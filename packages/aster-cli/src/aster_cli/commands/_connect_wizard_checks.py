# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reasoning selection, probe planning/execution, and saving for the connect wizard."""

import asyncio
import os
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import click
import yaml

from aster import paths
from aster.unifiedllm import connect

from . import _connect_prompts as prompts
from . import _connect_view as view
from ._connect_registry import diagnostic_context
from ._connect_wizard_metadata import reject_decision_media
from ._connect_wizard_state import (
    WizardState,
    clear_reasoning_controls,
    scrub_setup,
    setup_diagnostic,
    show_step,
)


def _wizard() -> Any:
    return sys.modules["aster_cli.commands._connect_wizard"]


def server_effort_levels(state: WizardState):
    """Return reasoning levels built from the effort names the server lists for this model.

    Returns ``{level: request settings}``, ``{}`` when the server says the
    model does not reason, or None when the server lists nothing. The list
    is only a suggestion; the chosen level is tested before it is saved.
    """
    efforts, supported = None, None
    for record in state.server_details.records if state.server_details else ():
        if record.get("schema") == "openrouter.fallback" or record.get("id") != state.model:
            continue
        facts = record.get("facts") or {}
        if isinstance(facts.get("supports_reasoning"), bool):
            supported = facts["supports_reasoning"]
        if facts.get("supported_reasoning_efforts"):
            efforts = list(facts["supported_reasoning_efforts"])
    if supported is False:
        return {}
    if not efforts:
        return None
    template = "adaptive" if state.api_style == "anthropic" else "effort"
    return {
        label: connect.reasoning_settings(template, state.api_style, label)
        for label in efforts
        if isinstance(label, str) and label
    } or None


def discovered_effort_levels(state: WizardState):
    """Return low/medium/high effort levels if the API style tests showed effort works.

    API style discovery sends one reasoning test call with an effort setting
    per API style. If the chosen API style returned reasoning for it, these
    three levels are offered (the chosen one is tested before saving).
    Returns None otherwise.
    """
    result = (state.interfaces.results or {}).get(state.api_style) if state.interfaces else None
    if result is None:
        return None
    for name, record in result.entry.get("provenance", {}).get("probes", {}).items():
        if (
            name.startswith("level:")
            and record.get("outcome") == "accepted"
            and record.get("reasoning_observed")
        ):
            template = state.reasoning_template or "effort"
            return {
                label: connect.reasoning_settings(template, state.api_style, label)
                for label in ("low", "medium", "high")
            }
    return None


def discovered_toggle_levels(state: WizardState):
    """Return "on"/"off" thinking levels for chat models that reason but ignore effort.

    Many open models served by vLLM or SGLang (Qwen, for example) turn
    thinking on and off with ``chat_template_kwargs.enable_thinking``. These
    levels are offered only for Chat Completions, when API style discovery
    saw reasoning but no effort test call returned it. The chosen setting is
    tested before saving. Returns None otherwise.
    """
    if state.api_style != "chat" or state.reasoning_template:
        return None
    result = (state.interfaces.results or {}).get("chat") if state.interfaces else None
    if result is None:
        return None
    probes = result.entry.get("provenance", {}).get("probes", {})
    effort_worked = any(
        name.startswith("level:")
        and record.get("outcome") == "accepted"
        and record.get("reasoning_observed")
        for name, record in probes.items()
    )
    reasons = any(record.get("reasoning_observed") for record in probes.values())
    if effort_worked or not reasons:
        return None
    return {
        "on": connect.reasoning_settings("toggle", "chat", "on"),
        "off": connect.reasoning_settings("toggle", "chat", "off"),
    }


def choose_reasoning(state: WizardState, *, deferred=False, edit=False) -> bool:
    """Ask which reasoning level to request for this route, if any.

    The levels offered come from, in order: ``--levels-file``, ``--levels``
    with ``--reasoning-template``, the saved entry, levels known for the
    model, the server's listed efforts, the API style tests, and exact
    OpenRouter information. Listing levels does not turn any on; the user
    picks one, keeps the current settings, or uses the model default. For
    a manual "on" thinking level, the thinking token allowance is also
    asked. Does nothing for decision API styles, or when ``deferred`` (the
    API style is not known yet). Returns False if the user cancels.
    """
    if state.api_style in connect.DECISION_API_STYLES:
        state.guided_reasoning_choice = state.guided_reasoning_levels = None
        state.guided_reasoning_route = state.guided_reasoning_active = None
        return True
    if deferred:
        view.note("Reasoning: choose after the request interface is known.")
        return True
    from aster.unifiedllm.connect._reasoning import native_levels

    route = (state.model, state.api_style, state.endpoint)
    if (
        not edit
        and state.guided_reasoning_route == route
        and state.guided_reasoning_choice is not None
    ):
        return True
    saved = state.editing or state.existing or {}
    routed = {
        "model_name": ("anthropic/" if state.api_style == "anthropic" else "openai/") + state.model,
        "api_base": connect.normalize_endpoint(state.endpoint),
        "api_style": state.api_style,
        "client_type": "responses" if state.api_style == "responses" else "completion",
    }
    if saved and not connect.same_media_route(saved, routed):
        saved = {}
    same_previous_route = state.guided_reasoning_route in {None, route}
    levels = deepcopy(state.edited_level_patches) if same_previous_route else None
    if state.levels_file:
        with Path(state.levels_file).open() as source:
            levels = yaml.safe_load(source)
    elif state.levels or state.reasoning_template:
        if not state.levels or not state.reasoning_template:
            raise click.UsageError("--reasoning-template and --levels must be supplied together.")
        levels = {
            label.strip(): connect.reasoning_settings(
                state.reasoning_template, state.api_style, label.strip()
            )
            for label in state.levels.split(",")
        }
    elif levels is None and saved:
        levels = deepcopy(saved.get("reasoning_levels"))
    native_manual = (
        state.manual_reasoning_origin
        and same_previous_route
        and not (state.levels_file or state.levels or state.reasoning_template)
    )
    if levels is None or native_manual:
        previous_on = deepcopy((levels or {}).get("on")) if native_manual else None
        levels = native_levels(
            state.selected_endpoint_model,
            model_id=state.model,
            api_style=state.api_style,
            source=state.endpoint_models_url,
            endpoint=state.endpoint,
        )
        native_manual = bool(levels and "on" in levels)
        state.manual_reasoning_origin = native_manual
        if native_manual and previous_on is not None:
            assert levels is not None
            levels["on"] = previous_on  # keep the allowance the user already set
    if levels is None:
        levels = server_effort_levels(state)
    if not levels:
        # The API style tests are more reliable than a server listing saying
        # the model does not reason, so they are used when they saw reasoning.
        levels = discovered_effort_levels(state) or discovered_toggle_levels(state) or levels
    if levels is None:
        # Use the catalogue's effort levels only when this endpoint is
        # OpenRouter itself and the record is for exactly this model.
        candidate = state.candidate or {}
        if (
            state.endpoint + "/models" == connect.CATALOGUE_URL
            and candidate.get("id") == state.model
        ):
            labels = (candidate.get("reasoning") or {}).get("supported_efforts") or []
            levels = {
                label: connect.reasoning_settings("effort", state.api_style, label)
                for label in labels
            } or None
    if levels is not None:
        from aster.unifiedllm.reasoning import ReasoningConfig

        ReasoningConfig(levels=levels)
    current = state.proposal.entry if edit and state.proposal else saved
    if state.reasoning_level is not None and not edit:
        from aster.unifiedllm.reasoning import ReasoningConfig

        ReasoningConfig(levels=levels).settings(state.reasoning_level)
        current = {**current, "reasoning_level": state.reasoning_level, "reasoning_levels": levels}
    if state.guided_reasoning_route not in {None, route}:
        current = {}
        state.guided_reasoning_active = None
    raw_controls = {
        "thinking",
        "reasoning",
        "reasoning_effort",
        "output_config",
        "chat_template_kwargs",
    }
    keep = bool(
        current.get("reasoning_level")
        or raw_controls & current.keys()
        or raw_controls & (current.get("extra_body") or {}).keys()
    )
    if not levels and not keep:
        view.note(
            "Reasoning: Model default (controls unknown)."
            if levels is None
            else "Reasoning: Model default (selection unsupported)."
        )
        state.guided_reasoning_choice = None
        state.guided_reasoning_levels = None
        state.guided_reasoning_route = route
        return True
    options = [("keep", "Keep current settings")] if keep else []
    options.append(("default", "Model default (no new override)"))
    selections = {}
    occupied = {"keep", "default", "cancel"}
    for label in levels or {}:
        token = label
        while token in occupied:
            token = "level:" + token
        occupied.add(token)
        selections[token] = label
        options.append((token, "Off" if label in {"off", "disabled", "none"} else label.title()))
    options = tuple(options)  # Ctrl-C cancels setup
    default = "keep" if keep else "default"
    if state.guided_reasoning_route == route and state.guided_reasoning_choice in dict(options):
        default = state.guided_reasoning_choice
    view.note("Choose how much reasoning to request. Test now checks your choice.")
    choice = prompts.labelled_choice("Reasoning", options, default=default)
    if choice == "cancel":
        view.note("Setup cancelled. Nothing saved.")
        return False
    state.guided_reasoning_current = deepcopy(current) if choice == "keep" else None
    state.guided_reasoning_active = (
        current.get("reasoning_level")
        if choice == "keep"
        else None
        if choice == "default"
        else selections[choice]
    )
    if choice == "keep" and current.get("reasoning_levels"):
        levels = deepcopy(current["reasoning_levels"])
    if native_manual and (
        choice == "on" or choice == "keep" and current.get("reasoning_level") == "on"
    ):
        state.manual_reasoning_owned = True
        assert levels is not None
        current_budget = levels["on"]["thinking"]["budget_tokens"]
        budget = prompts.prompt(
            "Reasoning token allowance (minimum 1,024)", default=str(current_budget)
        )
        try:
            budget = int(budget)
        except TypeError, ValueError:
            raise click.UsageError(
                "Reasoning token allowance must be an integer of at least 1,024."
            ) from None
        if budget < 1024:
            raise click.UsageError("Reasoning token allowance must be at least 1,024.")
        levels["on"] = {"thinking": {"type": "enabled", "budget_tokens": budget}}
    elif choice != "keep":
        state.manual_reasoning_owned = False
        if native_manual:
            assert levels is not None
            levels.pop("on", None)  # the "on" level is only kept when the user chooses it
    state.guided_reasoning_choice = choice
    state.guided_reasoning_levels = levels
    state.guided_reasoning_route = route
    return True


def bound_simple_reasoning(state: WizardState, levels) -> bool:
    """Make sure the thinking token allowance of a manual "on" level fits the reply cap.

    Only applies to the simple "on" level set up by this wizard; levels from
    files or templates are left alone. Thinking and the answer share the
    reply cap, so the allowance must be smaller. If it is not, the user can
    change the reply cap or the allowance, or cancel (returns False).
    """
    if not state.manual_reasoning_owned or state.guided_reasoning_active != "on":
        return True
    budget = levels["on"]["thinking"]["budget_tokens"]
    # Work out the reply cap the plan would choose without any thinking settings.
    base = connect.plan(
        state.alias or "candidate",
        state.model,
        state.api_style,
        state.endpoint,
        state.api_key_env,
        catalogue=state.candidate,
        endpoint_model=state.selected_endpoint_model,
        endpoint_models_url=state.endpoint_models_url,
        context_window=state.context_window,
        reply_tokens=state.reply_tokens,
        media_inputs=[],
        existing_entry=None,
    ).entry
    cap = connect.effective_config_snapshot(base)["params"]["max_tokens"]
    while budget >= cap:
        view.note(
            f"Reasoning needs at least 1,024 tokens and must be below the saved reply limit "
            f"({cap:,}); reasoning and the answer share that limit. No cap was changed."
        )
        if (
            prompts.labelled_choice(
                "The reply limit cannot fit this reasoning allowance",
                (("adjust", "Adjust reply limit"), ("cancel", "Cancel setup")),
                default="adjust",
            )
            == "cancel"
        ):
            return False
        maximum = (
            base.get("provenance", {}).get("catalogue_limits", {}).get("max_completion_tokens")
        )
        bounds = [
            v
            for v in (maximum, base.get("context_window", 0) - 1)
            if isinstance(v, int) and not isinstance(v, bool) and v > 0
        ]
        ceiling = min(bounds) if bounds else None
        if ceiling is not None and budget >= ceiling:
            view.note(
                f"The server limit ({ceiling:,}) cannot fit that allowance. Choose a smaller allowance or cancel."
            )
            action = prompts.labelled_choice(
                "Reasoning allowance exceeds the server limit",
                (("allowance", "Change reasoning allowance"), ("cancel", "Cancel setup")),
                default="allowance",
            )
            if action == "cancel":
                return False
            budget = int(
                prompts.prompt("Reasoning token allowance (minimum 1,024)", default="1024")
            )
            if budget < 1024:
                raise click.UsageError("Reasoning token allowance must be at least 1,024.")
            levels["on"]["thinking"]["budget_tokens"] = budget
            continue
        cap = prompts.choose_reply_limit(cap, ceiling, output_ceiling=maximum)
        state.reply_tokens = cap
    return True


def configure_checks(state: WizardState) -> bool:
    """Build the plan of test calls and the candidate model entry from all answers so far.

    Combines the route, media inputs, reasoning levels, limits and the
    model's published details into a ``connect.plan`` proposal, records in
    the entry's provenance where each value came from, and asks for the
    reply cap when it is not known yet. When editing, the saved entry's own
    settings are kept and only the edited fields are replaced; earlier test
    results are dropped. Stores ``state.proposal`` and ``state.configured``.
    Returns False if the user cancels.
    """
    reject_decision_media(state)
    from ._connect_input_policy import repair_native_media

    current = (
        prompts.parse_media_inputs(state.media_inputs)
        if state.media_inputs is not None
        else (state.editing or state.existing or {}).get("media_inputs", [])
    )
    repaired = repair_native_media(
        state, current, explicit=state.guided_media_explicit or state.yes
    )
    if repaired is None:
        return False
    _wizard().require_manual_limits(state)
    profile = connect.plan(
        state.alias or "candidate",
        state.model,
        state.api_style,
        state.endpoint,
        state.api_key_env,
        existing_entry=state.editing or state.existing,
        media_inputs=[] if state.editing is not None else repaired,
        structured_output_mode=(
            state.structured_output_mode
            if state.structured_output_mode_set
            else connect.STRUCTURED_OUTPUT_UNSET
        ),
        decision_image_transport=state.decision_image_transport,
        typesafe_danger_zone_images=state.typesafe_danger_zone_images,
    ).entry
    mode_kwargs = (
        {"structured_output_mode": profile["structured_output_mode"]}
        if "structured_output_mode" in profile
        else {}
    )
    if state.api_style in connect.DECISION_API_STYLES and any(
        (state.levels_file, state.levels, state.reasoning_template, state.reply_tokens)
    ):
        raise click.UsageError("Decision models do not use reasoning-level or reply-token options")
    if state.media_inputs is None or state.inherit_media_inputs:
        previous = connect.plan(
            state.alias or "candidate",
            state.model,
            state.api_style,
            state.endpoint,
            state.api_key_env,
            existing_entry=state.existing,
            media_inputs=[] if state.editing is not None else state.media_inputs,
            decision_image_transport=state.decision_image_transport,
            typesafe_danger_zone_images=state.typesafe_danger_zone_images,
        ).entry
        state.media_inputs = (
            list(repaired) if state.editing is not None else previous.get("media_inputs", [])
        )
    if state.levels_file and (state.levels or state.reasoning_template):
        raise click.UsageError("Use either --levels-file or --reasoning-template with --levels.")
    state.patches = deepcopy(state.edited_level_patches)
    if state.editing is not None and state.api_style not in connect.DECISION_API_STYLES:
        labels = state.candidate.get("reasoning", {}).get("supported_efforts", [])
        original_levels = state.editing.get("reasoning_levels", {})
        if not state.levels_file and any(label not in original_levels for label in labels):
            raise click.UsageError(
                "New reasoning levels need request settings; supply --levels-file"
            )
        if not state.levels_file:
            state.patches = {label: deepcopy(original_levels[label]) for label in labels}
    if state.levels_file:
        with Path(state.levels_file).open() as source:
            state.patches = yaml.safe_load(source)
    if state.levels or state.reasoning_template:
        if not state.reasoning_template or not state.levels:
            raise click.UsageError("--reasoning-template and --levels must be supplied together.")
        state.patches = {
            label.strip(): connect.reasoning_settings(
                state.reasoning_template, state.api_style, label.strip()
            )
            for label in state.levels.split(",")
        }
    if state.guided_reasoning_levels is not None and state.guided_reasoning_choice is not None:
        state.patches = deepcopy(state.guided_reasoning_levels)

    if not bound_simple_reasoning(state, state.patches):
        return False
    planning_candidate = state.candidate
    if state.manual_limits and planning_candidate is not None:
        # Use the context limit the user just entered, not the older value in
        # the candidate. plan() still applies the server's own limits.
        planning_candidate = deepcopy(planning_candidate)
        planning_candidate["context_length"] = state.context_window
        planning_candidate.setdefault("limit_sources", {})["context_length"] = "user"
        if planning_candidate.get("top_provider"):
            planning_candidate["top_provider"].pop("context_length", None)
    state.proposal = connect.plan(
        state.alias or "candidate",
        state.model,
        state.api_style,
        state.endpoint,
        state.api_key_env,
        catalogue=planning_candidate,
        catalogue_settings=bool(state.edited_settings),
        endpoint_model=state.selected_endpoint_model,
        endpoint_models_url=state.endpoint_models_url,
        media_inputs=[] if state.editing is not None else state.media_inputs,
        test_media_inputs=state.test_media_inputs,
        decision_image_transport=state.decision_image_transport,
        typesafe_danger_zone_images=state.typesafe_danger_zone_images,
        reasoning_levels=state.patches,
        **({"reasoning_level": state.reasoning_level} if state.reasoning_level is not None else {}),
        budget_tokens=state.budget_tokens,
        output_tokens=state.output_tokens,
        reasoning_output_tokens=state.reasoning_output_tokens,
        existing_entry=state.interfaces.results[state.api_style].entry
        if state.interfaces
        else state.existing,
        session_checks=state.approval == "all"
        and state.api_style not in connect.DECISION_API_STYLES,
        reply_tokens=state.reply_tokens,
        cache_enabled=state.cache_enabled,
        # Guided setup tests only the reasoning level the user chose.
        checked_levels=([state.guided_reasoning_active] if state.guided_reasoning_active else [])
        if state.guided
        and state.editing is None
        and not (state.levels or state.levels_file or state.reasoning_template)
        else None,
        **mode_kwargs,
    )
    if (
        state.guided
        and state.editing is None
        and state.interfaces
        and state.guided_reasoning_choice is None
        and not (state.levels or state.levels_file or state.reasoning_template)
    ):
        # The user was not asked about reasoning. The one level used by the API
        # style tests was only for testing, so do not save it.
        state.proposal.entry.pop("reasoning_levels", None)
        state.proposal.entry.pop("reasoning_default", None)
    if state.server_details is not None:
        state.proposal.entry["provenance"]["server_details"] = scrub_setup(
            state, {"id": state.model, "records": list(state.server_details.records)}
        )
    if state.interfaces:
        state.proposal.entry["provenance"]["interface_endpoint"] = deepcopy(
            state.interfaces.results[state.api_style]
            .entry["provenance"]
            .get("interface_endpoint", {})
        )
    if "advertised_model" in state.proposal.entry.get("provenance", {}) and state.models_url:
        state.proposal.entry["provenance"]["models_url"] = state.models_url
    if state.editing is not None:
        # Start from the saved entry, so its client settings, custom request
        # parameters and reasoning level settings are kept as they are. Only
        # the fields listed below are taken from the new plan.
        merged = deepcopy(state.editing)
        for field in (
            "structured_output_mode",
            "media_inputs",
            "decision_image_transport",
            "typesafe_danger_zone_images",
            "context_window",
            "max_output_tokens",
            "reasoning_levels",
            "reasoning_default",
        ):
            merged.pop(field, None)
            if field in state.proposal.entry:
                merged[field] = deepcopy(state.proposal.entry[field])
        # The plan was built with no media inputs, because its route is only
        # an approximation of the saved entry. Put the user's media choice on
        # the saved entry; refresh_plan below checks it before any test call
        # or save.
        merged["media_inputs"] = list(state.media_inputs or [])
        merged["api_key_env"] = state.api_key_env
        merged.setdefault("api_style", state.api_style)
        if state.proposal.entry.get("allowed_openai_params"):
            merged["allowed_openai_params"] = sorted(
                set(merged.get("allowed_openai_params", []))
                | set(state.proposal.entry["allowed_openai_params"])
            )
        if "reasoning_levels" not in state.editing and not merged.get("reasoning_levels"):
            merged.pop("reasoning_levels", None)
        merged["provenance"] = {
            **deepcopy(state.editing.get("provenance", {})),
            **state.proposal.entry["provenance"],
        }
        merged["provenance"]["probes"] = {}  # Old test results do not apply to edits.
        if state.editing.get("structured_output_mode") != merged.get("structured_output_mode"):
            for field in ("session_checks", "requests_accepted", "reasoning_observed"):
                merged["provenance"].pop(field, None)
        state.proposal = replace(state.proposal, entry=merged)
        if state.api_style == "responses":
            for check in state.proposal.probes:
                for field in ("store", "include"):
                    check.body.pop(field, None)
                    if field in merged:
                        check.body[field] = deepcopy(merged[field])
    if state.edited_settings:
        for field in (
            "context_window",
            "max_output_tokens",
            "reasoning_levels",
            "reasoning_default",
        ):
            state.proposal.entry["provenance"][field] = {
                "source": "user",
                "value": state.proposal.entry.get(field),
            }
    choice = state.guided_reasoning_choice
    if state.api_style not in connect.DECISION_API_STYLES and choice is not None:
        entry = state.proposal.entry
        if choice == "keep":
            current = state.guided_reasoning_current or {}
            for field in (
                "thinking",
                "reasoning",
                "reasoning_effort",
                "output_config",
                "chat_template_kwargs",
            ):
                if field in current:
                    entry[field] = deepcopy(current[field])
            if current.get("extra_body"):
                entry.setdefault("extra_body", {}).update(deepcopy(current["extra_body"]))
            if state.guided_reasoning_active is not None:
                entry["reasoning_level"] = state.guided_reasoning_active
        elif choice == "default":
            entry.pop("reasoning_level", None)
            clear_reasoning_controls(entry)
            if isinstance(entry.get("extra_body"), dict):
                clear_reasoning_controls(entry["extra_body"])
                if not entry["extra_body"]:
                    entry.pop("extra_body")
        else:
            entry["reasoning_level"] = state.guided_reasoning_active
        entry["provenance"]["reasoning_selection"] = {
            "source": "user",
            "choice": choice,
            "active": entry.get("reasoning_level"),
        }
    state.interface_spent = state.interfaces.tokens_charged_to_budget if state.interfaces else 0
    state.proposal = replace(
        state.proposal,
        budget_tokens=max(0, state.budget_tokens - state.tokens_spent),
    )
    if state.interfaces:
        state.proposal.entry["provenance"]["interfaces"] = {
            style: state.result.entry["provenance"]["probes"]["routing"]
            for style, state.result in state.interfaces.results.items()
        }
    if state.context_window:
        state.proposal = replace(
            state.proposal,
            entry=connect.apply_context_window(
                state.proposal.entry,
                state.context_window,
                model=state.model,
                endpoint_model=state.selected_endpoint_model,
            ),
        )
    if state.manual_limits and state.api_style not in connect.DECISION_API_STYLES:
        provenance = state.proposal.entry["provenance"]
        provenance["manual_limits"] = {"source": "user", **state.manual_limits}
        provenance["context_window"].update(
            value=state.proposal.entry["context_window"],
            declared=state.manual_limits["context_window"],
            effective=state.proposal.entry["context_window"],
        )
        # Limits typed by the user are neither catalogue values nor test
        # results, so drop those records.
        provenance["limit_sources"] = {"context_length": "user"}
        provenance.pop("catalogue", None)
        provenance["probes"] = {}
    if state.patches:
        state.proposal.entry["provenance"]["reasoning_levels"] = {
            "source": "user",
            "template": state.reasoning_template,
        }
    if (
        not state.guided
        and state.api_style not in connect.DECISION_API_STYLES
        and "context_window" not in state.proposal.entry
    ):
        view.note(
            scrub_setup(
                state,
                "Context limit unknown; ASTER will use its default. Set --context-window if you know the server limit.",
            )
        )
    state.configured = connect.configure_entry(
        state.proposal.entry,
        reply_tokens=state.reply_tokens,
        cache_enabled=state.cache_enabled,
        **mode_kwargs,
    )
    if state.api_style in connect.DECISION_API_STYLES:
        state.proposal = connect.refresh_plan(replace(state.proposal, entry=state.configured))
        state.remaining_estimate = state.proposal.token_estimate
        if not state.guided:
            view.line(scrub_setup(state, "Decision calls have no reply limit."))
        return True
    if state.reply_tokens is None and not state.yes and not state.guided:
        output_ceiling = (
            state.configured["provenance"].get("catalogue_limits", {}).get("max_completion_tokens")
        )
        if not (
            isinstance(output_ceiling, int)
            and not isinstance(output_ceiling, bool)
            and output_ceiling > 0
        ):
            output_ceiling = None
        bounds = [
            v
            for v in (
                state.configured["context_window"] - 1
                if state.configured.get("context_window")
                else None,
                output_ceiling,
            )
            if isinstance(v, int) and v > 0
        ]
        chosen_cap = prompts.choose_reply_limit(
            state.configured["max_tokens"],
            min(bounds) if bounds else None,
            output_ceiling=output_ceiling,
            source=state.configured["provenance"]["reply_limit"]["source"],
        )
        state.configured = connect.configure_entry(state.configured, reply_tokens=chosen_cap)
    state.proposal = connect.refresh_plan(replace(state.proposal, entry=state.configured))
    state.remaining_estimate = state.proposal.token_estimate
    if not state.guided:
        view.line(
            scrub_setup(
                state,
                f"Saved reply limit: {state.configured['max_tokens']:,} tokens, shared by reasoning and the answer.",
            )
        )
    for label, limit in state.configured["provenance"].get("level_reply_limits", {}).items():
        view.line(
            scrub_setup(
                state,
                f"Reasoning level {label}: reply limit raised to {limit['value']:,} tokens to leave room for its thinking budget.",
            ),
            fg="yellow",
        )
    return True


def baseline_allows_save(state: WizardState) -> bool:
    """Return True if the entry may be saved after the test calls.

    Without test calls (``--no-probe`` or approval ``none``) the entry is
    saved as untested. Otherwise the basic test call must have passed for
    both the tested entry and the entry about to be saved; if not, the
    reason is shown and False is returned.
    """
    if state.no_probe or state.approval == "none":
        return True
    entry = state.result.entry if state.result is not None else {}
    record = entry.get("provenance", {}).get("probes", {}).get("routing", {})
    candidate = connect.configure_entry(entry)
    # If the entry to save was changed after the tests, it must pass the
    # check on its own; the tested entry's result does not cover it.
    configured = state.configured if state.configured is not None else candidate
    if connect.routing_allows_save(entry, candidate) and connect.routing_allows_save(
        entry, configured
    ):
        return True
    state.test_failed = True
    reason = view.connection_detail(record)
    # Show only the summary from connection_detail, never the provider's
    # raw error or reply.
    view.note(
        scrub_setup(
            state,
            "Nothing was saved. Connection: " + reason.rstrip(".") + ". "
            "Review the server URL and settings, or increase --budget-tokens if checks were skipped. "
            "Review the current configuration before retrying or explicitly saving untested. "
            "Add --no-catalogue and an explicit model ID to avoid listing/metadata requests. "
            "See docs/model-configuration.md. No model entry or key was written.",
        ),
        err=True,
    )
    return False


def run_checks(state: WizardState) -> bool:
    """Step 4: send the approved test calls and show their results.

    Runs ``connect.run_steps`` on the plan within the remaining token budget,
    then enables media kinds whose tests passed, warns about calls skipped
    for lack of budget and about reasoning levels that returned no
    reasoning, and prints troubleshooting output when needed. Returns
    whether the entry may be saved (see ``baseline_allows_save``).
    """
    if not state.no_probe and state.approval != "none":
        show_step(state, 4)
    if state.api_style in connect.DECISION_API_STYLES:
        checks = ["decision connection", "boolean, choice and score answers"]
        if state.test_media_inputs:
            checks.append("image access and sample color")
    else:
        checks = ["connection", "tools"]
        if state.proposal.entry.get("reasoning_levels"):
            checks.append("reasoning")
        if any(p.name.startswith("media:") for p in state.proposal.probes):
            checks.append("media inputs")
    if state.proposal.session_checks:
        checks.append("conversation")
    view.line(
        scrub_setup(state, "Checking " + ", ".join(checks[:-1]) + " and " + checks[-1] + "…"),
        fg="bright_cyan",
        bold=True,
    )
    if state.remaining_estimate > state.proposal.budget_tokens:
        view.note(
            scrub_setup(
                state, "Some tests will be skipped. Increase --budget-tokens to run them all."
            ),
            err=True,
        )
    if state.budget_tokens is None:
        state.budget_tokens = state.proposal.budget_tokens
    state.proposal = replace(
        state.proposal, budget_tokens=max(0, state.budget_tokens - state.tokens_spent)
    )
    state.result = asyncio.run(
        _wizard().show_checks(
            connect.run_steps(state.proposal, approved=state.approval, api_key=state.api_key),
            reasoning_levels=state.proposal.entry.get("reasoning_levels"),
            media_inputs=state.media_inputs,
            diagnostics=state.show_diagnostics,
        )
    )
    state.tokens_spent += state.result.entry["provenance"].get("tokens_charged_to_budget", 0)
    state.result.entry["provenance"]["tokens_charged_to_budget"] = state.tokens_spent
    # Settings the server rejected during the tests were turned off in the
    # tested entry. The entry to save must have the same settings.
    for name, record_key in (
        ("cache_breakpoint", "explicit_cache"),
        ("include", "encrypted_reasoning"),
    ):
        record = state.result.entry["provenance"].get(record_key) or {}
        if (
            record.get("outcome") == "rejected"
            and state.configured is not None
            and name in state.result.entry
        ):
            state.configured[name] = deepcopy(state.result.entry[name])
    skipped = [
        name
        for name, record in state.result.entry["provenance"]["probes"].items()
        if record.get("reason") == "budget exhausted"
    ]
    if skipped:
        view.note(
            scrub_setup(
                state,
                "Warning: setup is incomplete; check budget used up before "
                + ", ".join(view.check_label(name) for name in skipped)
                + ". These settings have not been checked.",
            ),
            err=True,
        )
    if state.test_media_inputs:
        facts = state.result.entry["provenance"]["probes"]
        enabled = list(state.media_inputs)
        from ._connect_input_policy import available_media

        available = available_media(state, entry=state.result.entry)
        for kind in state.test_media_inputs:
            if (
                kind in available
                and facts.get(f"media:{kind}", {}).get("outcome") == "passed"
                and kind not in enabled
            ):
                enabled.append(kind)
        state.result.entry["media_inputs"] = enabled
    decision = connect.verdict(state.result.entry)
    state.unobserved = decision.unobserved_levels
    checks = {
        **state.result.entry["provenance"]["probes"],
        **state.result.entry["provenance"].get("session_checks", {}),
    }
    baseline_ok = _wizard().baseline_allows_save(state)
    if state.approval != "none" and (
        decision.needs_attention
        or any(
            checks[name].get("reason") != "not approved" and not media_cannot_apply(checks[name])
            for name in decision.skipped
        )
    ):
        # Print the troubleshooting prompt when the basic test call failed (or
        # --show-diagnostics is set); for other gaps only print a hint.
        if state.show_diagnostics or not baseline_ok:
            click.echo(
                "Agent diagnostic prompt:\n"
                + setup_diagnostic(
                    state,
                    "checks",
                    state.result.entry,
                    checks,
                    api_key=state.api_key,
                    run_context=diagnostic_context(
                        target=state.path,
                        alias=state.alias,
                        model=state.model,
                        endpoint=state.endpoint,
                        api_key_env=state.api_key_env,
                        api_key=state.api_key,
                        budget=state.budget_tokens,
                        remaining=max(
                            0,
                            state.budget_tokens - state.tokens_spent,
                        ),
                        output_tokens=state.output_tokens,
                        reasoning_output_tokens=state.reasoning_output_tokens,
                    ),
                )
            )
        else:
            view.line(
                scrub_setup(state, "For troubleshooting details, rerun with --show-diagnostics."),
                dim=True,
            )
    if state.unobserved:
        view.note(
            scrub_setup(
                state,
                "Warning: no reasoning information was returned for: "
                + ", ".join(state.unobserved)
                + ". Reasoning may still be active. Try another API format or review the server settings.",
            ),
            err=True,
        )
    return baseline_ok


def media_cannot_apply(record: dict) -> bool:
    """Return True for a media test call the API style can never send.

    Such a result is not something the user can fix, so it does not trigger
    troubleshooting output.
    """
    reason = str(record.get("reason", ""))
    return (
        record.get("implementation_supported") is False
        or reason.startswith("Unsupported media input for ")
        or reason.startswith(("Video testing not implemented", "Audio testing not implemented"))
    )


def save_model(state: WizardState) -> bool:
    """Step 5: review the entry, ask for the alias, and write it to the registry file.

    Shows the media settings and test results, lets the user change media
    inputs that were not confirmed, asks for the alias (and whether to
    replace an existing one), shows a summary, and writes the entry after
    confirmation. A key typed in during setup can be saved to the user's
    secrets file. Returns False when the user cancels or the basic test call
    did not pass.
    """
    if not _wizard().baseline_allows_save(state):
        return False
    show_step(state, 5)
    if state.no_probe or state.approval == "none":
        view.line(scrub_setup(state, "Connection: not tested (manual setup)"), fg="yellow")
    if state.api_style in connect.DECISION_API_STYLES:
        view.line(
            scrub_setup(
                state,
                "Image requests: "
                + (
                    "OpenAI Decisions"
                    if state.api_style == "openai"
                    else "TypeSafe multipart"
                    if state.result.entry["decision_image_transport"] == "typesafe_multipart"
                    else "System One JSON"
                )
                + (
                    " · experimental images on"
                    if state.result.entry["typesafe_danger_zone_images"]
                    else ""
                ),
            )
        )
    if "media_inputs" in state.result.entry:
        view.media_settings(state.result.entry)
    if state.test_media_inputs:
        facts = state.result.entry["provenance"]["probes"]
        unavailable = [
            kind
            for kind in state.test_media_inputs
            if facts.get(f"media:{kind}", {}).get("outcome") == "unavailable"
        ]
        if unavailable:
            from ._connect_input_policy import available_media

            view.line(scrub_setup(state, "Not available in this test: " + ", ".join(unavailable)))
            view.line(
                scrub_setup(
                    state,
                    "Inputs not supported by this request interface cannot be enabled. Other implemented inputs may be selected manually as not tested."
                    if len(available_media(state, entry=state.result.entry)) == 2
                    else "Unavailable inputs were not tested on this connection. Keep these settings, or enable inputs manually as unverified.",
                ),
                dim=True,
            )
    from ._connect_input_policy import repair_native_media

    repaired = repair_native_media(
        state, state.result.entry.get("media_inputs", []), entry=state.result.entry
    )
    if repaired is None:
        return False
    state.result.entry["media_inputs"] = repaired
    connect.configure_entry(state.result.entry)  # raises on an invalid entry before saving
    tested_media_inputs = list(state.result.entry.get("media_inputs", []))
    media_facts = state.result.entry.get("provenance", {}).get("probes", {})
    enabled_now = state.result.entry.get("media_inputs", [])
    all_passed = bool(state.test_media_inputs) and all(
        (media_facts.get(f"media:{kind}", {}).get("outcome") == "passed" and kind in enabled_now)
        or (
            media_facts.get(f"media:{kind}", {}).get("outcome") == "rejected"
            and kind not in enabled_now
        )
        for kind in state.test_media_inputs
    )
    # Nothing to ask when every tested kind either passed (and is on) or was
    # rejected by the server (and is off). If the model only said it could not
    # see a sample, the user may still choose to enable that kind.
    if not state.yes and state.test_media_inputs and not all_passed:
        action = prompts.review_media_inputs(state.result.entry["media_inputs"])
        if action == "manual":
            view.line(
                scrub_setup(state, "Inputs enabled manually will be saved as not tested."),
                fg="yellow",
            )
            from ._connect_input_policy import picker_options

            selected = prompts.choose_media_inputs(
                state.result.entry["media_inputs"],
                **picker_options(state, entry=state.result.entry),
            )
            connect.configure_entry({**state.result.entry, "media_inputs": selected})
            state.result.entry["media_inputs"] = selected
    if tested_media_inputs != state.result.entry.get("media_inputs", []):
        view.media_settings(state.result.entry)
    if state.test_media_inputs:
        facts = state.result.entry["provenance"]["probes"]
        for kind in state.test_media_inputs:
            record = facts.get(f"media:{kind}", {})
            if record.get("outcome") in {"inconclusive", "rejected", "unavailable"} and (
                kind in tested_media_inputs
            ) != (kind in state.result.entry["media_inputs"]):
                headline = view.check_outcome("media:" + kind, record, "attention")
                view.progress_result(
                    "–" if headline == "Not available" else "!",
                    view.check_label("media:" + kind),
                    view.media_test_detail(
                        kind, record, media_inputs=state.result.entry["media_inputs"]
                    ),
                    headline=headline,
                )
    if not _wizard().baseline_allows_save(state):
        return False
    # The media settings above have been reviewed before deciding to save.
    # The tests may have taken a while, so read the registry file again: an
    # alias may have been added since setup started.
    state.data = {}
    if state.path.exists():
        with state.path.open() as source:
            state.data = yaml.safe_load(source) or {}
    if isinstance(state.data, dict) and state.data.get("models") is None:
        state.data["models"] = {}
    if not isinstance(state.data, dict) or not isinstance(state.data.get("models", {}), dict):
        raise click.ClickException("Registry must contain a models mapping.")
    while not state.alias or not state.alias.strip():
        state.alias = prompts.prompt(
            "Save this model as",
            default=state.model.rsplit("/", 1)[-1],
            suggestions=list(state.data.get("models", {})) + [state.model.rsplit("/", 1)[-1]],
            existing=tuple(state.data.get("models", {})),
        )
        if not state.alias.strip():
            view.note(scrub_setup(state, "Enter a non-empty model name."), err=True)
    if state.alias in state.data.get("models", {}):
        view.note(
            scrub_setup(
                state, f"Warning: saving will overwrite model {state.alias!r} in {state.path}."
            ),
            err=True,
        )
        if not state.yes and not prompts.confirm("Replace this model?", default=False):
            return False
    expected_alias = connect.alias_target(state.data.get("models", {}), state.alias)
    state.result = replace(state.result, alias=state.alias)
    view.line(
        scrub_setup(
            state, f"{state.alias} · {state.model} · {prompts.choice_label(state.api_style)}"
        ),
        bold=True,
    )
    if state.show_config:
        preview = scrub_setup(state, {"models": {state.alias: state.result.entry}})
        click.echo(yaml.safe_dump(preview, sort_keys=False))
    else:
        view.line(
            scrub_setup(state, "Use --show-config to preview the full YAML settings."),
            dim=True,
        )
    if shadow := _wizard().shadowing_source(
        state.alias, state.path, extra_priority=bool(state.working_dir)
    ):
        view.line(
            scrub_setup(
                state,
                f"Warning: {shadow} currently defines this alias and takes precedence over this destination. Update that file or explicitly load {state.path} to use this entry.",
            ),
            fg="yellow",
        )
    if state.api_style in connect.DECISION_API_STYLES:
        view.line(scrub_setup(state, f"Save summary: {prompts.choice_label(state.api_style)}"))
    else:
        view.line(
            scrub_setup(
                state,
                f"Save summary: {prompts.choice_label(state.result.entry['api_style'])} · reply limit {state.result.entry['max_tokens']:,} tokens",
            )
        )
        view.line(
            scrub_setup(
                state,
                "Reasoning: "
                + (
                    state.result.entry["reasoning_level"].title()
                    if state.result.entry.get("reasoning_level")
                    else "Keep current settings"
                    if state.guided_reasoning_choice == "keep"
                    else "Model default (no new override)"
                ),
            )
        )
    if state.api_style not in connect.DECISION_API_STYLES and (
        "cache_breakpoint" in state.result.entry and state.result.entry["cache_breakpoint"] is None
    ):
        view.fields([("Caching", "Off")])
    view.fields(scrub_setup(state, structured_output_rows(state.result.entry)))
    from aster.unifiedllm.connect._verification import save_verification

    confidence, _ = save_verification(state.result.entry)
    view.fields([("Verification", confidence["state"] + " (recorded checks only)")])
    reviewed_entry = deepcopy(state.result.entry)
    if state.yes or prompts.confirm(f"Write model entry to {state.path}?", default=True):
        save_key_path = None
        if (
            state.api_key
            and state.api_key_env
            and state.api_key != os.environ.get(state.api_key_env)
        ):
            secrets_path = paths.get_user_dir("secrets.yaml")
            view.line(
                scrub_setup(
                    state,
                    f"This setup used a new key. It can be saved in {secrets_path} as plain text (not encrypted), readable only by your account.",
                )
            )
            save_key_path = (
                secrets_path
                if not state.yes
                and prompts.confirm("Save this key for future ASTER runs?", default=True)
                else None
            )
        if state.result.entry != reviewed_entry:
            raise ValueError("Model settings changed after review; review and retest before saving")
        if not _wizard().baseline_allows_save(state):
            return False
        if save_key_path is not None:
            from aster.secrets import new_secret_env

            def key_references(document):
                """Return the profiles in ``document`` that use the new key variable."""
                return {
                    alias: profile
                    for alias, profile in (document.get("models") or {}).items()
                    if isinstance(profile, dict) and profile.get("api_key_env") == state.api_key_env
                }

            # References that exist before the commit were not written by it,
            # so they alone must not keep the new key after a failed save. If
            # the file cannot be read now, assume there were none (keeps the key).
            try:
                before_document = yaml.safe_load(state.path.read_text())
                earlier_references = (
                    key_references(before_document)
                    if isinstance(before_document, dict)
                    and isinstance(before_document.get("models", {}), dict)
                    else {}
                )
            except Exception:
                earlier_references = {}

            def model_may_be_saved():
                # The usual registry reader ignores read and parse errors. Here an
                # unreadable file must not count as "model not saved", so read
                # it directly and let errors other than a missing file propagate.
                try:
                    saved_document = yaml.safe_load(state.path.read_text())
                except FileNotFoundError:
                    return False
                if not isinstance(saved_document, dict) or not isinstance(
                    saved_document.get("models", {}), dict
                ):
                    raise ValueError("Cannot determine whether the model was committed")
                # Another process may have changed the entry or its alias in the
                # meantime but still use the new key variable. If any entry that
                # was not there unchanged before the commit uses it, keep the
                # saved key.
                return any(
                    earlier_references.get(alias) != profile
                    for alias, profile in key_references(saved_document).items()
                )

            with new_secret_env(
                save_key_path,
                state.api_key_env,
                state.api_key,
                model_may_be_saved=model_may_be_saved,
                rollback_guard=lambda: connect.registry_write_lock(state.path),
            ):
                connect.write(
                    state.result.entry, state.path, alias=state.alias, expected_alias=expected_alias
                )
            view.line(
                scrub_setup(
                    state,
                    f"Saved key as {state.api_key_env}. Existing secret values are preserved.",
                )
            )
            if os.environ.get(state.api_key_env):
                view.line(
                    scrub_setup(
                        state,
                        f"Your current environment still overrides this file. Unset or update {state.api_key_env} before starting ASTER again.",
                    ),
                    fg="yellow",
                )
        else:
            connect.write(
                state.result.entry, state.path, alias=state.alias, expected_alias=expected_alias
            )
        view.section("Saved model")
        view.fields(scrub_setup(state, [("Alias", state.alias), ("File", state.path)]))
        view.media_settings(state.result.entry)
        view.fields(scrub_setup(state, structured_output_rows(state.result.entry)))
        if state.api_style in connect.DECISION_API_STYLES:
            view.line(
                scrub_setup(
                    state,
                    f"API format: {prompts.choice_label(state.api_style)} · decision model: {state.result.entry['model_name']}",
                )
            )
        if state.api_style not in connect.DECISION_API_STYLES:
            view.line(
                scrub_setup(
                    state,
                    f"API format: {prompts.choice_label(state.api_style)} · reply limit: {state.result.entry['max_tokens']:,} tokens",
                )
            )
        if (
            state.api_key
            and save_key_path is None
            and state.api_key != os.environ.get(state.api_key_env)
        ):
            view.note(
                scrub_setup(
                    state,
                    f"The key was not saved. Set {state.api_key_env} (or add it to your ASTER secrets file) before using this alias.",
                )
            )
        view.note(
            scrub_setup(
                state,
                f'Use it in Python: get_decision_model("{state.alias}")'
                if state.api_style in connect.DECISION_API_STYLES
                else f'Use it in Python: get_llm_client("{state.alias}")',
            )
        )
        if state.output and not state.working_dir:
            view.note(
                scrub_setup(
                    state,
                    "For a custom path, include it in ASTER_LLM_CONFIG or reload_registry(path).",
                )
            )
    return True


def structured_output_rows(entry):
    """Return review rows describing the entry's structured output (typed JSON) setting.

    The chosen mode and whether native JSON was actually seen in the test
    requests are shown as separate rows. Returns no rows if the entry has
    no ``structured_output_mode``.
    """
    if "structured_output_mode" not in entry:
        return []
    mode = entry["structured_output_mode"]
    profile = entry.get("provenance", {}).get("structured_output_profile", {})
    rows = [
        (
            "Answer format",
            "Native JSON (recommended by this server)"
            if mode == "anthropic" and profile.get("recommended")
            else "Native JSON (your choice)"
            if mode == "anthropic"
            else "Standard JSON",
        ),
        ("Structured output", f"{mode or 'none'} (declared)"),
    ]
    if mode == "anthropic":
        baseline = entry.get("provenance", {}).get("probes", {}).get("routing", {})
        observed = (
            connect.verification_is_current(baseline, entry)
            and baseline.get("structured_output_schema_observed") is True
            and baseline.get("structured_output_conflicts_observed") is False
            and baseline.get("settings_sent") is True
        )
        rows.append(("Native JSON", "Observed" if observed else "Not confirmed"))
    return rows
