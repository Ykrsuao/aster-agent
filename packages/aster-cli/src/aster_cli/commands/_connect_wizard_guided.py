# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guided setup proposal review and top-level wizard entry point."""

import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import click
import httpx
import yaml

from aster import paths
from aster._platform import PosixOnlyFeatureError
from aster.unifiedllm import connect

from . import _connect_prompts as prompts
from . import _connect_view as view
from ._connect_registry import diagnostic_context
from ._connect_wizard_checks import choose_reasoning, structured_output_rows
from ._connect_wizard_connection import (
    discard_chat_limits,
    keep_untested_media,
    select_request_interface,
)
from ._connect_wizard_metadata import (
    discard_catalogue_settings,
    select_manual_media,
    show_model_metadata,
)
from ._connect_wizard_state import (
    RestartSetup,
    WizardState,
    known_decision_model,
    offer_restart,
    scrub_setup,
    setup_diagnostic,
    show_step,
)


def _wizard() -> Any:
    return sys.modules["aster_cli.commands._connect_wizard"]


def show_guided_proposal(state: WizardState, *, deferred_style=False, updated=False):
    """Print the summary of the current plan: route, limits, reasoning, media and tests.

    Shown before the user decides to test, save or change settings, and
    again (``updated``) after each change, always from the current plan
    rather than the first one. ``deferred_style`` means the API style will
    only be found by testing.
    """
    entry = state.proposal.entry
    maximum = entry.get("provenance", {}).get("catalogue_limits", {}).get("max_completion_tokens")
    if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum <= 0:
        maximum = None
    view.section("Proposed configuration" + (" (updated)" if updated else ""))
    rows = [
        ("Model", scrub_setup(state, state.model)),
        ("Endpoint", scrub_setup(state, state.endpoint)),
        ("Interface", prompts.choice_label(state.api_style)),
    ]
    if deferred_style:
        rows.append(("Discovery", "When you choose Test now"))
    if state.api_style not in connect.DECISION_API_STYLES:
        rows.extend(
            (
                (
                    "Effective context bound" if state.manual_limits else "Context window",
                    f"{entry['context_window']:,} tokens"
                    if entry.get("context_window")
                    else "Not set",
                ),
                ("Reply limit", f"{entry['max_tokens']:,} tokens"),
            )
        )
        if state.manual_limits:
            rows.extend(
                [
                    (
                        "Context window (declared)",
                        f"{state.manual_limits['context_window']:,} tokens",
                    ),
                    (
                        "Input token limit (declared)",
                        f"{state.manual_limits['max_input_tokens']:,} tokens",
                    ),
                ]
            )
        if maximum:
            rows.append(("Reply maximum", f"{maximum:,} tokens"))
        if "cache_breakpoint" in entry and entry["cache_breakpoint"] is None:
            rows.append(("Caching", "Off"))
        active = entry.get("reasoning_level")
        label = active.title() if active else "Model default (no new override)"
        if state.guided_reasoning_choice == "keep" and active is None:
            label = "Keep current settings"
        rows.append(("Reasoning", label))
        seen = bool(state.interfaces and state.interfaces.reasoning_observed.get(state.api_style))
        rows.append(
            (
                "Reasoning check",
                "Returned during discovery; Test now checks your choice"
                if seen
                else "Test now checks your choice",
            )
        )
        if entry.get("reasoning_levels"):
            rows.append(("Other available choices", ", ".join(entry["reasoning_levels"])))
        rows.extend(structured_output_rows(entry))
    else:
        transport = (
            "OpenAI Decisions"
            if state.api_style == "openai"
            else "TypeSafe multipart"
            if state.decision_image_transport == "typesafe_multipart"
            else "System One JSON"
        )
        rows.append(("Image requests", transport))
        if state.typesafe_danger_zone_images:
            rows.append(("Image option", "experimental images on"))
    view.fields(scrub_setup(state, rows))
    if state.manual_limits and state.api_style not in connect.DECISION_API_STYLES:
        view.fields(scrub_setup(state, [("Model details", "Your settings")]))
        view.note(
            "Saved context bound is no greater than the smaller declared limit; raw limits remain in this review, not the saved registry."
        )
    elif state.edited_settings:
        view.fields(scrub_setup(state, [("Model details", "Your settings")]))
    elif (
        state.candidate is not None
        and state.editing is None
        and (
            state.candidate.get("context_length")
            or (state.candidate.get("top_provider") or {}).get("max_completion_tokens")
            or (state.candidate.get("reasoning") or {}).get("supported_efforts")
            or isinstance((state.candidate.get("reasoning") or {}).get("default_enabled"), bool)
            or state.candidate.get("description")
            or any(connect.media_metadata(state.candidate).values())
        )
    ):
        sources = set((state.candidate.get("limit_sources") or {}).values())
        endpoint_facts = bool(state.candidate.get("endpoint_limits"))
        endpoint_media = bool(state.endpoint_models_url) and (
            (state.media_hints or {}).get("media_source") == state.endpoint_models_url
        )
        server_details = endpoint_facts or (
            state.api_style in connect.DECISION_API_STYLES and endpoint_media
        )
        if server_details:
            view.fields(scrub_setup(state, [("Model details", "This server")]))
            if "catalogue" in sources:
                view.fields(scrub_setup(state, [("Additional details", "OpenRouter")]))
        elif state.candidate:
            view.fields(scrub_setup(state, [("Model details", "OpenRouter")]))
    view.section("Media inputs")
    enabled = entry.get("media_inputs", [])
    selected = state.test_media_inputs or []
    kinds = (
        ("image",)
        if state.api_style in connect.DECISION_API_STYLES
        else ("image", "audio", "video", "pdf")
    )
    selected_report = connect.advertised_media_suggestions(
        {"id": state.model, "input_modalities": list(selected)},
        api_style=state.api_style,
        decision_image_transport=state.decision_image_transport or "json",
        typesafe_danger_zone_images=state.typesafe_danger_zone_images,
    )
    unavailable = selected_report["unavailable_checks"]
    from ._connect_input_policy import available_media

    media_rows = []
    for kind in kinds:
        value = (
            "Enabled; test again"
            if kind in enabled and kind in selected
            else "Test before enabling"
            if kind in selected
            else "Enabled (not tested)"
            if kind in enabled
            else "Off"
        )
        if kind not in available_media(state, entry=entry):
            value = (
                "Repair required; interface doesn’t support this format"
                if kind in enabled
                else "Off; interface doesn’t support this format"
            )
        elif kind in unavailable:
            value = "Enabled; test unavailable" if kind in enabled else "Off; test unavailable"
        media_rows.append((view.media_label(kind), value))
    view.fields(scrub_setup(state, media_rows))
    # The rows above already say when the API style cannot send a kind, so
    # only explain unavailable tests for kinds it can send.
    for kind, reason in unavailable.items():
        if kind in available_media(state, entry=entry):
            view.fields(scrub_setup(state, [(view.media_label(kind) + " test", reason)]))
    view.section("Tests")
    if state.no_probe or state.probe == "none":
        view.fields(scrub_setup(state, [("Status", "Off")]))
    else:
        test_rows = []
        if selected:
            test_rows.append(("Media samples", ", ".join(view.media_label(k) for k in selected)))
        if state.budget_tokens is not None and state.budget_tokens < connect.DEFAULT_CHECK_BUDGET:
            test_rows.append(("Check budget", view.format_budget(state.budget_tokens) + " tokens"))
        if not test_rows:
            test_rows.append(("Status", "Optional — choose Test now to run"))
        view.fields(scrub_setup(state, test_rows))


def edit_guided_limits(state: WizardState) -> None:
    """Handle "Change settings" → "Reply limit and context": edit limits and reply cap.

    With limits typed by the user (or no published details), asks for them
    again; otherwise lets the user edit the published values. Then asks for
    the reply cap within the new limits. Reasoning is changed separately.
    """
    if not state.manual_limits_deferred and (state.manual_limits or state.candidate is None):
        _wizard().require_manual_limits(state, edit=True)
        maximum = (
            state.proposal.entry.get("provenance", {})
            .get("catalogue_limits", {})
            .get("max_completion_tokens")
        )
        limits = [state.context_window - 1]
        if isinstance(maximum, int) and not isinstance(maximum, bool) and maximum > 0:
            limits.append(maximum)
        else:
            maximum = None
        ceiling = min(limits)
        state.reply_tokens = prompts.choose_reply_limit(
            min(state.proposal.entry["max_tokens"], ceiling),
            ceiling,
            output_ceiling=maximum,
            source="user",
        )
    else:
        current = deepcopy(state.candidate or {})
        current.setdefault("id", state.model)
        entry = state.proposal.entry
        current["context_length"] = entry.get("context_window")
        current["top_provider"] = {
            "max_completion_tokens": entry.get("max_output_tokens")
            or entry.get("provenance", {}).get("catalogue_limits", {}).get("max_completion_tokens")
        }
        maximum = current["top_provider"]["max_completion_tokens"]
        if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum <= 0:
            current["top_provider"]["max_completion_tokens"] = None
        current["reasoning"] = {
            "supported_efforts": list(entry.get("reasoning_levels", {})),
            "default_effort": entry.get("reasoning_default"),
        }
        state.candidate = prompts.edit_model_details(current, reasoning=False)
        state.context_window = state.candidate.get("context_length")
        state.edited_settings = True
        state.edited_level_patches = deepcopy(entry.get("reasoning_levels"))
        limits = [
            v
            for v in (
                state.context_window - 1 if state.context_window else None,
                state.candidate.get("top_provider", {}).get("max_completion_tokens"),
            )
            if isinstance(v, int) and not isinstance(v, bool) and v > 0
        ]
        ceiling = min(limits) if limits else None
        state.reply_tokens = prompts.choose_reply_limit(
            min(entry["max_tokens"], ceiling) if ceiling else entry["max_tokens"],
            ceiling,
            output_ceiling=state.candidate.get("top_provider", {}).get("max_completion_tokens"),
            source=entry.get("provenance", {}).get("reply_limit", {}).get("source", "user"),
        )


def edit_guided_decision_media(state: WizardState) -> bool:
    """Handle "Change settings" → "Media" for decision API styles (images only).

    Returns False if the user cancels.
    """
    mode = prompts.choose_decision_images(state.media_inputs)
    if mode == "text":
        state.media_inputs, state.test_media_inputs = [], None
        state.inherit_media_inputs = False
    elif mode == "manual":
        state.media_inputs, state.test_media_inputs = ["image"], None
        state.inherit_media_inputs = False
    elif mode == "test":
        state.test_media_inputs = ["image"]
    if not _wizard().configure_media_inputs(state):
        return False
    return True


def edit_guided_media(state: WizardState) -> bool:
    """Handle "Change settings" → "Media": pick media kinds, then test or enable them.

    Returns False if the user cancels.
    """
    if state.api_style in connect.DECISION_API_STYLES:
        return edit_guided_decision_media(state)
    current = (state.proposal.entry.get("media_inputs") if state.proposal else None) or []
    select_manual_media(state, list(current))
    return True


def change_settings_options(state: WizardState):
    """Return the "Change settings" menu options that apply, and the default option."""
    decision = state.api_style in connect.DECISION_API_STYLES
    options = []
    if not decision:
        options += [("limits", "Reply limit and context"), ("reasoning", "Reasoning")]
    options.append(("media", "Media"))
    if state.api_style in {"chat", "anthropic"}:
        options.append(("structured", "Answer format"))
    if (
        not decision
        and state.candidate is not None
        and state.editing is None
        and not state.manual_limits_required
        and not state.manual_limits
    ):
        options.append(("skip", "Continue without catalogue settings"))
    options.append(("back", "Back"))
    return tuple(options), "media" if decision else "limits"


def review_guided_proposal(state: WizardState, *, deferred_style=False):
    """Ask whether to test, save without testing, or change settings; loop until decided.

    After each change, the plan is rebuilt and its summary shown again
    before asking once more. Saving after a failed test needs an extra
    confirmation (asked again whenever the settings change). Returns the
    chosen action, or None if the user cancels.
    """
    while True:
        options = (("test", "Test now"),) if not state.no_probe and state.probe != "none" else ()
        # Keep this menu short; all changes are under "Change settings".
        # Ctrl-C cancels without saving.
        action = prompts.labelled_choice(
            "Would you like to test these settings?",
            (*options, ("save", "Save without testing"), ("change", "Change settings")),
            default="test" if options else "save",
        )
        if action == "cancel":
            view.note("Setup cancelled. Nothing was saved.")
            return None
        if action == "save" and state.test_failed:
            snapshot = connect.effective_config_snapshot(state.proposal.entry)
            if state.failure_ack_snapshot != snapshot:
                if not prompts.confirm(
                    "An approved connection test failed. Save current settings explicitly as untested anyway?",
                    default=False,
                ):
                    continue
                state.failure_ack_snapshot = snapshot
        if action != "change":
            break
        change_options, change_default = change_settings_options(state)
        change = prompts.labelled_choice(
            "What would you like to change?", change_options, default=change_default
        )
        if change == "cancel":
            view.note("Setup cancelled. Nothing was saved.")
            return None
        if change == "back":
            continue
        if change == "structured":
            state.structured_output_mode = prompts.choose_structured_output_mode(
                state.proposal.entry.get("structured_output_mode")
            )
            state.structured_output_mode_set = True
        elif change == "skip":
            discard_catalogue_settings(state)
        elif change == "media":
            if not edit_guided_media(state):
                return None
        elif change == "reasoning":
            if not choose_reasoning(state, deferred=deferred_style, edit=True):
                return None
        else:
            edit_guided_limits(state)
            # Changing limits leaves the other settings and the chosen tests as they are.
        if not _wizard().configure_checks(state):
            return None
        _wizard().show_guided_proposal(state, deferred_style=deferred_style, updated=True)
    return action


def guided_setup(state: WizardState) -> bool:
    """Run the guided (interactive) setup from the first question to the save.

    Until the user approves testing, only GET requests are sent (model
    listing, server details, catalogue); no model is called. The user's
    answer to "Would you like to test these settings?" is the approval for
    model calls. If the API style was left to discovery, the API style tests
    run first, and the plan is rebuilt and shown again if it changed.
    Returns False when setup stops without saving.
    """
    if (
        not _wizard().select_connection(state)
        or not _wizard().select_model(state)
        or not _wizard().prepare_metadata(state)
    ):
        return False
    if not state.metadata_displayed:
        show_model_metadata(state)  # the model details end the Model step
    show_step(state, 3)
    if not select_request_interface(state):
        return False
    deferred_style = state.api_style is None
    if deferred_style and state.structured_output_mode_set:
        raise click.UsageError(
            "--structured-output-mode requires --api-style chat or anthropic, not interface discovery"
        )
    explicit_reply_tokens = state.reply_tokens
    if deferred_style and not state.no_probe and state.probe != "none":
        # Choosing "Find what works" approves these small API style tests. Run
        # them now, so media and reasoning are set up for the API style that
        # is actually used.
        state.approval = state.probe
        if not _wizard().check_interfaces(state):
            return False
        if state.api_style in connect.DECISION_API_STYLES:
            state.reply_tokens = explicit_reply_tokens
            discard_chat_limits(state)
        deferred_style = False
    # The provider preset's API style is only a default for the plan; it does
    # not show that the endpoint accepts that API style.
    state.api_style = state.api_style or state.default_style
    # While the API style is unknown, limits entered by the user apply. For a
    # model published as a decision model, ask for limits only later, once
    # the API style is known (decision styles do not use them).
    state.manual_limits_deferred = deferred_style and known_decision_model(state)
    if (
        not _wizard().configure_media_inputs(state)
        or not choose_reasoning(state, deferred=deferred_style)
        or not _wizard().configure_checks(state)
    ):
        return False
    # Changes made before this first summary are already shown in it; only
    # later changes need a second review.
    state.route_revised = state.guided_media_revised = False
    _wizard().show_guided_proposal(state, deferred_style=deferred_style)
    action = review_guided_proposal(state, deferred_style=deferred_style)
    if action is None:
        return False
    approved_snapshot = connect.effective_config_snapshot(state.proposal.entry)
    state.approval = state.probe if action == "test" else "none"
    if action == "save":
        keep_untested_media(state)
    elif not state.no_probe and state.approval != "none":
        show_step(state, 4)  # the approved API style tests are part of step 4
    if deferred_style:
        state.manual_limits_deferred = False
        state.api_style = None
        if not _wizard().check_interfaces(state):
            return False
        if state.api_style in connect.DECISION_API_STYLES:
            state.reply_tokens = explicit_reply_tokens
            discard_chat_limits(state)
            if not _wizard().configure_media_inputs(state):
                return False
        # Reasoning settings chosen for a provisional API style may not fit the
        # one found by the tests, so ask again.
        if not choose_reasoning(state):
            return False
        # Rebuild the plan for the chosen route with the limits already reviewed.
        if not _wizard().configure_checks(state):
            return False
    elif action == "save":
        if not _wizard().configure_checks(state):
            return False
    if (
        state.route_revised
        or state.guided_media_revised
        or deferred_style
        and connect.effective_config_snapshot(state.proposal.entry) != approved_snapshot
    ):
        _wizard().show_guided_proposal(state, updated=True)
        action = review_guided_proposal(state)
        if action is None:
            return False
        state.approval = state.probe if action == "test" else "none"
        if action == "save":
            keep_untested_media(state)
        if not _wizard().configure_checks(state):
            return False
    if not _wizard().run_checks(state):
        # The failure and the troubleshooting prompt were already shown.
        return offer_restart(state)
    return _wizard().save_model(state)


def new_state(options) -> WizardState:
    """Create the wizard state from the command options, with the default registry path."""
    state = WizardState(**options)
    state.path = Path(state.output) if state.output else paths.get_user_dir("llm_config.yaml")
    state.api_key = None
    state.explicit_key_env = state.api_key_env is not None
    state.editing = None
    return state


def run_wizard(**options):
    """Run the connect wizard with the ``aster connect`` options as keyword arguments.

    Without ``--yes`` the guided setup runs and can be restarted after a
    failure (a new state, same options). With ``--yes`` the steps run in a
    fixed order without questions. All test calls share one token budget,
    and nothing is saved without the user's (or ``--yes``) approval.

    Raises ``click.ClickException`` when an approved test fails or on errors
    such as invalid YAML, file errors or network errors; the message never
    contains the API key.
    """
    state = new_state(options)
    try:
        if not state.yes:
            while True:
                state.guided = True
                state.guided_media_explicit = (
                    state.media_inputs is not None or state.test_media_inputs is not None
                )
                try:
                    succeeded = guided_setup(state)
                    break
                except RestartSetup:
                    click.echo()
                    view.note("Starting again.")
                    state = new_state(options)
            if not succeeded and state.test_failed:
                view.note(
                    "Approved connection test failed or was cancelled. Nothing saved.", err=True
                )
                raise click.ClickException("Test failed.")
            return
        w = _wizard()
        for step in (
            w.select_connection,
            w.select_model,
            w.check_interfaces,
            w.prepare_metadata,
            w.configure_media_inputs,
            w.configure_metadata,
            w.configure_checks,
            w.run_checks,
            w.save_model,
        ):
            if not step(state):
                if state.test_failed:
                    view.note("Approved connection test failed. Nothing saved.", err=True)
                    raise click.ClickException("Test failed.")
                return
    except (ValueError, OSError, yaml.YAMLError, httpx.HTTPError, PosixOnlyFeatureError) as exc:
        detail = scrub_setup(
            state, view.local_failure(exc, api_key=state.api_key, api_key_env=state.api_key_env)
        )
        if state.show_diagnostics:
            click.echo(
                "Agent diagnostic prompt:\n"
                + setup_diagnostic(
                    state,
                    "setup",
                    {},
                    {"setup": {"outcome": "failed", "error": type(exc).__name__, "detail": detail}},
                    api_key=state.api_key,
                    run_context=diagnostic_context(
                        target=state.path,
                        alias=state.alias,
                        model=state.model,
                        api_key_env=state.api_key_env,
                        api_key=state.api_key,
                        output_tokens=state.output_tokens,
                        reasoning_output_tokens=state.reasoning_output_tokens,
                    ),
                ),
                err=True,
            )
        else:
            view.line(
                scrub_setup(state, "For troubleshooting details, rerun with --show-diagnostics."),
                dim=True,
            )
        raise click.ClickException(detail) from None
