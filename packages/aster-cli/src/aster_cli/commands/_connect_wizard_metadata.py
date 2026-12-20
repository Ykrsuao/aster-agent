# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Metadata discovery, manual limits, and media input setup for the connect wizard."""

import asyncio
import sys
from copy import deepcopy
from dataclasses import replace
from typing import Any

import click
import httpx

from aster.unifiedllm import connect

from . import _connect_prompts as prompts
from . import _connect_view as view
from ._connect_wizard_state import WizardState, known_decision_model, scrub_setup


def _wizard() -> Any:
    return sys.modules["aster_cli.commands._connect_wizard"]


def public_models_for_setup(state: WizardState):
    """Return OpenRouter catalogue records already fetched for this endpoint, if any.

    When the endpoint's model listing is the OpenRouter catalogue itself,
    its records are reused instead of fetching the catalogue again.
    """
    public_listing = (
        state.endpoint_models_url == connect.CATALOGUE_URL
        or state.models_url == connect.CATALOGUE_URL
    )
    if state.discovery_succeeded is False and (
        public_listing or state.endpoint + "/models" == connect.CATALOGUE_URL
    ):
        return []
    if (
        public_listing
        # Only a full listing (fetched or read from a file) counts as the
        # catalogue; a single record from server details does not.
        and state.listing_api_base is not None
        and state.endpoint_models is not None
        and state.discovery_endpoint == state.endpoint
        and not any(
            record["schema"] == "openrouter.models"
            for record in (state.server_details.records if state.server_details else ())
        )
    ):
        from aster.unifiedllm.connect._server_details import openrouter_facts

        return [openrouter_facts(item.get("public_model", item)) for item in state.endpoint_models]
    if state.server_details is not None and any(
        record["schema"] == "openrouter.models" for record in state.server_details.records
    ):
        return (
            [state.server_details.catalogue_model] if state.server_details.catalogue_model else []
        )
    return asyncio.run(connect.catalogue())


def usable_server_metadata(state: WizardState) -> bool:
    """Return True when the server itself published useful details for the selected model.

    Counts only details from a known set of fields for exactly this model ID
    (from the model listing or server details): limits, media types, model
    type, reasoning or feature flags. A bare ID, empty values or records for
    other models do not count. When this is True, the user is not asked to
    pick an OpenRouter catalogue match.
    """
    from aster.unifiedllm.connect._server_details import listing_facts, positive_integer

    selected = state.selected_endpoint_model or {}
    if state.model and selected.get("id") == state.model:
        if known_decision_model(state):
            return True
        facts = listing_facts(selected)
        for key, value in facts.items():
            if key == "architecture":
                if any(value.get(field) for field in ("input_modalities", "output_modalities")):
                    return True
            elif key != "id" and value:
                return True
    for record in state.server_details.records if state.server_details else ():
        if record.get("schema") == "openrouter.fallback" or record.get("id") != state.model:
            continue
        facts = record.get("facts") or {}
        if any(
            positive_integer(facts.get(key))
            for key in (
                "max_input_tokens",
                "max_output_tokens",
                "context_length",
                "context_window",
            )
        ):
            return True
        if any(
            isinstance(facts.get(key), bool)
            for key in (
                "supports_vision",
                "supports_function_calling",
                "supports_reasoning",
                "supports_parallel_function_calling",
                "supports_system_messages",
                "supports_response_schema",
                "supports_prompt_caching",
                "supports_audio_input",
                "supports_audio_output",
                "supports_web_search",
            )
        ):
            return True
        if (
            facts.get("mode")
            or facts.get("supported_reasoning_efforts")
            or facts.get("supported_openai_params")
        ):
            return True
    return False


def prepare_metadata(state: WizardState) -> bool:
    """Collect the published details of the selected model and show them.

    Requests server details for the model (unless metadata is turned off or
    an entry is being edited), then looks the model up in the OpenRouter
    catalogue by exact ID. If there is no exact match, the user may pick a
    similar ID or continue without catalogue details; nothing is chosen
    automatically. When no limits are known, the user is asked to enter them
    (``require_manual_limits``). Stores the results on ``state`` and returns
    True.
    """
    state.metadata_prepared = True
    state.selected_endpoint_model = (
        next(
            (item for item in (state.endpoint_models or ()) if item.get("id") == state.model), None
        )
        if state.endpoint == state.discovery_endpoint
        else None
    )
    # With --as, the existing entry of that alias (and its test results) can be
    # reused. Otherwise test calls use a temporary name, and the user names
    # the entry only when saving.
    state.existing = state.editing or (
        state.data.get("models", {}).get(state.alias) if state.alias else None
    )
    state.candidate = None
    state.edited_settings = False
    state.server_details = None
    if not state.no_metadata and not state.no_catalogue and state.editing is None:
        from ._connect_stages import listing_key

        state.discovery_api_key = listing_key(
            state.models_url, state.endpoint, state.api_key, state.discovery_api_key_env
        )
        listing = (
            connect.Discovery(
                state.listing_api_base or state.endpoint,
                tuple(state.endpoint_models),
                state.endpoint_models_url,
            )
            if state.endpoint == state.discovery_endpoint and state.discovery_succeeded is not False
            else None
        )
        state.server_details = (
            connect.ModelDetails(state.model, {"id": state.model})
            if state.discovery_succeeded is False and state.endpoint == state.discovery_endpoint
            else asyncio.run(
                connect.server_details(
                    state.endpoint,
                    state.model,
                    api_style=state.api_style or state.discovery_style or "chat",
                    api_key=state.api_key,
                    listing_api_key=state.discovery_api_key,
                    models_url=state.models_url,
                    listing_style=state.discovery_style,
                    listing=listing,
                    litellm=state.server_metadata == "litellm" or state.provider == "hub",
                    catalogue_id=state.catalogue_model,
                )
            )
        )
        if state.server_details.records:
            state.selected_endpoint_model = state.server_details.model
            if listing is None:
                state.endpoint_models = (state.selected_endpoint_model,)
                state.discovery_endpoint = state.endpoint
                state.endpoint_models_url = state.server_details.records[0]["source"]
    if state.api_style in connect.DECISION_API_STYLES:
        if state.no_catalogue and state.catalogue_model:
            raise click.UsageError("--catalogue-model cannot be used with --no-catalogue")
        if not state.no_catalogue and state.editing is None:
            from ._connect_stages import listing_key

            # Check the listing key options (raises if invalid) before any
            # catalogue request.
            listing_key(
                state.models_url, state.endpoint, state.api_key, state.discovery_api_key_env
            )
            try:
                models = public_models_for_setup(state)
            except httpx.HTTPError, TimeoutError, ValueError, KeyError:
                state.public_details_status = "Unavailable"
                models = []
            selected_id = state.catalogue_model or state.model
            matches = [item for item in models if item.get("id") == selected_id]
            if len(matches) > 1:
                raise click.ClickException("Requested catalogue model must match exactly once.")
            if len(matches) == 1:
                state.candidate = matches[0]
            else:
                if (
                    not state.yes
                    and models
                    and not state.catalogue_model
                    and not usable_server_metadata(state)
                ):
                    selected = prompts.prompt(
                        "Explicit OpenRouter match (blank continues without details)",
                        default="",
                        show_default=False,
                        choices=[""] + [item["id"] for item in models],
                        searchable=True,
                    )
                    if selected:
                        matches = [item for item in models if item["id"] == selected]
                        if len(matches) != 1:
                            raise click.ClickException("Choose one explicit OpenRouter model ID.")
                        state.candidate = matches[0]
            # Keep only the decision-relevant, size-limited details, so the
            # suggestions shown and the plan use the same information.
            if state.candidate is not None:
                state.candidate = connect.decision_metadata(state.model, state.candidate)
                state.candidate.setdefault("id", selected_id)
        state.media_hints = connect.decision_metadata(
            state.model, state.candidate, state.selected_endpoint_model
        )
        if state.media_hints.get("media_source") == "endpoint listing":
            state.media_hints["media_source"] = state.endpoint_models_url or "endpoint listing"
        show_model_metadata(state)
        return True
    if state.editing is not None:
        state.candidate = {
            "id": state.editing.get("underlying_model", state.model),
            "context_length": state.editing.get("context_window"),
            # Saved entries keep settings only, not the catalogue limits, and an
            # edit does not look the model up, so its ceiling is known here only
            # if the entry saved max_output_tokens. The saved cap is kept as is.
            "top_provider": {"max_completion_tokens": state.editing.get("max_output_tokens")},
            "reasoning": {
                "supported_efforts": list(state.editing.get("reasoning_levels", {})),
                "default_effort": state.editing.get("reasoning_default"),
            },
        }
        state.edited_settings = True
    if state.no_catalogue and state.catalogue_model:
        raise click.UsageError("--catalogue-model cannot be used with --no-catalogue")
    if not state.no_catalogue:
        if state.editing is None and not state.endpoint_models:
            # Check the listing key options (raises if invalid) before any
            # catalogue request.
            from ._connect_stages import listing_key

            state.discovery_api_key = listing_key(
                state.models_url, state.endpoint, state.api_key, state.discovery_api_key_env
            )
        try:
            models = public_models_for_setup(state)
        except httpx.HTTPError, TimeoutError, ValueError, KeyError:
            state.public_details_status = "Unavailable"
            models = []
        matches = (
            [item for item in models if item.get("id") == state.catalogue_model]
            if state.catalogue_model
            else [item for item in models if item.get("id") == state.model]
        )
        # On the OpenAI API, model "gpt-x" is "openai/gpt-x" in the catalogue.
        # This is an exact mapping, not a guess from a similar name.
        if (
            not matches
            and not state.catalogue_model
            and (
                state.provider == "openai" or state.endpoint == connect.PROVIDERS["openai"].api_base
            )
        ):
            matches = [item for item in models if item.get("id") == "openai/" + state.model]
        if len(matches) == 1:
            state.candidate = matches[0]
        elif matches:
            view.note(
                scrub_setup(
                    state, "Possible catalogue models: " + ", ".join(item["id"] for item in matches)
                )
            )
            if state.yes:
                raise click.ClickException(
                    "Ambiguous match: choose --catalogue-model or --no-catalogue."
                )
            selected = prompts.prompt(
                "Which of these is your model? (Enter for none)",
                default="",
                show_default=False,
                choices=[""] + [item["id"] for item in matches],
            )
            if not selected:
                state.manual_limits_required = True
            if selected:
                state.candidate = next((item for item in matches if item["id"] == selected), None)
                if state.candidate is None:
                    raise click.ClickException("Choose one of the displayed model IDs.")
        else:
            # No exact or suffix match. The model ID probably has a gateway
            # prefix (aws/..., bedrock-..., vertex/...) that the catalogue
            # does not use. Offer similar IDs for the user to confirm, but
            # never pick one automatically.
            fuzzy = (
                []
                if state.yes or state.catalogue_model or usable_server_metadata(state)
                else connect.fuzzy_match_models(state.model, models)
            )
            if fuzzy:
                view.note(
                    scrub_setup(
                        state,
                        "Model not found; did you mean one of these? "
                        + ", ".join(item["id"] for item in fuzzy),
                    )
                )
                selected = prompts.prompt(
                    "Which of these is your model? (Enter for none)",
                    default="",
                    show_default=False,
                    choices=[""] + [item["id"] for item in fuzzy],
                )
                if not selected:
                    state.manual_limits_required = True
                if selected:
                    state.candidate = next((item for item in fuzzy if item["id"] == selected), None)
                    if state.candidate is None:
                        raise click.ClickException("Choose one of the displayed model IDs.")
    if (
        state.candidate is not None
        and (
            state.endpoint + "/models" != connect.CATALOGUE_URL
            or state.candidate.get("id") != state.model
        )
        and state.editing is None
    ):
        # The catalogue describes OpenRouter's own endpoint. Its limits and media
        # types may fill in what this server does not publish, but its reasoning
        # settings, default request parameters, prices and reply maximum do not
        # apply to a different server, so remove them. The full record is kept
        # in the server details for display.
        public_facts = deepcopy(state.candidate)
        state.candidate = deepcopy(state.candidate)
        state.candidate.pop("reasoning", None)
        state.candidate.pop("default_parameters", None)
        state.candidate.pop("pricing", None)
        state.candidate.pop("top_provider", None)
        if isinstance(state.candidate.get("limit_sources"), dict):
            state.candidate["limit_sources"].pop("max_completion_tokens", None)
        if state.server_details is not None:
            state.server_details = replace(
                state.server_details,
                records=(
                    *state.server_details.records,
                    {
                        "source": connect.CATALOGUE_URL,
                        "schema": "openrouter.fallback",
                        "id": public_facts.get("id"),
                        "selected_id": state.model,
                        "facts": public_facts,
                    },
                ),
            )
    endpoint_model = state.selected_endpoint_model
    state.selected_endpoint_model = endpoint_model
    state.media_hints = deepcopy(state.candidate)
    if state.media_hints is not None and state.editing is None:
        state.media_hints.setdefault("media_source", connect.CATALOGUE_URL)
    if endpoint_model is not None and state.editing is None:
        combined = connect.model_metadata(state.model, state.candidate, endpoint_model)
        state.media_hints = combined
        state.media_hints.setdefault(
            "media_source", connect.CATALOGUE_URL if state.candidate else "endpoint listing"
        )
        if combined.get("endpoint_limits"):
            state.candidate = combined
    _wizard().require_manual_limits(state)
    show_model_metadata(state)
    return True


def model_media_hints(state):
    """Return the media types published for the selected model, as a new dict.

    The result is used to show and suggest media inputs; it never enables
    any. Media types in the model listing entry for exactly this model win,
    even when they are empty or false. Only when the listing says nothing
    about media is a LiteLLM model group's ``supports_vision`` flag used, and
    only for images: it says nothing about PDFs, audio or video, and it is
    not a test result.
    """
    hints = deepcopy(state.media_hints or state.candidate or state.selected_endpoint_model or {})
    endpoint = state.selected_endpoint_model or {}
    if endpoint.get("id") == state.model and connect.media_metadata(endpoint):
        return connect.model_metadata(state.model, hints, endpoint)
    records = state.server_details.records if state.server_details else ()
    for record in records:
        if record.get("schema") != "litellm.model_group.info" or record.get("id") != state.model:
            continue
        flag = (record.get("facts") or {}).get("supports_vision")
        if isinstance(flag, bool):
            # The flag (also when false) replaces image information from less
            # trusted sources. Other media types are listed separately and are
            # left as they are.
            original_source = hints.get("media_source", "published model information")
            other_types = [
                kind
                for kind in connect.advertised_media_suggestions(hints)["advertised"]
                if kind != "image"
            ]
            hints.setdefault("capabilities", {})["image_input"] = {"supported": flag}
            if flag:
                image_source = record.get("source") or "This server"
                hints["media_source"] = (
                    image_source + " (Images); " + original_source + " (other listed inputs)"
                    if other_types
                    else image_source
                )
            hints["media_model_id"] = state.model
            break
    return hints


def show_model_metadata(state: WizardState):
    """Print the "Model details" summary for the selected model.

    Shown once, before the API style and media questions and before any
    model request. Lists where the details came from (this server,
    OpenRouter, or the user's own settings), name, type, published media
    types, limits, and notices from the server details.
    """
    state.metadata_displayed = True
    model = model_media_hints(state)
    report = connect.advertised_media_suggestions(model)
    endpoint = state.selected_endpoint_model or {}
    view.section("Model details")
    rows = [("Model", state.model)]
    records = state.server_details.records if state.server_details else ()
    server_facts = usable_server_metadata(state)
    if state.edited_settings or state.manual_limits:
        rows.append(("Source", "Your settings"))
    elif server_facts:
        rows.append(("Source", "This server"))
        if state.candidate and (
            "catalogue" in (state.candidate.get("limit_sources") or {}).values()
            or model.get("media_source") == connect.CATALOGUE_URL
        ):
            rows.append(("Additional details", "OpenRouter"))
    elif (
        report["advertised"]
        and model.get("media_source") == connect.CATALOGUE_URL
        or state.candidate
        and any(
            key not in {"id", "limit_sources", "media_source", "media_model_id"}
            for key in state.candidate
        )
    ):
        rows.append(("Source", "OpenRouter"))
    else:
        rows.append(
            (
                "Status",
                "Details not requested"
                if state.no_catalogue or state.no_metadata
                else "No details listed",
            )
        )
    if state.public_details_status:
        rows.append(("OpenRouter", state.public_details_status))
    for record in records:
        product = record.get("product") or {}
        if product.get("title") == "LiteLLM API":
            rows.append(
                ("Server", "LiteLLM" + (" " + product["version"] if product.get("version") else ""))
            )
            break
    for key, label in (("display_name", "Name"), ("description", "Description")):
        value = (
            endpoint.get(key)
            or (endpoint.get("name") if key == "display_name" else None)
            or model.get(key)
        )
        if value:
            rows.append((label, value))
    if known_decision_model(state):
        rows.append(("Model type", "Decision"))
    elif endpoint.get("model_type") or endpoint.get("client_type"):
        rows.append(("Model type", endpoint.get("model_type") or endpoint.get("client_type")))
    for record in records:
        if record.get("schema") != "litellm.model_group.info" or record.get("id") != state.model:
            continue
        facts = record.get("facts") or {}
        for key, label in (
            ("supports_function_calling", "Tools listed"),
            ("supports_reasoning", "Reasoning listed"),
        ):
            if isinstance(facts.get(key), bool):
                rows.append((label, "Yes" if facts[key] else "No"))
        if facts.get("supported_reasoning_efforts"):
            rows.append(
                ("Reasoning efforts listed", ", ".join(facts["supported_reasoning_efforts"]))
            )
    interfaces = endpoint.get("supported_interfaces") or []
    if interfaces:
        rows.append(
            ("Interfaces listed", ", ".join(prompts.choice_label(style) for style in interfaces))
        )
    report = connect.advertised_media_suggestions(model)
    if report["advertised"]:
        rows.append(
            ("Media types", ", ".join(view.media_label(kind) for kind in report["advertised"]))
        )
        source = model.get("media_source")
        if source:
            rows.append(
                (
                    "Media source",
                    "OpenRouter"
                    if source == connect.CATALOGUE_URL
                    else "This server"
                    if source == "endpoint listing" or source == state.endpoint_models_url
                    else source,
                )
            )
    if (
        state.candidate
        and state.api_style not in connect.DECISION_API_STYLES
        and not any(value == "Decision" for key, value in rows if key == "Model type")
    ):
        rows.extend(
            view.model_details(
                state.candidate,
                output_tokens=state.output_tokens,
                edited=bool(state.edited_settings),
                heading=False,
                attribution=False,
                render=False,
            )
        )
    if state.manual_limits:
        rows.extend(
            [
                ("Context window (declared)", f"{state.manual_limits['context_window']:,} tokens"),
                (
                    "Input token limit (declared)",
                    f"{state.manual_limits['max_input_tokens']:,} tokens",
                ),
                ("Effective context bound", f"{state.context_window:,} tokens"),
            ]
        )
    view.fields(scrub_setup(state, rows))
    if not report["advertised"]:
        view.note("No media is listed.")
    if state.server_details:
        for notice in state.server_details.notices:
            view.warning(scrub_setup(state, notice))


def require_manual_limits(state: WizardState, *, edit=False):
    """Ask the user for the context window and input token limit when no limits are known.

    Only asked when the user continued without published details (or
    ``edit`` is set); limits are never made up from catalogue information.
    Skipped with ``--yes``, for decision API styles, and when the server's
    model listing already gives a context limit.

    Both values the user typed are kept in ``state.manual_limits`` (and end
    up in the entry's provenance). The registry entry can store only one
    ``context_window``, so the smaller of the two values (and of any limit
    from the server) is used as ``state.context_window``.
    """
    if (
        state.yes
        or state.manual_limits_deferred
        or state.api_style in connect.DECISION_API_STYLES
        or state.api_style is None
        and known_decision_model(state)
        and not edit
    ):
        return
    if not (edit or state.manual_limits_required or state.no_catalogue and state.editing is None):
        return
    if state.manual_limits is not None and not edit:
        return
    server = state.selected_endpoint_model or {}
    known = (
        connect.model_metadata(state.model, None, server) if server.get("id") == state.model else {}
    )
    if known.get("context_length") and not edit:
        # The server already reports a context or input limit for this model.
        # Keep it (with its record of where it came from) instead of asking.
        return
    previous = state.manual_limits or {}
    raw_context = previous.get("context_window", state.context_window)
    raw_input = previous.get("max_input_tokens")
    context, input_limit = prompts.manual_model_limits(raw_context, raw_input, edit=edit)
    state.manual_limits = {"context_window": context, "max_input_tokens": input_limit}
    state.context_window = min(context, input_limit)
    if known.get("context_length"):
        state.context_window = min(state.context_window, known["context_length"])
    if not state.guided:
        view.fields(
            [
                ("Source", "Your settings"),
                ("Context window (declared)", f"{context:,} tokens"),
                ("Input token limit (declared)", f"{input_limit:,} tokens"),
                ("Effective context bound", f"{state.context_window:,} tokens"),
            ]
        )


def discard_catalogue_settings(state: WizardState):
    """Drop the published catalogue settings after the user chose to continue without them.

    Details the server itself listed for exactly this model are kept.
    Settings from the command line are restored, and the user will be asked
    to enter the limits.
    """
    server = state.selected_endpoint_model
    state.candidate = (
        connect.model_metadata(state.model, None, server)
        if server and server.get("id") == state.model
        else None
    )
    if state.edited_settings:
        for key, value in state.settings_prefill.items():
            setattr(state, key, value)
    state.edited_level_patches = None
    state.manual_limits_required = True
    state.edited_settings = False


def configure_metadata(state: WizardState) -> bool:
    """Show the model's published settings and let the user use, edit or skip them.

    Runs after the media question; the order of questions is kept as it
    was. When editing an existing entry, its settings are offered for
    editing first. Returns False if the user cancels (or, when editing,
    discards the edits); True otherwise.
    """
    if not state.metadata_prepared:
        if not _wizard().prepare_metadata(state):
            return False
    if state.api_style in connect.DECISION_API_STYLES:
        return True
    if state.editing is not None and not state.yes:
        state.candidate = prompts.edit_model_details(state.candidate)
    if state.candidate is not None:
        while True:
            if state.edited_settings:
                view.model_details(
                    scrub_setup(state, state.candidate),
                    output_tokens=state.output_tokens,
                    edited=True,
                )
            action = (
                "use"
                if state.yes
                else prompts.prompt(
                    "Model settings",
                    default="use",
                    choices=("use", "edit", "skip", "cancel"),
                    labels={
                        "use": "Use these settings",
                        "edit": "Edit settings",
                        "skip": "Continue without these settings",
                        "cancel": "Cancel setup",
                    },
                    open_menu=True,
                )
            )
            if action == "cancel":
                view.note(scrub_setup(state, "Setup cancelled. Nothing saved."))
                return False
            if action == "skip":
                if state.editing is not None:
                    view.note(scrub_setup(state, "Edits discarded. Nothing saved."))
                    return False
                discard_catalogue_settings(state)
                view.note(
                    scrub_setup(
                        state,
                        "Continuing without the published model settings. Explicit command-line settings still apply.",
                    )
                )
                break
            if action == "use":
                break
            state.candidate = prompts.edit_model_details(state.candidate)
            state.edited_settings = True
        if state.edited_settings and state.editing is None:
            # The user accepted edited settings: they replace the settings from
            # the command line. (This is not done when the edits were skipped.)
            state.context_window = None
            state.levels_file = state.levels = state.reasoning_template = None
    _wizard().require_manual_limits(state)
    return True


def reject_decision_media(state: WizardState) -> None:
    """Raise ``click.UsageError`` for options that do not fit the chosen API style.

    Checks ``--structured-output-mode`` (chat and anthropic only) and, for a
    decision API style, ``--no-cache`` and the media options (decision models
    accept images only). Does nothing for options that were not given.
    """
    if state.structured_output_mode_set and state.api_style not in {None, "chat", "anthropic"}:
        raise click.UsageError("--structured-output-mode requires Completion (chat or anthropic)")
    if state.api_style in connect.DECISION_API_STYLES:
        if state.cache_enabled is not None:
            raise click.UsageError(
                "--no-cache does not apply to decision models; they do not configure chat caching"
            )
        from aster.decisions.media import decision_media_inputs

        try:
            decision_media_inputs(prompts.parse_media_inputs(state.media_inputs))
            decision_media_inputs(prompts.parse_media_inputs(state.test_media_inputs))
        except ValueError as exc:
            raise click.UsageError(str(exc)) from None


def select_manual_media(state: WizardState, previous, *, available=None):
    """Let the user pick media inputs by hand, then offer to test them.

    ``previous`` are the media inputs enabled before. If the user chooses to
    test, the picked kinds become ``state.test_media_inputs`` and the
    enabled list stays ``previous`` until the tests pass. Otherwise the
    picked kinds are enabled without testing. Raises ``click.Abort`` if the
    user cancels fixing unsupported saved inputs.
    """
    from ._connect_input_policy import picker_options, repair_native_media

    repaired = repair_native_media(state, previous)
    if repaired is None:
        raise click.Abort()
    options = {"available": available} if available is not None else picker_options(state)
    selected = prompts.choose_media_inputs(repaired, **options)
    repair_native_media(state, selected, explicit=True)
    state.test_media_inputs = None
    state.inherit_media_inputs = False
    state.media_inputs = selected
    if not selected:
        return
    report = connect.advertised_media_suggestions(
        {"id": state.model, "input_modalities": selected},
        api_style=state.api_style,
        decision_image_transport=state.decision_image_transport or "json",
        typesafe_danger_zone_images=state.typesafe_danger_zone_images,
    )
    from ._connect_input_policy import available_media

    supported = available_media(state)
    for kind, reason in report["unavailable_checks"].items():
        if kind in supported:
            view.fields([(view.media_label(kind) + " test", reason)])
    can_test = not state.no_probe and state.approval == "all" and bool(report["checkable"])
    if not can_test:
        return
    names = ", ".join(view.media_label(kind) for kind in selected)
    action = prompts.labelled_choice(
        f"Would you like to test these media types: {names}?",
        (("test", f"Test {names}"), ("enable", f"Enable {names} without testing")),
        default="test",
    )
    if action == "test":
        state.test_media_inputs = list(selected)
        state.media_inputs = list(previous)
        state.inherit_media_inputs = True


def configure_media_inputs(state: WizardState) -> bool:
    """Step 3: decide which media inputs this model entry enables or tests.

    The choice is part of this entry's settings and is made by the user (or
    the command line); published media types are only shown as suggestions.
    For decision API styles, only images are possible, and System One needs
    the TypeSafe multipart image transport with an explicit opt-in. Returns
    True to continue.
    """
    from aster.unifiedllm.media_inputs import validate_media_inputs

    from ._connect_advertised_media import offer_suggestions

    if state.api_style in connect.DECISION_API_STYLES:
        reject_decision_media(state)
        previous_entry = state.editing or (
            (state.data or {}).get("models", {}).get(state.alias) if state.alias else None
        )
        route = connect.plan(
            state.alias or "candidate",
            state.model,
            state.api_style,
            state.endpoint,
            state.api_key_env or "",
            existing_entry=previous_entry,
            decision_image_transport=state.decision_image_transport,
            typesafe_danger_zone_images=state.typesafe_danger_zone_images,
        ).entry
        previous = route.get("media_inputs", [])
        state.decision_image_transport = route["decision_image_transport"]
        state.typesafe_danger_zone_images = route["typesafe_danger_zone_images"]
        if offer_suggestions(state, previous):
            return True
        if state.test_media_inputs is not None:
            state.test_media_inputs = prompts.parse_media_inputs(state.test_media_inputs)
        if state.media_inputs is not None:
            state.media_inputs = prompts.parse_media_inputs(state.media_inputs)
        elif state.test_media_inputs:
            state.media_inputs = list(previous)
            state.inherit_media_inputs = True
        elif state.yes or state.no_probe or state.approval != "all" or state.budget_tokens < 2048:
            state.media_inputs = list(previous)
            state.inherit_media_inputs = True
        else:
            mode = prompts.choose_decision_images(previous)
            state.media_inputs = (
                list(previous) if mode == "keep" else ["image"] if mode == "manual" else []
            )
            state.test_media_inputs = ["image"] if mode == "test" else None
        if (
            state.api_style == "systemone"
            and (state.media_inputs or state.test_media_inputs)
            and not state.yes
        ):
            view.line(
                scrub_setup(
                    state,
                    "TypeSafe multipart is selected, but experimental image opt-in is missing; image requests are blocked until you confirm it."
                    if state.decision_image_transport == "typesafe_multipart"
                    and not state.typesafe_danger_zone_images
                    else "Image testing isn't available with System One JSON. Use direct TypeSafe multipart with experimental image requests, or leave images off."
                    if state.decision_image_transport == "json"
                    else "TypeSafe multipart image requests require the explicit confirmations below.",
                )
            )
            if prompts.confirm("Use direct TypeSafe multipart for images?", default=False):
                state.decision_image_transport = "typesafe_multipart"
                state.typesafe_danger_zone_images = prompts.confirm(
                    "Opt into experimental TypeSafe image requests?", default=False
                )
        view.line(
            scrub_setup(
                state,
                "The ASTER decision client currently supports image attachments only. Use Chat for audio, video or PDFs.",
            )
        )
        return True
    if state.media_inputs is not None:
        previous = ()
        try:
            previous = validate_media_inputs((state.editing or {}).get("media_inputs"))
        except ValueError:
            pass  # An invalid old saved value is replaced by --media-inputs anyway.
        from ._connect_input_policy import validate_native_declaration

        validate_native_declaration(state)
        offer_suggestions(state, previous)
        state.media_inputs = prompts.parse_media_inputs(state.media_inputs)
        if state.test_media_inputs is not None:
            state.test_media_inputs = prompts.parse_media_inputs(state.test_media_inputs)
        return True
    previous_entry = state.editing or (
        (state.data or {}).get("models", {}).get(state.alias) if state.alias else None
    )
    previous = ()
    if previous_entry and state.model and state.api_style:
        route = connect.plan(
            state.alias or "candidate",
            state.model,
            state.api_style,
            state.endpoint,
            state.api_key_env or "",
            existing_entry=previous_entry,
            media_inputs=[],  # preview only, to compare routes; nothing is changed
        ).entry
        saved_inputs = validate_media_inputs(previous_entry.get("media_inputs"))
        from ._connect_input_policy import available_media

        if connect.same_media_route(previous_entry, route) or state.editing is not None:
            previous = saved_inputs
        elif len(available_media(state, entry=route)) == 2 and {"audio", "video"}.intersection(
            saved_inputs
        ):
            # The route changed to one that cannot send audio or video. Keep the
            # saved inputs so that repair_native_media asks the user to fix
            # them, instead of dropping them without notice.
            previous = saved_inputs
        else:
            previous = ()
    elif state.editing:
        previous = validate_media_inputs(state.editing.get("media_inputs"))
    from ._connect_input_policy import repair_native_media

    repaired = repair_native_media(state, previous)
    if repaired is None:
        return False
    previous = tuple(repaired)
    if state.media_inputs is not None:
        return True  # The user just fixed the inputs; do not restore the old ones.
    if offer_suggestions(state, previous):
        return True
    if state.test_media_inputs is not None:
        state.test_media_inputs = prompts.parse_media_inputs(state.test_media_inputs)
    elif not state.yes and not state.no_probe and state.approval == "all":
        mode = prompts.choose_media_mode(editing=bool(state.editing))
        if mode == "test":
            state.test_media_inputs = ["image", "audio", "video", "pdf"]
        else:
            select_manual_media(state, previous)
            return True
    if state.test_media_inputs:
        # Testing does not turn off inputs that are already enabled, so keep
        # them. This list is only what the menu showed; it is worked out
        # again if the model or API style changes later.
        state.inherit_media_inputs = True
        state.media_inputs = list(previous)
        if not state.guided:
            view.line(scrub_setup(state, "Media tests: " + ", ".join(state.test_media_inputs)))
    else:
        state.inherit_media_inputs = bool(state.yes)
        if state.yes:
            state.media_inputs = list(previous)
        else:
            select_manual_media(state, previous)
    return True
