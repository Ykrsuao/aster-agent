# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connection, model selection, and interface discovery steps for the connect wizard."""

import asyncio
import os
import sys
from copy import deepcopy
from dataclasses import replace
from typing import Any

import click
import yaml

from aster.unifiedllm import connect

from . import _connect_prompts as prompts
from . import _connect_view as view
from ._connect_registry import credential_names, diagnostic_context
from ._connect_wizard_metadata import (
    reject_decision_media,
    show_model_metadata,
)
from ._connect_wizard_state import (
    WizardState,
    known_decision_model,
    offer_restart,
    scrub_setup,
    setup_diagnostic,
    show_step,
)


def _wizard() -> Any:
    return sys.modules["aster_cli.commands._connect_wizard"]


def select_connection(state: WizardState) -> bool:
    """Step 1: choose the endpoint, API key and API style, or the alias to edit.

    With ``--edit-model``, loads the saved entry and fills the state from
    it instead of asking. Returns False when the user cancels.
    """
    from ._connect_input_policy import validate_native_declaration

    if state.api_style:
        validate_native_declaration(state)
    state.registry = _wizard().entries(state.path if state.output else None)
    if state.edit_model is not None:
        if any(
            (
                state.model,
                state.provider,
                state.endpoint,
                state.api_style,
                state.catalogue_model,
                state.reasoning_template,
                state.levels,
            )
        ):
            raise click.UsageError(
                "--edit-model cannot also select a new connection or catalogue template"
            )
        if state.edit_model == "":
            if state.yes:
                raise click.UsageError("With --yes, --edit-model requires an alias")
            if not state.registry:
                raise click.ClickException(
                    "No registry models to edit. Run aster connect to add one."
                )
            state.edit_model = prompts.prompt(
                "Model to edit", choices=sorted(state.registry), open_menu=True
            )
        if state.edit_model not in state.registry:
            raise click.ClickException(f"Unknown registry model {state.edit_model!r}")
        state.editing, source_path = state.registry[state.edit_model]
        state.editing = deepcopy(state.editing)
        from ._connect_input_policy import repair_native_media

        current = (
            prompts.parse_media_inputs(state.media_inputs)
            if state.media_inputs is not None
            else state.editing.get("media_inputs", [])
        )
        repaired = repair_native_media(
            state, current, entry=state.editing, explicit=state.media_inputs is not None
        )
        if repaired is None:
            return False
        # Check the entry with the repaired media inputs, using a copy so the
        # saved entry and its test results are not changed.
        connect.configure_entry({**state.editing, "media_inputs": repaired})
        if not state.output:
            from aster.llm_config import bundled_config_paths

            if source_path.resolve() not in {p.resolve() for p in bundled_config_paths()}:
                state.path = source_path
        state.alias = state.alias or state.edit_model
        routed = state.editing.get("model_name", state.edit_model)
        state.api_style = state.editing.get("api_style") or (
            "systemone"
            if state.editing.get("client_type") == "decision"
            else "responses"
            if state.editing.get("client_type") == "responses"
            else "anthropic"
            if routed.startswith("anthropic/")
            else "chat"
        )
        prefix = (
            ""
            if state.api_style in connect.DECISION_API_STYLES
            else "anthropic/"
            if state.api_style == "anthropic"
            else "openai/"
        )
        state.model = routed.removeprefix(prefix)
        state.endpoint = (
            state.editing.get("endpoint")
            if state.api_style in connect.DECISION_API_STYLES
            else state.editing.get("api_base")
            or connect.PROVIDERS[
                "anthropic" if state.api_style == "anthropic" else "openai"
            ].api_base
        )
        if state.api_key_env is None:
            state.api_key_env = state.editing.get("api_key_env", "")
        state.explicit_key_env = True
        state.no_catalogue = True
        view.line(
            scrub_setup(
                state,
                f"Editing {state.edit_model} from {source_path}. No model discovery is needed.",
            )
        )
        # With --working-dir, entries() reads the project file only if it
        # already exists. Otherwise the alias was found in another registry
        # file (user or current directory), and saving it to the project file
        # copies it there. Say so, so that it does not look like an in-place
        # edit of settings the project already had.
        if state.working_dir and source_path.resolve() != state.path.resolve():
            view.line(
                scrub_setup(
                    state,
                    f"{state.path} does not define {state.edit_model!r} yet; copying it in from "
                    f"{source_path} rather than editing it in place there.",
                ),
                fg="yellow",
            )
    state.data = {}
    if state.path.exists():
        with state.path.open() as source:
            state.data = yaml.safe_load(source) or {}
    if isinstance(state.data, dict) and state.data.get("models") is None:
        state.data["models"] = {}
    if not isinstance(state.data, dict) or not isinstance(state.data.get("models", {}), dict):
        raise click.ClickException("Registry must contain a models mapping.")
    for name, entry in state.data.get("models", {}).items():
        if isinstance(name, str) and isinstance(entry, dict):
            state.registry.setdefault(name, (entry, state.path))
    state.server_urls = [p.api_base for p in connect.PROVIDERS.values()]
    for entry, _ in state.registry.values():
        address = (
            entry.get("endpoint") or entry.get("api_base") if isinstance(entry, dict) else None
        )
        if isinstance(address, str):
            try:
                state.server_urls.append(connect.normalize_endpoint(address))
            except ValueError:
                pass  # Skip malformed URLs and URLs that contain credentials.
    state.server_urls = list(dict.fromkeys(state.server_urls))
    state.default_style = "chat"
    state.approval = "none" if state.no_probe else state.probe
    state.budget_tokens = (
        connect.DEFAULT_CHECK_BUDGET if state.budget_tokens is None else state.budget_tokens
    )
    state.interfaces = None
    view.intro(
        checks=state.approval != "none",
        output_tokens=state.output_tokens,
        budget_tokens=state.budget_tokens,
        reasoning_output_tokens=state.reasoning_output_tokens,
    )
    if state.editing is None:
        show_step(state, 1)
    from aster.unifiedllm.connect.providers import providers

    provider_labels = {
        **{name: preset.label for name, preset in connect.PROVIDERS.items()},
        **{
            "litellm:custom" if item["id"] == "custom" else item["id"]: item["name"]
            + (" · other services" if item["chat"] is False else "")
            for item in providers()
        },
        "custom": "Custom endpoint",
    }
    if state.provider and state.provider not in provider_labels:
        raise click.UsageError(f"Unknown provider. Choose {', '.join(provider_labels)}.")
    if not state.provider and not state.endpoint and not state.yes:
        # Preselect the first provider whose key is already set, so Enter works;
        # without any key, preselect the first listed provider.
        keyed = next(
            (
                name
                for name, preset in connect.PROVIDERS.items()
                if os.environ.get(preset.api_key_env)
            ),
            next(iter(connect.PROVIDERS)),
        )
        state.provider = prompts.prompt(
            "Choose a provider",
            default=keyed,
            choices=tuple(provider_labels),
            labels=provider_labels,
            open_menu=True,
            searchable=True,
        )
    if state.provider and state.provider not in (*connect.PROVIDERS, "custom"):
        from ._connect_native import run

        run(state)
        return False
    # How the model listing is requested and authenticated depends on the
    # provider (or --listing-style). The API style for model requests is only
    # chosen after the model is selected.
    explicit_endpoint = state.endpoint
    state.connection_endpoint_explicit = explicit_endpoint is not None
    state.interface_endpoints = {}
    if state.systemone_endpoint:
        state.interface_endpoints["systemone"] = connect.normalize_endpoint(
            state.systemone_endpoint
        )
    elif state.provider == "hub":
        state.interface_endpoints["systemone"] = connect.PROVIDERS["hub"].api_base + "/systemone"
    elif state.provider == "openrouter":
        state.interface_endpoints["systemone"] = "https://openrouter.ai/api/alpha/decisions"
    if state.provider == "openai" and "openai" not in state.interface_endpoints:
        # OpenAI serves its decision models at /v1/decisions on the same server,
        # so "Find what works" can check them alongside Responses and Chat.
        state.interface_endpoints["openai"] = connect.PROVIDERS["openai"].api_base + "/decisions"
    if state.provider and state.provider != "custom":
        preset = connect.PROVIDERS[state.provider]
        if state.api_style in connect.DECISION_API_STYLES and not explicit_endpoint:
            state.endpoint = state.interface_endpoints.get(state.api_style)
            if not state.endpoint and state.yes:
                raise click.UsageError(
                    "Decision styles require a full --endpoint URL for this provider"
                )
        else:
            state.endpoint = state.endpoint or preset.api_base
        state.default_style = preset.api_style
        if state.api_key_env is None:
            state.api_key_env = preset.api_key_env
    if state.yes and state.provider and state.provider != "custom":
        state.api_style = state.api_style or state.default_style
    reject_decision_media(state)
    if state.structured_output_mode_set and state.api_style is None:
        raise click.UsageError(
            "--structured-output-mode requires --api-style chat or anthropic, not interface discovery"
        )
    if state.yes and not all((state.model, state.alias, state.endpoint, state.api_style)):
        raise click.UsageError(
            "With --yes supply MODEL, --as and either --provider or --endpoint plus --api-style."
        )
    state.endpoint = state.endpoint or prompts.prompt(
        "Full decision request URL"
        if state.api_style in connect.DECISION_API_STYLES
        else "Model server URL",
        suggestions=state.server_urls,
        open_menu=True,
    )
    state.endpoint = connect.normalize_endpoint(state.endpoint)
    announced = False
    if not state.explicit_key_env:
        saved_names = credential_names(state.registry, state.endpoint)
        if len(saved_names) == 1:
            state.api_key_env = saved_names[0]
            announced = True
            if not state.api_key_env:
                view.line(
                    scrub_setup(state, "Using this endpoint without authentication, as saved.")
                )
            elif os.environ.get(state.api_key_env):
                view.line(
                    scrub_setup(
                        state, f"Using saved key variable {state.api_key_env} for this endpoint."
                    )
                )
            else:
                # credential_names only knows which variable name this endpoint
                # used before, not whether it is set now. Do not say "using"
                # when the key is about to be asked for anyway.
                view.line(
                    scrub_setup(
                        state,
                        f"This endpoint previously used key variable {state.api_key_env}, "
                        "but it has no value set.",
                    )
                )
        elif len(saved_names) > 1:
            if state.yes:
                raise click.UsageError(
                    "Several key variables are saved for this endpoint; supply --api-key-env"
                )
            state.api_key_env = prompts.prompt(
                "Saved key variable",
                choices=[name or "-" for name in saved_names],
                labels={name or "-": name or "No authentication" for name in saved_names},
                open_menu=True,
            )
            if state.api_key_env == "-":
                state.api_key_env = ""
    if state.endpoint == connect.PROVIDERS["anthropic"].api_base:
        state.default_style = "anthropic"
    # The listing style only decides how the model listing is requested. It
    # does not choose the API style for model requests: a server that offers
    # several API styles may list all its models at /models.
    state.discovery_style = state.listing_style or (
        state.api_style
        if state.api_style in {"chat", "responses", "anthropic"}
        else state.default_style
    )
    if state.provider in {"hub", "openrouter"}:
        # These providers list all models (including decision models) at one
        # shared URL, independent of the decision request URL.
        state.models_url = (
            state.models_url or connect.PROVIDERS[state.provider].api_base + "/models"
        )
    if state.models_url:
        connect.validate_models_url(state.models_url)
    if state.api_key_env is None:
        default_env = (
            "DECISION_MODEL_API_KEY"
            if state.api_style in connect.DECISION_API_STYLES
            else "ANTHROPIC_API_KEY"
            if state.discovery_style == "anthropic"
            else "OPENAI_API_KEY"
        )
        state.api_key_env = (
            default_env
            if state.yes
            else prompts.key_source(
                default_env, [p.api_key_env for p in connect.PROVIDERS.values()]
            )
        )
        if state.api_key_env == "-":
            state.api_key_env = ""
    if state.api_key_env == "new":
        state.api_key_env = prompts.prompt(
            "Save key under variable name",
            default="ASTER_MODEL_API_KEY",
            suggestions=prompts.environment_names(),
        )
        state.prompt_key = True
    # Check the options (raises on invalid ones) before contacting the
    # endpoint or asking for a key.
    connect.plan(
        state.alias or "candidate",
        state.model or "candidate",
        state.api_style or state.default_style,
        state.endpoint,
        state.api_key_env,
        structured_output_mode=(
            state.structured_output_mode
            if state.structured_output_mode_set
            else connect.STRUCTURED_OUTPUT_UNSET
        ),
    )
    needs_key = (
        not state.yes
        and (
            state.approval != "none"
            or (
                not state.no_metadata
                and not state.model
                and not state.discovery_file
                and state.discovery_api_key_env is None
            )
        )
        and state.api_key_env
        and not os.environ.get(state.api_key_env)
    )
    asked = bool(state.prompt_key or needs_key)
    state.api_key = (
        prompts.prompt("API key (used only for this setup)", hide_input=True)
        if asked
        else os.environ.get(state.api_key_env)
        if state.api_key_env
        else None
    )
    if state.api_key and not asked and not announced:
        # Otherwise a preset's key variable is used without notice, and an
        # outdated key there would look like a provider problem.
        view.line(scrub_setup(state, f"Using the key in {state.api_key_env}."))
    return True


def select_model(state: WizardState) -> bool:
    """Step 2: choose the model, from the model listing when one is available.

    Uses ``--discovery-file`` if given, otherwise requests the model
    listing. If listing fails, or the endpoint has no listing (decision
    endpoints without ``--models-url``), the exact model ID is asked for.
    Returns False when the user cancels.
    """
    if state.editing is None:
        show_step(state, 2)
    state.discovery_succeeded = None
    state.discovery_endpoint = None
    state.endpoint_models = ()
    state.endpoint_models_url = None
    state.listing_api_base = None
    if state.discovery_file:
        if state.api_style in connect.DECISION_API_STYLES and not state.models_url:
            raise click.UsageError("--discovery-file for decision routes requires --models-url")
        from ._connect_stages import read_discovery_listing

        listing = read_discovery_listing(
            state.discovery_file,
            state.endpoint,
            models_url=state.models_url,
            api_style=state.api_style,
        )
        state.endpoint_models = listing.models
        state.listing_api_base = listing.api_base
        state.endpoint_models_url = listing.models_url
        state.discovery_endpoint = state.endpoint
    if (
        not state.model
        and state.api_style in connect.DECISION_API_STYLES
        and not (state.models_url or state.discovery_file)
    ):
        # The listing URL is unknown: a decision request URL is a complete
        # URL, so appending /models to it would not find a model listing.
        state.model = prompts.prompt("Exact decision model ID (Ctrl-C to cancel)")
    if not state.model and state.endpoint_models:
        state.model = prompts.prompt(
            "Search available models (type to search; Tab to select)",
            choices=[item["id"] for item in state.endpoint_models],
            searchable=True,
        )
    if state.no_metadata and not state.model:
        if state.yes:
            raise click.UsageError("--no-metadata requires an exact MODEL")
        state.model = prompts.prompt("Exact model ID (metadata is disabled; Ctrl-C to cancel)")
    while not state.model:
        view.note(scrub_setup(state, "Connecting to the server and listing models..."))
        try:
            from ._connect_stages import listing_key

            key = listing_key(
                state.models_url, state.endpoint, state.api_key, state.discovery_api_key_env
            )
            if (
                state.models_url == connect.CATALOGUE_URL
                or state.endpoint + "/models" == connect.CATALOGUE_URL
            ):
                key = None
            state.discovery_api_key = key
            found = asyncio.run(
                connect.discover(
                    state.endpoint,
                    api_style=state.api_style
                    if state.api_style in connect.DECISION_API_STYLES
                    else state.discovery_style,
                    api_key=key,
                    **(
                        {"models_url": state.models_url, "listing_style": state.discovery_style}
                        if state.models_url
                        else {}
                    ),
                )
            )
        except connect.DiscoveryError as exc:
            state.discovery_succeeded = False
            state.discovery_endpoint = state.endpoint
            view.note(scrub_setup(state, f"Could not list models: {exc}"), err=True)
            if exc.status_code in {401, 403}:
                view.line(
                    scrub_setup(
                        state,
                        "Model listing unavailable. Continue with an exact model ID or cancel.",
                    )
                )
            if state.yes:
                raise click.ClickException(
                    "Authentication failed. Supply an exact MODEL or check the listing key."
                    if exc.status_code in {401, 403}
                    else "Model listing unavailable. Supply an exact MODEL."
                ) from None
            state.model = prompts.prompt("Exact model ID (if known; Ctrl-C to cancel)")
        else:
            if not state.models_url and state.api_style not in connect.DECISION_API_STYLES:
                state.endpoint = found.api_base
            state.discovery_succeeded = True
            state.discovery_endpoint = state.endpoint
            state.endpoint_models = found.models
            state.listing_api_base = found.api_base
            state.endpoint_models_url = found.models_url
            names = [item["id"] for item in found.models]
            view.note(
                scrub_setup(
                    state, f"Found {len(names)} models. Type part of a name, then Tab to select."
                )
            )
            state.model = prompts.prompt(
                "Search available models (type to search; Tab to select)",
                choices=names,
                searchable=True,
            )
    return True


def discard_chat_limits(state: WizardState):
    """Forget the chat limits collected so far once a decision API style is chosen.

    Context window and reply cap limits only apply to chat-style requests;
    a decision model entry does not use them. The candidate is rebuilt from
    the decision model's details.
    """
    # This also drops a --context-window given on the command line: it is a
    # chat limit and has no meaning for a decision model.
    state.context_window = None
    state.manual_limits = None
    state.manual_limits_required = False
    state.manual_limits_deferred = False
    # A candidate that already includes this server's limits is not a plain
    # OpenRouter record; passing it as the catalogue would attribute the
    # server's values to OpenRouter.
    mapping = state.candidate
    if isinstance(mapping, dict) and mapping.get("endpoint_limits"):
        mapping = None
    state.candidate = (
        connect.decision_metadata(state.model, mapping, state.selected_endpoint_model) or None
    )
    state.media_hints = state.candidate


def select_request_interface(state: WizardState) -> bool:
    """Ask which API style to use for model requests, or ``discover`` to test them all.

    Runs after the model and its details are shown and before the user
    approves any test calls. Skipped when the API style is already known
    (option, ``--yes``, editing, or the Anthropic API). For a decision API
    style, also picks the decision request URL; using the same key on a
    different server requires ``--share-interface-key``. Returns True to
    continue (choosing ``discover`` leaves ``state.api_style`` unset).
    """
    if not state.metadata_displayed:
        show_model_metadata(state)
    if state.api_style or state.yes or state.editing is not None:
        return True
    # The Anthropic API itself only accepts Anthropic Messages. (A Claude model
    # behind another gateway may not, so this is not decided by model name.)
    if state.provider == "anthropic" or state.endpoint == connect.PROVIDERS["anthropic"].api_base:
        state.api_style = "anthropic"
        return True
    choices = ("discover", "chat", "responses", "anthropic", "systemone", "openai")
    # Suggest an API style from the published model type, not the model name.
    decision_hint = known_decision_model(state)
    suggested = (
        "systemone" if decision_hint and "systemone" in state.interface_endpoints else "discover"
    )
    choice = prompts.prompt(
        "Request interface",
        choices=choices,
        default=suggested,
        open_menu=True,
        labels={style: prompts.choice_label(style) for style in choices},
    )
    if choice == "discover":
        return True
    state.api_style = choice
    if choice in connect.DECISION_API_STYLES:
        preset_base = (
            connect.PROVIDERS[state.provider].api_base
            if state.provider in connect.PROVIDERS
            else None
        )
        mapped = state.interface_endpoints.get(choice)
        if mapped and (
            state.systemone_endpoint
            or not state.connection_endpoint_explicit
            or state.endpoint == preset_base
        ):
            selected_endpoint = mapped
        elif state.connection_endpoint_explicit:
            selected_endpoint = state.endpoint
        else:
            selected_endpoint = prompts.prompt(
                "Full decision request URL",
                default=mapped or state.endpoint,
                suggestions=state.server_urls,
            )
        selected_endpoint = connect.normalize_endpoint(selected_endpoint)
        if (state.api_key or state.api_key_env) and not state.share_interface_key:
            from urllib.parse import urlsplit

            def origin(url):
                address = urlsplit(url)
                return (
                    address.scheme,
                    address.hostname,
                    address.port or (443 if address.scheme == "https" else 80),
                )

            if origin(selected_endpoint) != origin(state.endpoint):
                raise click.UsageError(
                    "Changing the server origin requires --share-interface-key to reuse this key, "
                    "or supply the target directly with --endpoint and --api-style."
                )
        state.endpoint = selected_endpoint
        # The model's published details from the shared listing are kept, but
        # chat limits and settings from it do not apply to a decision model.
        discard_chat_limits(state)
    # A chat-style API style chosen for a model published as a decision model
    # still needs chat limits, which the user must then enter.
    if choice not in connect.DECISION_API_STYLES:
        _wizard().require_manual_limits(state)
    reject_decision_media(state)
    return True


def keep_untested_media(state: WizardState) -> None:
    """Move media kinds waiting to be tested into the enabled list, as untested.

    Used when the user saves without running the tests, so the choice of
    those kinds is not lost.
    """
    if state.test_media_inputs:
        current = list(state.media_inputs or [])
        state.media_inputs = current + [k for k in state.test_media_inputs if k not in current]
        state.inherit_media_inputs = False
    state.test_media_inputs = None


def check_interfaces(state: WizardState) -> bool:
    """Step 3 start: settle the API style, testing all of them if it is not chosen.

    Without an API style (and with test calls allowed), sends one basic test
    call and one reasoning test call per API style (``connect.check_interfaces``)
    and shows which work. If only one works it is used; otherwise the user
    picks one. If none works, offers to start over. Also asks the user to
    review media choices that a decision API style cannot send. Returns
    False to stop without saving.
    """
    if state.structured_output_mode_set and not state.api_style:
        raise click.UsageError(
            "--structured-output-mode requires an explicit Completion interface, not interface discovery"
        )
    reject_decision_media(state)
    from ._connect_input_policy import validate_native_declaration

    if state.api_style:
        validate_native_declaration(state)
    show_step(state, 3)
    if state.api_style == "responses":
        view.line(scrub_setup(state, connect.ENCRYPTED_REASONING_EXPLANATION), dim=True)
    if not state.api_style:
        available = ("chat", "responses", "anthropic", *state.interface_endpoints)
        if state.approval != "none":
            state.interface_spent = state.interface_spent or 0
            retry_styles = available
            interface_timeout = connect.INTERFACE_DISCOVERY_TIMEOUT
            while True:
                # Test reasoning for each API style as well as the basic request,
                # so a plain "aster connect" runs the most useful tests without
                # extra options. A --reasoning-template from the user is used
                # as given; otherwise "effort", which Chat and Responses
                # understand and which other styles can ignore or reject.
                reasoning_level = state.reasoning_level or (
                    state.levels.split(",")[0].strip() if state.levels else "medium"
                )
                state.interfaces = asyncio.run(
                    _wizard().show_checks(
                        connect.check_interfaces(
                            state.alias or "candidate",
                            state.model,
                            state.endpoint,
                            state.api_key_env,
                            budget_tokens=max(0, state.budget_tokens - state.tokens_spent),
                            output_tokens=state.output_tokens,
                            api_key=state.api_key,
                            styles=retry_styles,
                            endpoints=state.interface_endpoints,
                            allow_cross_origin_credentials=state.share_interface_key,
                            timeout_seconds=interface_timeout,
                            reasoning_template=state.reasoning_template or "effort",
                            reasoning_level=reasoning_level,
                            reasoning_output_tokens=(
                                state.reasoning_output_tokens
                                or connect.DEFAULT_REASONING_OUTPUT_TOKENS
                            ),
                        ),
                        summary=False,
                        diagnostics=state.show_diagnostics,
                    )
                )
                state.tokens_spent += state.interfaces.tokens_charged_to_budget
                state.interface_spent += state.interfaces.tokens_charged_to_budget
                state.interfaces = replace(
                    state.interfaces, tokens_charged_to_budget=state.interface_spent
                )
                available = state.interfaces.accepted
                if available:
                    if state.interfaces.recommended_style in available:
                        state.default_style = state.interfaces.recommended_style
                    break
                state.test_failed = True
                failed_checks = {
                    style: r.entry["provenance"]["probes"]["routing"]
                    for style, r in state.interfaces.results.items()
                }
                slow = (
                    state.endpoint == state.discovery_endpoint
                    and state.discovery_succeeded
                    and all(r.get("timeout_kind") for r in failed_checks.values())
                )
                view.line(
                    scrub_setup(
                        state,
                        f"Model listing succeeded, but model responses timed out after {interface_timeout} s; the route may be slow."
                        if slow
                        else "Connection check failed. Review the key, server URL and API format, then try again.",
                    ),
                    fg="yellow",
                )
                if state.show_diagnostics:
                    click.echo(
                        "Agent diagnostic prompt:\n"
                        + setup_diagnostic(
                            state,
                            "interfaces",
                            {
                                "model_name": state.model,
                                "api_base": state.endpoint,
                                "api_key_env": state.api_key_env,
                            },
                            failed_checks,
                            api_key=state.api_key,
                            run_context=diagnostic_context(
                                target=state.path,
                                alias=state.alias,
                                model=state.model,
                                endpoint=state.endpoint,
                                api_key_env=state.api_key_env,
                                api_key=state.api_key,
                                budget=state.budget_tokens,
                                remaining=max(0, state.budget_tokens - state.tokens_spent),
                                output_tokens=state.output_tokens,
                                reasoning_output_tokens=state.reasoning_output_tokens,
                                stage="interfaces",
                                interface_timeout_seconds=interface_timeout,
                                discovery_succeeded=state.discovery_succeeded
                                if state.endpoint == state.discovery_endpoint
                                else None,
                            ),
                        )
                    )
                else:
                    view.line(
                        scrub_setup(
                            state, "For troubleshooting details, rerun with --show-diagnostics."
                        ),
                        dim=True,
                    )
                if state.yes:
                    raise click.ClickException(
                        "Check credentials and endpoint, or run without --yes to correct them interactively."
                    )
                remaining = max(0, state.budget_tokens - state.tokens_spent)
                if remaining < state.output_tokens + 512:
                    view.line(
                        scrub_setup(
                            state,
                            "Check budget used up. Nothing was saved. Restart with a larger --budget-tokens value.",
                        )
                    )
                    return False
                # No API style works: the results are shown; offer to start over.
                return offer_restart(state)
            if state.interfaces is None:
                view.note("Replacement API formats have not been tested; choose one explicitly.")
            else:
                view.note(
                    scrub_setup(
                        state,
                        "Working API formats: "
                        + ", ".join(prompts.choice_label(style) for style in available),
                    )
                )
                observed = [s for s in available if state.interfaces.reasoning_observed.get(s)]
                view.note(
                    scrub_setup(
                        state,
                        "API formats that returned reasoning: "
                        + (
                            ", ".join(prompts.choice_label(style) for style in observed)
                            if observed
                            else "none"
                        ),
                    )
                )
        same_kind = len({style in connect.DECISION_API_STYLES for style in available}) == 1
        if state.interfaces and (len(available) == 1 or (state.guided and same_kind)):
            # The tests already show what works, so use the recommended API
            # style without asking again. The user is still asked when both
            # chat-style and decision API styles work, because that is a real
            # choice between two kinds of model use.
            state.api_style = (
                state.default_style if state.default_style in available else available[0]
            )
            view.note(
                scrub_setup(
                    state, f"Using {prompts.choice_label(state.api_style)} for {state.model}."
                )
            )
        else:
            view.note(scrub_setup(state, f"Choose the request interface for {state.model}:"))
            state.api_style = prompts.prompt(
                "API format",
                choices=available,
                labels={style: prompts.choice_label(style) for style in available},
                default=state.default_style if state.default_style in available else available[0],
            )
        if state.api_style == "responses":
            view.line(scrub_setup(state, connect.ENCRYPTED_REASONING_EXPLANATION), dim=True)
        if state.interfaces:
            selected = state.interfaces.results[state.api_style].entry
            selected_endpoint = selected.get("endpoint") or selected["api_base"]
            if (
                state.api_style == "anthropic"
                and state.endpoint == state.discovery_endpoint
                and selected_endpoint == state.endpoint.removesuffix("/v1")
            ):
                # Anthropic Messages adds /v1/messages to the base URL at
                # runtime, so the base without /v1 is the same server. Keep the
                # model listing's limits for it. (A shared models_url on its
                # own does not make two endpoints the same.)
                state.discovery_endpoint = selected_endpoint
            state.endpoint = selected_endpoint
        elif state.api_style in state.interface_endpoints:
            state.endpoint = state.interface_endpoints[state.api_style]
    # Media kinds chosen earlier assumed a chat-style API style. If the tests
    # picked a decision API style, which can only send images, the user must
    # review that choice.
    if (
        state.guided
        and state.api_style in connect.DECISION_API_STYLES
        and any(
            kind != "image"
            for kind in (*(state.media_inputs or []), *(state.test_media_inputs or []))
        )
    ):
        view.line(
            scrub_setup(
                state,
                "The ASTER decision client currently supports image attachments only. Review audio, video and PDF selections before continuing.",
            )
        )
        action = prompts.labelled_choice(
            "Review media for the selected decision interface",
            (
                ("image", "Use only the selected image inputs/tests"),
                ("off", "Leave media inputs and tests off"),
                ("cancel", "Cancel without saving"),
            ),
            default="image",
        )
        if action == "cancel":
            if state.guided_media_explicit:
                reject_decision_media(state)
            return False
        state.media_inputs = (
            ["image"] if action == "image" and "image" in (state.media_inputs or []) else []
        )
        state.test_media_inputs = (
            ["image"] if action == "image" and "image" in (state.test_media_inputs or []) else None
        )
        state.inherit_media_inputs = False
        state.guided_media_revised = True
    # The user's corrections are applied above; this check still rejects
    # invalid media options in --yes runs and when the API style was given.
    reject_decision_media(state)
    return True
