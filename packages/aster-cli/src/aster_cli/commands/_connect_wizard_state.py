# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared state, step display, and common helpers for the connect wizard."""

from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

import click

from aster.unifiedllm import connect

from . import _connect_prompts as prompts
from . import _connect_view as view


@dataclass
class WizardState:
    """Everything the wizard has learned so far, passed from step to step.

    Holds the user's answers and command-line options (alias, endpoint, API
    style, key variable, reply cap, media inputs, ...), the data fetched along
    the way (model listing, server details, catalogue information), and the
    plan and results of the test calls. Most fields start as None, meaning
    "not chosen yet".
    """

    alias: Any = None
    last_step: int = 0  # highest step header shown in this attempt
    api_key: Any = None
    api_key_env: Any = None
    api_style: Any = None
    approval: Any = None
    budget_tokens: Any = None
    candidate: Any = None
    catalogue_model: Any = None
    configured: Any = None
    context_window: Any = None
    manual_limits: Any = None
    manual_limits_required: bool = False
    manual_limits_deferred: bool = False
    settings_prefill: Any = field(default_factory=dict, init=False)
    route_settings_prefill: Any = field(default_factory=dict, init=False)
    data: Any = None
    default_style: Any = None
    discovery_endpoint: Any = None
    endpoint_models_url: Any = None
    listing_api_base: Any = None
    discovery_file: Any = None
    discovery_style: Any = None
    models_url: Any = None
    listing_style: Any = None
    discovery_api_key_env: Any = None
    discovery_api_key: Any = None
    discovery_succeeded: Any = None
    edit_model: Any = None
    edited_settings: Any = None
    edited_level_patches: Any = None
    editing: Any = None
    endpoint: Any = None
    endpoint_models: Any = None
    existing: Any = None
    explicit_key_env: Any = None
    interface_spent: Any = None
    tokens_spent: int = 0
    test_failed: bool = False
    failure_ack_snapshot: Any = None
    route_revised: bool = False
    manual_reasoning_owned: bool = False
    manual_reasoning_origin: bool = False
    share_interface_key: bool = False
    connection_endpoint_explicit: bool = False
    interfaces: Any = None
    levels: Any = None
    levels_file: Any = None
    metadata_prepared: bool = False
    metadata_displayed: bool = False
    public_details_status: str | None = None
    guided: bool = False
    guided_media_explicit: bool = False
    guided_media_revised: bool = False
    selected_endpoint_model: Any = None
    media_hints: Any = None
    media_inputs: Any = None
    inherit_media_inputs: bool = False
    test_media_inputs: Any = None
    decision_image_transport: Any = None
    typesafe_danger_zone_images: Any = None
    model: Any = None
    no_catalogue: Any = None
    no_metadata: bool = False
    server_metadata: str = "listing"
    server_details: Any = None
    no_probe: Any = None
    output: Any = None
    output_tokens: Any = None
    patches: Any = None
    path: Any = None
    probe: Any = None
    prompt_key: Any = None
    proposal: Any = None
    provider: Any = None
    reasoning_level: Any = None
    guided_reasoning_choice: Any = None
    guided_reasoning_levels: Any = None
    guided_reasoning_route: Any = None
    guided_reasoning_active: Any = None
    guided_reasoning_current: Any = None
    reasoning_output_tokens: Any = None
    reasoning_template: Any = None
    registry: Any = None
    remaining_estimate: Any = None
    reply_tokens: Any = None
    cache_enabled: bool | None = None
    structured_output_mode: str | None = None
    structured_output_mode_set: bool = False
    result: Any = None
    server_urls: Any = None
    systemone_endpoint: Any = None
    interface_endpoints: Any = None
    show_config: Any = None
    show_diagnostics: Any = False
    unobserved: Any = None
    working_dir: Any = None
    yes: Any = None

    def __post_init__(self):
        # Remember the settings given on the command line, so they can be
        # restored when the user changes the model or the route.
        self.settings_prefill = {
            key: getattr(self, key)
            for key in ("context_window", "levels_file", "levels", "reasoning_template")
        }
        self.route_settings_prefill = {
            **self.settings_prefill,
            **{
                key: getattr(self, key)
                for key in (
                    "reply_tokens",
                    "media_inputs",
                    "test_media_inputs",
                    "reasoning_level",
                    "structured_output_mode",
                )
            },
        }


def scrub_setup(state: WizardState, value):
    """Replace both API keys (model requests and model listing) in ``value`` with a marker.

    Used on any text or data shown to the user, such as previews and
    troubleshooting output.
    """
    from aster.unifiedllm.connect._diagnostics import scrub_report

    value = scrub_report(value, api_key=state.api_key, api_key_env=state.api_key_env)
    return scrub_report(
        value, api_key=state.discovery_api_key, api_key_env=state.discovery_api_key_env
    )


def setup_diagnostic(state: WizardState, *args, **kwargs):
    """Return ``connect.diagnostic_prompt(...)`` with both API keys removed."""
    return scrub_setup(state, connect.diagnostic_prompt(*args, **kwargs))


def clear_reasoning_controls(params: dict) -> None:
    """Remove explicit reasoning controls from ``params`` in place.

    These are the request settings the reasoning templates write
    (``connect.reasoning_settings``): ``reasoning_effort``, ``reasoning`` and
    ``thinking`` as a whole, ``effort`` in ``output_config`` and
    ``enable_thinking`` in ``chat_template_kwargs``. Other keys of those two
    mappings, and all other settings, are kept; a mapping left empty is
    removed.
    """
    for name in ("reasoning_effort", "reasoning", "thinking"):
        params.pop(name, None)
    for name, key in (("output_config", "effort"), ("chat_template_kwargs", "enable_thinking")):
        value = params.get(name)
        if isinstance(value, dict):
            value.pop(key, None)
            if not value:
                params.pop(name)


def reasoning_disabled(params) -> bool:
    """Return True when a reasoning level's request settings ask the model not to reason.

    The same rule as ``connect.reasoning_disabled``, which decides whether
    such a level counts as verified.
    """
    return connect.reasoning_disabled(params)


async def show_checks(
    events, *, reasoning_levels=None, summary=True, media_inputs=None, diagnostics=False
):
    """Show test call progress for ``events`` with LiteLLM's banners turned off.

    See ``display_checks`` for the arguments and return value.
    """
    with view.quiet_provider_messages():
        return await display_checks(
            events,
            reasoning_levels=reasoning_levels,
            summary=summary,
            media_inputs=media_inputs,
            diagnostics=diagnostics,
        )


async def display_checks(
    events, *, reasoning_levels=None, summary=True, media_inputs=None, diagnostics=False
):
    """Print each test call result from ``events`` and return the final result.

    ``events`` is the async iterator from a ``connect`` check (per-call
    events, then a ``ConnectResult`` or ``InterfaceResult``).
    ``reasoning_levels`` maps level names to their request settings; they are
    used to tell when a level returned no reasoning, or returned reasoning
    although it turns reasoning off. Raises ``click.ClickException`` if the
    events end without a final result.
    """
    progress = view.CheckProgress()
    progress.diagnostics = diagnostics
    try:
        async with aclosing(events) as steps:
            async for event in steps:
                if isinstance(event, (connect.ConnectResult, connect.InterfaceResult)):
                    return event
                missing = connect.unobserved_reasoning_levels(
                    {
                        "reasoning_levels": reasoning_levels or {},
                        "provenance": {"probes": {event.name: event.outcome}},
                    }
                )
                ignored_off = (
                    event.name.startswith("level:")
                    and event.outcome.get("outcome") == "accepted"
                    and bool(event.outcome.get("reasoning_observed"))
                    and reasoning_disabled((reasoning_levels or {}).get(event.name[6:], {}))
                )
                progress.update(
                    event.name,
                    event.outcome,
                    missing_reasoning=bool(missing),
                    ignored_off=ignored_off,
                    media_inputs=media_inputs,
                )
    finally:
        progress.finish(summary=summary)
    raise click.ClickException("Checks ended without a result.")


STEP_TITLES = {1: "Connection", 2: "Model", 3: "Settings", 4: "Test", 5: "Save model"}


def show_step(state: WizardState, number: int) -> None:
    """Print the heading of step ``number`` unless it or a later step was already shown.

    Each heading is shown once per attempt. When steps are skipped, the
    headings still show the total number of steps.
    """
    if number > state.last_step:
        state.last_step = number
        view.step(number, STEP_TITLES[number], total=len(STEP_TITLES))


def known_decision_model(state: WizardState) -> bool:
    """Return True when the published details say the selected model is a decision model.

    Only explicit type information counts: output modalities of
    ``decisions`` without ``text``, a ``model_type``/``client_type`` of
    ``decision``, or ``mode: evaluation``. The model name is not used. When
    this is True, the chat-only limits collected so far (context window,
    reply cap) can be dropped.
    """
    metadata = state.selected_endpoint_model or state.candidate or {}

    def declared_outputs(record):
        return (record.get("architecture") or {}).get("output_modalities") or record.get(
            "output_modalities"
        )

    # Prefer the model listing's information; use the catalogue record only
    # when the listing does not say.
    outputs = declared_outputs(metadata)
    if outputs is None and state.candidate:
        outputs = declared_outputs(state.candidate)
    outputs = outputs or []
    return (
        (isinstance(outputs, list) and "decisions" in outputs and "text" not in outputs)
        or any(metadata.get(field) == "decision" for field in ("model_type", "client_type"))
        or (metadata.get("mode") == "evaluation")
    )


class RestartSetup(Exception):
    """The user chose to start setup again from the first step."""


def offer_restart(state: WizardState) -> bool:
    """After a failure, ask whether to start over.

    Raises ``RestartSetup`` if the user says yes; returns False (stop
    without saving) otherwise, and always with ``--yes``.
    """
    if state.yes:
        return False
    if prompts.confirm("Start over?", default=True):
        raise RestartSetup
    view.note("Nothing was saved. Give the prompt above to an agent, or run aster connect again.")
    return False
