# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe execution, staged checks, diagnostics, and interface discovery."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import os
import re
import sys
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import aclosing
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import httpx

from aster.unifiedllm.limits import REPLY_CAP_KEYS

from ._discovery import normalize_endpoint
from ._planning import (
    configured_reply_cap,
    entry_warnings,
    plan,
    reasoning_settings,
    refresh_plan,
)
from ._records import (
    TYPED_TEXT_BASELINE,
    public_record,
    text_baseline_passed,
    text_baseline_reason,
)
from ._types import (
    _PATHS,
    DECISION_API_STYLES,
    DEFAULT_CHECK_BUDGET,
    DEFAULT_REASONING_OUTPUT_TOKENS,
    DISCOVERY_OUTPUT_TOKENS,
    INTERFACE_DISCOVERY_TIMEOUT,
    REASONING_DISCOVERY_TIMEOUT,
    ConnectPlan,
    ConnectResult,
    InterfaceResult,
    Probe,
    ProbeUpdate,
    _cache_options_rejected,
    _disable_encrypted_reasoning,
    _disable_explicit_cache,
    _include_rejected,
)
from ._verification import (
    invalidate_verification,
    stamp_verification,
    verification_is_current,
)


def _connect_pkg() -> Any:
    return sys.modules[__package__ or "aster.unifiedllm.connect"]


async def _run_probe(alias: str, entry: dict, probe: Probe, api_key: str | None):
    """Send one test call for the unsaved ``entry``; return its probe record.

    The client is built by ``client_from_config``, the same factory agents use,
    so the test exercises the real request path. Retries are off and the
    probe's timeout applies; probes that use the configured cap send the
    saved reply cap. Runtime modules are imported only here so that
    ``discover`` and ``plan`` stay lightweight. Tool calls in the reply are
    inspected as data; Connect never executes them.
    """
    from aster.unifiedllm import RetryConfig, Tool
    from aster.unifiedllm.http_config import HttpConfig
    from aster.unifiedllm.registry import client_from_config

    def probe_tool(value: str):
        # Offered to the model, but Connect never runs tools during tests.
        raise RuntimeError("Setup checks never execute tools")

    params = deepcopy(probe.body)
    params.pop("model")  # The entry selects the model, not the planned body.
    messages = params.pop("input" if entry["api_style"] == "responses" else "messages")
    if params.pop("tools", None):
        params["tools"] = [Tool(name="probe_tool", description="Echo a value", callable=probe_tool)]
    if probe.name.startswith("level:"):
        label = probe.name.removeprefix("level:")
        settings = entry["reasoning_levels"][label]
        if any(
            probe.body.get(key) != value
            for key, value in settings.items()
            if key not in REPLY_CAP_KEYS
        ):
            raise ValueError("Reasoning settings changed after planning; make a new plan")
        for key in settings:
            params.pop(key, None)
        if {"max_tokens", "max_completion_tokens", "max_output_tokens"} & settings.keys():
            for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
                params.pop(key, None)
        # The client applies the level's settings (which may set the cap), so
        # no conflicting value is passed here.
        params["reasoning_level"] = label
    elif selected := entry.get("reasoning_level"):
        settings = (entry.get("reasoning_levels") or {}).get(selected, {})
        for key in settings:
            params.pop(key, None)
        if REPLY_CAP_KEYS & settings.keys():
            for key in REPLY_CAP_KEYS:
                params.pop(key, None)
    client = cast(
        Any,
        client_from_config(
            alias,
            {**entry, "media_inputs": [probe.name[6:]]}
            if probe.name.startswith("media:")
            else entry,
            api_key=api_key,
            retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
            num_retries=0,
            timeout=probe.timeout_seconds,
            http_config=HttpConfig(read_timeout=probe.timeout_seconds),
        ),
    )
    typed_media_check = probe.name.startswith("media:")
    typed = (probe.name == "routing" and probe.uses_configured_cap) or typed_media_check
    settings_sent = []
    attachments_sent = []
    output_settings_sent = []
    response_status = []
    reply_evidence = {}
    schema_carrier = None
    schema_completed = False
    schema_value = None
    send_started = False
    native = typed and entry.get("structured_output_mode") == "anthropic"
    expected_format = None
    carrier_evidence = {}

    def capture_output_model(output_model):
        nonlocal expected_format
        from aster.unifiedllm.structured_output import anthropic_output_format

        # The JSON schema format Predict actually generated, including strict
        # fields and titles, to compare with what was sent.
        expected_format = anthropic_output_format(output_model)

    async def capture_status(response):
        nonlocal schema_completed, schema_value
        response_status.append(response.status_code)
        if (typed_media_check or native) and response.is_success:
            # Read usage and finish facts from the raw response here, so they
            # are kept even if the typed result fails validation later. The
            # reply text is neither stored nor judged. The schema used is only
            # compared with the exact requested output format; Predict still
            # has to validate and return the typed result itself.
            await response.aread()
            try:
                body = response.json()
                from aster.llm_types import LLMUsage

                usage = LLMUsage.from_provider(body.get("usage"))
                if usage:
                    reply_evidence.update(
                        input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens,
                        reasoning_tokens=usage.reasoning_tokens,
                        reported_tokens=usage.input_tokens + usage.output_tokens,
                    )
                if "choices" in body:
                    choice = body["choices"][0]
                    finish = choice.get("finish_reason")
                    final = choice.get("message", {}).get("content")
                elif body.get("type") == "message":
                    blocks = body.get("content", [])
                    carriers = [b for b in blocks if b.get("type") == "tool_use"]
                    schema_completed = bool(
                        schema_carrier
                        and body.get("stop_reason") == "tool_use"
                        and len(carriers) == 1
                        and carriers[0].get("name") == schema_carrier
                        and isinstance(carriers[0].get("input"), dict)
                        and set(carriers[0]["input"]) == {"value"}
                        and type(carriers[0]["input"]["value"]) is bool
                    )
                    if schema_completed:
                        schema_value = carriers[0]["input"]["value"]
                    finish = {
                        "end_turn": "stop",
                        "max_tokens": "length",
                        "tool_use": "tool_calls",
                    }.get(body.get("stop_reason"), "error")
                    final = "".join(
                        b.get("text", "")
                        for b in body.get("content", [])
                        if b.get("type") == "text"
                    )
                elif body.get("object") == "response":
                    finish = (
                        "stop"
                        if body.get("status") == "completed"
                        else "length"
                        if body.get("status") == "incomplete"
                        else "error"
                    )
                    final = "".join(
                        b.get("text", "")
                        for m in body.get("output", [])
                        if m.get("type") == "message" and m.get("status") == "completed"
                        for b in m.get("content", [])
                        if b.get("type") == "output_text"
                    )
                else:
                    raise ValueError("Unrecognized response envelope")
                reply_evidence["finish_reason"] = (
                    finish
                    if finish in {"stop", "length", "tool_calls", "content_filter"}
                    else "error"
                )
                reply_evidence["final_answer_observed"] = isinstance(final, str) and bool(
                    final.strip()
                )
            except ValueError, TypeError, KeyError, IndexError, AttributeError:
                pass

    async def capture(request):
        nonlocal send_started, schema_carrier
        from aster.unifiedllm.connect._session import settings_on_wire

        if typed and send_started:
            raise RuntimeError("Configured typed check permits only one outbound send")
        send_started = True

        # Work out the settings this request should carry, the same way the
        # runtime does when sending (including the selected level and
        # extra_body merged into the top level). Typed calls use only the
        # client's defaults; other test calls add their planned parameters.
        resolved = client._prepare_call_config({} if typed else params)
        selected_level = params.get(
            "reasoning_level", entry.get("reasoning_level", client.reasoning_level)
        )
        selected_settings = (entry.get("reasoning_levels") or {}).get(selected_level, {})
        control_keys = {
            "temperature",
            "top_p",
            "reasoning",
            "reasoning_effort",
            "thinking",
            "chat_template_kwargs",
            "output_config",
            "store",
            "include",
            *REPLY_CAP_KEYS,
        } | (selected_settings.keys() - {"extra_body"})
        expected = {
            **{key: entry[key] for key in control_keys - REPLY_CAP_KEYS if key in entry},
            **{key: resolved[key] for key in control_keys if key in resolved},
            # If a buggy adapter drops a selected level setting while
            # resolving, it must still be expected in the sent request.
            **{
                key: resolved.get(key, value)
                for key, value in selected_settings.items()
                if key not in REPLY_CAP_KEYS and key != "extra_body"
            },
            **(resolved.get("extra_body") or {}),
        }
        wire = json.loads(request.content)
        if typed_media_check and entry["api_style"] == "anthropic" and not native:
            tools = wire.get("tools", [])
            choice = wire.get("tool_choice", {})
            if len(tools) == 1 and choice.get("type") == "tool":
                tool = tools[0]
                schema = tool.get("input_schema", {})
                if (
                    tool.get("name") == choice.get("name")
                    and schema.get("type") == "object"
                    and schema.get("required") == ["value"]
                    and set(schema.get("properties", {})) == {"value"}
                    and schema["properties"]["value"].get("type") == "boolean"
                ):
                    schema_carrier = tool["name"]
        # Responses SDKs leave out an empty include list. A missing include
        # then means the same as [], but a non-empty include still fails.
        controls_wire = (
            {**wire, "include": []}
            if expected.get("include") == [] and "include" not in wire
            else wire
        )
        observed = settings_on_wire(expected, controls_wire)
        if native:
            output = wire.get("output_config")
            exact = (
                expected_format is not None
                and isinstance(output, dict)
                and output.get("format") == expected_format
            )
            # Typed Predict calls send no tools, so tools/tool_choice here would
            # mean the schema was sent as a tool instead of natively. (The tools
            # test call has no output model and is not checked here.) Format
            # fields left inside extra_body are not the native request shape.
            conflicts = any(
                k in wire
                for k in ("response_format", "text.format", "output_format", "tools", "tool_choice")
            )
            conflicts |= isinstance(wire.get("text"), dict) and "format" in wire["text"]
            conflicts |= isinstance(wire.get("extra_body"), dict) and any(
                k in wire["extra_body"]
                for k in (
                    "output_config",
                    "output_format",
                    "response_format",
                    "tools",
                    "tool_choice",
                    "text",
                )
            )
            carrier_evidence.update(
                structured_output_mode="anthropic",
                structured_output_carrier="output_config.format" if exact else "unconfirmed",
                structured_output_schema_observed=bool(exact),
                structured_output_conflicts_observed=bool(conflicts),
            )
            observed = observed and exact and not conflicts
        output_settings_sent.append(observed)
        if probe.name.startswith("media:"):
            from ._media import media_on_wire

            attachment = media_on_wire(probe.name[6:], probe.body, wire)
            attachments_sent.append(attachment)
            observed = observed and attachment
        settings_sent.append(observed)

    hooks = client._http.httpx_async.event_hooks["request"]
    response_hooks = client._http.httpx_async.event_hooks["response"]
    hooks.append(capture)
    response_hooks.append(capture_status)
    try:
        params["timeout"] = probe.timeout_seconds
        if typed:
            from ._baseline import typed_baseline

            resolved = client._prepare_call_config({})
            effective = {**resolved, **(resolved.get("extra_body") or {})}
            caps = [effective[k] for k in REPLY_CAP_KEYS if k in effective]
            if caps != [configured_reply_cap(entry)]:
                raise ValueError("Configured baseline reply cap differs from the approved cap")
            if effective.get("stream") or any(effective.get(k, 1) != 1 for k in ("n", "best_of")):
                raise ValueError("Configured baseline requires one non-streaming generation")
            if typed_media_check:
                from ._typed_media import typed_media

                response, result = await typed_media(
                    client,
                    probe.name[6:],
                    **({"observe_output_model": capture_output_model} if native else {}),
                )
            else:
                response, result = await typed_baseline(
                    client, **({"observe_output_model": capture_output_model} if native else {})
                )
            response.parsed = result  # Typed result, used here only; never saved.
        else:
            response = await client.acall(messages=messages, **params)
        if (
            typed_media_check
            and schema_completed
            and type(response.parsed) is bool
            and response.parsed is schema_value
            and not response.tool_calls
            and response.finish_reason == "stop"
        ):
            # A tool call carrying exactly the requested schema output is the
            # typed answer, not a tool request, so count it as a final answer.
            # Other test calls are not affected.
            reply_evidence.update(finish_reason="stop", final_answer_observed=True)
        transport = getattr(client, "transport", "litellm")
        observed = (len(settings_sent) == 1 and all(settings_sent)) if settings_sent else None
        response.metadata["connect_evidence"] = {
            **reply_evidence,
            **carrier_evidence,
            "request_accepted": bool(response_status and 200 <= response_status[-1] < 300),
            "attachment_observed": len(attachments_sent) == 1 and all(attachments_sent),
            "output_settings_observed": len(output_settings_sent) == 1
            and all(output_settings_sent),
        }
        return response, observed, transport
    except Exception as exc:
        vars(exc)["_connect_evidence"] = {
            **reply_evidence,
            **carrier_evidence,
            "settings_sent": (len(settings_sent) == 1 and all(settings_sent))
            if settings_sent
            else None,
            "request_accepted": bool(response_status and 200 <= response_status[-1] < 300),
            "attachment_observed": len(attachments_sent) == 1 and all(attachments_sent),
            "output_settings_observed": len(output_settings_sent) == 1
            and all(output_settings_sent),
        }
        if response_status:
            # LiteLLM can report a malformed HTTP 200 response as a 422 error,
            # so also record the status the server actually returned.
            vars(exc)["_connect_http_status"] = response_status[-1]
        raise
    finally:
        hooks.remove(capture)
        response_hooks.remove(capture_status)
        await client.aclose()


async def _run_decision_probe(alias: str, entry: dict, probe: Probe, api_key: str | None):
    """Send one decision test call; return ``(response, http_status, facts)``.

    Uses an own httpx client whose hooks allow only one request, read token
    usage from the raw response, and, for the image test, check that the
    generated PNG really was in the request (as an ``input_image`` data URL
    for OpenAI Decisions, or a multipart part with the experimental-image
    header for TypeSafe). On failure the status, usage and attachment facts
    are attached to the exception for the caller; nothing else is kept.
    """
    import json
    from email import policy
    from email.parser import BytesParser

    from aster.unifiedllm import RetryConfig
    from aster.unifiedllm.registry import client_from_config

    from ._decision import typed_decision
    from ._media import png_fixture

    statuses = []
    observed_usage = {}
    wire = {"attachment_observed": False}
    sent = False

    async def capture_request(request):
        nonlocal sent
        if sent:
            raise RuntimeError("Decision check permits only one outbound request")
        sent = True
        if probe.name != "media:image":
            return
        body = await request.aread()
        if entry["api_style"] == "openai":
            from ._media import _data_url

            payload = json.loads(body)
            blocks = payload.get("input", [{}])[0].get("content", [])
            wire["attachment_observed"] = any(
                block.get("type") == "input_image"
                and block.get("image_url") == _data_url("image/png", png_fixture())
                for block in blocks
            )
        else:
            message = BytesParser(policy=policy.default).parsebytes(
                ("Content-Type: " + request.headers.get("content-type", "") + "\r\n\r\n").encode()
                + body
            )
            parts = list(message.iter_parts())
            wire["attachment_observed"] = request.headers.get(
                "TypeSafe-Danger-Zone-Images"
            ) == "true" and any(
                part.get_content_type() == "image/png"
                and part.get_payload(decode=True) == png_fixture()
                for part in parts
            )

    async def capture_status(response):
        statuses.append(response.status_code)
        # Read usage even if the reply later fails validation; keep only the counts.
        await response.aread()
        try:
            usage = response.json().get("usage", {})
            if isinstance(usage, dict):
                for field in ("input_tokens", "output_tokens"):
                    value = usage.get(field)
                    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                        observed_usage[field] = value
        except ValueError, AttributeError:
            pass

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    http_client = httpx.AsyncClient(
        timeout=probe.timeout_seconds,
        headers=headers,
        event_hooks={"request": [capture_request], "response": [capture_status]},
    )
    client = None
    try:
        client = client_from_config(
            alias,
            {**entry, **({"media_inputs": ["image"]} if probe.name == "media:image" else {})},
            api_key=api_key,
            client=http_client,
            media_inputs=["image"]
            if probe.name == "media:image"
            else entry.get("media_inputs", []),
            decision_image_transport=entry.get("decision_image_transport", "json"),
            typesafe_danger_zone_images=entry.get("typesafe_danger_zone_images", False),
            retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
        )
        response, facts = await typed_decision(client, probe.name)
        if probe.name == "media:image":
            facts.update(wire)
        return response, statuses[-1] if statuses else None, facts
    except Exception as exc:
        if statuses:
            vars(exc)["_connect_http_status"] = statuses[-1]
        vars(exc)["_connect_usage"] = observed_usage
        vars(exc)["_connect_wire"] = wire if probe.name == "media:image" else {}
        raise
    finally:
        close = getattr(client, "aclose", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result
        await http_client.aclose()


async def run(
    proposal: ConnectPlan,
    *,
    approved: Literal["all", "minimal", "none"],
    api_key: str | None = None,
) -> ConnectResult:
    """Run ``run_steps`` to the end and return its final ``ConnectResult``."""
    async for event in _connect_pkg().run_steps(proposal, approved=approved, api_key=api_key):
        if isinstance(event, ConnectResult):
            return event
    raise RuntimeError("Probe run ended without a result")


async def check_stage(
    proposal: ConnectPlan, stage: str, *, api_key: str | None = None
) -> ConnectResult:
    """Run the test calls of one stage again and return the updated entry.

    ``stage`` is routing, decision, tools, reasoning, media, session or all.
    Calling this counts as the user's approval for that stage, within the
    plan's existing limits. It does not prompt or write the registry. Results
    of other stages are kept; the selected stage's old results are discarded
    and never reused. The API key is read from ``api_key_env`` if not given.

    Raises ValueError for an unknown stage, a stage the plan has no test calls
    for, or a missing API key.
    """
    if stage not in {"routing", "tools", "reasoning", "media", "decision", "session", "all"}:
        raise ValueError("Unknown check stage")
    if proposal.entry.get("client_type") == "decision" and stage not in {
        "routing",
        "decision",
        "media",
        "all",
    }:
        raise ValueError("Decision models support routing, decision, media and all checks")
    if stage == "decision" and proposal.entry.get("client_type") != "decision":
        raise ValueError("Decision stage requires a native decision model")
    # If the selected reasoning level is in the approved plan with the same
    # cap, the routing/media calls may use that cap. Running a stage must not
    # approve a changed cap; such edits need refresh_plan and a new review.
    level = proposal.entry.get("reasoning_level")
    planned_level = next((p for p in proposal.probes if p.name == f"level:{level}"), None)
    if planned_level and configured_reply_cap(proposal.entry) == (
        planned_level.token_estimate - planned_level.input_reservation
    ):
        refreshed = refresh_plan(proposal)
        proposal = replace(
            refreshed,
            # Level test calls keep the caps they were approved with.
            probes=tuple(
                old if old.name.startswith("level:") else new
                for old, new in zip(proposal.probes, refreshed.probes, strict=True)
            ),
        )
    probes = tuple(
        p
        for p in proposal.probes
        if stage == "all"
        or p.name == stage
        or stage == "decision"
        and (p.name == "routing" or p.name.startswith("decision:"))
        or stage == "reasoning"
        and p.name.startswith("level:")
        or stage == "media"
        and (
            p.name == "routing"
            or p.name.startswith("media:")
            or proposal.entry.get("client_type") == "decision"
            and p.name.startswith("decision:")
        )
    )
    if stage == "decision" and not any(p.name.startswith("decision:") for p in probes):
        raise ValueError("Decision stage requires a fresh typed decision plan")
    if stage == "media" and not any(p.name.startswith("media:") for p in probes):
        raise ValueError("Media stage requires explicit test_media_inputs")
    if stage == "reasoning" and not probes:
        raise ValueError("No reasoning levels configured; provide a reasoning_levels mapping")
    entry = _connect_pkg().configure_entry(proposal.entry)
    for probe in probes:
        entry["provenance"]["probes"].pop(probe.name, None)
    if api_key is None and entry.get("api_key_env"):
        api_key = os.environ.get(entry["api_key_env"])
        if not api_key:
            raise ValueError("The configured credential variable is unset or empty")
    selected = replace(
        proposal,
        entry=entry,
        probes=probes,
        session_checks=stage in {"session", "all"} and entry.get("client_type") != "decision",
    )
    return await run(selected, approved="all", api_key=api_key)


def diagnostic_prompt(
    stage: str,
    entry: dict,
    checks: dict,
    *,
    run_context: dict | None = None,
    api_key: str | None = None,
) -> str:
    """Return a text a user can copy to a person or agent to diagnose a failed stage.

    Contains instructions, the connection settings, the public test results
    and installation details (see ``installation_context``), plus allowed
    ``run_context`` keys. API keys are removed, and no raw request or reply
    bodies are included.
    """
    from aster.unifiedllm.connect._diagnostics import installation_context, scrub_report

    installation = installation_context()
    context = {
        key: entry[key]
        for key in (
            "model_name",
            "api_style",
            "client_type",
            "api_base",
            "endpoint",
            "api_key_env",
            "transport",
            "max_tokens",
            "store",
            "include",
            "cache_breakpoint",
            "reasoning_default",
        )
        if key in entry
    }
    # The endpoint may come from user input and contain credentials or a query;
    # normalising rejects those, and an invalid value is left out.
    endpoint_key = "endpoint" if "endpoint" in context else "api_base"
    if endpoint_key in context:
        try:
            context[endpoint_key] = normalize_endpoint(context[endpoint_key])
        except TypeError, ValueError:
            context[endpoint_key] = "[invalid endpoint omitted]"
    outcomes = {name: public_record(record) for name, record in checks.items()}
    text = (
        f"Diagnose and fix ASTER Connect stage {stage!r}. "
        "First read the aster-connect skill for permission and headless operation, then "
        "the model-configuration reference and companion docs located by the "
        "installation references below. "
        "Inspect the configuration, credential lookup, and actual request construction. "
        "Test the key with a connection check. Distinguish rejection, missing "
        "evidence, and unsupported features by reviewing the answer and settings sent. "
        "Use aster.unifiedllm.connect library functions or aster connect --stage to isolate the failure, "
        "then rerun the affected checks within configured limits. Never print or copy key "
        "values, reasoning text, opaque state, or raw error bodies. Preserve unrelated aliases "
        "and inspect layer precedence before editing the target file. Confirm permission for "
        "additional paid calls, model configuration or writes, and confirm the scope and "
        "remaining allowance before rerunning. "
        "Report the cause, fix, and evidence.\n"
        + json.dumps(
            {
                "connection": context,
                "checks": outcomes,
                "run_context": installation
                | {
                    key: value
                    for key, value in (run_context or {}).items()
                    if key
                    in {
                        "target_file",
                        "working_directory",
                        "alias",
                        "wire_model",
                        "registry_files",
                        "effective_alias_source",
                        "aster_version",
                        "transport_override",
                        "approved_budget_tokens",
                        "remaining_budget_tokens",
                        "output_tokens",
                        "reasoning_output_tokens",
                        "credential_source",
                        "credential_available",
                        "interface_timeout_seconds",
                        "reasoning_timeout_seconds",
                        "rerun_command",
                        "discovery_succeeded",
                        "proxy_variables_set",
                        "target_in_registry_chain",
                        "target_load_note",
                        "credential_note",
                    }
                },
            },
            indent=2,
        )
    )

    return scrub_report(text, api_key=api_key, api_key_env=entry.get("api_key_env"))


async def run_steps(
    proposal: ConnectPlan,
    *,
    approved: Literal["all", "minimal", "none"],
    api_key: str | None = None,
) -> AsyncGenerator[ProbeUpdate | ConnectResult]:
    """Send the approved test calls of ``proposal`` and yield progress and the result.

    ``approved`` is "all", "minimal" (only the routing call) or "none" (no
    calls; every test is recorded as not approved). Calls are not retried
    and there is no fallback to another provider. If the routing call fails,
    the remaining calls are skipped. An earlier result is reused when it is
    current and was made with exactly the same request.

    An HTTP 400 is recorded as a rejection, not as proof the feature is
    unsupported; authentication and temporary failures leave the feature
    untested. Errors record status codes, never server bodies or keys.

    Yields a ``ProbeUpdate`` before and after each call, and finally the
    ``ConnectResult`` to save. The library never prints. Consume the iterator
    fully, or close it with ``contextlib.aclosing`` when stopping early, so
    HTTP clients are closed. Raises ValueError if the API key is needed but
    its environment variable is unset.
    """
    if approved not in {"all", "minimal", "none"}:
        raise ValueError("approved must be all, minimal or none")
    if proposal.entry.get("client_type") == "decision":
        async for update in _run_decision_steps(proposal, approved=approved, api_key=api_key):
            yield update
        return
    entry = _connect_pkg().configure_entry(proposal.entry)
    provenance = entry["provenance"]
    records = provenance["probes"]
    spent = 0
    stopped = False
    key = api_key
    if approved != "none" and key is None and entry["api_key_env"]:
        key = os.environ.get(entry["api_key_env"])
        if not key:
            raise ValueError(f"Set {entry['api_key_env']} before probing, or approve none")
    pending = deque(proposal.probes)
    while pending:
        probe = pending.popleft()
        if entry.get("include") == [] and "include" in probe.body:
            probe = replace(probe, body={**probe.body, "include": []})
        previous = records.get(probe.name, {})
        if (
            verification_is_current(previous, entry, probe.name)
            and previous.get("outcome") == "accepted"
            and previous.get("request") == probe.body
            and previous.get("client") == "unifiedllm"
            and previous.get("settings_sent") is True
            and previous.get("structured_output_mode") == entry.get("structured_output_mode")
            and (
                probe.name != "routing"
                or not probe.uses_configured_cap
                and previous.get("baseline_kind") == "interface_acceptance"
                or probe.uses_configured_cap
                and text_baseline_passed(previous)
            )
        ):
            if probe.name == "routing" and entry.get("include"):
                provenance.setdefault("encrypted_reasoning", {})["outcome"] = "accepted"
            yield ProbeUpdate(
                probe.name, {**deepcopy(previous), "reason": "previous result reused"}
            )
            continue
        record: dict[str, Any] = {"outcome": "not_probed"}
        if "structured_output_mode" in entry:
            record["structured_output_mode"] = entry["structured_output_mode"]
        records[probe.name] = record
        if approved == "none" or approved == "minimal" and probe.name != "routing":
            record["reason"] = "not approved"
            yield ProbeUpdate(probe.name, deepcopy(record))
            continue
        if probe.name.startswith("media:"):
            from aster.media_policy import entry_input_interface, implemented_input_kinds

            if probe.name[6:] not in implemented_input_kinds(entry_input_interface(entry)):
                record["implementation_supported"] = False
            baseline = records.get("routing", {})
            if probe.skip_reason or not _connect_pkg().routing_allows_save(entry, entry):
                record["reason"] = (
                    probe.skip_reason or text_baseline_reason(baseline) + "; media not tested"
                )
                yield ProbeUpdate(probe.name, deepcopy(record))
                continue
        if stopped or spent + probe.token_estimate > proposal.budget_tokens:
            record["reason"] = "previous check failed" if stopped else "budget exhausted"
            yield ProbeUpdate(probe.name, deepcopy(record))
            continue
        if (
            not isinstance(probe.timeout_seconds, (int, float))
            or not 1 <= probe.timeout_seconds <= 120
        ):
            record["reason"] = "probe timeout must be between 1 and 120 seconds"
            yield ProbeUpdate(probe.name, deepcopy(record))
            continue
        if probe.body.get("stream") or any(
            probe.body.get(name, 1) != 1 for name in ("n", "best_of")
        ):
            record["reason"] = "probes require one non-streaming generation"
            yield ProbeUpdate(probe.name, deepcopy(record))
            continue
        style = entry["api_style"]
        caps = [
            probe.body[name]
            for name in ("max_tokens", "max_output_tokens", "max_completion_tokens")
            if name in probe.body
        ]
        required_cap = "max_output_tokens" if style == "responses" else "max_tokens"
        expected_cap = configured_reply_cap(
            entry, probe.name[6:] if probe.name.startswith("level:") else None
        )
        if probe.uses_configured_cap and probe.body.get(required_cap) != expected_cap:
            record["reason"] = "Configured reply cap changed after planning; make a new plan"
            yield ProbeUpdate(probe.name, deepcopy(record))
            continue
        if required_cap not in probe.body or any(
            not isinstance(cap, int)
            or isinstance(cap, bool)
            or cap < 1
            or cap > probe.token_estimate - probe.input_reservation
            for cap in caps
        ):
            record["reason"] = "declared output cap exceeds the approved probe cap"
            yield ProbeUpdate(probe.name, deepcopy(record))
            continue
        spent += probe.token_estimate
        yield ProbeUpdate(probe.name, {"outcome": "running"})
        stamp_verification(record, entry, probe.name, timeout_seconds=probe.timeout_seconds)
        started = time.monotonic()
        deadline = asyncio.timeout(probe.timeout_seconds)
        record["request_shape"] = {
            "api_style": style,
            "timeout_seconds": probe.timeout_seconds,
            "output_tokens": probe.body[required_cap],
            **{k: deepcopy(probe.body[k]) for k in ("store", "include") if k in probe.body},
        }
        try:
            async with deadline:
                response, settings_sent, transport = await _connect_pkg()._run_probe(
                    proposal.alias, entry, probe, key
                )
            usage = response.usage
            # Look for reasoning parts directly instead of using
            # response.reasoning, which joins only non-empty reasoning text.
            # Some providers return a signed reasoning part with empty text
            # (Claude Sonnet 5/Opus 5 via Azure or Bedrock), which would
            # otherwise look like no reasoning. _session.py does the same.
            reasoning_parts = [part for part in response.parts if part.kind == "reasoning"]
            # usage.reasoning_tokens alone does not count: in live tests
            # Kimi/Qwen reported reasoning tokens on endpoints that return no
            # reasoning content at all. Only a reasoning part in the reply
            # counts, with or without visible text.
            reasoning = bool(reasoning_parts)
            # Detect reasoning whose readable text was withheld ("encrypted").
            # Anthropic does this in two forms, both kept in part.native by
            # chat_parts.py: a redacted_thinking block (an opaque "data"
            # string, no text), and a signed "thinking" block with empty text
            # (seen live with Claude Sonnet 5/Opus 5 via Bedrock/Azure). With
            # no text, litellm cannot estimate reasoning tokens, so report
            # "withheld" rather than a misleading 0.
            reasoning_encrypted = False
            reasoning_encrypted_bytes = None

            def _encrypted_blob_size(data: str) -> int:
                # Decoded size of an encrypted reasoning string: a rough
                # indication of how much reasoning it holds, not a token
                # count (providers give no way to convert it).
                try:
                    return len(base64.b64decode(data, validate=False))
                except ValueError:  # binascii.Error is a ValueError subclass
                    return len(data)

            for part in reasoning_parts:
                if not isinstance(part.native, Mapping):
                    continue
                block = part.native.get("thinking_blocks")
                if isinstance(block, Mapping):
                    kind = block.get("type")
                    if kind == "redacted_thinking" and isinstance(block.get("data"), str):
                        reasoning_encrypted = True
                        data = block["data"]
                        reasoning_encrypted_bytes = (reasoning_encrypted_bytes or 0) + (
                            _encrypted_blob_size(data)
                        )
                    elif (
                        kind == "thinking"
                        and isinstance(block.get("signature"), str)
                        and not part.text
                    ):
                        # chat_parts.py moved the "thinking" text out of this
                        # dict into part.text, so check part.text for empty.
                        # A signature has a fixed length regardless of how
                        # much was reasoned, so no size is reported.
                        reasoning_encrypted = True
                    continue
                # OpenAI/Azure Chat Completions endpoints (chat_parts.py) keep
                # their reasoning item under "reasoning_items", with the same
                # encrypted_content field as the Responses form below.
                #
                # Such an item can have a visible summary (part.text) and
                # encrypted_content at the same time; the encrypted part is
                # state to send back, not proof the text was withheld. So only
                # mark it withheld when there is no visible text.
                block = part.native.get("reasoning_items")
                if isinstance(block, Mapping):
                    encrypted_content = block.get("encrypted_content")
                    if isinstance(encrypted_content, str) and encrypted_content and not part.text:
                        reasoning_encrypted = True
                        reasoning_encrypted_bytes = (reasoning_encrypted_bytes or 0) + (
                            _encrypted_blob_size(encrypted_content)
                        )
                    continue
                # Responses API endpoints (response_parts.py) keep the raw
                # output item directly in part.native, e.g. {"type":
                # "reasoning", "encrypted_content": "..."}. Same rule about
                # visible summaries as above.
                encrypted_content = part.native.get("encrypted_content")
                if isinstance(encrypted_content, str) and encrypted_content and not part.text:
                    reasoning_encrypted = True
                    reasoning_encrypted_bytes = (reasoning_encrypted_bytes or 0) + (
                        _encrypted_blob_size(encrypted_content)
                    )
            # litellm estimates reasoning tokens from text length only for
            # Anthropic/Bedrock; for other providers it reports nothing even
            # when reasoning text came back (seen live with Qwen and DeepSeek).
            # Record the length of that text instead; the text itself is never
            # stored.
            reasoning_text_chars = (
                sum(len(part.text) for part in reasoning_parts if part.text) or None
            )
            tool = any(call.name == "probe_tool" for call in response.tool_calls)
            tokens = usage.input_tokens + usage.output_tokens if usage else 0
        except Exception as exc:
            from aster.unifiedllm.connect._diagnostics import timeout_details

            status = getattr(exc, "_connect_http_status", getattr(exc, "status_code", None))
            record["error"] = type(exc).__name__
            record["elapsed_seconds"] = round(time.monotonic() - started, 3)
            if isinstance(status, int):
                record["status_code"] = status
                record["outcome"] = "rejected" if status in {400, 422} else "not_probed"
                if 200 <= status < 300:
                    record.update(
                        outcome="not_confirmed", reason="Reply not understood by the runtime"
                    )
                if status == 404:
                    from ._diagnostics import unavailable_for_account

                    if unavailable_for_account(exc):
                        record["unavailable_for_account"] = True
            record.update(timeout_details(exc, deadline_expired=deadline.expired()))
            if type(exc).__name__ == "ReasoningReplayError":
                record.update(
                    outcome="not_confirmed", reason="Reply not understood (ReasoningReplayError)"
                )
            if probe.name == "routing" and probe.uses_configured_cap:
                if entry.get("structured_output_mode") == "anthropic":
                    # Keep what was observed about the request and raw response
                    # (schema field used, settings sent, finish) even though the
                    # typed result failed validation or did not finish with stop.
                    record.update(public_record(getattr(exc, "_connect_evidence", {})))
                record.update(
                    baseline_kind=TYPED_TEXT_BASELINE,
                    typed_result_validated=False,
                    answer_correct=False,
                )
                if status is None or 200 <= status < 300:
                    record["outcome"] = "not_confirmed"
                record.setdefault("reason", "Text baseline did not return a validated integer")
            if probe.name.startswith("media:"):
                from ._media import exception_reason, explicitly_rejected

                record.update(getattr(exc, "_connect_evidence", {}))
                if record.get("timeout_kind"):
                    record["request_accepted"] = False
                record.update(typed_result_validated=False)
                record.setdefault("final_answer_observed", False)
                record["outcome"] = (
                    "rejected" if explicitly_rejected(exc, probe.name[6:]) else "inconclusive"
                )
                record["reason"] = (
                    "Provider explicitly rejected this media request"
                    if record["outcome"] == "rejected"
                    else exception_reason(record, probe.name[6:], exc)
                )
            if (
                probe.name == "routing"
                and not probe.uses_configured_cap
                and entry.get("include") == ["reasoning.encrypted_content"]
                and _include_rejected(exc)
                and isinstance(status, int)
            ):
                rejection = _disable_encrypted_reasoning(entry, status)
                yield ProbeUpdate("encrypted_reasoning", deepcopy(rejection))
                # Retry once without encrypted reasoning (the entry has changed);
                # the retry is charged as another capped request.
                pending.appendleft(probe)
                yield ProbeUpdate(probe.name, deepcopy(record))
                continue
            if (
                probe.name == "routing"
                and entry.get("cache_breakpoint", "auto") is not None
                and "explicit_cache" not in entry["provenance"]
                and _cache_options_rejected(exc)
                and isinstance(status, int)
            ):
                rejection = _disable_explicit_cache(entry, status)
                # Retry once without cache fields; the saved entry keeps explicit
                # caching off. The rejected attempt is not reported as a failure.
                yield ProbeUpdate("explicit_cache", deepcopy(rejection))
                pending.appendleft(probe)
                continue
            spent += max(0, record.get("reported_tokens", 0) - probe.token_estimate)
            stopped = probe.name == "routing" or status in {401, 403}
            yield ProbeUpdate(probe.name, deepcopy(record))
            continue
        record.update(
            outcome="accepted",
            elapsed_seconds=round(time.monotonic() - started, 3),
            client="unifiedllm",
            transport=transport,
            request=deepcopy(probe.body),
            reasoning_observed=reasoning,
            reasoning_encrypted=reasoning_encrypted,
            reasoning_encrypted_bytes=reasoning_encrypted_bytes,
            reasoning_text_chars=reasoning_text_chars,
            tool_observed=tool,
            reported_tokens=tokens,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            reasoning_tokens=usage.reasoning_tokens if usage else None,
            finish_reason=response.finish_reason,
            checked_at=datetime.now(UTC).isoformat(),
            configured_reply_tokens=configured_reply_cap(
                entry, probe.name[6:] if probe.name.startswith("level:") else None
            ),
            tested_reply_tokens=probe.body[required_cap],
            settings_sent=settings_sent,
        )
        if not settings_sent:
            record.update(
                outcome="not_confirmed",
                reason="Could not observe the actual request; the runtime used an uninstrumented HTTP client"
                if settings_sent is None
                else "Configured reply cap or settings missing from the actual request",
            )
        if probe.name == "routing":
            record.update(response.metadata.get("connect_evidence", {}))
            if probe.uses_configured_cap:
                record.update(
                    baseline_kind=TYPED_TEXT_BASELINE,
                    typed_result_validated=type(response.parsed) is int,
                    answer_correct=type(response.parsed) is int and response.parsed == 323,
                    final_answer_observed=bool((response.content or "").strip()),
                )
                record["reason"] = text_baseline_reason(record)
                if not text_baseline_passed(record):
                    record["outcome"] = "not_confirmed"
                    stopped = True
            else:
                record["baseline_kind"] = "interface_acceptance"
        if probe.name.startswith("media:"):
            from ._media import reply_failure_reason

            record.update(response.metadata.get("connect_evidence", {}))
            record.update(
                typed_result_validated=type(response.parsed) is bool,
                final_answer_observed=bool((response.content or "").strip())
                and record.get("final_answer_observed", True),
            )
            if type(response.parsed) is bool:
                record["access_reported"] = response.parsed
            complete = (
                record["typed_result_validated"]
                and settings_sent is True
                and record["finish_reason"] == "stop"
                and record["final_answer_observed"]
                and record.get("request_accepted") is True
                and record.get("attachment_observed") is True
                and record.get("output_settings_observed") is True
            )
            if complete:
                record["outcome"] = "passed" if record["access_reported"] else "unavailable"
                record["reason"] = (
                    "Model reported access to this input"
                    if record["access_reported"]
                    else "Model cannot access this input"
                )
            else:
                record["outcome"] = "inconclusive"
                record["reason"] = reply_failure_reason(probe.name[6:], record)
        if probe.name.startswith("level:"):
            # Check only the final answer; reasoning and reply text are not
            # stored. A correct answer does not prove the setting was applied,
            # and a wrong one does not fail the check.
            record["answer_correct"] = (
                re.sub(r"[\s,]+", "", response.content or "").upper() == "BGDACEFH"
            )
            record["settings_sent"] = settings_sent
            if settings_sent is False:
                record["outcome"] = "not_confirmed"
                record["reason"] = (
                    "The client did not send the requested settings; check parameter filtering"
                )
        spent += max(0, tokens - probe.token_estimate)
        yield ProbeUpdate(probe.name, deepcopy(record))
        if probe.name == "routing" and entry.get("include"):
            provenance.setdefault("encrypted_reasoning", {})["outcome"] = "accepted"
    provenance["requests_accepted"] = [
        name for name, item in records.items() if item["outcome"] == "accepted"
    ]
    provenance["reasoning_observed"] = [
        name for name, item in records.items() if item.get("reasoning_observed")
    ]
    provenance["tokens_charged_to_budget"] = spent
    if proposal.session_checks:
        from aster.unifiedllm.connect._session import session_steps

        checks = {}
        provenance["session_checks"] = checks
        if approved != "all" or stopped:
            checks["session"] = {
                "outcome": "not_probed",
                "reason": "not approved or earlier check failed",
            }
            yield ProbeUpdate("session", deepcopy(checks["session"]))
        else:
            async with aclosing(
                session_steps(
                    proposal.alias,
                    entry,
                    api_key=key,
                    budget_tokens=max(0, proposal.budget_tokens - spent),
                )
            ) as steps:
                async for update in steps:
                    if update.outcome["outcome"] != "running":
                        checks[update.name] = update.outcome
                    if update.outcome.get("include_rejected"):
                        rejection = _disable_encrypted_reasoning(
                            entry, update.outcome["status_code"]
                        )
                        yield ProbeUpdate("encrypted_reasoning", deepcopy(rejection))
                    yield update
            provenance["tokens_charged_to_budget"] += checks.get("session", {}).get(
                "tokens_charged_to_budget", 0
            )
    provenance["warnings"] = entry_warnings(entry)
    yield ConnectResult(proposal.alias, invalidate_verification(entry))


async def _run_decision_steps(
    proposal: ConnectPlan, *, approved: Literal["all", "minimal", "none"], api_key: str | None
) -> AsyncIterator[ProbeUpdate | ConnectResult]:
    """``run_steps`` for decision entries: send each approved decision test call once.

    All calls share the plan's token budget and are not retried. Only an
    earlier accepted routing result may be reused; the typed decision and
    image tests always run again. Later calls are skipped after an
    authentication failure, if routing was not accepted, or (for the image
    test) if a typed decision test did not answer correctly.
    """
    from ._diagnostics import timeout_details, unavailable_for_account

    entry = _connect_pkg().configure_entry(proposal.entry)
    records = entry["provenance"]["probes"]
    charged = 0
    accepted = []
    baseline_ok = False
    auth_failed = False
    for probe in proposal.probes:
        previous = records.get(probe.name, {})
        # Only an accepted routing result is reused; answer and media tests rerun.
        if (
            probe.name == "routing"
            and verification_is_current(previous, entry, probe.name)
            and previous.get("outcome") == "accepted"
            and previous.get("request") == probe.body
            and previous.get("client") == "decision"
        ):
            accepted.append(probe.name)
            baseline_ok = True
            yield ProbeUpdate(
                probe.name, {**deepcopy(previous), "reason": "previous result reused"}
            )
            continue
        record: dict[str, Any] = {"outcome": "not_probed"}
        records[probe.name] = record
        reason = None
        if approved == "none" or approved == "minimal" and probe.name != "routing":
            reason = "not approved"
        elif probe.skip_reason:
            reason = probe.skip_reason
        elif auth_failed:
            # Do not send a rejected key again in the same run.
            reason = "Authentication failed; later checks not sent"
        elif charged + probe.token_estimate > proposal.budget_tokens:
            reason = "budget exhausted"
        elif probe.name != "routing" and not baseline_ok:
            reason = "Decision baseline not accepted; fresh checks not tested"
        elif probe.name == "media:image" and any(
            records.get(name, {}).get("answer_correct") is not True
            for name in ("decision:typed", "decision:positive", "decision:negative")
        ):
            reason = "Typed decision baseline did not pass; image not tested"
        if reason:
            record["reason"] = reason
            yield ProbeUpdate(probe.name, deepcopy(record))
            continue
        key = api_key
        if key is None and entry.get("api_key_env"):
            key = os.environ.get(entry["api_key_env"])
            if not key:
                raise ValueError(f"Set {entry['api_key_env']} before probing, or approve none")
        yield ProbeUpdate(probe.name, {"outcome": "running"})
        charged += probe.token_estimate
        stamp_verification(record, entry, probe.name, timeout_seconds=probe.timeout_seconds)
        started = time.monotonic()
        deadline = asyncio.timeout(probe.timeout_seconds)
        record["request_shape"] = {
            "api_style": entry["api_style"],
            "timeout_seconds": probe.timeout_seconds,
            "question_count": len(probe.body["questions"]),
            "image_transport": "openai_input_image"
            if entry["api_style"] == "openai"
            else entry["decision_image_transport"],
        }
        try:
            async with deadline:
                response, status, facts = await _run_decision_probe(
                    proposal.alias, entry, probe, key
                )
            record.update(facts)
            usage = response.usage
            reported = 0
            for field in ("input_tokens", "output_tokens"):
                value = usage.get(field)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    record[field] = value
                    reported += value
            record.update(
                request_accepted=True,
                client="decision",
                transport="httpx",
                resolved_model=response.model,
                reported_tokens=reported,
                status_code=status,
                checked_at=datetime.now(UTC).isoformat(),
            )
            charged += max(0, reported - probe.token_estimate)
            record["tokens_charged_to_budget"] = max(probe.token_estimate, reported)
            if probe.name == "routing":
                record.update(outcome="accepted", request=deepcopy(probe.body))
                baseline_ok = True
            elif probe.name.startswith("decision:"):
                record["outcome"] = "accepted" if facts["answer_correct"] else "not_confirmed"
                if not facts["answer_correct"]:
                    record["reason"] = "Native typed response accepted but fixture answer incorrect"
            else:
                passed = (
                    facts["attachment_observed"]
                    and facts["access_reported"]
                    and facts["answer_correct"]
                )
                record["outcome"] = "passed" if passed else "not_confirmed"
                if not passed:
                    record["reason"] = (
                        "Image access, known color accuracy and actual wire attachment must all be confirmed"
                    )
            if record["request_accepted"]:
                accepted.append(probe.name)
        except Exception as exc:
            status = getattr(exc, "_connect_http_status", None)
            usage = getattr(exc, "_connect_usage", {})
            reported = sum(usage.values())
            record.update(usage)
            record.update(getattr(exc, "_connect_wire", {}))
            record["reported_tokens"] = reported
            charged += max(0, reported - probe.token_estimate)
            record.update(
                error=type(exc).__name__,
                outcome="not_probed",
                tokens_charged_to_budget=max(probe.token_estimate, reported),
            )
            if isinstance(status, int):
                record["status_code"] = status
                record["outcome"] = "rejected" if status in {400, 422} else "not_probed"
                auth_failed = auth_failed or status in {401, 403}
                if status == 404 and unavailable_for_account(exc):
                    record["unavailable_for_account"] = True
                if 200 <= status < 300:
                    record.update(
                        outcome="not_confirmed",
                        request_accepted=True,
                        reason="Reply not understood by the decision client",
                        typed_result_validated=False,
                    )
            record.update(timeout_details(exc, deadline_expired=deadline.expired()))
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        yield ProbeUpdate(probe.name, deepcopy(record))
    entry["provenance"].update(
        requests_accepted=accepted, tokens_charged_to_budget=charged, warnings=entry_warnings(entry)
    )
    yield ConnectResult(proposal.alias, invalidate_verification(entry))


async def check_interfaces(
    alias: str,
    model: str,
    api_base: str,
    api_key_env: str,
    *,
    budget_tokens: int = DEFAULT_CHECK_BUDGET,
    output_tokens: int = DISCOVERY_OUTPUT_TOKENS,
    api_key: str | None = None,
    styles: tuple[str, ...] = ("chat", "responses", "anthropic"),
    endpoints: Mapping[str, str] | None = None,
    allow_cross_origin_credentials: bool = False,
    timeout_seconds: float = INTERFACE_DISCOVERY_TIMEOUT,
    reasoning_template: str | None = None,
    reasoning_level: str = "medium",
    reasoning_output_tokens: int = DEFAULT_REASONING_OUTPUT_TOKENS,
) -> AsyncIterator[ProbeUpdate | InterfaceResult]:
    """Send one routing test call per API style in ``styles`` to see which ones work.

    These are paid calls: the frontend warns the user before calling this.
    All styles share one token budget and nothing is retried. Yields a
    ``ProbeUpdate`` per progress event (named after the style) and finally an
    ``InterfaceResult``; close the iterator when cancelling. A timeout,
    authentication error or rejection is recorded as such, never as "not
    supported". A failure on one style does not stop the others, since styles
    authenticate differently. The chosen style's entry can be passed to
    ``plan(existing_entry=...)`` to reuse its routing result.

    ``reasoning_template``, if given, also sends one reasoning test call per
    style (the same puzzle ``plan`` uses for its level checks), with settings
    built for each style by ``reasoning_settings``. Then
    ``InterfaceResult.reasoning_observed`` and ``recommended_style`` show
    which styles actually return reasoning for this model, not only which
    accept a call. An endpoint may accept every style while only one returns
    reasoning; for example, some NVIDIA Inference Hub models return
    ``reasoning_content`` on Chat without extra parameters, but on Responses
    only when ``reasoning.summary`` is requested. Only the "effort" template
    works for chat and responses alike; an anthropic-only comparison needs a
    matching template (adaptive, budget or thinking). Templates are ignored
    for decision styles.

    ``endpoints`` maps a style to its own endpoint instead of ``api_base``.
    Decision endpoints are full URLs and are never derived from a chat URL.
    When several styles are compared, every decision style needs an entry in
    ``endpoints``; a single decision style may use ``api_base``. All
    endpoints are validated before any request. If an API key is given or
    ``api_key_env`` is set, an endpoint on a different origin (scheme, host
    or port) than ``api_base`` requires ``allow_cross_origin_credentials=True``
    (``--share-interface-key`` in the CLI), so keys are never sent to another
    origin by default. Calls without a key, and different paths on the same
    origin, are always allowed.

    Raises ValueError for invalid styles, timeouts or endpoints.
    """
    if (
        not styles
        or any(style not in _PATHS for style in styles)
        or not 1 <= timeout_seconds <= 120
    ):
        raise ValueError("Choose supported interfaces and a timeout between 1 and 120 seconds")
    api_base = normalize_endpoint(api_base)
    if endpoints is not None and not isinstance(endpoints, Mapping):
        raise ValueError("endpoints must map API styles to endpoint URLs")
    selected_endpoints = {}
    for style, endpoint in (endpoints or {}).items():
        if style not in _PATHS or not isinstance(endpoint, str):
            raise ValueError("endpoints must map supported API styles to endpoint URLs")
        selected_endpoints[style] = normalize_endpoint(endpoint)
    unique_styles = tuple(dict.fromkeys(styles))
    if len(unique_styles) > 1:
        for style in unique_styles:
            if style in DECISION_API_STYLES and style not in selected_endpoints:
                raise ValueError(
                    f"Mixed interfaces require an explicit endpoints entry for {style}"
                )

    def origin(endpoint: str) -> tuple[str, str | None, int | None]:
        parsed = urlsplit(endpoint)
        scheme = parsed.scheme.lower()
        port = parsed.port if parsed.port is not None else {"https": 443, "http": 80}.get(scheme)
        return (scheme, parsed.hostname, port)

    if (api_key or api_key_env) and not allow_cross_origin_credentials:
        source_origin = origin(api_base)
        for style in unique_styles:
            if origin(selected_endpoints.get(style, api_base)) != source_origin:
                raise ValueError(
                    "Cross-origin interface credentials require "
                    "allow_cross_origin_credentials=True (--share-interface-key in the CLI)"
                )
    results = {}
    spent = 0
    proposals = {}
    for style in unique_styles:
        style_reasoning_levels = (
            {reasoning_level: reasoning_settings(reasoning_template, style, reasoning_level)}
            if reasoning_template and style not in DECISION_API_STYLES
            else None
        )
        proposal = plan(
            alias,
            model,
            style,
            selected_endpoints.get(style, api_base),
            api_key_env,
            budget_tokens=budget_tokens,
            output_tokens=output_tokens,
            reasoning_levels=style_reasoning_levels,
            reasoning_output_tokens=reasoning_output_tokens,
            decision_checks=False,
        )
        if style in DECISION_API_STYLES:
            # Decision requests have no reply token field to cap.
            probes: tuple[Probe, ...] = (
                replace(proposal.probes[0], timeout_seconds=timeout_seconds),
            )
        else:
            routing = replace(
                proposal.probes[0],
                timeout_seconds=timeout_seconds,
                body={
                    **proposal.probes[0].body,
                    "max_output_tokens" if style == "responses" else "max_tokens": output_tokens,
                },
                token_estimate=output_tokens + 512,
                uses_configured_cap=False,
            )
            level_probes = tuple(
                replace(
                    p,
                    # Reasoning takes longer than a plain reply; a short
                    # timeout would hide reasoning on slower models.
                    timeout_seconds=max(timeout_seconds, REASONING_DISCOVERY_TIMEOUT),
                    body={
                        **p.body,
                        "max_output_tokens" if style == "responses" else "max_tokens": (
                            reasoning_output_tokens
                        ),
                    },
                    token_estimate=reasoning_output_tokens + 512,
                    uses_configured_cap=False,
                )
                for p in proposal.probes
                if p.name.startswith("level:")
            )
            probes = (routing, *level_probes)
        proposal.entry["provenance"]["interface_endpoint"] = {
            "api_style": style,
            "endpoint": proposal.entry.get("endpoint", proposal.entry.get("api_base")),
            "source": "endpoints" if style in selected_endpoints else "api_base",
        }
        proposals[style] = replace(proposal, probes=probes)
    for style, proposal in proposals.items():
        proposal = replace(proposal, budget_tokens=max(0, budget_tokens - spent))
        async with aclosing(
            _connect_pkg().run_steps(proposal, approved="all", api_key=api_key)
        ) as steps:
            async for event in steps:
                if isinstance(event, ConnectResult):
                    results[style] = event
                    spent += event.entry["provenance"]["tokens_charged_to_budget"]
                else:
                    yield ProbeUpdate(style, event.outcome)
    yield InterfaceResult(results, spent)
