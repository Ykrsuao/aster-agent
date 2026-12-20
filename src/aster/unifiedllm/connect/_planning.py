# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Entry configuration, metadata resolution, verdicts, and probe planning."""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from aster.unifiedllm.limits import REPLY_CAP_KEYS

from ._advertised_media import advertised_media_suggestions, media_metadata
from ._context_limits import apply_context_window, bound_context_window, scoped_endpoint_limits
from ._discovery import normalize_endpoint, validate_models_url
from ._records import check_status
from ._server_details import token_limit
from ._types import (
    _PATHS,
    _RESERVED,
    CATALOGUE_URL,
    DECISION_API_STYLES,
    DEFAULT_CHECK_BUDGET,
    DEFAULT_REASONING_OUTPUT_TOKENS,
    DISCOVERY_OUTPUT_TOKENS,
    REASONING_CHECK_PROMPT,
    STRUCTURED_OUTPUT_UNSET,
    ConnectPlan,
    Probe,
    _validate_structured_output,
)
from ._verification import (
    effective_route_scope,
    invalidate_verification,
)


def _connect_pkg() -> Any:
    return sys.modules[__package__ or "aster.unifiedllm.connect"]


@dataclass(frozen=True)
class Verdict:
    """Test results of a model entry grouped by verdict (see ``verdict``).

    Tests the user did not approve are "skipped"; tests that ran but did not
    show the expected result "need attention". ``unobserved_levels`` lists
    reasoning levels whose test call returned no reasoning. A level that turns
    reasoning off but still reasoned also needs attention.
    """

    passed: tuple[str, ...]
    needs_attention: tuple[str, ...]
    skipped: tuple[str, ...]
    unobserved_levels: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True if at least one test passed and none was skipped or needs attention."""
        return bool(self.passed) and not self.needs_attention and not self.skipped


def verdict(entry: dict) -> Verdict:
    """Group the test results stored in ``entry`` by verdict.

    Uses only the stored records (``check_status``); makes no requests and
    assumes nothing about tests that did not run.
    """
    provenance = entry.get("provenance", {})
    missing = tuple(unobserved_reasoning_levels(entry))
    # A level that turns reasoning off but still reasoned needs attention too.
    flagged = {*missing, *ignored_off_reasoning_levels(entry)}
    groups = {"passed": [], "attention": [], "skipped": []}
    for name, record in {
        **provenance.get("probes", {}),
        **provenance.get("session_checks", {}),
    }.items():
        status = check_status(
            name,
            record,
            entry=entry,
            missing_reasoning=name.startswith("level:") and name[6:] in flagged,
        )
        groups[status].append(name)
    return Verdict(
        tuple(groups["passed"]), tuple(groups["attention"]), tuple(groups["skipped"]), missing
    )



def reasoning_settings(template: str, style: str, level: str, *, budget: int = 4096) -> dict:
    """Return the request settings for reasoning ``level`` in a given ``template``.

    ``template`` names a known way providers control reasoning: ``effort``
    (``reasoning_effort``, or ``reasoning.effort`` for the Responses API),
    ``adaptive`` (Anthropic adaptive thinking with an effort), ``budget``
    (thinking with a token budget of ``budget``), ``toggle``
    (``chat_template_kwargs.enable_thinking``) or ``thinking`` (on/off).
    Levels "none", "off" and "disabled" turn reasoning off. The result is a
    setting to test, not a claim that the model supports it. Raises
    ValueError for an unknown template.

    For the Responses API, ``reasoning.summary`` is always requested with the
    effort. Some endpoints (seen with OpenAI, Azure and DeepSeek) return a
    summary anyway, but others (seen with Kimi and Qwen on the NVIDIA
    Inference Hub) leave out the whole reasoning item unless a summary is
    requested, even though they still report reasoning tokens. Requesting it
    is harmless where it is the default and needed to see reasoning at all
    elsewhere.
    """
    if template == "effort":
        return (
            {"reasoning": {"effort": level, "summary": "auto"}}
            if style == "responses"
            else {"reasoning_effort": level}
        )
    enabled = level not in {"none", "off", "disabled"}
    if template == "adaptive":
        return (
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": level}}
            if enabled
            else {"thinking": {"type": "disabled"}}
        )
    if template == "budget":
        return (
            {"thinking": {"type": "enabled", "budget_tokens": budget}, "max_tokens": budget + 1024}
            if enabled
            else {"thinking": {"type": "disabled"}}
        )
    if template == "toggle":
        return {"chat_template_kwargs": {"enable_thinking": enabled}}
    if template == "thinking":
        return {"thinking": {"type": "enabled" if enabled else "disabled"}}
    raise ValueError(f"Unknown reasoning template: {template}")


def reasoning_disabled(params: Mapping[str, Any]) -> bool:
    """Return True when a reasoning level's request settings ask the model not to reason.

    Recognises ``thinking.type: disabled``, ``enable_thinking: false`` in
    ``chat_template_kwargs``, and an effort of ``none`` or ``off``.
    """
    thinking = params.get("thinking")
    template = params.get("chat_template_kwargs")
    reasoning = params.get("reasoning")
    efforts = (
        params.get("reasoning_effort"),
        reasoning.get("effort") if isinstance(reasoning, dict) else None,
    )
    return (
        (isinstance(thinking, dict) and thinking.get("type") == "disabled")
        or (isinstance(template, dict) and template.get("enable_thinking") is False)
        or any(isinstance(e, str) and e.strip().lower() in {"none", "off"} for e in efforts)
    )


def ignored_off_reasoning_levels(entry: dict) -> list[str]:
    """Return the levels that turn reasoning off but whose test reply still reasoned.

    Such a level did not do what it asks for, so its check needs attention
    and the level is never counted as verified; the stored test results are
    not changed.
    """
    records = entry.get("provenance", {}).get("probes", {})
    return [
        label
        for label, params in entry.get("reasoning_levels", {}).items()
        if isinstance(params, Mapping)
        and reasoning_disabled(params)
        and records.get(f"level:{label}", {}).get("outcome") == "accepted"
        and records.get(f"level:{label}", {}).get("reasoning_observed") is True
    ]


def unobserved_reasoning_levels(entry: dict) -> list[str]:
    """Return the reasoning levels that should reason but returned no reasoning.

    A level is listed if its test call was accepted, no reasoning was seen in
    the reply, and its settings turn reasoning on. Whether reasoning is "on"
    is read from the settings (as produced by ``reasoning_settings``), not
    from the level's name or the provider; custom settings with unknown
    meaning are not listed. Seeing no reasoning does not prove reasoning was
    off. Frontends use this to show one warning; the stored test results are
    not changed.
    """
    missing = []
    records = entry.get("provenance", {}).get("probes", {})
    for label, params in entry.get("reasoning_levels", {}).items():
        record = records.get(f"level:{label}", {})
        if record.get("outcome") != "accepted" or record.get("reasoning_observed"):
            continue
        reasoning = params.get("reasoning")
        thinking = params.get("thinking")
        template = params.get("chat_template_kwargs")
        efforts = (
            params.get("reasoning_effort"),
            reasoning.get("effort") if isinstance(reasoning, dict) else None,
        )
        enabled = any(
            isinstance(effort, str)
            and effort.strip().lower() not in {"", "none", "off", "disabled"}
            for effort in efforts
        )
        enabled |= isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive")
        enabled |= isinstance(template, dict) and template.get("enable_thinking") is True
        if enabled:
            missing.append(label)
    return missing


def configure_entry(
    entry: dict,
    *,
    reply_tokens: int | None = None,
    cache_enabled: bool | None = None,
    structured_output_mode=STRUCTURED_OUTPUT_UNSET,
) -> dict:
    """Validate ``entry`` and return a copy with Connect's defaults filled in.

    Does no I/O. Raises ValueError for invalid or conflicting settings,
    including literal credentials anywhere in the entry (use ``api_key_env``).

    - ``max_tokens`` is the reply cap sent on every request. ``reply_tokens``
      sets it; otherwise the saved value is kept, or a default is chosen (at
      most 32768 and at most half the context window). Limits published by
      the endpoint or catalogue are recorded in ``provenance`` and only bound
      the cap; they are never used as the cap themselves.
    - For the Responses API with ``store: false``, encrypted reasoning is
      requested (``include: ["reasoning.encrypted_content"]``) so reasoning can
      be sent back on later turns; ``include: []`` explicitly opts out.
    - ``structured_output_mode`` applies only to Completion clients. Not
      passing it keeps the saved value, None clears it, "auto" keeps the
      older way of requesting JSON output, and only "anthropic" uses
      Anthropic's ``output_config.format``.
    - ``cache_enabled=False`` turns off explicit prompt-cache options and
      markers (the provider's automatic caching is unaffected); True selects
      the runtime's automatic policy; None keeps the entry's setting.

    Also records the active reasoning settings and warnings in
    ``provenance`` and recomputes which test results are still current.
    Decision entries are only validated, since they have no reply cap,
    reasoning or cache settings.
    """

    def reject_credentials(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if isinstance(key, str) and key.lower().replace("-", "_") in {
                    "api_key",
                    "apikey",
                    "x_api_key",
                    "authorization",
                    "proxy_authorization",
                    "access_token",
                    "client_secret",
                    "password",
                }:
                    raise ValueError(
                        "Use api_key_env, never literal credentials in model configuration"
                    )
                reject_credentials(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                reject_credentials(child)

    if cache_enabled is not None and not isinstance(cache_enabled, bool):
        raise ValueError("cache_enabled must be a boolean or None")
    _validate_structured_output(entry, structured_output_mode)
    reject_credentials(entry)
    if "provider_params" in entry or "provider_credentials" in entry:
        from aster.unifiedllm.provider_settings import validate_provider_settings

        validate_provider_settings(entry)
    from aster.unifiedllm.media_inputs import validate_media_inputs

    result = deepcopy(entry)
    effective_mode = (
        entry.get("structured_output_mode")
        if structured_output_mode is STRUCTURED_OUTPUT_UNSET
        else structured_output_mode
    )
    provenance = result.get("provenance") or {}
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be a mapping")
    snapshot = provenance.get("structured_output_profile")
    if (
        "structured_output_mode" in entry
        or structured_output_mode is not STRUCTURED_OUTPUT_UNSET
        or snapshot is not None
    ):
        result.setdefault("provenance", {})["structured_output_profile"] = (
            {**deepcopy(snapshot), "mode": effective_mode}
            if isinstance(snapshot, dict) and snapshot.get("mode") == effective_mode
            else {"mode": effective_mode}
        )
    if structured_output_mode is not STRUCTURED_OUTPUT_UNSET:
        result["structured_output_mode"] = structured_output_mode
    from aster.media_policy import entry_input_interface, validate_implemented_media_inputs

    interface = entry_input_interface(result)
    result["media_inputs"] = list(
        validate_implemented_media_inputs(result.get("media_inputs"), interface)
        if interface in {"anthropic", "responses"}
        else validate_media_inputs(result.get("media_inputs"))
    )
    for patch in (result.get("reasoning_levels") or {}).values():
        if "media_inputs" in patch or "media_inputs" in (patch.get("extra_body") or {}):
            raise ValueError("media_inputs belongs on the connection, not a reasoning level")
    result.setdefault("transport", "direct")
    if result.get("client_type") == "decision":
        if cache_enabled is not None:
            raise ValueError("Decision models do not configure chat caching")
        from aster.decisions.media import decision_media_inputs

        result["media_inputs"] = list(decision_media_inputs(result["media_inputs"]))
        result.setdefault("decision_image_transport", "json")
        result.setdefault("typesafe_danger_zone_images", False)
        image_transport = result["decision_image_transport"]
        optin = result["typesafe_danger_zone_images"]
        if image_transport not in {"json", "typesafe_multipart"}:
            raise ValueError("decision_image_transport must be json or typesafe_multipart")
        if not isinstance(optin, bool):
            raise ValueError("typesafe_danger_zone_images must be an explicit boolean")
        if image_transport == "typesafe_multipart" and result.get("api_style") != "systemone":
            raise ValueError("typesafe_multipart requires api_style=systemone")
        if optin and image_transport != "typesafe_multipart":
            raise ValueError("typesafe_danger_zone_images requires typesafe_multipart transport")
        if result.get("api_style") not in DECISION_API_STYLES:
            raise ValueError("Decision entries require api_style: systemone or openai")
        if not isinstance(result.get("endpoint"), str) or not result["endpoint"].strip():
            raise ValueError("Decision entries require a complete endpoint URL")
        if reply_tokens is not None:
            raise ValueError("Decision models do not use reply-token budgets")
        forbidden = {
            "max_tokens",
            "max_output_tokens",
            "reasoning_levels",
            "reasoning_default",
            "reasoning_level",
            "store",
            "include",
            "cache_breakpoint",
        }
        present = sorted(forbidden & result.keys())
        if present:
            raise ValueError(
                "Decision entries cannot configure chat-only fields: " + ", ".join(present)
            )
        provenance = result.setdefault("provenance", {})
        if not isinstance(provenance, dict):
            raise ValueError("provenance must be a mapping")
        provenance.setdefault("probes", {})
        provenance.setdefault(
            "not_probed",
            ["context_window", "reasoning", "tools", "sessions", "reply_limit"],
        )
        return invalidate_verification(result)
    provenance = result.setdefault("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be a mapping")
    if cache_enabled is False:

        def reject_cache_options(value):
            if isinstance(value, dict):
                if {
                    "prompt_cache_options",
                    "prompt_cache_breakpoint",
                    "cache_control",
                    "aster_cache_boundary",
                } & value.keys():
                    raise ValueError(
                        "cache_enabled=False conflicts with explicit cache options/markers; "
                        "remove them from the profile settings first"
                    )
                for child in value.values():
                    reject_cache_options(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    reject_cache_options(child)

        # Raise instead of silently removing the user's own settings.
        reject_cache_options({k: v for k, v in result.items() if k != "provenance"})
    if cache_enabled is not None:
        cache_breakpoint = "auto" if cache_enabled else None
        result["cache_breakpoint"] = cache_breakpoint
    from aster.unifiedllm.reasoning import ReasoningConfig

    declaration = ReasoningConfig(
        levels=result.get("reasoning_levels"), default=result.get("reasoning_default")
    )
    if result.get("reasoning_level") is not None:
        declaration.settings(result["reasoning_level"])
    extra = result.get("extra_body") or {}
    if not isinstance(extra, dict):
        raise ValueError("extra_body must be a mapping")
    responses = result.get("api_style") == "responses" or result.get("client_type") == "responses"
    managed = {"max_tokens", "max_output_tokens", "max_completion_tokens", "media_inputs"}
    if responses:
        managed |= {"include", "store"}
    if managed & extra.keys():
        raise ValueError(
            "Reply limits and Responses retention settings belong on the entry, not in extra_body"
        )
    if "max_completion_tokens" in result:
        raise ValueError("Use max_tokens for the saved reply limit, not max_completion_tokens")
    provenance = result.setdefault("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be a mapping")
    window = result.get("context_window")
    if window is not None:
        model = result.get("model_name", "").split("/", 1)[-1]
        endpoint_limits = scoped_endpoint_limits(result)
        context_evidence = bound_context_window(window, model=model, endpoint_model=endpoint_limits)
        result["context_window"] = context_evidence["effective"]
        previous = provenance.get("context_window") or {}
        if previous and provenance.get("endpoint_limits") and not endpoint_limits:
            # The endpoint changed, so the stored endpoint limit no longer
            # applies: keep the value declared now, not the old limit or an
            # older, larger declaration.
            provenance["context_window"] = context_evidence
            previous = context_evidence
        if previous.get("effective", window) != window:
            previous = {
                **previous,
                "declared": window,
                "value": window,
                "effective_source": context_evidence["effective_source"],
            }
        if previous or endpoint_limits.get("id") == model:
            # Reconfiguring or importing may lower the effective value, but
            # must not bring back an older, larger declaration after the user
            # deliberately changed the value.
            provenance["context_window"] = {
                **context_evidence,
                "source": provenance.get("limit_sources", {}).get("context_length", "entry"),
                **previous,
                "effective": context_evidence["effective"],
            }
            if context_evidence["effective"] < window:
                provenance["context_window"]["effective_source"] = context_evidence[
                    "effective_source"
                ]
    ceiling = result.pop("max_output_tokens", None)
    limits = provenance.setdefault("catalogue_limits", {})
    if not isinstance(limits, dict):
        raise ValueError("catalogue_limits must be a mapping")
    if isinstance(ceiling, int) and not isinstance(ceiling, bool) and ceiling > 0:
        limits["max_completion_tokens"] = ceiling
    supplied_ceiling = ceiling
    ceiling = limits.get("max_completion_tokens")
    if (
        supplied_ceiling is None
        and str(provenance.get("limit_sources", {}).get("max_completion_tokens", "")).startswith(
            "endpoint"
        )
        and not scoped_endpoint_limits(result)
    ):
        # An output limit read from a different endpoint no longer applies.
        # A limit passed in this call (initial planning) still does.
        ceiling = None
    known_limits = [
        v
        for v in (ceiling, result.get("context_window"))
        if isinstance(v, int) and not isinstance(v, bool) and v > 0
    ]
    bound = min(known_limits) if known_limits else None
    cap = reply_tokens if reply_tokens is not None else result.get("max_tokens")
    source = "user" if reply_tokens is not None else "entry"
    if cap is None:
        window = result.get("context_window")
        default_bound = (
            min(bound, max(1, window // 2)) if isinstance(window, int) and bound else bound
        )
        cap = min(32768, default_bound) if default_bound else 32768
        source = "connect_default"
    if not isinstance(cap, int) or isinstance(cap, bool) or cap <= 0:
        raise ValueError("Reply limit max_tokens must be a positive integer")
    window = result.get("context_window")
    if (
        reply_tokens is None
        and provenance.get("reply_limit", {}).get("source")
        in {"connect_default", "catalogue_recommendation"}
        and isinstance(window, int)
        and cap >= window
    ):
        cap = min(cap, max(1, window // 2))
        provenance["reply_limit"]["value"] = cap
    if isinstance(window, int) and cap >= window:
        raise ValueError(
            "Reply limit leaves no room for input; set max_tokens below context_window"
        )
    if (
        bound is not None
        and cap > bound
        and reply_tokens is None
        and provenance.get("reply_limit", {}).get("source")
        in {"connect_default", "catalogue_recommendation"}
    ):
        cap = bound
        provenance["reply_limit"]["value"] = cap
    if bound is not None and cap > bound:
        raise ValueError(f"Reply limit {cap} exceeds the configured model limit {bound}")
    result["max_tokens"] = cap
    if reply_tokens is not None or provenance.get("reply_limit", {}).get("value") != cap:
        provenance["reply_limit"] = {"source": source, "value": cap}
    for label, patch in (result.get("reasoning_levels") or {}).items():
        thinking = patch.get("thinking") or {}
        budget = thinking.get("budget_tokens") if isinstance(thinking, dict) else None
        cap_names = {"max_tokens", "max_output_tokens", "max_completion_tokens"} & patch.keys()
        if len(cap_names) > 1:
            raise ValueError(f"Reasoning level {label!r} must set only one reply limit")
        cap_name = next(iter(cap_names), "max_tokens")
        level_cap = patch.get(cap_name, cap)
        if not isinstance(level_cap, int) or isinstance(level_cap, bool) or level_cap <= 0:
            raise ValueError(f"Reasoning level {label!r} has an invalid reply limit")
        if isinstance(budget, int) and not isinstance(budget, bool) and budget >= level_cap:
            level_cap = budget + 1024
            patch[cap_name] = level_cap
            provenance.setdefault("level_reply_limits", {})[label] = {
                "source": "thinking_budget",
                "value": level_cap,
            }
        if bound is not None and level_cap > bound:
            raise ValueError(
                f"Reasoning level {label!r} reply limit exceeds the model limit {bound}"
            )
        if isinstance(window, int) and level_cap >= window:
            raise ValueError(f"Reasoning level {label!r} reply limit leaves no room for input")
    if responses:
        result.setdefault("store", False)
        if not isinstance(result["store"], bool):
            raise ValueError("Responses store must be true or false")
        if result["store"] is False:
            if "include" not in result:
                result["include"] = ["reasoning.encrypted_content"]
                provenance["encrypted_reasoning"] = {"source": "connect", "outcome": "not_probed"}
            elif not isinstance(result["include"], list) or not all(
                isinstance(v, str) for v in result["include"]
            ):
                raise ValueError("include must be a list; use [] to opt out of encrypted reasoning")
            elif result["include"] and "reasoning.encrypted_content" not in result["include"]:
                result["include"].append("reasoning.encrypted_content")
                provenance["encrypted_reasoning"] = {"source": "connect", "outcome": "not_probed"}
    active = result.get("reasoning_level")
    controls = {
        "thinking",
        "reasoning",
        "reasoning_effort",
        "output_config",
        "chat_template_kwargs",
    }
    base = {k: deepcopy(result[k]) for k in controls if k in result}
    extra_controls = {
        k: deepcopy(v) for k, v in (result.get("extra_body") or {}).items() if k in controls
    }
    effective = {**extra_controls, **base}
    if active is not None:
        effective.update((result.get("reasoning_levels") or {})[active])
    snapshot = {"level": active, "settings": effective, "reply_cap": configured_reply_cap(result)}
    provenance["active_reasoning"] = snapshot
    provenance["warnings"] = entry_warnings(result)
    return invalidate_verification(result)


def model_metadata(
    model: str, catalogue: dict | None = None, endpoint_model: dict | None = None
) -> dict:
    """Combine catalogue and endpoint limits for ``model`` into one metadata dict.

    ``catalogue`` is the model's catalogue record and ``endpoint_model`` its
    record from the endpoint's listing. Endpoint values win, but only when
    the endpoint record has the same ID (records without an ID are accepted
    for older callers). ``limit_sources`` records where each limit came from.

    The context length is never computed by adding input and output limits.
    An input-only limit is used as a cautious context bound, not as the
    model's total context size. The endpoint's raw limits are kept in
    ``endpoint_limits``, and its media fields replace the catalogue's.
    """
    result: dict[str, Any] = deepcopy(catalogue or {"id": model})
    sources = result.setdefault("limit_sources", {})
    top_provider = result.get("top_provider") or {}
    route_context = token_limit(top_provider.get("context_length"))
    if route_context is not None:
        context = token_limit(result.get("context_length"))
        result["context_length"] = (
            min(context, route_context) if context is not None else route_context
        )
    for owner, field in (
        (result, "context_length"),
        (top_provider, "max_completion_tokens"),
    ):
        value = token_limit(owner.get(field))
        if value is not None:
            owner[field] = value
            sources.setdefault(field, "catalogue")
    endpoint_model = endpoint_model or {}
    # Older callers may omit the ID; a record for a different model is ignored.
    if "id" in endpoint_model and endpoint_model["id"] != model:
        endpoint_model = {}
    reported = {}
    for key in ("context_window", "context_length", "max_input_tokens", "max_output_tokens"):
        value = token_limit(endpoint_model.get(key))
        if value is not None:
            reported[key] = value
    context = reported.get("context_window", reported.get("context_length"))
    input_limit = reported.get("max_input_tokens")
    if context or input_limit:
        result["context_length"] = min(v for v in (context, input_limit) if v)
        sources["context_length"] = (
            "endpoint_input_limit"
            if input_limit and (context is None or input_limit < context)
            else "endpoint"
        )
    if "max_output_tokens" in reported:
        result["top_provider"] = {
            **(result.get("top_provider") or {}),
            "max_completion_tokens": reported["max_output_tokens"],
        }
        sources["max_completion_tokens"] = "endpoint"
    if reported:
        result["endpoint_limits"] = reported
    # Media fields are stored apart from limits and settings. The endpoint's
    # fields replace the catalogue's only when its record has the same ID,
    # never for another model listed on the same hub.
    media = media_metadata(endpoint_model) if endpoint_model.get("id") == model else {}
    if media:
        for key in ("architecture", "input_modalities", "capabilities"):
            result.pop(key, None)
        result.update(media)
        result["media_source"] = endpoint_model.get("media_source", "endpoint listing")
        result["media_model_id"] = endpoint_model["id"]
    return result


def decision_metadata(
    model: str, catalogue: dict | None = None, endpoint_model: dict | None = None
) -> dict:
    """Return the description and media fields for a decision model.

    ``catalogue`` is an OpenRouter catalogue record the user explicitly chose
    for this decision model; ``endpoint_model`` is used only if its ID equals
    ``model``. Descriptions are never read as capabilities, and no chat
    settings are copied. The source labels (``media_source``) are set here,
    not taken from the records. Endpoint media fields replace the
    catalogue's. Raises ValueError for a missing or invalid record ID.
    """
    result = {}
    for record, source in (
        (catalogue, CATALOGUE_URL),
        (
            endpoint_model if endpoint_model and endpoint_model.get("id") == model else None,
            "endpoint listing",
        ),
    ):
        if not isinstance(record, dict):
            continue
        name = record.get("id")
        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > 500
            or any(ord(c) < 32 for c in name)
        ):
            raise ValueError("Decision metadata requires a bounded explicit model ID")
        result.setdefault("id", name)
        result.setdefault("media_source", source)
        result.setdefault("media_model_id", name)
        description = record.get("description")
        if (
            isinstance(description, str)
            and len(description) <= 4096
            and not any(ord(c) < 32 for c in description)
        ):
            result["description"] = description
        media = media_metadata(record)
        if media:
            for key in ("architecture", "input_modalities", "capabilities"):
                result.pop(key, None)
            result.update(media)
            result["media_source"] = source
            result["media_model_id"] = name
            result["id"] = name
    return result


def entry_warnings(entry: dict) -> list[str]:
    """Return the warnings to show for ``entry`` (wizard, library and stage reports).

    For decision entries: images enabled where they cannot be sent. For
    other entries: no known context window, or a reply cap that no accepted
    test call has used with the saved settings.
    """
    if entry.get("client_type") == "decision":
        if (
            "image" in entry.get("media_inputs", [])
            and entry.get("api_style") == "systemone"
            and not (
                entry.get("decision_image_transport") == "typesafe_multipart"
                and entry.get("typesafe_danger_zone_images") is True
            )
        ):
            reason = (
                "TypeSafe multipart requires explicit experimental image opt-in before sending"
                if entry.get("decision_image_transport") == "typesafe_multipart"
                else "System One JSON blocks image requests before sending"
            )
            return [
                f"Images are enabled, but {reason}. Use OpenAI Decisions or an approved direct TypeSafe multipart connection, or turn images off."
            ]
        return []
    warnings = (
        []
        if entry.get("context_window")
        else [
            "Context window not listed. ASTER will use its default; supply --context-window or your server model details if you know the limit."
        ]
    )
    cap = entry.get("max_tokens")
    evidence = entry.get("provenance", {})
    records = {**evidence.get("probes", {}), **evidence.get("session_checks", {})}.values()
    if cap and not any(
        r.get("outcome") == "accepted"
        and r.get("tested_reply_tokens") == cap
        and r.get("settings_sent") is True
        for r in records
        if isinstance(r, dict)
    ):
        warnings.append(
            "Reply limit not tested with the saved settings. Run a connection check to test it."
        )
    return warnings


def same_media_route(previous: dict, entry: dict) -> bool:
    """Return True if two entries send media to the same model, endpoint and interface.

    Media permissions are tied to that combination (plus the decision image
    transport settings), not to the API key, so they may be kept when only
    the key or other settings change.
    """

    def route(value):
        style = value.get("api_style") or (
            "responses" if value.get("client_type") == "responses" else "chat"
        )
        endpoint = (
            value.get("endpoint")
            if value.get("client_type") == "decision"
            else value.get("api_base")
        )
        if not endpoint or not value.get("model_name"):
            return None
        endpoint = normalize_endpoint(endpoint)
        if style == "anthropic":
            endpoint = endpoint.removesuffix("/v1")
        return (
            value["model_name"],
            endpoint,
            style,
            value.get("client_type", "responses" if style == "responses" else "completion"),
            value.get("decision_image_transport", "json"),
            value.get("typesafe_danger_zone_images", False),
        )

    old = route(previous)
    return old is not None and old == route(entry)


def configured_reply_cap(entry: dict, level: str | None = None) -> int:
    """Return the reply cap requests use: the level's own cap if it sets one, else ``max_tokens``.

    ``level`` defaults to the entry's selected reasoning level.
    """
    if level is None:
        level = entry.get("reasoning_level")
    settings = (entry.get("reasoning_levels") or {}).get(level, {})
    return next((settings[k] for k in REPLY_CAP_KEYS if k in settings), entry["max_tokens"])


def refresh_plan(proposal: ConnectPlan) -> ConnectPlan:
    """Return ``proposal`` with its test calls rebuilt for the edited entry.

    Re-runs ``configure_entry`` and rebuilds every request body and token
    reservation from the current settings. Every test call uses the saved
    reply cap (or the reasoning level's cap); only the interface test calls,
    made before settings are chosen, use the small ``DISCOVERY_OUTPUT_TOKENS``.
    """
    entry = _connect_pkg().configure_entry(proposal.entry)
    if entry.get("client_type") == "decision":
        return replace(
            proposal,
            entry=entry,
            token_estimate=sum(probe.token_estimate for probe in proposal.probes),
            price_estimate=None,
            session_checks=False,
        )
    token_key = "max_output_tokens" if entry["api_style"] == "responses" else "max_tokens"
    probes = []
    for probe in proposal.probes:
        body = deepcopy(probe.body)
        if probe.uses_configured_cap:
            level = (
                probe.name[6:] if probe.name.startswith("level:") else entry.get("reasoning_level")
            )
            settings = (entry.get("reasoning_levels") or {}).get(level, {})
            # The body may still hold settings of a previously selected level.
            # Remove every field any level (or the old selection) sets before
            # applying the new one; e.g. switching from adaptive to Off must
            # not keep the old effort block or thinking budget.
            controlled = {
                key for patch in (entry.get("reasoning_levels") or {}).values() for key in patch
            }
            controlled.update(
                (proposal.entry.get("provenance") or {})
                .get("active_reasoning", {})
                .get("settings", {})
            )
            for key in controlled:
                body.pop(key, None)
            body.update(settings)
            cap = configured_reply_cap(
                entry, probe.name[6:] if probe.name.startswith("level:") else None
            )
            for k in REPLY_CAP_KEYS:
                body.pop(k, None)
            body[token_key] = cap
            for k in ("store", "include"):
                if k in entry:
                    body[k] = deepcopy(entry[k])
            probe = replace(
                probe, body=body, token_estimate=probe.input_reservation + cap, timeout_seconds=120
            )
        probes.append(probe)
    # Skipped test calls keep their full reservations and caps in the plan, so
    # if a skip is later removed the call still goes through the budget and
    # approved-cap checks.
    estimate = sum(p.token_estimate for p in probes if not p.skip_reason)
    if proposal.session_checks:
        from ._session import reply_budget

        estimate += 3 * reply_budget(entry, max(0, proposal.budget_tokens - estimate))[2]
    return replace(
        proposal,
        entry=entry,
        probes=tuple(probes),
        token_estimate=estimate,
        price_estimate=proposal.price_estimate if tuple(probes) == proposal.probes else None,
    )


REASONING_SELECTION_UNSET = sentinel("REASONING_SELECTION_UNSET")


def plan(
    alias: str,
    model: str,
    api_style: str,
    api_base: str,
    api_key_env: str,
    *,
    catalogue: dict | None = None,
    catalogue_settings: bool = False,
    endpoint_model: dict | None = None,
    endpoint_models_url: str | None = None,
    context_window: int | None = None,
    reasoning_levels: dict | None = None,
    reasoning_level=REASONING_SELECTION_UNSET,
    budget_tokens: int = DEFAULT_CHECK_BUDGET,
    output_tokens: int = DISCOVERY_OUTPUT_TOKENS,
    reasoning_output_tokens: int = DEFAULT_REASONING_OUTPUT_TOKENS,
    existing_entry: dict | None = None,
    session_checks: bool = False,
    reply_tokens: int | None = None,
    cache_enabled: bool | None = None,
    structured_output_mode=STRUCTURED_OUTPUT_UNSET,
    media_inputs: list[str] | tuple[str, ...] | None = None,
    test_media_inputs: list[str] | tuple[str, ...] | None = None,
    decision_image_transport: str | None = None,
    typesafe_danger_zone_images: bool | None = None,
    decision_checks: bool = True,
    checked_levels: list[str] | tuple[str, ...] | None = None,
) -> ConnectPlan:
    """Build the model entry and the test calls for the user to approve.

    Reads no API key, file or network resource; ``run`` sends the calls.
    Returns a ``ConnectPlan``. Raises ValueError for invalid arguments.

    Model and endpoint:

    - ``model`` is the model ID exactly as the endpoint knows it, without a
      LiteLLM provider prefix; the returned entry adds the prefix the runtime
      currently needs (``openai/`` or ``anthropic/``).
    - ``endpoint_model`` is the model's record from the endpoint's listing and
      ``endpoint_models_url`` the URL it was read from (default
      ``<api_base>/models``). Only a record whose ID equals ``model`` counts.
    - ``catalogue`` is the model's catalogue record. A record from the
      OpenRouter catalogue only supplies reasoning levels, default reply
      cap, prices and OpenRouter-specific limits when the entry actually
      points at OpenRouter for the same model ID. ``catalogue_settings=True``
      marks a catalogue dict written by the user (e.g. in a settings editor),
      which is used as given. For decision styles, ``catalogue`` is an
      OpenRouter record the user mapped to the decision model; only its
      description and media fields are kept, never chat settings.
    - ``context_window`` is the user's declared context window, lowered to
      the endpoint's limit if smaller (see ``apply_context_window``). It does
      not set the reply cap.

    Settings (for each, "not given" keeps the value of ``existing_entry`` when
    it points at the same model, endpoint and interface):

    - ``reasoning_level``: the reasoning level selected for use (not
      ``reasoning_default``, which only records the provider's default); None
      clears it. ``checked_levels`` limits the level test calls to these
      labels (for example only the chosen level); None tests every level.
    - ``structured_output_mode``: "anthropic" uses Anthropic's
      ``output_config.format`` for typed output on Completion chat/anthropic
      entries; None and "auto" keep the older JSON output method. Native
      support is never guessed, except that a listing record from the same
      Anthropic endpoint reporting structured output support makes
      "anthropic" the recommended default. The saved value is also kept only
      when the API key variable is the same.
    - ``cache_enabled``: False saves ``cache_breakpoint: null`` (no explicit
      cache options or markers; the provider's automatic caching still
      applies); True selects "auto". This does not test whether caching works.
    - ``media_inputs`` are the media kinds to permit; ``test_media_inputs``
      the kinds to test with generated attachments. Media fields from
      listings only produce suggestions and never change these settings.
      Media kinds an interface cannot send are planned as skipped.

    Budget: each test call reserves its reply cap plus an input estimate of
    512 tokens (4,096 for media test calls). Usage reported by the server can
    add to that. Servers may ignore caps, so the budget is not a billing limit.
    """
    if cache_enabled is not None and not isinstance(cache_enabled, bool):
        raise ValueError("cache_enabled must be a boolean or None")
    if api_style in DECISION_API_STYLES and reasoning_level is not REASONING_SELECTION_UNSET:
        raise ValueError("Decision models do not configure chat reasoning")
    if api_style in DECISION_API_STYLES and cache_enabled is not None:
        raise ValueError("Decision models do not configure chat caching")
    _validate_structured_output({"api_style": api_style}, structured_output_mode)
    if existing_entry is not None:
        _validate_structured_output(existing_entry)
    if api_style not in _PATHS:
        raise ValueError("api_style must be chat, responses, anthropic, systemone or openai")
    api_base = normalize_endpoint(api_base)
    if (
        not catalogue_settings
        and catalogue is not None
        and "id" in catalogue
        and (api_base + "/models" != CATALOGUE_URL or catalogue["id"] != model)
        and api_style not in DECISION_API_STYLES
    ):
        # An OpenRouter record describing a different endpoint or model may
        # supply general facts, but not its routing-specific settings. Dicts
        # without an ID are older hand-written settings and are used as given.
        catalogue = deepcopy(catalogue)
        for field in ("reasoning", "default_parameters", "pricing", "top_provider"):
            catalogue.pop(field, None)
        # The general context length is still used as a fallback, but the
        # output limit of OpenRouter's provider applies only via OpenRouter.
        if isinstance(catalogue.get("limit_sources"), dict):
            catalogue["limit_sources"].pop("max_completion_tokens", None)
    if endpoint_models_url is not None:
        endpoint_models_url = validate_models_url(endpoint_models_url)
    if (
        not alias.strip()
        or not model.strip()
        or api_key_env
        and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env)
    ):
        raise ValueError(
            "An alias and model ID are required; api_key_env must be empty or a variable name"
        )
    if not 1 <= output_tokens <= 4096 or budget_tokens < 1:
        raise ValueError("output_tokens must be 1..4096 and budget_tokens must be positive")
    if not 1 <= reasoning_output_tokens <= 32768:
        raise ValueError("reasoning_output_tokens must be 1..32768")
    from aster.unifiedllm.media_inputs import validate_media_inputs

    tested_media = validate_media_inputs(test_media_inputs)
    decision_facts = (
        decision_metadata(model, catalogue, endpoint_model)
        if api_style in DECISION_API_STYLES
        else None
    )
    selected_media_model = (
        decision_facts
        if api_style in DECISION_API_STYLES
        else (
            endpoint_model
            if endpoint_model is not None
            and endpoint_model.get("id") == model
            and media_metadata(endpoint_model)
            else catalogue
        )
    )
    endpoint_media_selected = (
        endpoint_model is not None
        and endpoint_model.get("id") == model
        and bool(media_metadata(endpoint_model))
    )
    if endpoint_media_selected:
        # Set the source labels here; labels already in the record are not
        # trusted as coming from the listing.
        selected_media_model = {
            **(selected_media_model or {}),
            "media_model_id": model,
            "media_source": endpoint_models_url or "endpoint listing",
        }
    media_suggestions = advertised_media_suggestions(
        selected_media_model,
        source=(selected_media_model or {}).get(
            "media_source",
            "endpoint listing"
            if endpoint_media_selected
            else CATALOGUE_URL
            if selected_media_model
            else "unknown",
        ),
        api_style=api_style,
        decision_image_transport=decision_image_transport
        or (existing_entry or {}).get("decision_image_transport", "json"),
        typesafe_danger_zone_images=typesafe_danger_zone_images
        if typesafe_danger_zone_images is not None
        else (existing_entry or {}).get("typesafe_danger_zone_images", False),
    )
    if api_style in DECISION_API_STYLES:
        if reasoning_levels:
            raise ValueError("Decision models do not configure reasoning levels")
        if session_checks:
            raise ValueError("Decision models are stateless and do not use session checks")
        if reply_tokens is not None:
            raise ValueError("Decision models do not use reply-token budgets")
        from aster.decisions.media import decision_media_inputs

        decision_media_inputs(tested_media)
        decision_media_inputs(media_inputs)
        entry = {
            "model_name": model,
            "client_type": "decision",
            "media_inputs": list(decision_media_inputs(media_inputs)),
            "decision_image_transport": decision_image_transport or "json",
            "typesafe_danger_zone_images": typesafe_danger_zone_images
            if typesafe_danger_zone_images is not None
            else False,
            "api_style": api_style,
            "endpoint": api_base,
            "api_key_env": api_key_env,
            "provenance": {
                "media_suggestions": media_suggestions,
                "probes": {},
                "requests_accepted": [],
                "not_probed": [
                    "context_window",
                    "reasoning",
                    "tools",
                    "sessions",
                    "reply_limit",
                ],
            },
        }
        if catalogue is not None:
            entry["provenance"]["catalogue"] = {
                "url": CATALOGUE_URL,
                "id": catalogue["id"],
                "model_id": model,
            }
            entry["provenance"]["catalogue_metadata"] = decision_metadata(model, catalogue)
        if decision_facts and "description" in decision_facts:
            entry["provenance"]["model_description"] = decision_facts["description"]
        # Keep the old permissions and settings only if the existing entry
        # uses the same model, endpoint and interface.
        if existing_entry:
            candidate = {**entry}
            if decision_image_transport is None:
                candidate["decision_image_transport"] = existing_entry.get(
                    "decision_image_transport", "json"
                )
            if typesafe_danger_zone_images is None:
                candidate["typesafe_danger_zone_images"] = existing_entry.get(
                    "typesafe_danger_zone_images", False
                )
            if same_media_route(existing_entry, candidate):
                entry = candidate
                if media_inputs is None:
                    entry["media_inputs"] = list(
                        decision_media_inputs(existing_entry.get("media_inputs"))
                    )
        entry["provenance"]["media_suggestions"] = advertised_media_suggestions(
            selected_media_model,
            source=media_suggestions["source"],
            api_style=api_style,
            decision_image_transport=entry["decision_image_transport"],
            typesafe_danger_zone_images=entry["typesafe_danger_zone_images"],
        )
        if (
            tested_media
            and api_style == "systemone"
            and not (
                entry["decision_image_transport"] == "typesafe_multipart"
                and entry["typesafe_danger_zone_images"] is True
            )
        ):
            raise ValueError(
                "Image testing isn't available with System One JSON. Use --decision-image-transport typesafe_multipart and --typesafe-danger-zone-images for an approved direct TypeSafe connection, or leave images off"
            )
        if endpoint_model is not None and endpoint_model.get("id") == model:
            # Keep the listing record for reference only; it never becomes
            # chat settings.
            entry["provenance"]["advertised_model"] = deepcopy(endpoint_model)
        from ._decision import planned_body

        body = {"model": model, **planned_body("routing")}
        probes = [Probe("routing", body, 512, uses_configured_cap=False)]
        if decision_checks:
            probes.extend(
                Probe(name, planned_body(name), 512, uses_configured_cap=False)
                for name in ("decision:typed", "decision:positive", "decision:negative")
            )
        if tested_media:
            probes.append(
                Probe(
                    "media:image",
                    planned_body("media:image"),
                    4096,
                    uses_configured_cap=False,
                    input_reservation=4096,
                )
            )
        proposal = ConnectPlan(
            alias,
            _connect_pkg().configure_entry(entry),
            tuple(probes),
            budget_tokens,
            sum(p.token_estimate for p in probes),
            None,
        )
        if existing_entry:
            keys = (
                "model_name",
                "endpoint",
                "api_key_env",
                "client_type",
                "api_style",
                "decision_image_transport",
                "typesafe_danger_zone_images",
            )
            if all(existing_entry.get(key) == proposal.entry.get(key) for key in keys):
                previous = existing_entry.get("provenance", {}).get("probes", {})
                if "routing" in previous:
                    proposal.entry["provenance"]["probes"]["routing"] = deepcopy(
                        previous["routing"]
                    )
        return proposal
    if decision_image_transport is not None or typesafe_danger_zone_images is not None:
        raise ValueError("Decision image transport options require a decision interface")
    vendor = "anthropic" if api_style == "anthropic" else "openai"
    entry: dict[str, Any] = {
        "model_name": f"{vendor}/{model}",
        "media_inputs": list(validate_media_inputs(media_inputs)),
        "client_type": "responses" if api_style == "responses" else "completion",
        "api_style": api_style,
        # The Anthropic client appends /v1/messages itself, so store the root;
        # Chat and Responses clients expect the API base including /v1.
        "api_base": api_base.removesuffix("/v1") if api_style == "anthropic" else api_base,
        "api_key_env": api_key_env,
    }
    if media_inputs is None and existing_entry and same_media_route(existing_entry, entry):
        entry["media_inputs"] = list(validate_media_inputs(existing_entry.get("media_inputs")))
    if existing_entry and same_media_route(existing_entry, entry):
        if "cache_breakpoint" in existing_entry:
            entry["cache_breakpoint"] = deepcopy(existing_entry["cache_breakpoint"])
        if (
            existing_entry.get("api_key_env", "") == entry.get("api_key_env", "")
            and "structured_output_mode" in existing_entry
        ):
            entry["structured_output_mode"] = existing_entry["structured_output_mode"]
    provenance: dict[str, Any] = {
        "media_suggestions": media_suggestions,
        "probes": {},
        "requests_accepted": [],
        "reasoning_observed": [],
        "not_probed": [
            "underlying_model",
            "context_window",
            "max_output_tokens",
            "reasoning_default",
            "cache_breakpoint",
            "encrypted_reasoning",
        ],
    }
    if catalogue is not None or endpoint_model is not None:
        catalogue = model_metadata(model, catalogue, endpoint_model)
        provenance["limit_sources"] = deepcopy(catalogue.get("limit_sources", {}))
        if catalogue.get("endpoint_limits"):
            if (endpoint_model or {}).get("id") == model:
                provenance["endpoint_model_id"] = model
            provenance["endpoint_limits"] = {
                **catalogue["endpoint_limits"],
                "url": endpoint_models_url or api_base + "/models",
            }
            if (endpoint_model or {}).get("id") == model:
                provenance["endpoint_limit_scope"] = effective_route_scope(entry)
        if any(
            v == "catalogue" for v in catalogue.get("limit_sources", {}).values()
        ) or catalogue.get("reasoning"):
            provenance["catalogue"] = {"url": CATALOGUE_URL, "id": catalogue["id"]}
        for field, value in (
            ("context_window", catalogue.get("context_length")),
            (
                "max_output_tokens",
                (catalogue.get("top_provider") or {}).get("max_completion_tokens"),
            ),
        ):
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                entry[field] = value
    reasoning = (catalogue or {}).get("reasoning") or {}
    if reasoning_levels is None and reasoning.get("supported_efforts"):
        template = "adaptive" if api_style == "anthropic" else "effort"
        reasoning_levels = {
            label: reasoning_settings(template, api_style, label)
            for label in reasoning["supported_efforts"]
        }
        provenance["reasoning_levels"] = {"source": "catalogue", "template": template}
    if reasoning_levels is not None and not isinstance(reasoning_levels, dict):
        raise ValueError("reasoning_levels must be a mapping of labels to request settings")
    levels = deepcopy(reasoning_levels or {})
    for label, params in levels.items():
        if (
            not isinstance(label, str)
            or not label.strip()
            or not isinstance(params, dict)
            or not params
        ):
            raise ValueError(
                "Reasoning levels must map string labels to request dictionaries; quote YAML boolean labels"
            )
        if any(
            not isinstance(key, str)
            or key in _RESERVED
            or key.startswith("reasoning_")
            and key != "reasoning_effort"
            for key in params
        ):
            raise ValueError(
                "Reasoning levels cannot set routing, credentials or framework declarations"
            )
    if reasoning_levels is not None:
        entry["reasoning_levels"] = levels
        # The user asked for these fields; they are not guessed capabilities.
        # Allow them explicitly so LiteLLM's parameter filtering does not drop
        # them for a model missing from its own model list.
        entry["allowed_openai_params"] = sorted({key for patch in levels.values() for key in patch})
    if (default := reasoning.get("default_effort")) in levels:
        entry["reasoning_default"] = default
    if existing_entry and same_media_route(existing_entry, entry):
        if reasoning_levels is None and "reasoning_levels" in existing_entry:
            entry["reasoning_levels"] = deepcopy(existing_entry["reasoning_levels"])
            levels = entry["reasoning_levels"] or {}
        if existing_entry.get("reasoning_default") in levels:
            entry["reasoning_default"] = existing_entry["reasoning_default"]
        if existing_entry.get("reasoning_level") in levels:
            entry["reasoning_level"] = existing_entry["reasoning_level"]
        retained = existing_entry.get("allowed_openai_params") or []
        if retained:
            entry["allowed_openai_params"] = sorted(
                set(entry.get("allowed_openai_params", [])) | set(retained)
            )
    # Levels kept from the existing entry need the same allowed parameters as
    # new ones; otherwise their settings could be filtered out.
    if levels:
        entry["allowed_openai_params"] = sorted(
            set(entry.get("allowed_openai_params", []))
            | {key for patch in levels.values() for key in patch}
        )
    if reasoning_level is not REASONING_SELECTION_UNSET:
        if reasoning_level is None:
            entry.pop("reasoning_level", None)
        else:
            entry["reasoning_level"] = reasoning_level
    if api_style == "responses":
        entry["store"] = False
        entry["include"] = ["reasoning.encrypted_content"]
        provenance["encrypted_reasoning"] = {"source": "connect", "outcome": "not_probed"}
        if (
            existing_entry
            and same_media_route(existing_entry, entry)
            and existing_entry.get("api_key_env") == entry.get("api_key_env")
        ):
            # Keep the user's store/include values; saves drop provenance, so
            # the values themselves must be carried over.
            for field in ("store", "include"):
                if field in existing_entry:
                    entry[field] = deepcopy(existing_entry[field])
            previous = existing_entry.get("provenance", {}).get("encrypted_reasoning")
            if entry["include"] == [] and previous and previous.get("outcome") == "rejected":
                provenance["encrypted_reasoning"] = deepcopy(previous)
    token_key = "max_output_tokens" if api_style == "responses" else "max_tokens"
    body = {
        "model": model,
        token_key: output_tokens,
        "input" if api_style == "responses" else "messages": [
            {"role": "user", "content": "Compute 17 * 19. Reply with the number."}
        ],
    }
    if api_style == "responses":
        body["store"] = entry["store"]
        body["include"] = list(entry["include"])
    probes = [Probe("routing", body, output_tokens + 512)]
    tool_body = deepcopy(body)
    tool_body["input" if api_style == "responses" else "messages"][0]["content"] = (
        "Call probe_tool with value 'ok'."
    )
    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    function = {"name": "probe_tool", "description": "Echo a value", "parameters": schema}
    tool_body["tools"] = (
        [{"name": "probe_tool", "description": "Echo a value", "input_schema": schema}]
        if api_style == "anthropic"
        else [{"type": "function", **function}]
        if api_style == "responses"
        else [{"type": "function", "function": function}]
    )
    probes.append(Probe("tools", tool_body, output_tokens + 512))
    for label, params in levels.items():
        if checked_levels is not None and label not in checked_levels:
            continue
        level_body = deepcopy(body)
        level_body[token_key] = reasoning_output_tokens
        level_body["input" if api_style == "responses" else "messages"][0]["content"] = (
            REASONING_CHECK_PROMPT
        )
        level_body.update(params)
        probes.append(Probe(f"level:{label}", level_body, reasoning_output_tokens + 512, 120))
    from ._media import media_content

    for kind in tested_media:
        content, expected, skip = media_content(kind, api_style)
        media_body = deepcopy(body)
        media_body["input" if api_style == "responses" else "messages"][0]["content"] = (
            content or ""
        )
        probes.append(
            Probe(
                f"media:{kind}",
                media_body,
                output_tokens + 4096,
                input_reservation=4096,
                expected_answer=expected,
                skip_reason=skip,
            )
        )
    entry["provenance"] = provenance
    if context_window is not None:
        entry = apply_context_window(
            entry, context_window, model=model, endpoint_model=endpoint_model
        )
        provenance = entry["provenance"]
    if reply_tokens is None:
        recommendation = ((catalogue or {}).get("default_parameters") or {}).get("max_tokens")
        if (
            isinstance(recommendation, int)
            and not isinstance(recommendation, bool)
            and recommendation > 0
        ):
            ceiling = entry.get("max_output_tokens")
            window = entry.get("context_window")
            entry["max_tokens"] = min(
                [recommendation] + [v for v in (ceiling, window) if isinstance(v, int) and v > 0]
            )
            provenance["reply_limit"] = {
                "source": "catalogue_recommendation",
                "value": entry["max_tokens"],
            }
    # If the Anthropic endpoint's own listing says this model supports
    # structured output, recommend Anthropic's native format. Other gateways
    # and explicitly given values (including None/"auto") are left alone.
    from ._reasoning import native_metadata_matches, reasoning_metadata

    native_format = (
        structured_output_mode is STRUCTURED_OUTPUT_UNSET
        and "structured_output_mode" not in entry
        and native_metadata_matches(
            endpoint_model,
            model_id=model,
            api_style=api_style,
            source=endpoint_models_url,
            endpoint=api_base,
        )
        and reasoning_metadata(endpoint_model)
        .get("capabilities", {})
        .get("structured_outputs", {})
        .get("supported")
        is True
    )
    if native_format:
        structured_output_mode = "anthropic"
    entry = _connect_pkg().configure_entry(
        entry,
        reply_tokens=reply_tokens,
        cache_enabled=cache_enabled,
        structured_output_mode=structured_output_mode,
    )
    if native_format:
        entry["provenance"]["structured_output_profile"].update(
            source=endpoint_models_url,
            model_id=model,
            field="data[].capabilities.structured_outputs.supported",
            recommended=True,
        )
    provenance = entry["provenance"]
    for probe in probes:
        if probe.name.startswith("level:"):
            probe.body.update(entry["reasoning_levels"][probe.name.removeprefix("level:")])
    if existing_entry:
        # Reuse earlier results when the connection is unchanged; run_steps
        # also compares each result with its exact request. Adding a level
        # should not discard unchanged routing or tool results.
        keys = (
            "model_name",
            "api_base",
            "api_key_env",
            "api_style",
            "client_type",
            "structured_output_mode",
            "reasoning_level",
            "reasoning_levels",
        )
        if all(existing_entry.get(key) == entry.get(key) for key in keys) and existing_entry.get(
            "cache_breakpoint", "auto"
        ) == entry.get("cache_breakpoint", "auto"):
            previous = existing_entry.get("provenance", {}).get("probes", {})
            provenance["probes"] = {
                probe.name: deepcopy(previous[probe.name])
                for probe in probes
                if probe.name in previous
            }
    refreshed = refresh_plan(ConnectPlan(alias, entry, tuple(probes), budget_tokens, 0, None))
    entry, probes = refreshed.entry, refreshed.probes
    estimate = refreshed.token_estimate
    price = None
    if catalogue and catalogue.get("pricing"):
        try:
            rates = [float(catalogue["pricing"][key]) for key in ("prompt", "completion")]
            if all(math.isfinite(rate) and rate >= 0 for rate in rates):
                price = (
                    sum(probe.input_reservation for probe in probes if not probe.skip_reason)
                    * rates[0]
                    + sum(
                        probe.token_estimate - probe.input_reservation
                        for probe in probes
                        if not probe.skip_reason
                    )
                    * rates[1]
                )
        except ValueError, TypeError, KeyError:
            pass  # Invalid prices mean "unknown", never zero.
    if session_checks:
        from aster.unifiedllm.connect._session import reply_budget

        estimate += 3 * reply_budget(entry, max(0, budget_tokens - estimate))[2]
        price = None  # Session cost depends on the first reply's length.
    return ConnectPlan(alias, entry, tuple(probes), budget_tokens, estimate, price, session_checks)

