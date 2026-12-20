# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared constants, dataclasses, and validation helpers for model connect."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

CATALOGUE_URL = "https://openrouter.ai/api/v1/models"
# OpenRouter lists only text-output models by default; also ask for decision
# models.
OPENROUTER_MODEL_OUTPUTS = "text,decisions"
# Token budget used when --budget-tokens is not set. It is far above any real
# test plan, so no test is skipped for budget reasons. A large int is used
# instead of float("inf") so arithmetic, type hints and the JSON form of a
# ConnectPlan keep working with ints.
DEFAULT_CHECK_BUDGET = 10**15
DEFAULT_REASONING_OUTPUT_TOKENS = 4096
# Reply cap for the interface test calls (one short routing request per API
# style). Reasoning models spend part of the cap on reasoning before the
# visible reply, so a small cap (it was 200) made them run out of reply
# tokens before answering. Must stay within plan()'s allowed range 1..4096.
DISCOVERY_OUTPUT_TOKENS = 2048
REASONING_CHECK_PROMPT = """Eight jobs—A, B, C, D, E, F, G and H—must run one at a time.
Each job runs exactly once.

Rules:
- A runs exactly three positions after B.
- C runs immediately before E.
- F runs immediately after E.
- G runs immediately before D.
- E runs after A.
- H runs last.

Find the order that satisfies every rule.
Reply only with the eight letters in order, without explanation."""
ENCRYPTED_REASONING_EXPLANATION = (
    "Responses setup asks the server not to store replies. Connect requests encrypted "
    "reasoning so ASTER can carry the model's reasoning context into later turns and tool steps."
)


def _include_rejected(exc: Exception) -> bool:
    """Return True if ``exc`` says the endpoint rejected the ``include`` field.

    Used to detect servers that refuse ``include: ["reasoning.encrypted_content"]``
    (encrypted reasoning) on the Responses API. Requires HTTP 400/422 and
    either a structured ``param`` naming ``include``, or an error message that
    mentions include/encrypted_content together with a word like
    "unsupported". Only a True/False answer is returned; the provider's error
    text is not kept.
    """
    status = getattr(exc, "_connect_http_status", getattr(exc, "status_code", None))
    if status not in {400, 422}:
        return False
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else {}
    param = error.get("param") if isinstance(error, dict) else None
    message = str(exc).lower()
    wrapped_param = re.search(r"""["']param["']\s*:\s*["']([^"']+)""", message)
    if param is None and wrapped_param:
        param = wrapped_param.group(1)
    if isinstance(param, str):
        # A structured param is enough even if the message is generic. A
        # rejection of another field (e.g. the model or message history) must
        # not turn off encrypted reasoning.
        return (
            param == "include"
            or param.startswith("include[")
            or param == "reasoning.encrypted_content"
        )
    return bool(
        re.search(r"\b(include|encrypted_content)\b", message)
        and re.search(
            r"unsupported|unknown|unrecognized|not supported|not allowed|invalid|reject", message
        )
    )


REASONING_DISCOVERY_TIMEOUT = 90
# Interface discovery calls: some routes (seen on NVIDIA Build) take more than
# 30 seconds to answer even a short request.
INTERFACE_DISCOVERY_TIMEOUT = 90

CACHE_PARAMS = ("prompt_cache_options", "prompt_cache_breakpoint", "cache_control")


def _cache_options_rejected(exc: Exception) -> bool:
    """Return True if ``exc`` says the endpoint rejected the prompt-cache fields.

    Requires HTTP 400/422 and a ``param`` or message naming one of
    ``CACHE_PARAMS``.
    """
    status = getattr(exc, "_connect_http_status", getattr(exc, "status_code", None))
    if status not in {400, 422}:
        return False
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else {}
    param = error.get("param") if isinstance(error, dict) else None
    message = str(exc).lower()
    if isinstance(param, str) and param in CACHE_PARAMS:
        return True
    return any(name in message for name in CACHE_PARAMS) and bool(
        re.search(
            r"unsupported|unknown|unrecognized|not supported|not allowed|invalid|extra", message
        )
    )


def _disable_explicit_cache(entry: dict, status: int) -> dict:
    """Turn off explicit prompt caching in ``entry`` and record why; return the record."""
    entry["cache_breakpoint"] = None
    record = {
        "source": "connect",
        "outcome": "rejected",
        "status_code": status,
        "reason": "The endpoint rejected explicit prompt caching; it is turned off for this model.",
        "checked_at": datetime.now(UTC).isoformat(),
    }
    entry["provenance"]["explicit_cache"] = record
    return record


def _disable_encrypted_reasoning(entry: dict, status: int) -> dict:
    """Stop requesting encrypted reasoning in ``entry`` and record why; return the record."""
    # An explicit empty list also stops the runtime from adding its own
    # default include for native OpenAI endpoints.
    entry["include"] = []
    record = {
        "source": "connect",
        "outcome": "rejected",
        "status_code": status,
        "reason": "The endpoint rejected encrypted reasoning; omitted from requests. Reasoning replay may be unavailable.",
        "checked_at": datetime.now(UTC).isoformat(),
    }
    entry["provenance"]["encrypted_reasoning"] = record
    return record


# Default for structured-output arguments: "not given" keeps the saved value,
# while an explicit None clears it.
STRUCTURED_OUTPUT_UNSET = sentinel("STRUCTURED_OUTPUT_UNSET")


def _validate_structured_output(entry: dict, override=STRUCTURED_OUTPUT_UNSET):
    """Check the entry's ``structured_output_mode`` setting (and ``override``).

    Runs before any API key is read or request is built. Raises ValueError if
    the mode is invalid, if it appears inside ``extra_body`` or
    ``reasoning_levels`` (it is a connection setting, not a request field), or
    if it is set for anything other than a Completion client with the chat or
    anthropic API style.
    """
    from aster.unifiedllm.structured_output import validate_structured_output_mode

    def reject_payload(value):
        if isinstance(value, dict):
            if "structured_output_mode" in value:
                raise ValueError(
                    "structured_output_mode belongs on the connection, not request settings"
                )
            for child in value.values():
                reject_payload(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                reject_payload(child)

    reject_payload(entry.get("extra_body"))
    reject_payload(entry.get("reasoning_levels"))
    if "structured_output_mode" in entry:
        validate_structured_output_mode(entry["structured_output_mode"])
    if override is not STRUCTURED_OUTPUT_UNSET:
        validate_structured_output_mode(override)
    declared = "structured_output_mode" in entry or override is not STRUCTURED_OUTPUT_UNSET
    if declared and (
        entry.get("client_type", "completion") != "completion"
        or entry.get("api_style", "chat") not in {"chat", "anthropic"}
    ):
        raise ValueError(
            "structured_output_mode is a Completion-only profile control (chat or anthropic)"
        )


_RESERVED = {
    "structured_output_mode",
    "media_inputs",
    "model",
    "messages",
    "input",
    "api_base",
    "base_url",
    "api_key",
    "custom_llm_provider",
    "extra_body",
    "client",
    "transport",
    "api_style",
    "replay_vendor",
}
_PATHS = {
    "chat": "chat/completions",
    "responses": "responses",
    "anthropic": "messages",
    "systemone": "",
    "openai": "",
}
# Decision API styles: their endpoint is the complete decisions URL, used as
# given (no path is appended).
DECISION_API_STYLES = ("systemone", "openai")


@dataclass(frozen=True)
class ProviderPreset:
    """Default connection settings for a well-known provider.

    Frontends offer these as starting points; the list of models is always
    read from the provider, not stored here.
    """

    label: str
    api_base: str
    api_style: str
    api_key_env: str


PROVIDERS = {
    "nvidia": ProviderPreset(
        "NVIDIA (build.nvidia.com)", "https://integrate.api.nvidia.com/v1", "chat", "NVIDIA_API_KEY"
    ),
    "hub": ProviderPreset(
        "NVIDIA Inference Hub (inference-api.nvidia.com)",
        "https://inference-api.nvidia.com/v1",
        "chat",
        "NVIDIA_INFERENCE_API_KEY",
    ),
    "openai": ProviderPreset("OpenAI", "https://api.openai.com/v1", "responses", "OPENAI_API_KEY"),
    "anthropic": ProviderPreset(
        "Anthropic", "https://api.anthropic.com/v1", "anthropic", "ANTHROPIC_API_KEY"
    ),
    "google": ProviderPreset(
        "Google (Gemini)",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "chat",
        "GEMINI_API_KEY",
    ),
    "openrouter": ProviderPreset(
        "OpenRouter", "https://openrouter.ai/api/v1", "chat", "OPENROUTER_API_KEY"
    ),
}


@dataclass(frozen=True)
class Probe:
    """One planned test call: a request body to POST, plus its limits.

    ``body`` never contains credentials. ``token_estimate`` is the tokens
    reserved from the budget, ``uses_configured_cap`` says whether the reply
    cap comes from the entry, ``expected_answer`` is the answer checked for (if
    any), and ``skip_reason`` is set when the call will not be sent.
    """

    name: str
    body: dict[str, Any]
    token_estimate: int
    timeout_seconds: float = 30
    uses_configured_cap: bool = True
    input_reservation: int = 512
    expected_answer: str | None = None
    skip_reason: str | None = None


@dataclass(frozen=True)
class ConnectPlan:
    """The test calls planned for one model entry, shown to the user before ``run``.

    The token and price estimates help the user decide; they do not limit
    what the provider bills.
    """

    alias: str
    entry: dict[str, Any]
    probes: tuple[Probe, ...]
    budget_tokens: int
    token_estimate: int
    price_estimate: float | None
    session_checks: bool = False


@dataclass(frozen=True)
class ConnectResult:
    """A model entry after its test calls, with results under ``entry["provenance"]``."""

    alias: str
    entry: dict[str, Any]


@dataclass(frozen=True)
class InterfaceResult:
    """Results of trying several API styles against one model (``check_interfaces``).

    These describe what happened in this run, not a lasting statement of
    what the provider supports. ``results`` maps API style -> result.
    """

    results: dict[str, ConnectResult]
    tokens_charged_to_budget: int

    @property
    def accepted(self) -> tuple[str, ...]:
        """API styles whose routing test call was accepted, in test order."""
        return tuple(
            style
            for style, result in self.results.items()
            if result.entry["provenance"]["probes"]["routing"]["outcome"] == "accepted"
        )

    @property
    def accepted_client_types(self) -> tuple[str, ...]:
        """Client types (completion, responses, decision) of the accepted styles, no repeats."""
        return tuple(
            dict.fromkeys(self.results[style].entry["client_type"] for style in self.accepted)
        )

    @property
    def reasoning_observed(self) -> dict[str, bool]:
        """For each API style, whether a reasoning-level test call returned reasoning.

        All False unless ``check_interfaces`` was given ``reasoning_levels``.
        A style can accept requests and still never return reasoning.
        """
        observed: dict[str, bool] = {}
        for style, result in self.results.items():
            probes = result.entry["provenance"]["probes"]
            observed[style] = any(
                record.get("reasoning_observed")
                for name, record in probes.items()
                if name.startswith("level:")
            )
        return observed

    @property
    def recommended_style(self) -> str | None:
        """The API style to suggest to the user, or None if none was accepted.

        If both a decision client and another client type were accepted, the
        first accepted style wins. Otherwise the first accepted style that
        returned reasoning wins, else the first accepted style.
        """
        accepted = self.accepted
        if "decision" in self.accepted_client_types and len(self.accepted_client_types) > 1:
            return accepted[0]
        observed = self.reasoning_observed
        for style in accepted:
            if observed.get(style):
                return style
        return accepted[0] if accepted else None


@dataclass(frozen=True)
class ProbeUpdate:
    """Progress event from a running test: test ``name`` started or finished.

    ``outcome`` is the test's runtime record, including internal progress fields
    (``{"outcome": "running"}`` while it runs).
    """

    name: str
    outcome: dict[str, Any]



@dataclass(frozen=True)
class Discovery:
    """Result of ``discover``: the models an endpoint lists.

    Being listed does not mean a model works with a given API style.
    ``api_base`` is the base URL that requests are sent to; when the user gave
    a server root and only ``/v1/models`` answered, it ends in ``/v1``.
    ``models_url`` is the URL the listing was actually read from, which may
    differ from the request URL. ``request_count`` counts the GETs made.
    """

    api_base: str
    models: tuple[dict[str, Any], ...]
    models_url: str | None = None
    request_count: int = 0


class DiscoveryError(ValueError):
    """Model listing failed; the message contains no provider text or secrets.

    ``status_code`` is the HTTP status if there was one (frontends can offer
    to enter a new key on 401 or 403); ``request_count`` counts the GETs made.
    """

    def __init__(self, message: str, *, status_code: int | None = None, request_count: int = 0):
        super().__init__(message)
        self.status_code = status_code
        self.request_count = request_count

