# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One stable-prefix boundary policy, applied after provider projection."""

import logging
from collections.abc import Mapping
from typing import Any, Literal

from aster.llm_types import CacheBoundary

logger = logging.getLogger(__name__)


def reject_legacy_cache_config(config: Mapping[str, Any]) -> None:
    extra = config.get("extra_body")
    if "cache_control_injection_points" in config or (
        isinstance(extra, Mapping) and "cache_control_injection_points" in extra
    ):
        raise ValueError(
            "cache_control_injection_points was removed. Use cache_breakpoint="
            "'auto', 'anthropic', 'openai', or None; place "
            "CacheBoundary() before dynamic context."
        )


def wrap_responses_text(text: str, kind: str = "input_text") -> dict[str, Any]:
    """The one stable Responses content-block shape for a string.

    ``input_text`` for every non-assistant message, ``output_text`` for
    assistant messages -- the wire-shape-stability wrap outside this module
    (``unifiedllm._transform_messages``, run for every message regardless of
    whether it's marked this turn) and marking below must produce the exact
    same block shape, or a message renders differently once it stops being
    "the newest eligible block" and the provider's literal-prefix cache
    match breaks there on every later turn.
    """
    return {"type": kind, "text": text}


def _mark_openai_content(content: Any, *, responses: bool = True) -> tuple[Any, bool]:
    """Mark the last cacheable input block, including stable images and files."""
    marker = {"mode": "explicit"}
    kinds = (
        {"input_text", "input_image", "input_file"}
        if responses
        else {"text", "image_url", "file", "input_audio"}
    )
    if isinstance(content, str):
        kind = "input_text" if responses else "text"
        return [{**wrap_responses_text(content, kind), "prompt_cache_breakpoint": marker}], True
    if isinstance(content, list):
        for index in range(len(content) - 1, -1, -1):
            block = content[index]
            if isinstance(block, dict) and block.get("type") in kinds:
                updated = list(content)
                updated[index] = {**block, "prompt_cache_breakpoint": marker}
                return updated, True
    return content, False


def _mark_openai_cache_breakpoints(
    messages: list[dict[str, Any]], boundary: int, *, responses: bool = True
) -> bool:
    """Reconstruct the latest 80 eligible message endpoints before ``boundary``.

    Explicit lookup considers the latest 80 breakpoints (writes use the latest
    four). Retain recent checkpoints as history grows, not just the newest one.
    Only marked containers are copied; content strings and all other items are
    shared. Stop after 80 endpoints, skipping ineligible assistant/native items.
    """
    count = 0
    for index in range(boundary - 1, -1, -1):
        item = messages[index]
        if responses and item.get("type") == "function_call_output":
            output, marked = _mark_openai_content(item.get("output"))
            if marked:
                messages[index] = {**item, "output": output}
                count += 1
        # Assistant output cannot host input cache checkpoints.
        elif item.get("role") in {"system", "developer", "user"} or (
            not responses and item.get("role") == "tool"
        ):
            content, marked = _mark_openai_content(item.get("content"), responses=responses)
            if marked:
                messages[index] = {**item, "content": content}
                count += 1
        if count == 80:
            break
    return count > 0


SESSION_AFFINITY_HEADER = "x-session-affinity"


def add_session_affinity_header(api_params: dict[str, Any]) -> None:
    """Mirror ``prompt_cache_key`` into the ``x-session-affinity`` request header.

    A prompt cache only helps if a conversation's requests reach the worker
    that holds its prefix. Baseten-served Hub routes (Kimi, GLM, Nemotron)
    pick a worker per request, and every switch to a cold prefill worker is
    a full cache miss. Baseten reads this header as a routing hint and
    echoes it back as ``x-baseten-session-id``; on Kimi's disaggregated
    deployment it kept a conversation on one prefill worker for every
    follow-up where the same conversation without it rotated workers and
    missed. Routes that don't know the header ignore it (Azure OpenAI,
    DeepSeek, non-disaggregated Nemotron: no change in behaviour).

    ``prompt_cache_key`` already identifies the conversation for the
    provider's cache, so it is the right affinity value too. A caller's
    explicit ``extra_headers`` entry for this header wins.
    """
    key = api_params.get("prompt_cache_key")
    if not isinstance(key, str) or not key:
        return
    headers = api_params.get("extra_headers")
    if headers is not None and not isinstance(headers, Mapping):
        raise ValueError("extra_headers must be a mapping")
    merged = dict(headers or {})
    # Header names are case-insensitive; a caller's X-Session-Affinity wins too.
    if not any(
        isinstance(name, str) and name.lower() == SESSION_AFFINITY_HEADER for name in merged
    ):
        merged[SESSION_AFFINITY_HEADER] = key
    api_params["extra_headers"] = merged


def enable_openai_cache_breakpoints(
    api_params: dict[str, Any], *, default_mode: Literal["implicit", "explicit"] = "implicit"
) -> None:
    """Enable checkpoints without overriding the caller's implicit/explicit mode."""
    options = api_params.get("prompt_cache_options")
    if options is not None and not isinstance(options, Mapping):
        raise ValueError("prompt_cache_options must be a mapping")
    extra = api_params.get("extra_body")
    if extra is not None and not isinstance(extra, Mapping):
        raise ValueError("extra_body must be a mapping")
    extra = dict(extra or {})
    extra_options = extra.get("prompt_cache_options")
    if extra_options is not None and not isinstance(extra_options, Mapping):
        raise ValueError("extra_body.prompt_cache_options must be a mapping")
    options = {"mode": default_mode, **(options or {}), **(extra_options or {})}
    # LiteLLM reads cache options before merging extra_body into the wire payload.
    api_params["prompt_cache_options"] = options
    extra["prompt_cache_options"] = dict(options)
    api_params["extra_body"] = extra


def wrap_anthropic_text(text: str) -> dict[str, Any]:
    """The one stable Anthropic content-block shape for a string.

    The wire-shape-stability wrap outside this module (``chat_parts.
    project_chat_turn``, ``replay_state.prepare_chat_messages`` -- both
    already conditioned on whether marking applies this turn) and marking
    below must produce the exact same block shape, for the same reason as
    ``wrap_responses_text``.
    """
    return {"type": "text", "text": text}


def _mark_anthropic(message: dict[str, Any], *, native: bool) -> dict[str, Any] | None:
    if message.get("cache_control") is not None:
        return message
    content = message.get("content")
    marker = {"type": "ephemeral"}
    if native and message.get("role") in {"tool", "function"}:
        # Messages caches the outer tool_result block. Chat gateways use its content.
        return {**message, "cache_control": marker}
    if isinstance(content, str) and content:
        return {
            **message,
            "content": [{**wrap_anthropic_text(content), "cache_control": marker}],
        }
    if isinstance(content, list):
        for i in range(len(content) - 1, -1, -1):
            block = content[i]
            if isinstance(block, dict) and block.get("type") in {
                "text",
                "tool_result",
                "image",
                "image_url",
                "document",
                "file",
            }:
                if block.get("cache_control") is not None:
                    return message
                blocks = list(content)
                blocks[i] = {**block, "cache_control": marker}
                return {**message, "content": blocks}
    return None


def _has_hour_checkpoint(item: Any) -> bool:
    if not isinstance(item, Mapping):
        return False
    control = item.get("cache_control")
    if isinstance(control, Mapping) and control.get("ttl") == "1h":
        return True
    for key in ("content", "tool_calls"):
        parts = item.get(key)
        if isinstance(parts, list) and any(_has_hour_checkpoint(part) for part in parts):
            return True
    return False


def _mark_anthropic_cache_breakpoints(
    messages: list[dict[str, Any]], boundary: int, config: Mapping[str, Any], *, native: bool
) -> None:
    if not boundary:
        return
    from litellm.integrations.anthropic_cache_control_hook import (
        MAX_CACHE_CONTROL_BLOCKS,
        AnthropicCacheControlHook,
    )

    used = AnthropicCacheControlHook.count_request_cache_breakpoints(messages)
    used += AnthropicCacheControlHook.count_external_cache_breakpoints_on_messages_route(
        config.get("tools"), config.get("cache_control"), config
    )
    if (
        used >= MAX_CACHE_CONTROL_BLOCKS
        or _has_hour_checkpoint(config)
        or _has_hour_checkpoint(config.get("extra_body"))
    ):
        return

    # Anthropic requires 1-hour checkpoints to precede all default 5-minute checkpoints.
    earliest = 0
    if used:
        for index in range(len(messages) - 1, -1, -1):
            if _has_hour_checkpoint(messages[index]):
                earliest = index + 1
                break

    system_end = 0
    while system_end < boundary and messages[system_end].get("role") == "system":
        system_end += 1
    # Prefer the latest history, then keep the system prefix beyond the 20-block lookback.
    for start, end in ((system_end, boundary), (0, system_end)):
        for index in range(end - 1, max(start, earliest) - 1, -1):
            marked = _mark_anthropic(messages[index], native=native)
            if marked is None:
                continue
            if marked is not messages[index]:
                messages[index] = marked
                used += 1
                if used == MAX_CACHE_CONTROL_BLOCKS:
                    return
            break


def reject_boundary_dict(message: Mapping[str, Any]) -> None:
    """JSON projections are not cache-policy inputs; use the typed boundary."""
    if "aster_cache_boundary" in message:
        raise ValueError(
            "Pass CacheBoundary() from aster.unifiedllm before dynamic context, "
            "not a aster_cache_boundary dictionary."
        )


def apply_cache_policy(
    messages: list[dict[str, Any] | CacheBoundary],
    mapping: Literal["auto", "anthropic", "openai"] | None,
    *,
    responses: bool,
    instructions: str | None = None,
    request_config: Mapping[str, Any] | None = None,
    native_anthropic: bool = False,
) -> tuple[list[dict[str, Any]], str | None, bool]:
    """Consume one boundary; direct callers default to their leading instructions."""
    clean = []
    boundary = None
    for message in messages:
        if isinstance(message, CacheBoundary):
            if boundary is not None:
                raise ValueError("Rendered history contains more than one cache boundary")
            boundary = len(clean)
            continue
        reject_boundary_dict(message)
        clean.append(message)
    if mapping is None:
        return clean, instructions, False
    automatic = mapping == "auto"
    if automatic and boundary is None:
        return clean, instructions, False
    if boundary is None:
        boundary = 0
        for message in clean:
            if message.get("role") not in {"system", "developer"}:
                break
            boundary += 1
    if mapping == "anthropic":
        if responses:
            raise ValueError("The Anthropic cache mapping requires CompletionClient")
        _mark_anthropic_cache_breakpoints(
            clean, boundary, request_config or {}, native=native_anthropic
        )
        return clean, instructions, False
    if not responses:
        # Keep content shapes stable when old checkpoints leave the lookup window.
        clean = [
            {**item, "content": [wrap_responses_text(item["content"], "text")]}
            if item.get("role") in {"system", "developer", "user", "tool"}
            and isinstance(item.get("content"), str)
            else item
            for item in clean
        ]
    config = request_config or {}
    if (
        responses
        and instructions
        and "instructions" not in config
        and "instructions" not in (config.get("extra_body") or {})
    ):
        # Keep the system checkpoint in the same wire slot when history grows.
        # An explicit instructions parameter retains its existing precedence.
        clean.insert(0, {"role": "system", "content": [wrap_responses_text(instructions)]})
        boundary += 1
        instructions = None
    marked = _mark_openai_cache_breakpoints(clean, boundary, responses=responses)
    if responses and not marked and instructions:
        content, marked = _mark_openai_content(instructions)
        clean.insert(0, {"role": "system", "content": content})
        instructions = None
    if not marked and not automatic:
        logger.warning(
            "OpenAI explicit cache policy found no eligible stable block; this request "
            "will not use prompt caching. Add stable instructions or place "
            "CacheBoundary() after reusable input text to enable cache writes."
        )
    # No eligible stable input: explicit mode deliberately avoids caching a
    # changing suffix. Never invent an empty text block just to host a marker.
    return clean, instructions, marked or not automatic
