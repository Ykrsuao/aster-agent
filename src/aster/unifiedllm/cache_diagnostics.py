# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in cache diagnostics: compare wire prefixes in memory, write counts only.

Install ``CacheDiagnostics(path).middleware`` with ``intercept('llm_call', ...)``.
Character counts describe a JSON projection, not the provider's tokenization.
Only one prior successful foreground request is retained. Payloads above 8 MiB,
unrecognized suffix layouts, and transports outside the client's owned HTTP
clients are reported as unknown rather than inferred cache hits.
"""

import json
import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from aster.llm_types import CacheBoundary

logger = logging.getLogger(__name__)
_MAX_BYTES = 8 * 1024 * 1024
_MARKERS = {"cache_control", "prompt_cache_breakpoint"}
_current: ContextVar[Any] = ContextVar("aster_cache_diagnostic_call", default=None)


def _json(value: Any) -> str:
    return (
        ""
        if value is None
        else json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def _strip_markers(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip_markers(child) for key, child in value.items() if key not in _MARKERS}
    if isinstance(value, list):
        return [_strip_markers(child) for child in value]
    return value


def _marker_count(value: Any) -> int:
    if isinstance(value, dict):
        return sum(key in _MARKERS for key in value) + sum(
            _marker_count(child) for child in value.values()
        )
    return sum(map(_marker_count, value)) if isinstance(value, list) else 0


def _suffix(messages: list[Any]) -> tuple[str, ...] | None:
    boundaries = [i for i, message in enumerate(messages) if isinstance(message, CacheBoundary)]
    if len(boundaries) != 1:
        return None
    tail = messages[boundaries[0] + 1 :]
    if not tail:
        return ()
    if len(tail) == 1 and isinstance(tail[0], dict) and tail[0].get("role") == "user":
        content = tail[0].get("content")
        if isinstance(content, str):
            return (content,)
    return None


def _without_suffix(messages: list[Any], suffix: tuple[str, ...] | None):
    if suffix == ():
        return messages, 0
    if suffix is None or not messages or not isinstance(messages[-1], dict):
        return None, None
    last = messages[-1]
    if last.get("role") != "user":
        return None, None
    content = last.get("content")
    if content == suffix[0]:
        return messages[:-1], len(_json(last))
    if isinstance(content, list) and content:
        part = content[-1]
        if (
            isinstance(part, dict)
            and part.get("type") in {"text", "input_text"}
            and part.get("text") == suffix[0]
        ):
            # Anthropic may append live context to the last historical user message.
            remaining = (
                [*messages[:-1], {**last, "content": content[:-1]}]
                if len(content) > 1
                else messages[:-1]
            )
            return remaining, len(_json(part))
    return None, None


@dataclass
class _Snapshot:
    sections: dict[str, str] = field(repr=False)
    messages: list[str] = field(repr=False)
    route: tuple[Any, ...] = field(repr=False)
    cache_key: tuple[Any, ...] = field(repr=False)

    @property
    def chars(self) -> int:
        return sum(map(len, self.sections.values())) + sum(map(len, self.messages))


def _difference(previous: _Snapshot, current: _Snapshot) -> dict[str, Any]:
    matched = 0
    pairs: list[tuple[str, int | None, str, str]] = [
        (section, None, before, current.sections[section])
        for section, before in previous.sections.items()
    ]
    pairs.extend(
        ("messages", i, before, current.messages[i] if i < len(current.messages) else "")
        for i, before in enumerate(previous.messages)
    )
    for section, index, before, after in pairs:
        if before == after:
            matched += len(before)
            continue
        offset = next(
            (i for i, (a, b) in enumerate(zip(before, after, strict=False)) if a != b),
            min(len(before), len(after)),
        )
        return {
            "comparison": "changed",
            "matched_prefix_chars": matched + offset,
            "first_difference_section": section,
            "first_difference_message": index,
            "first_difference_char": offset,
        }
    return {"comparison": "stable", "matched_prefix_chars": matched}


@dataclass
class _Capture:
    suffix: tuple[str, ...] | None = field(repr=False)
    active: bool = True
    requests: int = 0
    observed: bool = False
    reason: str = "wire_unobserved"
    markers: int = 0
    dynamic_chars: int | None = None
    snapshot: _Snapshot | None = field(default=None, repr=False)

    def observe(self, request) -> None:
        if request.method != "POST":
            return
        self.requests += 1
        self.snapshot = None
        self.observed = False
        self.markers = 0
        self.dynamic_chars = None
        self.reason = "unreadable_request"
        try:
            if len(request.content) > _MAX_BYTES:
                self.reason = "payload_too_large"
                return
            body = json.loads(request.content)
            if not isinstance(body, dict):
                return
            messages = body.get("messages", body.get("input"))
            if not isinstance(messages, list):
                self.reason = "unsupported_wire"
                return
            self.observed = True
            self.markers = (
                _marker_count(messages)
                + _marker_count(body.get("system"))
                + _marker_count(body.get("tools"))
            )
            stable, self.dynamic_chars = _without_suffix(_strip_markers(messages), self.suffix)
            if stable is None:
                self.reason = "boundary_unknown"
                return
            text = body.get("text")
            output = body.get("output_config")
            self.snapshot = _Snapshot(
                sections={
                    "tools": _json(_strip_markers(body.get("tools"))),
                    "system": _json(_strip_markers(body.get("system"))),
                    "instructions": _json(body.get("instructions")),
                    "response_schema": _json(
                        [
                            body.get("response_format"),
                            text.get("format") if isinstance(text, dict) else None,
                            output.get("format") if isinstance(output, dict) else None,
                        ]
                    ),
                },
                messages=[_json(message) for message in stable],
                route=(
                    str(request.url),
                    body.get("model"),
                    request.headers.get("authorization"),
                    request.headers.get("x-api-key"),
                ),
                cache_key=(body.get("prompt_cache_key"), request.headers.get("x-session-affinity")),
            )
        except Exception:
            # Diagnostics cannot fail an otherwise valid provider request.
            self.reason = "unreadable_request"


class CacheDiagnostics:
    """Append privacy-preserving, per-call cache measurements to a JSONL path.

    The middleware leaves requests, responses, streaming and retries unchanged.
    Missing provider counters remain null. Round-trip duration includes queueing
    and retries; it is not a first-token latency measurement.
    """

    def __init__(self, output_path: str | Path):
        self.output_path = Path(output_path)
        self._series = uuid4().hex
        self._previous: _Snapshot | None = None
        self._sequence = 0
        self._active = 0
        self._overlap_epoch = 0

    async def middleware(self, ctx, nxt):
        from aster.agents.summarization import summary_fork_active

        if getattr(ctx, "filtered_history", False) or summary_fork_active():
            token = _current.set(None)
            try:
                return await nxt(ctx)
            finally:
                _current.reset(token)
        capture = _Capture(_suffix(ctx.messages))
        token = _current.set(capture)
        self._sequence += 1
        sequence = self._sequence
        self._active += 1
        overlapping = self._active > 1
        if overlapping:
            self._overlap_epoch += 1
            self._previous = None
        epoch = self._overlap_epoch
        attached = []

        def observe(request):
            if _current.get() is capture and capture.active and not summary_fork_active():
                capture.suffix = _suffix(ctx.messages)
                capture.observe(request)

        async def observe_async(request):
            observe(request)

        http = getattr(ctx.client, "_http", None)
        for name, hook in (("httpx_sync", observe), ("httpx_async", observe_async)):
            client = getattr(http, name, None)
            if client is not None:
                hooks = client.event_hooks.setdefault("request", [])
                hooks.append(hook)
                attached.append((hooks, hook))
        started = perf_counter()
        result = None
        try:
            result = await nxt(ctx)
            return result
        finally:
            capture.active = False
            for hooks, hook in attached:
                if hook in hooks:
                    hooks.remove(hook)
            _current.reset(token)
            overlap = overlapping or self._active > 1 or epoch != self._overlap_epoch
            self._active -= 1
            try:
                self._record(
                    capture,
                    getattr(result, "response", None),
                    result is not None,
                    sequence,
                    overlap,
                    (perf_counter() - started) * 1000,
                )
            except Exception as exc:
                logger.warning("Could not record cache diagnostics (%s)", type(exc).__name__)

    def _record(self, capture, response, success, sequence, overlap, elapsed):
        usage = getattr(response, "usage", None)

        def reported(name):
            return (
                getattr(usage, name)
                if usage is not None and getattr(usage, f"{name}_reported", False)
                else None
            )

        tokens, cached = reported("input_tokens"), reported("cached_input_tokens")
        if tokens is not None and cached is not None and 0 <= cached <= tokens:
            uncached_input_tokens: int | None = tokens - cached
            cache_hit_ratio: float | None = cached / tokens if tokens > 0 else None
        else:
            uncached_input_tokens = None
            cache_hit_ratio = None
        row = {
            "version": 1,
            "series": self._series,
            "timestamp": datetime.now(UTC).isoformat(),
            "call": sequence,
            "success": success,
            "wire_observed": capture.observed,
            "requests": capture.requests,
            "comparison": capture.reason,
            "matched_prefix_chars": None,
            "stable_prefix_chars": capture.snapshot.chars if capture.snapshot else None,
            "dynamic_suffix_chars": capture.dynamic_chars,
            "marker_count": capture.markers if capture.observed else None,
            "first_difference_section": None,
            "first_difference_message": None,
            "first_difference_char": None,
            "input_tokens": tokens,
            "cached_input_tokens": cached,
            "uncached_input_tokens": uncached_input_tokens,
            "cache_hit_ratio": cache_hit_ratio,
            "cache_write_input_tokens": reported("cache_write_input_tokens"),
            "output_tokens": reported("output_tokens"),
            "cost_usd": usage.cost_usd if usage is not None and usage.cost_known else None,
            "elapsed_ms": round(elapsed, 3),
        }
        if overlap:
            row["comparison"] = "concurrent_calls"
        elif not success:
            row["comparison"] = "call_failed"
        elif capture.requests != 1:
            row["comparison"] = "multiple_requests" if capture.requests else "wire_unobserved"
            self._previous = None
        elif capture.snapshot is not None:
            current = capture.snapshot
            if self._previous is None:
                row["comparison"] = "initial"
            elif self._previous.route != current.route:
                row["comparison"] = "route_changed"
            elif self._previous.cache_key != current.cache_key:
                row["comparison"] = "cache_key_changed"
            else:
                row.update(_difference(self._previous, current))
            self._previous = current
        else:
            self._previous = None
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        except (OSError, ValueError) as exc:
            logger.warning("Could not write cache diagnostics (%s)", type(exc).__name__)
