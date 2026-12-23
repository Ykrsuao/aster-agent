# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider call execution, stream collection, usage extraction, and response parsing helpers."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import math
import re
from collections.abc import Callable, Coroutine, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal

from aster.llm_types import LLMUsage, ToolCall
from aster.task_budget import TaskBudgetError, current_task_budget, task_budget_activity

from ._http_client import _record_admission_observation, _record_llm_metric
from .admission import _current_admission_controller, _run_admitted_attempt
from .streaming import emit_stream

if TYPE_CHECKING:
    import litellm

logger = logging.getLogger(__name__)

_USAGE_COUNTERS = (
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "reasoning_tokens",
)


class _ResponseUsageObservation:
    """Retain only usage provenance from a request's pre-normalization response."""

    def __init__(self, logger_fn: Any = None) -> None:
        self.logger_fn = logger_fn
        self.usage: LLMUsage | None = None

    def __call__(self, details: Mapping[str, Any]) -> None:
        if details.get("log_event_type") == "post_api_call":
            raw = details.get("original_response")
            try:
                if isinstance(raw, str):
                    raw = json.loads(raw)
                if isinstance(raw, Mapping):
                    # Observed missing usage differs from never observing the response.
                    self.usage = LLMUsage.from_provider(raw.get("usage") or {})
            except TypeError, ValueError, OverflowError:
                # Telemetry must not interfere with the response or the caller's logger.
                pass
        if callable(self.logger_fn):
            self.logger_fn(details)

    def apply(self, response: Any) -> None:
        hidden = getattr(response, "_hidden_params", None)
        if (
            self.usage is not None
            and isinstance(hidden, dict)
            and "aster_input_tokens_reported" not in hidden
        ):
            # Stream collectors already record provenance at their own SDK boundary.
            for name in _USAGE_COUNTERS:
                hidden[f"aster_{name}_reported"] = getattr(self.usage, f"{name}_reported")
            if not (
                self.usage.cost_known
                or (self.usage.input_tokens_reported and self.usage.output_tokens_reported)
            ):
                hidden["aster_cost_unavailable"] = True


@contextmanager
def _reported_stream_tokens(raw: Any) -> Iterator[dict[str, int]]:
    """Observe SDK usage before LiteLLM replaces missing fields and zeros."""
    from ._litellm import litellm

    reported: dict[str, int] = {}
    create_chunk = getattr(raw, "chunk_creator", None)
    if not callable(create_chunk):
        yield reported
        return

    def field(value: Any, name: str) -> Any:
        return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)

    def observed_chunk(chunk: Any) -> Any:
        value = field(chunk, "usage")
        if value is None:
            value = field(field(chunk, "message"), "usage")
        for target, names in (
            ("prompt_tokens", ("prompt_tokens", "input_tokens")),
            ("completion_tokens", ("completion_tokens", "output_tokens")),
        ):
            for name in names:
                count = field(value, name)
                if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                    # This upstream type has already replaced missing fields
                    # with zero. Its positive counts are usable; zero's source
                    # is no longer distinguishable, so retain unknown status.
                    if count == 0 and isinstance(value, litellm.Usage):
                        continue
                    reported[target] = count
                    break
        # Anthropic's iterator normalizes usage before chunk_creator runs. Its
        # cumulative provider mapping retains fields omitted by later deltas.
        native_usage = getattr(getattr(raw, "completion_stream", None), "_cumulative_usage", None)
        source = native_usage if isinstance(native_usage, Mapping) else value
        observed = LLMUsage.from_provider(source)
        if observed is not None:
            for name in _USAGE_COUNTERS[2:]:
                count = getattr(observed, name)
                if (
                    getattr(observed, f"{name}_reported")
                    and count >= 0
                    and (count > 0 or not isinstance(source, litellm.Usage))
                ):
                    reported[name] = count
        return create_chunk(chunk=chunk)

    # This wrapper belongs to one request. Restore its adapter even when the
    # request fails or is cancelled; no SDK or LiteLLM global is patched.
    raw.chunk_creator = observed_chunk
    try:
        yield reported
    finally:
        raw.chunk_creator = create_chunk


def _complete_stream_usage(
    raw: Any,
    result: Any,
    reported: dict[str, int],
    *,
    chunks: list[Any],
    messages: list[dict[str, Any]] | None,
) -> None:
    """Keep actual counters and known prices while retaining core token fallbacks."""
    from ._litellm import litellm

    hidden = getattr(result, "_hidden_params", None)
    provider_usage = getattr(result, "usage", None)
    if not isinstance(hidden, dict) or provider_usage is None:
        return
    original = LLMUsage.from_provider(provider_usage)
    if (
        reported.get("prompt_tokens") == 0
        and original is not None
        and (original.cached_input_tokens > 0 or original.cache_write_input_tokens > 0)
    ):
        # A native adapter may add cache tokens to its provider's input count.
        # Without that provenance, zero must not replace the normalized total.
        reported = {key: value for key, value in reported.items() if key != "prompt_tokens"}
    hidden["aster_input_tokens_reported"] = "prompt_tokens" in reported
    hidden["aster_output_tokens_reported"] = "completion_tokens" in reported
    for name in _USAGE_COUNTERS[2:]:
        hidden[f"aster_{name}_reported"] = name in reported
    complete = "prompt_tokens" in reported and "completion_tokens" in reported
    # Keep explicit zeros and provider-specific normalization (including cache
    # accounting). SDK-normalized missing fields also become zero in newer
    # builders, so request estimates separately, without any usage-bearing
    # chunks, and only fill counters the provider omitted.
    corrected: dict[str, Any] = {
        key: value
        for key, value in reported.items()
        if key in ("prompt_tokens", "completion_tokens") and value == 0
    }
    missing = [
        key
        for key in ("prompt_tokens", "completion_tokens")
        if key not in reported and not getattr(provider_usage, key, None)
    ]
    if missing:
        unmetered_chunks = []
        for chunk in chunks:
            unmetered = chunk.model_copy(update={"usage": None})
            unmetered._hidden_params = {
                key: value for key, value in chunk._hidden_params.items() if key != "usage"
            }
            unmetered_chunks.append(unmetered)
        try:
            estimate = litellm.stream_chunk_builder(unmetered_chunks, messages=messages)
            estimate_usage = getattr(estimate, "usage", None)
            if estimate_usage is not None:
                corrected.update({key: getattr(estimate_usage, key, 0) for key in missing})
        except Exception:
            logger.debug("Stream token estimates unavailable")
    if corrected:
        corrected["total_tokens"] = corrected.get(
            "prompt_tokens", provider_usage.prompt_tokens or 0
        ) + corrected.get("completion_tokens", provider_usage.completion_tokens or 0)
    # LiteLLM may stamp its own estimate onto usage.cost. Retain the original
    # upstream amount, including zero, before deciding whether billing is known.
    if not any(getattr(chunk, "usage", None) is not None for chunk in chunks):
        # A builder can mistake its hidden fallback usage for an upstream quote.
        hidden["upstream_usage_cost"] = None
    if "upstream_usage_cost" in hidden:
        corrected["cost"] = hidden["upstream_usage_cost"]
    result.usage = provider_usage.model_copy(update=corrected)
    hidden.pop("response_cost", None)
    hidden["aster_cost_unavailable"] = not complete
    usage = _extract_usage(result)
    if usage is None or usage.cost_known or not complete:
        return
    # Reuse the stream's original request pricing context (including custom
    # prices and cache/service-tier rules). The upstream calculator otherwise
    # prefers provider_response_model even when the requested route is unknown.
    logging_obj = getattr(raw, "logging_obj", None)
    calculate = getattr(logging_obj, "_response_cost_calculator", None)
    if logging_obj is None or not callable(calculate):
        return
    priced = result.model_copy(update={"model": logging_obj.model})
    priced._hidden_params = {
        key: value for key, value in hidden.items() if key != "provider_response_model"
    }
    try:
        amount = calculate(priced)
    except Exception:
        logger.debug("Stream cost unavailable")
        return
    if (
        isinstance(amount, (int, float))
        and not isinstance(amount, bool)
        and math.isfinite(amount)
        and amount >= 0
    ):
        hidden["response_cost"] = float(amount)


def _collect_sync(
    raw: Any, *, messages: list[dict[str, Any]] | None = None
) -> litellm.ModelResponse:
    """Consume a sync streaming or non-streaming litellm response, returning ModelResponse."""
    from ._litellm import litellm

    # Tracing wraps the provider stream; read through the wrapper so its span
    # completes, and take usage and pricing state from the provider stream.
    stream, raw = raw, getattr(raw, "provider_stream", raw)
    if isinstance(raw, litellm.CustomStreamWrapper):
        with _reported_stream_tokens(raw) as reported:
            chunks = list(stream)
        result = litellm.stream_chunk_builder(
            chunks, messages=messages, logging_obj=getattr(raw, "logging_obj", None)
        )
        if result is None:
            raise ValueError("stream_chunk_builder returned None for empty stream")
        if not isinstance(result, litellm.ModelResponse):
            raise TypeError(f"Expected ModelResponse, got {type(result)}")
        _complete_stream_usage(raw, result, reported, chunks=chunks, messages=messages)
        return result
    if not isinstance(raw, litellm.ModelResponse):
        raise TypeError(f"Expected ModelResponse, got {type(raw)}")
    return raw


def _with_sdk_retries(client: Any, max_retries: int) -> Any:
    """Return a per-call copy of an OpenAI SDK client with its own retry setting.

    LiteLLM writes ``max_retries`` onto the SDK client it is given, so a shared
    client would let concurrent calls change each other's retry budget. The
    copy keeps the same HTTP pool. Other client types are returned unchanged.
    """
    with_options = getattr(client, "with_options", None)
    return with_options(max_retries=max_retries) if callable(with_options) else client


async def _collect_async(
    raw: Any, *, messages: list[dict[str, Any]] | None = None
) -> litellm.ModelResponse:
    """Consume an async streaming or non-streaming litellm response, returning ModelResponse."""
    from ._litellm import litellm

    # Tracing wraps the provider stream; read through the wrapper so its span
    # completes, and take usage and pricing state from the provider stream.
    stream, raw = raw, getattr(raw, "provider_stream", raw)
    if isinstance(raw, litellm.CustomStreamWrapper):
        chunks = []
        try:
            with _reported_stream_tokens(raw) as reported:
                async for chunk in stream:  # type: ignore[attr-defined]
                    chunks.append(chunk)
                    emit_stream("chat", chunk)
        finally:
            close = getattr(stream, "aclose", None) or getattr(raw, "aclose", None)
            if callable(close):
                try:
                    close_res = close()
                    if inspect.isawaitable(close_res):
                        await asyncio.wait_for(asyncio.shield(close_res), timeout=2.0)
                except BaseException:
                    logger.debug("Failed to close provider stream in _collect_async", exc_info=True)
        result = litellm.stream_chunk_builder(
            chunks, messages=messages, logging_obj=getattr(raw, "logging_obj", None)
        )
        if result is None:
            raise ValueError("stream_chunk_builder returned None for empty stream")
        if not isinstance(result, litellm.ModelResponse):
            raise TypeError(f"Expected ModelResponse, got {type(result)}")
        _complete_stream_usage(raw, result, reported, chunks=chunks, messages=messages)
        return result
    if not isinstance(raw, litellm.ModelResponse):
        raise TypeError(f"Expected ModelResponse, got {type(raw)}")
    return raw


async def _collect_responses_async(raw: Any) -> Any:
    """Keep the terminal Responses object, observing deltas before it arrives."""
    if isinstance(getattr(raw, "output", None), list) or not hasattr(raw, "__aiter__"):
        return raw
    final = None
    try:
        async for event in raw:
            emit_stream("responses", event)
            kind = event.get("type") if isinstance(event, dict) else getattr(event, "type", None)
            if kind in {"response.completed", "response.incomplete", "response.failed"}:
                final = event.get("response") if isinstance(event, dict) else event.response
            elif kind == "error":
                raise RuntimeError("The model stream reported an error")
    finally:
        close = getattr(raw, "aclose", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result
    if final is None:
        raise ValueError("Model stream ended without a terminal response")
    if isinstance(final, dict):
        from ._litellm import litellm

        final = litellm.ResponsesAPIResponse(**final)
    return final


async def _run_async_provider_call[T](
    call: Callable[[], Coroutine[Any, Any, T]],
    *,
    request_timeout: float | None,
) -> T:
    """Run one provider attempt, holding admission through its actual exit.

    Acquisition happens before the provider task is created, so cancelling a
    queued caller cannot dispatch abandoned work.  Once dispatched, the
    provider task owns the permit and releases it in ``finally``.  Shielding
    keeps that accounting correct when the caller is cancelled while remote
    work or a stream is still active.

    ``request_timeout`` bounds the whole attempt, stream included. On expiry it
    cancels the task and raises TimeoutError. None disables it.
    """
    budget = current_task_budget()
    if budget is not None:
        async with task_budget_activity(budget):
            return await _run_budgeted_async_provider_call(call, request_timeout=request_timeout)

    admission_controller = _current_admission_controller()
    if admission_controller is None:
        return await _await_provider_task(asyncio.create_task(call()), request_timeout)

    permit = await admission_controller.acquire(_record_admission_observation)
    if permit is None:
        return await _await_provider_task(asyncio.create_task(call()), request_timeout)

    try:
        task = asyncio.create_task(_run_admitted_attempt(call, permit))
    except BaseException:
        permit.release()
        raise

    return await _await_provider_task(task, request_timeout)


def _budget_usage(raw_response: Any) -> LLMUsage | None:
    # Normalization accepts strings/floats for compatibility. Accounting must not
    # turn malformed provider counters into smaller, apparently known integers.
    raw = getattr(raw_response, "usage", None)
    if raw is not None and hasattr(raw, "model_dump"):
        raw = raw.model_dump(exclude_unset=True)
    for aliases in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
        values = [
            raw.get(key) if isinstance(raw, Mapping) else getattr(raw, key, None) for key in aliases
        ]
        value = next((item for item in values if item is not None), None)
        if type(value) is not int or value < 0:
            return None
    try:
        return _extract_usage(raw_response)
    except TypeError, ValueError, OverflowError:
        return None


def _validate_budget_retries(api_params: dict[str, Any]) -> None:
    if current_task_budget() is not None:
        if any(api_params.get(key, 0) not in (None, 0) for key in ("max_retries", "num_retries")):
            raise TaskBudgetError(
                "Task budgets require SDK retries disabled (max_retries=0); use RetryConfig."
            )
        api_params["max_retries"] = 0
        client = api_params.get("client")
        if client is not None:
            api_params["client"] = _with_sdk_retries(client, 0)


def _run_sync_provider_call[T](call: Callable[[], T]) -> T:
    budget = current_task_budget()
    if budget is None:
        return call()
    if budget.limits.time_seconds is not None:
        raise TaskBudgetError(
            "Time-limited tasks require cancellable provider calls; use acall() instead of call()."
        )
    with budget.active():
        attempt = budget.reserve()
        try:
            response = call()
        except BaseException:
            budget.settle(attempt, None)
            raise
        budget.settle(attempt, _budget_usage(response))
        return response


async def _run_budgeted_async_provider_call[T](
    call: Callable[[], Coroutine[Any, Any, T]], *, request_timeout: float | None
) -> T:
    budget = current_task_budget()
    assert budget is not None
    controller = _current_admission_controller()
    while True:
        budget.check()
        permit = await controller.acquire(_record_admission_observation) if controller else None
        try:
            # This durable write is after admission and before provider dispatch.
            attempt = budget.try_reserve()
        except BaseException:
            if permit is not None:
                permit.release()
            raise
        if attempt is None:
            if permit is not None:
                permit.release()
            await budget.wait_settled()
            continue
        break

    started = False

    async def run_attempt() -> T:
        nonlocal started
        started = True
        # The provider owns settlement and active time, even if its shielded
        # caller leaves. Its independent deadline also performs cancellation.
        async with task_budget_activity(budget, check=False):
            try:
                response = await call()
            except BaseException:
                budget.settle(attempt, None)
                raise
            budget.settle(attempt, _budget_usage(response))
            return response

    operation = _run_admitted_attempt(run_attempt, permit) if permit else run_attempt()
    try:
        task = asyncio.create_task(operation)
    except BaseException:
        operation.close()
        if permit is not None:
            permit.release()
        budget.abandon_before_dispatch(attempt)
        raise
    budget.track_provider(task)

    def never_started(_task: asyncio.Task[T]) -> None:
        if not started:
            if permit is not None:
                permit.release()
            budget.abandon_before_dispatch(attempt)

    task.add_done_callback(never_started)
    return await _await_provider_task(task, request_timeout)


async def _await_provider_task[T](task: asyncio.Task[T], request_timeout: float | None) -> T:
    """Await a shielded provider task, bounded by ``request_timeout`` if set.

    The deadline is armed on the task, not on this await, so it still fires
    after the caller cancels. A caller cancel raises CancelledError, even when
    it lands with the deadline.
    """
    task.add_done_callback(_consume_async_provider_result)
    if request_timeout is None:
        return await asyncio.shield(task)

    timed_out = False

    def _on_deadline() -> None:
        nonlocal timed_out
        if not task.done():
            timed_out = True
            task.cancel()

    handle = asyncio.get_running_loop().call_later(request_timeout, _on_deadline)
    task.add_done_callback(lambda _done: handle.cancel())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if timed_out and (current is None or not current.cancelling()):
            raise TimeoutError from None
        raise


def _consume_async_provider_result(task: asyncio.Task[Any]) -> None:
    try:
        task.result()
    except BaseException:
        pass


def _map_completion_finish_reason(
    raw_response: Any,
) -> Literal["stop", "tool_calls", "length", "error"]:
    """Map a Chat-Completions provider finish_reason onto LLMResponse.finish_reason.

    litellm/OpenAI report the provider's stop condition on
    ``raw_response.choices[0].finish_reason``. We surface ``"length"`` (output
    tokens exhausted) and ``"error"`` (e.g. ``content_filter``) so downstream
    logic (e.g. CodeAct's max-tokens abort) can react.
    """
    raw = None
    try:
        raw = raw_response.choices[0].finish_reason
    except AttributeError, IndexError, TypeError:
        raw = None

    if raw == "length":
        return "length"
    if raw == "tool_calls":
        return "tool_calls"
    if raw in ("content_filter", "error"):
        return "error"
    return "stop"


def _map_responses_finish_reason(
    raw_response: Any,
) -> Literal["stop", "tool_calls", "length", "error"]:
    """Map a Responses-API response onto LLMResponse.finish_reason.

    The Responses API reports truncation via ``status == "incomplete"`` with
    ``incomplete_details.reason == "max_output_tokens"`` (rather than a
    per-choice finish_reason). A ``status == "failed"`` response is surfaced as
    ``"error"``.
    """
    status = getattr(raw_response, "status", None)

    if status == "incomplete":
        details = getattr(raw_response, "incomplete_details", None)
        reason = getattr(details, "reason", None)
        if reason is None and isinstance(details, dict):
            reason = details.get("reason")
        if reason == "max_output_tokens":
            return "length"
        return "error"
    if status == "failed":
        return "error"
    return "stop"


def _finish_reason_for_tool_calls(
    provider_finish_reason: Literal["stop", "tool_calls", "length", "error"],
) -> Literal["tool_calls", "length", "error"]:
    """Keep provider failure/truncation authoritative over parsed tool calls."""
    if provider_finish_reason in ("length", "error"):
        return provider_finish_reason
    return "tool_calls"


def _extract_usage(raw_response: Any) -> LLMUsage | None:
    """Normalize provider usage plus LiteLLM's per-response cost metadata."""
    provider_usage = getattr(raw_response, "usage", None)
    hidden = getattr(raw_response, "_hidden_params", None)
    if (
        provider_usage is not None
        and isinstance(hidden, Mapping)
        and "upstream_usage_cost" in hidden
    ):
        # A stamped usage.cost is LiteLLM's bill, not an upstream quote. Keep
        # cost_usd and other provider fields intact while restoring its source.
        if hasattr(provider_usage, "model_dump"):
            provider_usage = provider_usage.model_dump(exclude_unset=True)
        elif hasattr(provider_usage, "_asdict"):
            provider_usage = provider_usage._asdict()
        if isinstance(provider_usage, Mapping):
            provider_usage = {**provider_usage, "cost": hidden["upstream_usage_cost"]}
        else:
            provider_usage = copy.copy(provider_usage)
            provider_usage.cost = hidden["upstream_usage_cost"]
    usage = LLMUsage.from_provider(provider_usage)
    if usage is None:
        return None

    if isinstance(hidden, Mapping):
        presence = {
            f"{name}_reported": hidden[f"aster_{name}_reported"]
            for name in _USAGE_COUNTERS
            if isinstance(hidden.get(f"aster_{name}_reported"), bool)
        }
        if presence:
            usage = usage.model_copy(update=presence)
        if hidden.get("aster_cost_unavailable") is True:
            return usage
    if usage.cost_known:
        return usage
    response_cost = hidden.get("response_cost") if isinstance(hidden, Mapping) else None
    if response_cost is None:
        return usage
    if (
        isinstance(response_cost, bool)
        or not isinstance(response_cost, (int, float))
        or not math.isfinite(response_cost)
        or response_cost < 0
    ):
        logger.warning("Ignoring malformed LiteLLM response_cost metadata: %r", response_cost)
        return usage
    return usage.model_copy(update={"cost_usd": float(response_cost), "cost_known": True})


def _extract_reasoning_and_usage(raw_response: Any) -> tuple[str | None, LLMUsage | None]:
    """Extract reasoning and normalized usage from a raw LLM response."""
    reasoning = None

    # Extract reasoning (o1-style or DeepSeek/QwQ)
    if hasattr(raw_response, "choices") and raw_response.choices:
        msg = raw_response.choices[0].message
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)

    return reasoning, _extract_usage(raw_response)


def _item_field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _extract_xml_tool_calls(content: str) -> list[ToolCall]:
    """Extract tool calls from XML format used by Nemotron/NIM models.

    vLLM's hermes parser expects JSON inside <tool_call> but these models output:
        <tool_call><function=name><parameter=p>v</parameter>...</function></tool_call>

    This is called as a fallback when raw_tool_calls is empty but content has <tool_call>.
    """
    import uuid as _uuid

    tool_calls = []
    tool_call_pattern = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)

    for match in tool_call_pattern.finditer(content):
        block = match.group(1).strip()

        # Try JSON format first (standard hermes: {"name": ..., "arguments": ...})
        try:
            import json as _json

            data = _json.loads(block)
            name = data.get("name", "")
            args = _json.dumps(data.get("arguments", data.get("parameters", {})))
            if name:
                tool_calls.append(
                    ToolCall(id=f"call_{_uuid.uuid4().hex[:8]}", name=name, arguments=args)
                )
            continue
        except ValueError, TypeError:
            pass

        # XML format: <function=name><parameter=p1>v1</parameter>...</function>
        func_match = re.match(r"<function=([^>]+)>(.*?)</function>", block, re.DOTALL)
        if not func_match:
            continue

        func_name = func_match.group(1).strip()
        params_block = func_match.group(2)
        params: dict[str, str] = {}
        for param_match in re.finditer(
            r"<parameter=([^>]+)>(.*?)</parameter>", params_block, re.DOTALL
        ):
            params[param_match.group(1).strip()] = param_match.group(2).strip()

        import json as _json

        tool_calls.append(
            ToolCall(
                id=f"call_{_uuid.uuid4().hex[:8]}", name=func_name, arguments=_json.dumps(params)
            )
        )

    return tool_calls


def _extract_think_tags(content: str) -> tuple[str, str | None]:
    """Response cleanup: extract <think>...</think> tags from content.

    Returns (cleaned_content, reasoning) where:
    - cleaned_content is the content with think tags removed
    - reasoning is the extracted thinking content (or None if no tags found)

    Handles both complete tags and malformed tags (missing opening tag due to litellm bug).
    """
    # Pattern for complete <think>...</think> tags
    think_pattern = r"<think>(.*?)</think>"
    match = re.search(think_pattern, content, re.DOTALL)

    if match:
        reasoning = match.group(1).strip()
        cleaned = re.sub(think_pattern, "", content, flags=re.DOTALL).strip()
        _record_llm_metric("think_tag_extracted")
        return cleaned, reasoning

    # Handle malformed case: content starts with thinking and ends with </think>
    # (litellm bug strips opening <think> but leaves closing </think>)
    if "</think>" in content:
        parts = content.split("</think>", 1)
        if len(parts) == 2:
            reasoning = parts[0].strip()
            cleaned = parts[1].strip()
            _record_llm_metric("malformed_think_tag_fixed")
            return cleaned, reasoning

    return content, None


# The output schema of the native-output call running in this context, read by
# the request hooks below. A ContextVar keeps concurrent calls separate.
_NATIVE_OUTPUT_CONTRACT: ContextVar[dict[str, Any] | None] = ContextVar(
    "aster_native_output_contract", default=None
)


def _check_native_output_request(request):
    """httpx request hook: verify the outgoing body still has the expected schema.

    Raises ``ValueError`` (which stops the request) if
    ``output_config.format`` is missing or differs from the schema built for
    this call, or if another output format or tools were added. Requests
    outside a native-output call are not checked. This is one module-level
    function, so a shared httpx client gets a single hook that keeps no ASTER
    client alive; the expected schema comes from the ContextVar set by the
    active call's ``_native_output_request_scope``.
    """
    expected = _NATIVE_OUTPUT_CONTRACT.get()
    if expected is None:
        return
    wire = json.loads(request.content)
    output = wire.get("output_config")
    if (
        not isinstance(output, dict)
        or output.get("format") != expected
        or any(
            key in wire
            for key in (
                "response_format",
                "output_format",
                "text_format",
                "text.format",
                "tools",
                "tool_choice",
            )
        )
        or isinstance(wire.get("text"), dict)
        and "format" in wire["text"]
    ):
        raise ValueError(
            "Native output_config.format schema was changed or dropped before send; "
            "generic structured-output carriers are not permitted"
        )


async def _acheck_native_output_request(request):
    """Async version of ``_check_native_output_request`` for ``httpx.AsyncClient``."""
    _check_native_output_request(request)
