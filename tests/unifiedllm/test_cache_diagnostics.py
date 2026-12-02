# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache diagnostics observe serialized requests without retaining them in reports."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from aster.unifiedllm import CacheBoundary, CompletionClient, ResponsesClient, RetryConfig, Tool
from aster.unifiedllm.cache_diagnostics import CacheDiagnostics
from aster.unifiedllm.unifiedllm import _ClientHttp


def _reply(style, *, usage=True):
    if style == "responses":
        result = {
            "id": "private-response-id",
            "object": "response",
            "created_at": 1,
            "model": "gpt-5.6",
            "status": "completed",
            "output": [],
        }
        counters = {
            "input_tokens": 100,
            "output_tokens": 5,
            "total_tokens": 105,
            "input_tokens_details": {"cached_tokens": 80},
        }
    elif style == "anthropic":
        result = {
            "id": "private-response-id",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "OK"}],
            "stop_reason": "end_turn",
        }
        counters = {"input_tokens": 20, "output_tokens": 5, "cache_read_input_tokens": 80}
    else:
        result = {
            "id": "private-response-id",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "OK"},
                    "finish_reason": "stop",
                }
            ],
        }
        counters = {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": 80},
        }
    if usage:
        result["usage"] = counters
    return result


@pytest.fixture
def client_factory(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    def factory(style="chat", respond=None, *, usage=True):
        def default_response(request):
            return httpx.Response(200, json=_reply(style, usage=usage))

        monkeypatch.setattr(
            _ClientHttp,
            "_httpx_hardening",
            staticmethod(lambda: {"transport": httpx.MockTransport(respond or default_response)}),
        )
        cls = ResponsesClient if style == "responses" else CompletionClient
        return cls(
            "anthropic/claude-sonnet-4-5" if style == "anthropic" else "openai/gpt-5.6",
            api_key="private-api-key",
            api_base="https://models.example/v1",
            retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
        )

    return factory


def _messages(live="first", stable="private-stable-text"):
    return [
        {"role": "system", "content": "Stable instructions"},
        {"role": "user", "content": stable},
        CacheBoundary(),
        {"role": "user", "content": f"<context>\n{live}\n</context>"},
    ]


async def _call(diagnostics, client, messages=None, *, filtered=False, **params):
    ctx = SimpleNamespace(
        client=client,
        messages=messages or _messages(),
        params=params,
        response=None,
        filtered_history=filtered,
    )

    async def call(current):
        current.response = await client.acall(current.messages, **current.params)
        return current

    return await diagnostics.middleware(ctx, call)


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("style", ["chat", "responses", "anthropic"])
async def test_wire_prefix_and_live_suffix_are_measured_without_content(
    client_factory, tmp_path, style
):
    path = tmp_path / "diagnostics.jsonl"
    diagnostics = CacheDiagnostics(path)
    async with client_factory(style) as client:
        await _call(diagnostics, client, _messages("one"), prompt_cache_key="private-key")
        await _call(diagnostics, client, _messages("two"), prompt_cache_key="private-key")
        await _call(
            diagnostics,
            client,
            _messages("three", "changed-reference"),
            prompt_cache_key="private-key",
        )
        assert client._http.httpx_async.event_hooks["request"] == []
        assert client._http.httpx_sync.event_hooks["request"] == []

    first, second, third = _rows(path)
    assert first["series"] == second["series"] == third["series"]
    assert first["timestamp"].endswith("+00:00")
    assert first["comparison"] == "initial"
    assert second["comparison"] == "stable"
    assert second["matched_prefix_chars"] == first["stable_prefix_chars"]
    assert second["dynamic_suffix_chars"] > 0
    assert second["marker_count"] > 0
    assert second["input_tokens"] == 100
    assert second["cached_input_tokens"] == 80
    assert second["uncached_input_tokens"] == 20
    assert second["cache_hit_ratio"] == 0.8
    assert second["elapsed_ms"] >= 0
    assert third["comparison"] == "changed"
    assert third["first_difference_section"] == "messages"
    assert third["first_difference_message"] >= 0
    assert third["first_difference_char"] >= 0
    encoded = path.read_text(encoding="utf-8")
    for secret in (
        "private-",
        "Stable instructions",
        "changed-reference",
        "models.example",
        "gpt-5.6",
        "claude",
    ):
        assert secret not in encoded


async def test_tool_change_is_reported_before_history(client_factory, tmp_path):
    path = tmp_path / "tools.jsonl"
    diagnostics = CacheDiagnostics(path)

    def helper(value: str) -> str:
        return value

    async with client_factory() as client:
        await _call(
            diagnostics, client, tools=[Tool(name="helper", description="first", callable=helper)]
        )
        await _call(
            diagnostics, client, tools=[Tool(name="helper", description="second", callable=helper)]
        )
    row = _rows(path)[1]
    assert row["comparison"] == "changed"
    assert row["first_difference_section"] == "tools"
    assert row["first_difference_message"] is None


async def test_missing_usage_and_unmapped_suffix_are_unknown(client_factory, tmp_path):
    path = tmp_path / "unknown.jsonl"
    diagnostics = CacheDiagnostics(path)
    async with client_factory(usage=False) as client:
        await _call(diagnostics, client, [{"role": "user", "content": "No boundary"}])
    row = _rows(path)[0]
    assert row["wire_observed"] is True
    assert row["comparison"] == "boundary_unknown"
    for key in (
        "input_tokens",
        "cached_input_tokens",
        "uncached_input_tokens",
        "cache_hit_ratio",
        "cost_usd",
        "stable_prefix_chars",
    ):
        assert row[key] is None, (key, row)


async def test_failure_removes_hooks_and_keeps_error_text_private(client_factory, tmp_path):
    path = tmp_path / "failure.jsonl"
    diagnostics = CacheDiagnostics(path)
    async with client_factory() as client:
        ctx = SimpleNamespace(
            client=client, messages=_messages(), params={}, filtered_history=False
        )

        async def fail(current):
            raise RuntimeError("private-failure-detail")

        with pytest.raises(RuntimeError, match="private-failure-detail"):
            await diagnostics.middleware(ctx, fail)
        assert client._http.httpx_async.event_hooks["request"] == []
        assert client._http.httpx_sync.event_hooks["request"] == []
    row = _rows(path)[0]
    assert row["success"] is False
    assert row["wire_observed"] is False
    assert row["marker_count"] is None
    assert "private-failure-detail" not in path.read_text(encoding="utf-8")


async def test_concurrent_agents_on_shared_client_do_not_mix_requests(client_factory, tmp_path):
    count = 0
    ready = asyncio.Event()

    async def respond(request):
        nonlocal count
        count += 1
        if count == 2:
            ready.set()
        await ready.wait()
        return httpx.Response(200, json=_reply("chat"))

    paths = [tmp_path / "first.jsonl", tmp_path / "second.jsonl"]
    probes = [CacheDiagnostics(path) for path in paths]
    async with client_factory(respond=respond) as client:
        await asyncio.gather(
            *[
                _call(probe, client, _messages(stable=f"agent-{i}"))
                for i, probe in enumerate(probes)
            ]
        )
        await _call(probes[0], client, _messages("later", "agent-0"))
        assert client._http.httpx_async.event_hooks["request"] == []
    assert [row["requests"] for row in _rows(paths[0])] == [1, 1]
    assert _rows(paths[0])[1]["comparison"] == "stable"
    assert _rows(paths[1])[0]["requests"] == 1
    assert _rows(paths[0])[0]["series"] != _rows(paths[1])[0]["series"]


async def test_cache_key_change_resets_baseline_and_filtered_calls_do_not(client_factory, tmp_path):
    path = tmp_path / "keys.jsonl"
    diagnostics = CacheDiagnostics(path)
    async with client_factory() as client:
        await _call(diagnostics, client, prompt_cache_key="first-private-key")
        await _call(diagnostics, client, prompt_cache_key="second-private-key")
        await _call(diagnostics, client, _messages(stable="unrelated"), filtered=True)
        await _call(diagnostics, client, prompt_cache_key="second-private-key")
    assert [row["comparison"] for row in _rows(path)] == ["initial", "cache_key_changed", "stable"]


async def test_overlapping_calls_in_one_observer_do_not_create_a_false_baseline(
    client_factory, tmp_path
):
    count = 0
    ready = asyncio.Event()

    async def respond(request):
        nonlocal count
        count += 1
        if count == 2:
            ready.set()
        await ready.wait()
        return httpx.Response(200, json=_reply("chat"))

    path = tmp_path / "overlap.jsonl"
    diagnostics = CacheDiagnostics(path)
    async with client_factory(respond=respond) as client:
        await asyncio.gather(_call(diagnostics, client), _call(diagnostics, client))
        await _call(diagnostics, client)
    assert [row["comparison"] for row in _rows(path)] == [
        "concurrent_calls",
        "concurrent_calls",
        "initial",
    ]


async def test_route_change_and_failed_output_write_are_observational(client_factory, tmp_path):
    path = tmp_path / "route.jsonl"
    diagnostics = CacheDiagnostics(path)
    async with client_factory() as first, client_factory() as second:
        await _call(diagnostics, first)
        await _call(diagnostics, second)
        assert _rows(path)[1]["comparison"] == "stable"
        await _call(diagnostics, second, extra_headers={"Authorization": "another-private-key"})
        assert _rows(path)[2]["comparison"] == "route_changed"
        diagnostics.output_path = tmp_path
        assert (await _call(diagnostics, second)).response.content == "OK"
        assert second._http.httpx_async.event_hooks["request"] == []


async def test_summary_fork_does_not_replace_foreground_baseline(client_factory, tmp_path):
    from aster.agents.summarization import _in_summary_fork

    path = tmp_path / "summary.jsonl"
    diagnostics = CacheDiagnostics(path)
    async with client_factory() as client:
        await _call(diagnostics, client)
        token = _in_summary_fork.set(True)
        try:
            await _call(diagnostics, client, _messages(stable="summary-only-data"))
        finally:
            _in_summary_fork.reset(token)
        await _call(diagnostics, client)
    assert [row["comparison"] for row in _rows(path)] == ["initial", "stable"]


async def test_cancellation_removes_request_hooks(client_factory, tmp_path):
    path = tmp_path / "cancel.jsonl"
    entered = asyncio.Event()
    diagnostics = CacheDiagnostics(path)
    async with client_factory() as client:
        ctx = SimpleNamespace(client=client, messages=_messages(), filtered_history=False)

        async def wait(current):
            entered.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(diagnostics.middleware(ctx, wait))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert client._http.httpx_async.event_hooks["request"] == []
    assert _rows(path)[0]["success"] is False


async def test_oversized_request_is_unknown(client_factory, tmp_path, monkeypatch):
    import aster.unifiedllm.cache_diagnostics as module

    monkeypatch.setattr(module, "_MAX_BYTES", 16)
    path = tmp_path / "large.jsonl"
    async with client_factory() as client:
        await _call(CacheDiagnostics(path), client)
    row = _rows(path)[0]
    assert row["comparison"] == "payload_too_large"
    assert row["marker_count"] is None
    assert row["stable_prefix_chars"] is None


async def test_rewritten_live_suffix_is_not_guessed(client_factory, tmp_path):
    path = tmp_path / "rewrite.jsonl"
    diagnostics = CacheDiagnostics(path)
    async with client_factory() as client:
        ctx = SimpleNamespace(client=client, messages=_messages(), filtered_history=False)

        async def rewrite(current):
            current.response = await client.acall(_messages("changed-by-inner-middleware"))
            return current

        await diagnostics.middleware(ctx, rewrite)
    row = _rows(path)[0]
    assert row["wire_observed"] is True
    assert row["comparison"] == "boundary_unknown"
    assert row["stable_prefix_chars"] is None


@pytest.mark.parametrize("style", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize("remove_tail", [False, True])
async def test_suffix_is_observed_after_inner_middleware_edits(
    client_factory, tmp_path, style, remove_tail
):
    path = tmp_path / "delta.jsonl"
    diagnostics = CacheDiagnostics(path)
    async with client_factory(style) as client:
        await _call(diagnostics, client)
        ctx = SimpleNamespace(client=client, messages=_messages(), filtered_history=False)

        async def compact(current):
            if remove_tail:
                current.messages.pop()
            else:
                current.messages[-1] = {"role": "user", "content": "<context>\nx\n</context>"}
            current.response = await client.acall(current.messages)
            return current

        await diagnostics.middleware(ctx, compact)

    first, second = _rows(path)
    assert second["wire_observed"] is True
    assert second["comparison"] == "stable"
    assert second["matched_prefix_chars"] == first["stable_prefix_chars"]
    if remove_tail:
        assert second["dynamic_suffix_chars"] == 0
    else:
        assert 0 < second["dynamic_suffix_chars"] < first["dynamic_suffix_chars"]


async def test_streaming_observer_and_usage_survive_diagnostics(client_factory, tmp_path):
    from aster.unifiedllm.streaming import observe_stream
    from tests.unifiedllm.test_observed_stream_usage import USAGE, _sse

    def respond(request):
        body = json.loads(request.content)
        assert body["stream"] is True
        assert body["stream_options"]["include_usage"] is True
        return httpx.Response(
            200, text=_sse(True, model="gpt-5.6"), headers={"content-type": "text/event-stream"}
        )

    path = tmp_path / "stream.jsonl"
    seen = []
    async with client_factory(respond=respond) as client:
        with observe_stream(lambda kind, value: seen.append(kind)):
            result = await _call(CacheDiagnostics(path), client)
        assert result.response.content == "streamed answer"
        assert client._http.httpx_async.event_hooks["request"] == []
    assert "chat" in seen
    row = _rows(path)[0]
    assert row["requests"] == 1
    assert row["input_tokens"] == USAGE["prompt_tokens"]
    assert row["cached_input_tokens"] == USAGE["prompt_tokens_details"]["cached_tokens"]
