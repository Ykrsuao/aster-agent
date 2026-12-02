# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPT Chat cache boundaries survive the real LiteLLM and OpenAI wire transforms."""

import copy
import json

import httpx
import pytest

from aster.unifiedllm import CacheBoundary, CompletionClient, RetryConfig


@pytest.fixture
def chat_bodies(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    bodies = []

    def respond(request):
        assert request.url.host == "models.example"
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        bodies.append(body)
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "chat-cache-test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 1, "total_tokens": 21},
            },
        )

    async def send_async(self, request, **kwargs):
        return respond(request)

    monkeypatch.setattr(httpx.Client, "send", lambda self, request, **kwargs: respond(request))
    monkeypatch.setattr(httpx.AsyncClient, "send", send_async)
    return bodies


def _messages(turns):
    messages = [
        {"role": "system", "content": "Stable instructions"},
        {
            "role": "developer",
            "content": [
                {"type": "text", "text": "Stable reference"},
                {"type": "text", "text": "Reference endpoint"},
            ],
        },
        {"role": "user", "content": "Run the task"},
    ]
    for turn in range(turns):
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": f"Working on step {turn}",
                    "tool_calls": [
                        {
                            "id": f"cell-{turn}",
                            "type": "function",
                            "function": {"name": "python_cell", "arguments": '{"code":"1"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": f"cell-{turn}", "content": f"Output {turn}"},
            ]
        )
    return [*messages, CacheBoundary(), {"role": "user", "content": f"Live state: {turns}"}]


def _without_markers(messages):
    result = copy.deepcopy(messages)
    for message in result:
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                block.pop("prompt_cache_breakpoint", None)
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("cache_breakpoint", ["auto", "openai"])
async def test_gpt_chat_preserves_growing_cache_prefix(chat_bodies, asynchronous, cache_breakpoint):
    async with CompletionClient(
        "openai/lingxi/gpt-6.1-sol",
        api_key="test",
        api_base="https://models.example/v1",
        cache_breakpoint=cache_breakpoint,
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    ) as client:
        for turns in (2, 3, 84):
            messages = _messages(turns)
            before = copy.deepcopy(messages)
            if asynchronous:
                await client.acall(messages)
            else:
                client.call(messages)
            assert messages == before

    assert len(chat_bodies) == 3
    for body in chat_bodies:
        assert body["prompt_cache_options"] == {
            "mode": "implicit" if cache_breakpoint == "auto" else "explicit"
        }
        wire = body["messages"]
        assert "aster_cache_boundary" not in json.dumps(body)
        eligible = [i for i, message in enumerate(wire[:-1]) if message["role"] != "assistant"]
        marked = []
        for index, message in enumerate(wire):
            content = message.get("content")
            if not isinstance(content, list):
                continue
            markers = [i for i, block in enumerate(content) if "prompt_cache_breakpoint" in block]
            if markers:
                assert markers == [len(content) - 1]
                assert content[-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
                marked.append(index)
        assert marked == eligible[-80:]
        assert "prompt_cache_breakpoint" not in repr(wire[-1])
        assert "Live state:" in repr(wire[-1])

    for previous, later in zip(chat_bodies, chat_bodies[1:], strict=False):
        prefix = _without_markers(previous["messages"][:-1])
        assert prefix == _without_markers(later["messages"][: len(prefix)])


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("model", "cache_breakpoint", "boundary"),
    [
        ("openai/lingxi/gpt-6.1-sol", None, True),
        ("openai/lingxi/gpt-6.1-sol", "auto", False),
        ("openai/gpt-4o", "auto", True),
        ("openai/nvidia/deepseek-v4", "auto", True),
        ("deepseek/deepseek-chat", "auto", True),
    ],
)
async def test_chat_implicit_cache_compatibility(
    chat_bodies, asynchronous, model, cache_breakpoint, boundary
):
    messages = _messages(1)
    if not boundary:
        messages = [message for message in messages if not isinstance(message, CacheBoundary)]
    before = copy.deepcopy(messages)
    async with CompletionClient(
        model,
        api_key="test",
        api_base="https://models.example/v1",
        cache_breakpoint=cache_breakpoint,
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    ) as client:
        if asynchronous:
            await client.acall(messages)
        else:
            client.call(messages)

    assert messages == before
    assert len(chat_bodies) == 1
    encoded = json.dumps(chat_bodies[0])
    assert "aster_cache_boundary" not in encoded
    assert "prompt_cache_options" not in encoded
    assert "prompt_cache_breakpoint" not in encoded
    assert "cache_control" not in encoded


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "other_model"),
    [
        ("openai/lingxi/gpt-6.1-sol", "openai/nvidia/deepseek-v4"),
        ("openai/nvidia/deepseek-v4", "openai/lingxi/gpt-6.1-sol"),
    ],
)
async def test_chat_auto_cache_tracks_call_model_override(chat_bodies, model, other_model):
    messages = _messages(1)
    async with CompletionClient(
        model,
        api_key="test",
        api_base="https://models.example/v1",
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    ) as client:
        await client.acall(messages)
        await client.acall(messages, model=other_model)
        await client.acall(messages)

    for body, effective_model in zip(chat_bodies, (model, other_model, model), strict=True):
        assert body["model"] == effective_model.removeprefix("openai/")
        explicit = effective_model.endswith("gpt-6.1-sol")
        assert ("prompt_cache_options" in body) is explicit
        assert ("prompt_cache_breakpoint" in json.dumps(body)) is explicit


@pytest.mark.parametrize("assistant_prefix", [False, True])
def test_chat_auto_without_cacheable_prefix_stays_implicit(chat_bodies, assistant_prefix):
    messages = [{"role": "assistant", "content": "Earlier answer"}] if assistant_prefix else []
    messages.extend([CacheBoundary(), {"role": "user", "content": "Live suffix"}])
    with CompletionClient(
        "openai/lingxi/gpt-6.1-sol",
        api_key="test",
        api_base="https://models.example/v1",
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    ) as client:
        client.call(messages)

    body = chat_bodies[0]
    assert "prompt_cache_options" not in body
    assert "prompt_cache_breakpoint" not in json.dumps(body)
    assert len(body["messages"]) == 1 + assistant_prefix
    assert body["messages"][-1]["content"] == [{"type": "text", "text": "Live suffix"}]
    if assistant_prefix:
        assert body["messages"][0] == messages[0]


def test_chat_explicit_cache_preserves_configured_ttl(chat_bodies):
    options = {"ttl": "30m"}
    with CompletionClient(
        "openai/lingxi/gpt-6.1-sol",
        api_key="test",
        api_base="https://models.example/v1",
        extra_body={"prompt_cache_options": options},
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    ) as client:
        client.call(_messages(1))

    assert chat_bodies[0]["prompt_cache_options"] == {"mode": "implicit", "ttl": "30m"}
    assert options == {"ttl": "30m"}


@pytest.mark.asyncio
async def test_codeact_runtime_keeps_gpt_chat_prefix_with_live_context(tmp_path, monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import aster.agent as agent_module
    from tests.integration import test_agent_cache_live as harness

    monkeypatch.setattr(agent_module, "_auto_tracing_attempted", True)
    case = harness.CacheCase(
        "gpt-chat", "openai/lingxi/gpt-6.1-sol", "https://inference-api.nvidia.com/v1"
    )
    bodies = []

    async def respond(self, request, **kwargs):
        assert request.url.path == "/v1/chat/completions"
        index = len(bodies)
        assert index < 4, "unexpected retry or extra model call"
        bodies.append(json.loads(request.content))
        return httpx.Response(200, request=request, json=harness._mock_reply(case, index))

    monkeypatch.setattr(httpx.AsyncClient, "send", respond)
    async with harness._make_client(case, "test") as client:
        await harness._run_agent(case, client, tmp_path / "native-turns.db")

    assert len(bodies) == 4
    for phase, body in enumerate(bodies):
        assert body["prompt_cache_options"] == {"mode": "implicit"}
        messages = body["messages"]
        assert "prompt_cache_breakpoint" not in repr(messages[-1])
        live_state = f'<live_state expr="self._live_state">\n{phase}\n</live_state>'
        assert live_state in messages[-1]["content"][0]["text"]
        for message in messages[:-1]:
            if message["role"] != "assistant":
                assert message["content"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    for previous, later in zip(bodies, bodies[1:], strict=False):
        assert previous["tools"] == later["tools"]
        assert previous["prompt_cache_key"] == later["prompt_cache_key"]
        prefix = _without_markers(previous["messages"][:-1])
        assert prefix == _without_markers(later["messages"][: len(prefix)])
