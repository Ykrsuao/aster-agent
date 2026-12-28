# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache auto policy follows route capabilities and explicit caller modes."""

import copy
import json
from typing import Any

import httpx
import pytest

from aster.unifiedllm import CacheBoundary, CompletionClient, ResponsesClient, RetryConfig


@pytest.fixture
def wire_bodies(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    bodies = []

    def send(self, request, **kwargs):
        assert request.url.host == "models.example"
        body = json.loads(request.content)
        bodies.append(body)
        if request.url.path.endswith("/responses"):
            data = {
                "id": "r",
                "object": "response",
                "created_at": 1,
                "model": body["model"],
                "status": "completed",
                "output": [],
                "usage": {"input_tokens": 10, "output_tokens": 0, "total_tokens": 10},
            }
        else:
            data = {
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            }
        return httpx.Response(200, request=request, json=data)

    monkeypatch.setattr(httpx.Client, "send", send)
    return bodies


def _messages():
    return [
        {"role": "system", "content": "Stable instructions"},
        {"role": "user", "content": "Stable reference"},
        CacheBoundary(),
        {"role": "user", "content": "Live state"},
    ]


@pytest.mark.parametrize("client_type", [CompletionClient, ResponsesClient])
@pytest.mark.parametrize("mode", [None, "implicit", "explicit"])
@pytest.mark.parametrize("extra", [False, True])
def test_cache_auto_preserves_caller_mode(wire_bodies, client_type, mode, extra):
    options = {"prompt_cache_options": {"mode": mode, "ttl": "30m"}} if mode else {}
    if extra:
        options = {"extra_body": options}
    before = copy.deepcopy(options)
    with client_type(
        "openai/lingxi/gpt-6.1-sol",
        api_key="test",
        api_base="https://models.example/v1",
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
        **options,
    ) as client:
        client.call(_messages())
    assert options == before
    body = wire_bodies[0]
    assert body["prompt_cache_options"]["mode"] == (mode or "implicit")
    if mode:
        assert body["prompt_cache_options"]["ttl"] == "30m"
    assert "prompt_cache_breakpoint" in json.dumps(body)
    assert "prompt_cache_breakpoint" not in json.dumps(
        body["input" if client_type is ResponsesClient else "messages"][-1]
    )


@pytest.mark.parametrize(
    "model", ["openai/gpt-4o", "openai/auto/deepseek-v4.1-flash", "deepseek/deepseek-flash"]
)
def test_responses_auto_does_not_inject_unsupported_cache_fields(wire_bodies, model):
    with ResponsesClient(
        model,
        api_key="test",
        api_base="https://models.example/v1",
        drop_params=True,
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    ) as client:
        client.call(_messages())
    assert len(wire_bodies) == 1
    assert "prompt_cache_options" not in wire_bodies[0]
    assert "prompt_cache_breakpoint" not in json.dumps(wire_bodies[0])


@pytest.mark.parametrize("mode", [None, "implicit"])
def test_forced_openai_mapping_keeps_default_and_caller_mode(wire_bodies, mode):
    options = {"prompt_cache_options": {"mode": mode}} if mode else {}
    with ResponsesClient(
        "openai/gpt-6.1-sol",
        api_key="test",
        api_base="https://models.example/v1",
        cache_breakpoint="openai",
        **options,
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    ) as client:
        client.call(_messages())
    assert wire_bodies[0]["prompt_cache_options"]["mode"] == (mode or "explicit")
    assert "prompt_cache_breakpoint" in json.dumps(wire_bodies[0])


@pytest.mark.parametrize("client_type", [CompletionClient, ResponsesClient])
@pytest.mark.parametrize(
    "model",
    [
        "gemini/gemini-2.5-pro",
        "vertex_ai/gemini-2.5-pro",
        "deepseek/deepseek-chat",
        "openai/local-llama",
    ],
)
def test_auto_unsupported_dialects_consume_only_boundary(client_type, model):
    messages = _messages()
    with client_type(model, api_key="test", api_base="https://models.example/v1") as client:
        wire, _, enabled = client._prepare_cache_boundary(
            messages, responses=client_type is ResponsesClient
        )
    assert enabled is False
    assert wire == [message for message in messages if not isinstance(message, CacheBoundary)]


def test_responses_auto_uses_effective_call_route(wire_bodies):
    with ResponsesClient(
        "openai/gpt-6.1-sol",
        api_key="test",
        api_base="https://models.example/v1",
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    ) as client:
        client.call(_messages(), model="deepseek/deepseek-flash")
        client.call(_messages())
    assert "prompt_cache_options" not in wire_bodies[0]
    assert "prompt_cache_breakpoint" not in json.dumps(wire_bodies[0])
    assert wire_bodies[1]["prompt_cache_options"] == {"mode": "implicit"}


def test_anthropic_chat_gateway_marks_the_last_tool_content_block(wire_bodies):
    with CompletionClient(
        "openai/azure/anthropic/claude-sonnet-4-5",
        api_key="test",
        api_base="https://models.example/v1",
    ) as client:
        client.call(
            [
                {"role": "tool", "tool_call_id": "call_1", "content": "Result"},
                CacheBoundary(),
                {"role": "user", "content": "Live state"},
            ]
        )
    result, live = wire_bodies[0]["messages"]
    assert result["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in result and "cache_control" not in json.dumps(live)


@pytest.mark.parametrize("cache_breakpoint", ["auto", "openai"])
def test_responses_preserves_system_checkpoint_when_history_grows(wire_bodies, cache_breakpoint):
    system = {"role": "system", "content": "Reusable system instructions"}
    first_user = {"role": "user", "content": "First user message"}
    with ResponsesClient(
        "openai/gpt-6.1-sol",
        api_key="test",
        api_base="https://models.example/v1",
        cache_breakpoint=cache_breakpoint,
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    ) as client:
        client.call([system, CacheBoundary(), first_user])
        client.call([system, first_user, CacheBoundary(), {"role": "user", "content": "Next"}])
        client.call([system, *([first_user] * 80), CacheBoundary(), first_user])

    first, second, long = wire_bodies
    assert all("instructions" not in body for body in wire_bodies)
    assert first["input"][0] == second["input"][0]
    assert second["input"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert second["input"][1]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert "prompt_cache_breakpoint" not in json.dumps(second["input"][-1])
    assert long["input"][0] == {
        "role": "system",
        "content": [{"type": "input_text", "text": system["content"]}],
    }
    assert json.dumps(long["input"]).count('"prompt_cache_breakpoint"') == 80


@pytest.mark.parametrize("extra", [False, True])
def test_responses_checkpoint_keeps_existing_explicit_instructions_precedence(wire_bodies, extra):
    config: dict[str, Any] = {"instructions": "Configured instructions"}
    if extra:
        config = {"extra_body": config}
    with ResponsesClient(
        "openai/gpt-6.1-sol",
        api_key="test",
        api_base="https://models.example/v1",
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
        **config,
    ) as client:
        client.call(_messages())

    body = wire_bodies[0]
    assert body["instructions"] == ("Configured instructions" if extra else "Stable instructions")
    assert body["input"][0]["role"] == "user"


def test_extra_body_mode_takes_precedence_without_losing_root_options(wire_bodies):
    with ResponsesClient(
        "openai/gpt-6.1-sol",
        api_key="test",
        api_base="https://models.example/v1",
        prompt_cache_options={"mode": "explicit", "ttl": "30m"},
        extra_body={"prompt_cache_options": {"mode": "implicit"}},
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    ) as client:
        client.call(_messages())
    assert wire_bodies[0]["prompt_cache_options"] == {"mode": "implicit", "ttl": "30m"}
