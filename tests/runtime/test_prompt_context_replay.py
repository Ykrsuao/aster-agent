# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Only final, verified dynamic suffixes may become conversational history."""

import json
from unittest.mock import MagicMock

import httpx
import pytest

from aster import Agent, Context, strategy
from aster.config import CodeActConfig
from aster.context_blocks.formatter import OpenAIProviderFormatter
from aster.context_blocks.models import BlockMetadata, ResolvedBlock, Role
from aster.context_blocks.renderer import render_context
from aster.context_blocks.renderers.cached import CachedBlockFormatter
from aster.llm_types import CacheBoundary, LLMResponse, ToolCall
from aster.runtime.actor import _current_llm_var, _current_method_var
from aster.runtime.hooks import hooks_scope
from aster.strategies import PredictStrategy
from aster.strategies.codeact_v2 import CodeActV2
from aster.unifiedllm import CompletionClient, FakeLLMClient, RetryConfig
from aster.unifiedllm.unifiedllm import _ClientHttp


@pytest.fixture
def runtime_calls(monkeypatch):
    import aster.agent as agent_module

    monkeypatch.setattr(agent_module, "_auto_tracing_attempted", True)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    bodies = []
    codes = ["self._live = 'PRIVATE_STATE_SENTINEL_B'; print('advanced')", "return_result('done')"]

    def respond(request):
        body = json.loads(request.content)
        index = len(bodies)
        assert index < len(codes), "unexpected retry or extra call"
        bodies.append(body)
        return httpx.Response(
            200,
            json={
                "id": f"response-{index}",
                "object": "chat.completion",
                "created": 0,
                "model": "gateway-deepseek",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"cell-{index}",
                                    "type": "function",
                                    "function": {
                                        "name": "python_cell",
                                        "arguments": json.dumps({"code": codes[index]}),
                                    },
                                }
                            ],
                        },
                    }
                ],
            },
        )

    monkeypatch.setattr(
        _ClientHttp,
        "_httpx_hardening",
        staticmethod(lambda: {"transport": httpx.MockTransport(respond)}),
    )
    return bodies


class ReplayAgent(Agent):
    def __init__(self, llm):
        super().__init__(llm=llm)
        self._live = "PRIVATE_STATE_SENTINEL_A"
        self.context["live"] = Context(expr="self._live")
        self.context["unchanged"] = Context("UNCHANGED_CONTEXT_SENTINEL")

    @strategy(CodeActV2(config=CodeActConfig(prefill=None, max_iterations=3)))
    async def task(self) -> str:
        """Advance the state once and return done."""
        ...


def _client():
    return CompletionClient(
        "openai/gateway-deepseek",
        api_key="test",
        api_base="https://models.example/v1",
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    )


@pytest.mark.parametrize("mode", ["fast", "redact", "after-response-edit"])
async def test_runtime_replays_only_context_seen_after_middleware(runtime_calls, mode):
    async with _client() as client:
        agent = ReplayAgent(client)

        async def replace_suffix(ctx, nxt):
            assert isinstance(ctx.messages[-2], CacheBoundary)
            if mode == "redact":
                ctx.messages[-1] = {
                    "role": "user",
                    "content": f"<context>\nredacted-{len(runtime_calls)}\n</context>",
                }
            result = await nxt(ctx)
            if mode == "after-response-edit":
                ctx.messages[-1] = {"role": "user", "content": "<context>\nnever-sent\n</context>"}
            return result

        if mode != "fast":
            agent.event_manager.intercept("llm_call", replace_suffix)
        try:
            assert await agent.task() == "done"
            turns = [
                event for event in agent.event_manager.values() if isinstance(event, LLMResponse)
            ]
            assert len(turns) == 2
            first, later = [body["messages"] for body in runtime_calls]
            assert first == later[: len(first)]
            assert turns[0].dynamic_context == first[-1]["content"]
            assert turns[0].replay_dynamic_context is True
            if mode == "redact":
                assert "PRIVATE_STATE_SENTINEL_A" not in json.dumps(runtime_calls)
                assert "PRIVATE_STATE_SENTINEL_A" not in turns[0].dynamic_context
                assert "redacted-0" in later[len(first) - 1]["content"]
                assert "redacted-1" in later[-1]["content"]
            else:
                assert "PRIVATE_STATE_SENTINEL_A" in first[-1]["content"]
                assert "PRIVATE_STATE_SENTINEL_B" in later[-1]["content"]
                assert "never-sent" not in json.dumps(runtime_calls)
                assert "UNCHANGED_CONTEXT_SENTINEL" in first[-1]["content"]
                assert "UNCHANGED_CONTEXT_SENTINEL" not in later[-1]["content"]
                assert json.dumps(later).count("UNCHANGED_CONTEXT_SENTINEL") == 1
        finally:
            await agent.aclose()


@pytest.mark.parametrize("invalid", ["no-boundary", "embedded-envelope", "wrong-role"])
async def test_arbitrary_context_text_is_not_promoted_to_replay(runtime_calls, invalid):
    async with _client() as client:
        agent = ReplayAgent(client)

        async def replace_suffix(ctx, nxt):
            if invalid == "no-boundary":
                ctx.messages = [
                    message for message in ctx.messages if not isinstance(message, CacheBoundary)
                ]
            role = "system" if invalid == "wrong-role" else "user"
            text = "<context>\nuntrusted-user-envelope\n</context>"
            if invalid == "embedded-envelope":
                text = "ordinary user text\n" + text
            ctx.messages[-1] = {"role": role, "content": text}
            return await nxt(ctx)

        agent.event_manager.intercept("llm_call", replace_suffix)
        try:
            assert await agent.task() == "done"
            turns = [
                event for event in agent.event_manager.values() if isinstance(event, LLMResponse)
            ]
            assert len(turns) == 2
            assert all(getattr(event, "replay_dynamic_context", False) is False for event in turns)
            assert json.dumps(runtime_calls[-1]["messages"]).count("untrusted-user-envelope") == 1
        finally:
            await agent.aclose()


async def test_filtered_response_does_not_replay_its_context(runtime_calls):
    from aster.runtime.event_query import EventQuery

    async with _client() as client:
        agent = ReplayAgent(client)

        def filter_history(event):
            if event.turn_number == 2:
                agent.event_manager.set_event_query(EventQuery.by_type("Task"))

        agent.event_manager.on("BeforeTurn", filter_history)
        try:
            assert await agent.task() == "done"
            assert "PRIVATE_STATE_SENTINEL_A" in json.dumps(runtime_calls[0])
            assert "PRIVATE_STATE_SENTINEL_A" not in json.dumps(runtime_calls[1])
            assert not any(
                message["role"] == "assistant" for message in runtime_calls[1]["messages"]
            )
            assert "PRIVATE_STATE_SENTINEL_B" in runtime_calls[1]["messages"][-1]["content"]
        finally:
            await agent.aclose()


async def test_short_circuit_response_does_not_claim_unsent_context(runtime_calls):
    async with _client() as client:
        agent = ReplayAgent(client)

        async def short_circuit(ctx, nxt):
            ctx.response = LLMResponse(
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCall(
                        id="short",
                        name="python_cell",
                        arguments='{"code":"return_result(\'done\')"}',
                    )
                ],
            )
            return ctx

        agent.event_manager.intercept("llm_call", short_circuit)
        try:
            assert await agent.task() == "done"
            assert runtime_calls == []
            turn = next(
                event for event in agent.event_manager.values() if isinstance(event, LLMResponse)
            )
            assert turn.replay_dynamic_context is False
            assert "PRIVATE_STATE_SENTINEL_A" in turn.dynamic_context
            assert "PRIVATE_STATE_SENTINEL_A" not in repr(_render_response(turn).output)
        finally:
            await agent.aclose()


def _render_response(turn):
    return render_context(
        [
            ResolvedBlock(
                key="instructions",
                content="stable",
                role=Role.SYSTEM,
                metadata=BlockMetadata(static=True),
            ),
            ResolvedBlock(key="turn", content="", role=Role.ASSISTANT, event=turn),
            ResolvedBlock(key="live", content="current", role=Role.SYSTEM),
        ],
        block_formatter=CachedBlockFormatter(),
        provider_formatter=OpenAIProviderFormatter(),
    )


@pytest.mark.parametrize("replay", [False, True])
def test_legacy_telemetry_requires_explicit_replay_permission(replay):
    turn = LLMResponse(
        content="answer",
        dynamic_context="<context>\narchived-context\n</context>",
        replay_dynamic_context=replay,
    )
    # Exercise the durable representation too; legacy archives default to False.
    payload = turn.model_dump(mode="json")
    if not replay:
        payload.pop("replay_dynamic_context")
    turn = LLMResponse.model_validate_json(json.dumps(payload))
    assert turn.replay_dynamic_context is replay
    rendered = _render_response(turn)
    messages = rendered.output
    assert ("archived-context" in repr(messages)) is replay
    without = _render_response(turn.model_copy(update={"replay_dynamic_context": False}))
    assert rendered.stats.events_chars == without.stats.events_chars + (
        len(turn.dynamic_context) if replay else 0
    )
    if replay:
        index = next(i for i, message in enumerate(messages) if message is turn)
        assert messages[index - 1] == {"role": "user", "content": turn.dynamic_context}


def test_incomplete_tool_batch_does_not_replay_its_context():
    turn = LLMResponse(
        content="",
        finish_reason="tool_calls",
        tool_calls=[ToolCall(id="missing", name="python_cell", arguments='{"code":"1"}')],
        dynamic_context="<context>\nhidden-incomplete-state\n</context>",
        replay_dynamic_context=True,
    )
    rendered = _render_response(turn)
    messages = rendered.output
    assert not any(message is turn for message in messages)
    assert "hidden-incomplete-state" not in repr(messages)
    without = _render_response(turn.model_copy(update={"replay_dynamic_context": False}))
    assert rendered.stats.events_chars == without.stats.events_chars


async def test_nested_middleware_generation_preserves_each_requests_context_stats(monkeypatch):
    import aster.agent as agent_module

    monkeypatch.setattr(agent_module, "_auto_tracing_attempted", True)
    client = FakeLLMClient(
        scripted_responses=[LLMResponse(content="answer") for _ in range(3)],
        strict_exhaustion=True,
    )
    agent = Agent(llm=client)
    agent.context["stable"] = Context("Stable", prefix=True)
    agent.context["large"] = Context("x" * 10000)
    nested = False

    async def handle():
        pass

    async def middleware(ctx, nxt):
        nonlocal nested
        if not nested:
            nested = True
            await agent.runtime.generate()
        return await nxt(ctx)

    llm_token = _current_llm_var.set(client)
    method_token = _current_method_var.set(handle)
    try:
        await agent.runtime.generate()
        agent.event_manager.intercept("llm_call", middleware)
        observer = MagicMock()
        with hooks_scope(observer):
            await agent.runtime.generate()

        observations = [call.kwargs for call in observer.on_messages_built.call_args_list]
        assert len(observations) == 2
        for observed in observations:
            assert isinstance(observed["messages"][-1], CacheBoundary)
            static_chars = sum(
                len(message.content or "")
                for message in observed["rendered_messages"]
                if message.role == Role.SYSTEM
            )
            assert observed["context_stats"].context_blocks_chars == static_chars
        assert agent.runtime._last_context_stats == observations[-1]["context_stats"]
    finally:
        _current_llm_var.reset(llm_token)
        _current_method_var.reset(method_token)
        await agent.aclose()


@pytest.mark.asyncio
async def test_dispatched_unchanged_context_is_not_recorded_as_sent(monkeypatch):
    import aster.agent as agent_module

    monkeypatch.setattr(agent_module, "_auto_tracing_attempted", True)
    client = FakeLLMClient(
        scripted_responses=[LLMResponse(content='"ok"'), LLMResponse(content='"ok"')],
        strict_exhaustion=True,
    )

    class AgentWithFixedContext(Agent, llm=client):
        def __init__(self):
            super().__init__()
            self.context["fixed"] = Context("same state")

        @strategy(PredictStrategy())
        async def answer(self) -> str:
            """Answer with the fixed context."""
            ...

    agent = AgentWithFixedContext()
    try:
        assert await agent.answer() == "ok"
        assert await agent.answer() == "ok"
        turns = [event for event in agent.event_manager.values() if isinstance(event, LLMResponse)]
        assert len(turns) == 2
        assert turns[0].dynamic_context
        assert turns[0].replay_dynamic_context is True
        assert turns[1].dynamic_context == ""
        assert turns[1].replay_dynamic_context is False
    finally:
        await agent.aclose()
