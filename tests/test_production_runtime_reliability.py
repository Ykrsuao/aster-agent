# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Stage 2 production runtime reliability hardening."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel, ValidationError

from aster import Agent, CodeActStrategy, PredictStrategy, strategy
from aster.config import (
    CaptureConfig,
    CodeActConfig,
    PredictConfig,
    ReflexionConfig,
    TruncationConfig,
)
from aster.errors import GenerationError
from aster.llm_types import LLMResponse, LLMUsage, ToolCall
from aster.runtime.hooks import (
    CompositeInstrumentationHooks,
    call_after_hook,
    call_before_hook,
    set_hooks,
)
from aster.strategies.pure_python import PurePythonStrategy
from aster.strategies.reflexion import ReflexionStrategy
from aster.unifiedllm import FakeLLMClient, ResponsesClient
from aster.unifiedllm._provider_helpers import _collect_async
from aster.unifiedllm.retry import is_non_retryable_api_error, sync_retry, with_retry
from aster.unifiedllm.retry_config import RetryConfig


class _StatusError(Exception):
    def __init__(self, message: str, status_code: int, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers or {}


class _PredictOut(BaseModel):
    value: int


class TestRetryHardening:
    def test_retry_config_validation_and_529_default(self):
        cfg = RetryConfig()
        assert 529 in cfg.retryable_status_codes

        with pytest.raises(ValidationError):
            RetryConfig(max_retries=-1)
        with pytest.raises(ValidationError):
            RetryConfig(base_delay=math.nan)
        with pytest.raises(ValidationError):
            RetryConfig(max_delay=math.inf)
        with pytest.raises(ValidationError):
            RetryConfig(jitter_factor=1.5)
        with pytest.raises(ValidationError):
            RetryConfig(total_timeout=0.0)

    @pytest.mark.asyncio
    async def test_with_retry_retries_529_honors_retry_after_and_tags_exhausted(self):
        slept: list[float] = []

        async def fake_sleep(delay: float) -> None:
            slept.append(delay)

        attempts = 0

        async def fail_529():
            nonlocal attempts
            attempts += 1
            raise _StatusError("overloaded", status_code=529, headers={"Retry-After": "4"})

        cfg = RetryConfig(
            max_retries=2,
            base_delay=0.1,
            max_delay=3.0,
            jitter_factor=0.0,
            rate_limit_extra_retries=0,
        )
        with patch("aster.unifiedllm.retry.asyncio.sleep", side_effect=fake_sleep):
            with pytest.raises(_StatusError) as exc_info:
                await with_retry(fail_529, config=cfg)

        assert attempts == 3
        # Retry-After=4 is capped by max_delay=3.0
        assert slept == [3.0, 3.0]
        assert is_non_retryable_api_error(exc_info.value)

    def test_sync_retry_respects_total_timeout(self):
        attempts = 0

        def fail_503():
            nonlocal attempts
            attempts += 1
            raise _StatusError("unavailable", status_code=503)

        cfg = RetryConfig(
            max_retries=5,
            base_delay=10.0,
            max_delay=10.0,
            jitter_factor=0.0,
            total_timeout=0.5,
        )
        with pytest.raises(_StatusError) as exc_info:
            sync_retry(fail_503, config=cfg)

        assert attempts == 1
        assert is_non_retryable_api_error(exc_info.value)

    @pytest.mark.asyncio
    async def test_codeact_and_pure_python_do_not_amplify_non_retryable_4xx(self):
        calls = 0

        async def fail_401(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            raise _StatusError("invalid api key", status_code=401)

        llm = FakeLLMClient()

        class A(Agent, llm=llm):
            @strategy(CodeActStrategy(config=CodeActConfig(max_retries=3)))
            async def run_codeact(self) -> str:
                """Do work."""
                ...

            @strategy(PurePythonStrategy(max_retries=3))
            async def run_pure(self) -> str:
                """Do work."""
                ...

        agent = A()
        with patch.object(llm, "acall", side_effect=fail_401):
            with pytest.raises(GenerationError):
                await agent.run_codeact()
        assert calls == 1

        calls = 0
        with patch.object(llm, "acall", side_effect=fail_401):
            with pytest.raises(GenerationError):
                await agent.run_pure()
        assert calls == 1

    @pytest.mark.asyncio
    async def test_codeact_enforces_max_tool_calls(self):
        responses = iter(
            [
                LLMResponse(
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        ToolCall(id="c1", name="execute_python", arguments='{"code": "x = 1"}')
                    ],
                ),
                LLMResponse(
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=[
                        ToolCall(id="c2", name="execute_python", arguments='{"code": "x = 2"}')
                    ],
                ),
            ]
        )
        llm = FakeLLMClient()

        class A(Agent, llm=llm):
            @strategy(CodeActStrategy(config=CodeActConfig(max_tool_calls=1, max_iterations=10)))
            async def work(self) -> int:
                """Return an integer."""
                ...

        agent = A()
        with patch.object(llm, "acall", side_effect=lambda *_a, **_kw: next(responses)):
            with pytest.raises(GenerationError, match="max_tool_calls=1"):
                await agent.work()


class TestCancellationAndResourceCleanup:
    @pytest.mark.asyncio
    async def test_hooks_propagate_active_task_cancellation_and_isolate_rogue_errors(self):
        class _CancellingHook:
            def before_generation(self, **_kwargs):
                raise asyncio.CancelledError

            def after_generation(self, **_kwargs):
                raise asyncio.CancelledError

        class _BoomHook:
            def before_generation(self, **_kwargs):
                raise RuntimeError("boom")

        # Ordinary exceptions are isolated
        set_hooks(_BoomHook())  # type: ignore[arg-type]
        try:
            assert call_before_hook("before_generation") is None
        finally:
            set_hooks(None)

        # Without an active task cancel, a rogue CancelledError from a hook is isolated
        set_hooks(_CancellingHook())  # type: ignore[arg-type]
        try:
            assert call_before_hook("before_generation") is None
            call_after_hook("after_generation", None)
        finally:
            set_hooks(None)

        # When the running task IS being cancelled, CancelledError must propagate
        async def _cancelled_runner():
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            set_hooks(_CancellingHook())  # type: ignore[arg-type]
            try:
                call_before_hook("before_generation")
            finally:
                set_hooks(None)

        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(_cancelled_runner())

        async def _cancelled_composite():
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            comp = CompositeInstrumentationHooks(_CancellingHook())  # type: ignore[arg-type]
            comp.before_generation(
                agent=None,
                method_name="m",
                strategy="s",
                generation_id="g1",
                parent_generation_id=None,
                strategy_kwargs={},
            )

        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(_cancelled_composite())

    @pytest.mark.asyncio
    async def test_collect_async_closes_stream_on_mid_stream_error(self):
        import litellm

        closed = False

        class _FakeStream(litellm.CustomStreamWrapper):
            def __init__(self):
                self.logging_obj = None

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise RuntimeError("mid-stream disconnect")

            async def aclose(self):
                nonlocal closed
                closed = True

        stream = _FakeStream()
        with pytest.raises(RuntimeError, match="mid-stream disconnect"):
            await _collect_async(stream)
        assert closed

    @pytest.mark.asyncio
    async def test_agent_aclose_closes_alias_cache_clients_only(self):
        shared_llm = FakeLLMClient()
        shared_closed = False

        async def _mark_shared_closed():
            nonlocal shared_closed
            shared_closed = True

        shared_llm.aclose = _mark_shared_closed  # type: ignore[method-assign]

        class A(Agent, llm=shared_llm):
            pass

        agent = A()
        owned_client = MagicMock()
        owned_client.aclose = AsyncMock()
        agent._strategy_llm_alias_cache = {"fast": owned_client}  # type: ignore[attr-defined]

        await agent.aclose()

        owned_client.aclose.assert_awaited_once()
        assert agent._strategy_llm_alias_cache == {}  # type: ignore[attr-defined]
        assert not shared_closed

    @pytest.mark.asyncio
    async def test_file_backed_stdout_temp_file_cleaned_on_agent_aclose(self):
        llm = FakeLLMClient()

        class A(Agent, llm=llm):
            pass

        agent = A(
            truncation=TruncationConfig(capture=CaptureConfig(max_stdout=100, file_backed=True))
        )
        # Produce stdout large enough to trigger file-backed spill
        res = await agent.runtime.execute_code("print('A' * 500)")
        assert res.success
        import re

        match = re.search(r"is in:\s*(.+)", res.stdout)
        assert match is not None
        spilled = Path(match.group(1).strip())
        assert spilled.exists()
        await agent.aclose()
        assert not spilled.exists()


class TestBudgetAndStrategyFixes:
    @pytest.mark.asyncio
    async def test_responses_client_records_token_usage_metric(self):
        client = ResponsesClient(model="gpt-4o", retry_config=RetryConfig(max_retries=0))
        fake_raw = SimpleNamespace(
            id="resp_1",
            output=[
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello"}],
                }
            ],
            usage=SimpleNamespace(input_tokens=12, output_tokens=5, total_tokens=17),
            status="completed",
        )
        recorded: list[tuple[str, LLMUsage]] = []

        with (
            patch(
                "aster.unifiedllm._responses_client._run_async_provider_call",
                new=AsyncMock(return_value=fake_raw),
            ),
            patch(
                "aster.unifiedllm.unifiedllm._record_llm_metric",
                side_effect=lambda name, val: recorded.append((name, val)),
            ),
        ):
            await client.acall([{"role": "user", "content": "hi"}])

        assert len(recorded) == 1
        assert recorded[0][0] == "token_usage"
        assert recorded[0][1].total_tokens == 17

    @pytest.mark.asyncio
    async def test_predict_recovers_raw_response_on_premature_parse_error(self):
        err = json.JSONDecodeError("bad json", "{not json", 1)
        err._aster_raw_response = LLMResponse(content="{not json")  # type: ignore[attr-defined]

        llm = FakeLLMClient()

        class A(Agent, llm=llm):
            @strategy(PredictStrategy(config=PredictConfig(max_retries=2)))
            async def extract(self) -> _PredictOut:
                """Extract value."""
                ...

        agent = A()
        error_events: list[str] = []
        agent.event_manager.on("Error", lambda ev: error_events.append(ev.content))
        with patch.object(llm, "acall", side_effect=err):
            with pytest.raises(GenerationError):
                await agent.extract()

        assert len(error_events) == 1
        assert "{not json" in error_events[0]
        assert "(llm_response was None)" not in error_events[0]

    @pytest.mark.asyncio
    async def test_reflexion_allows_none_result_and_handles_bad_reflection_output(self):
        class _NoneBase(CodeActStrategy):
            async def execute(self, runtime, call):
                return None

        llm = FakeLLMClient()

        class A(Agent, llm=llm):
            @strategy(
                ReflexionStrategy(
                    base=_NoneBase(),
                    config=ReflexionConfig(max_iterations=1),
                )
            )
            async def do_nothing(self) -> None:
                """Return None."""
                ...

        agent = A()
        with patch.object(
            llm, "acall", side_effect=json.JSONDecodeError("bad reflection", "oops", 0)
        ):
            result = await agent.do_nothing()
        assert result is None

    @pytest.mark.asyncio
    async def test_retry_caps_retry_after_at_zero_max_delay_and_bounds_hung_call(self):
        from aster.unifiedllm.retry import _compute_retry_delay

        class _RateLimitErr(Exception):
            status_code = 429
            response = SimpleNamespace(headers={"Retry-After": "3600"})

        zero_cfg = RetryConfig(max_delay=0.0, base_delay=0.0, jitter_factor=0.0)
        assert _compute_retry_delay(_RateLimitErr(), 0, zero_cfg, is_rate_limit=True) == 0.0

        async def _hang():
            await asyncio.sleep(5)

        with pytest.raises(TimeoutError):
            await with_retry(_hang, config=RetryConfig(max_retries=2, total_timeout=0.05))

    @pytest.mark.asyncio
    async def test_collect_async_preserves_original_error_when_aclose_fails(self):
        import litellm

        from aster.unifiedllm._provider_helpers import _collect_async

        class _FailingCloseStream(litellm.CustomStreamWrapper):
            def __init__(self):
                pass

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise RuntimeError("upstream boom")

            async def aclose(self):
                raise OSError("broken close")

        with pytest.raises(RuntimeError, match="upstream boom"):
            await _collect_async(_FailingCloseStream())

    @pytest.mark.asyncio
    async def test_composite_hook_activate_exits_entered_managers_on_active_cancel(self):
        from contextlib import contextmanager

        from aster.runtime.hooks import CompositeInstrumentationHooks

        exited: list[str] = []

        class _FirstHook:
            def before_agent_call(self, **kwargs):
                return "ctx1"

            @contextmanager
            def activate_agent_call(self, context):
                try:
                    yield
                finally:
                    exited.append("first")

        class _CancellingHook:
            def before_agent_call(self, **kwargs):
                return "ctx2"

            def activate_agent_call(self, context):
                task = asyncio.current_task()
                assert task is not None
                task.cancel()
                raise asyncio.CancelledError()

        comp = CompositeInstrumentationHooks(_FirstHook(), _CancellingHook())
        ctx = comp.before_agent_call(
            agent=None, method_name="m", args=(), kwargs={}, call_id="c1", parent_call_id=None
        )

        async def _run():
            with comp.activate_agent_call(ctx):
                pass

        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(_run())
        assert exited == ["first"]
