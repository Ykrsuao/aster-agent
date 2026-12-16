# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in saved-model + real microVM regression; see MODEL_SANDBOX_LIVE.md.

PYTEST_DONT_REWRITE keeps pytest assertion helpers out of the guest namespace.
"""

from __future__ import annotations

from aster import hidden

with hidden:
    import ast
    import asyncio
    import json
    import logging
    import os

    import httpx
    import pytest
    from opentelemetry.trace import INVALID_SPAN, use_span

    import aster.agent as agent_module
    from aster import Agent
    from aster.agentdoc.visibility import filter_mro_module_globals
    from aster.config.strategy_config import CodeActConfig
    from aster.layered_config import load_layered_yaml
    from aster.runtime.hooks import hooks_scope
    from aster.runtime.sandbox import SandboxConfig
    from aster.runtime.sandbox.microsandbox_executor import SandboxedExecutor
    from aster.strategies import CodeActStrategy
    from aster.task_budget import TaskBudget, TaskBudgetLimits, task_budget_scope
    from aster.unifiedllm import HttpConfig, LLMResponse, RetryConfig, ToolCall
    from aster.unifiedllm.registry import get_llm_client, get_registry_config, reload_registry

    _CODE = "answer = self.add_numbers(19, 23)\nprint(answer)"
    _TIMEOUT = 600


@hidden
class _Probe(Agent):
    _helper_calls: int = 0

    def add_numbers(self, left: int, right: int) -> int:
        """Add the fixed synthetic operands."""
        assert (type(left), type(right), left, right) == (int, int, 19, 23)
        assert self._helper_calls == 0
        self._helper_calls += 1
        return left + right

    async def arithmetic(self) -> int:
        """Use exactly two tool calls on separate turns.

        First call execute_python with exactly this code:
        answer = self.add_numbers(19, 23)
        print(answer)

        After observing its output, call return_result with result equal to 42.
        Do not import, inspect the environment, read files, or run other code.
        """
        ...


@hidden
class _NoHooks:
    def __bool__(self):
        return False


@hidden
def _guard(response, phase):
    assert len(response.tool_calls) == 1, "Expected one approved tool call"
    call = response.tool_calls[0]
    arguments = json.loads(call.arguments)
    if phase == 0:
        assert call.name == "execute_python" and set(arguments) == {"code"}
        assert ast.dump(ast.parse(arguments["code"])) == ast.dump(ast.parse(_CODE))
    else:
        assert phase == 1 and call.name == "return_result"
        assert set(arguments) == {"result"}
        assert type(arguments["result"]) is int and arguments["result"] == 42


@hidden
def _response(name, arguments):
    return LLMResponse(
        tool_calls=[ToolCall(id="synthetic", name=name, arguments=json.dumps(arguments))]
    )


@hidden
@pytest.mark.parametrize(
    "name,arguments,phase,accepted",
    [
        ("execute_python", {"code": _CODE}, 0, True),
        ("return_result", {"result": 42}, 1, True),
        ("execute_python", {"code": _CODE + "\nimport os"}, 0, False),
        ("execute_python", {"code": "print(self._llm.config)"}, 0, False),
        ("execute_python", {"code": "print(self.add_numbers(18, 24))"}, 0, False),
        ("return_result", {"result": 42}, 0, False),
        ("return_result", {"result": 42.0}, 1, False),
        ("execute_python", {"code": _CODE, "extra": True}, 0, False),
    ],
)
def test_model_sandbox_guard(name, arguments, phase, accepted):
    response = _response(name, arguments)
    if accepted:
        _guard(response, phase)
    else:
        with pytest.raises(AssertionError):
            _guard(response, phase)


@hidden
def test_model_sandbox_hides_host_configuration():
    assert set(filter_mro_module_globals(_Probe)) <= {"annotations", "hidden"}
    response = _response("execute_python", {"code": _CODE})
    response = LLMResponse(tool_calls=response.tool_calls * 2)
    with pytest.raises(AssertionError):
        _guard(response, 0)


@hidden
async def _exercise(client, workspace, monkeypatch, progress):
    strategy = CodeActStrategy(
        config=CodeActConfig(
            execution_backend="sandbox",
            sandbox=SandboxConfig(
                backend="microsandbox",
                workspace=str(workspace),
                network=False,
                require=True,
                startup_timeout_s=360,
                broker_timeout_s=10,
                recovery="disabled",
            ),
            prefill=None,
            cell_timeout=10,
            max_iterations=2,
            max_retries=1,
            max_consecutive_text_only=1,
            max_tokens=4096,
        )
    )
    agent = _Probe(llm=client)
    budget = TaskBudget(TaskBudgetLimits(calls=2, tokens=20_000, time_seconds=_TIMEOUT))
    calls = posts = cells = 0
    executors = []
    original_send = httpx.AsyncClient.send

    async def bounded_send(session, request, *args, **kwargs):
        nonlocal posts
        if request.method == "POST":
            assert posts < 2, "HTTP POST budget exhausted"
            posts += 1
        return await original_send(session, request, *args, **kwargs)

    async def observe_llm(ctx, nxt):
        nonlocal calls
        progress["stage"] = "model_1" if calls == 0 else "model_2"
        assert calls < 2, "Model request budget exhausted"
        if calls == 1:
            assert cells == agent._helper_calls == 1
        phase = calls
        calls += 1
        ctx = await nxt(ctx)
        assert ctx.response is not None
        _guard(ctx.response, phase)
        return ctx

    async def observe_execution(ctx, nxt):
        nonlocal cells
        progress["stage"] = "execute_cell"
        assert calls == 1 and cells == 0
        executor = ctx.params.get("sandbox_executor")
        assert type(executor) is SandboxedExecutor
        _guard(_response("execute_python", {"code": ctx.code}), 0)
        executors.append(executor)
        ctx = await nxt(ctx)
        assert ctx.result is not None and ctx.result.success
        assert ctx.result.stdout.strip() == "42" and not ctx.result.stderr
        assert agent._helper_calls == 1 and not executor.degraded_guards
        assert executor._vm is not None and isinstance(executor._worker_pid, int)
        assert executor._worker_pid > 0
        cells += 1
        return ctx

    monkeypatch.setattr(httpx.AsyncClient, "send", bounded_send)
    agent.event_manager.intercept("llm_call", observe_llm)
    agent.event_manager.intercept("execute_python", observe_execution)
    try:
        with (
            task_budget_scope(budget),
            hooks_scope(_NoHooks(), compose=False),
            use_span(INVALID_SPAN),
        ):
            result = await asyncio.wait_for(agent.arithmetic(_strategy=strategy), timeout=_TIMEOUT)
        assert type(result) is int and result == 42
        assert calls == posts == 2 and cells == agent._helper_calls == 1
        usage = budget.snapshot()
        assert usage["calls"] == 2 and usage["unknown_usage"] == 0
        assert usage["input_tokens"] + usage["output_tokens"] <= 20_000
        progress["stage"] = "cleanup"
        assert len(executors) == 1 and executors[0]._closed and executors[0]._vm is None
        return {
            key: usage[key] for key in ("calls", "input_tokens", "output_tokens", "unknown_usage")
        }
    except BaseException:
        progress["failed_stage"] = progress["stage"]
        raise
    finally:
        progress["stage"] = "cleanup"
        agent.event_manager.clear()
        try:
            await agent.aclose()
        finally:
            try:
                for executor in executors:
                    await executor.aclose()
            finally:
                await budget.aclose()


@hidden
@pytest.mark.integration
@pytest.mark.sandbox
@pytest.mark.timeout(_TIMEOUT + 60)
@pytest.mark.skipif(
    os.getenv("ASTER_RUN_MODEL_SANDBOX_LIVE") != "1",
    reason="set ASTER_RUN_MODEL_SANDBOX_LIVE=1 to spend inference tokens and start a microVM",
)
async def test_saved_model_executes_in_real_sandbox(
    tmp_path, monkeypatch, capsys, caplog, record_property
):
    if not __debug__:
        pytest.fail("Optimization mode disables required guards", pytrace=False)
    alias = os.getenv("ASTER_MODEL_SANDBOX_ALIAS")
    assert alias, "Set ASTER_MODEL_SANDBOX_ALIAS to a saved registry alias"
    assert os.getenv("MSB_HOME"), "Set MSB_HOME to a dedicated short runtime directory"
    monkeypatch.setenv("ASTER_MODEL_METADATA_REFRESH", "False")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(agent_module, "_auto_tracing_attempted", True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert not any(workspace.iterdir())
    previous_logging = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    progress = {"stage": "load_config"}
    try:
        reload_registry()
        config = get_registry_config(alias)
        assert config, "Saved registry alias is missing"
        key_name = config.get("api_key_env")
        assert isinstance(key_name, str) and key_name, "Alias must declare api_key_env"
        key = os.environ.get(key_name) or load_layered_yaml("secrets.yaml", "ASTER_SECRETS").get(
            "env", {}
        ).get(key_name)
        assert isinstance(key, str) and key, "Saved alias credential is unavailable"
        progress["stage"] = "client"
        async with get_llm_client(
            alias,
            api_key=key,
            max_tokens=4096,
            num_retries=0,
            retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
            http_config=HttpConfig(read_timeout=90, request_timeout=110),
        ) as client:
            usage = await _exercise(client, workspace, monkeypatch, progress)
        record_property("model_sandbox_usage", json.dumps(usage))
    except Exception as error:
        pytest.fail(
            "Model/sandbox probe failed at "
            f"{progress.get('failed_stage', progress['stage'])} "
            f"({type(error).__name__}); details suppressed",
            pytrace=False,
        )
    finally:
        record_property("model_sandbox_stage", progress.get("failed_stage", progress["stage"]))
        logging.disable(previous_logging)
        capsys.readouterr()
        caplog.clear()
