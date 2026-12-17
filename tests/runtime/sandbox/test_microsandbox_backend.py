# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real microVM tests through the executor and Agent interfaces."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from aster import Agent, strategy
from aster.config import CodeActConfig
from aster.events import PythonOutput, ResultStatus
from aster.runtime.sandbox.config import SandboxConfig
from aster.runtime.sandbox.executor import SandboxedExecutor
from aster.strategies.codeact import CodeActStrategy
from aster.strategies.codeact_v2 import CodeActV2
from aster.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

pytestmark = pytest.mark.sandbox


class Service:
    value = 2

    def multiply(self, value):
        self.value = value * 3
        return self.value

    async def bump_async(self):
        self.value += 1
        return self.value

    def read_path(self, path):
        return Path(path).read_text(encoding="utf-8")


class GuestResult(BaseModel):
    value: int


async def test_real_vm_keeps_namespace_and_brokers_state(tmp_path):
    service = Service()
    executor = SandboxedExecutor(
        service, SandboxConfig(backend="microsandbox", workspace=str(tmp_path)), cell_timeout=15
    )
    try:
        first = await executor.run_cell("values = [1, 2, 3]\ndef bump(v):\n    return v + 1")
        assert first.error is None, first.error
        second = await executor.run_cell(
            "print(self.multiply(bump(sum(values))))", execution_count=2
        )
        assert second.error is None, second.error
        assert second.stdout.strip() == "21"
        assert service.value == 21
    finally:
        await executor.aclose()


@pytest.mark.stress
async def test_parallel_real_vms_keep_state_and_workspaces_isolated(tmp_path):
    import microsandbox as sdk

    rounds = 12
    services = [Service(), Service()]
    workspaces = [tmp_path / f"worker-{index}" for index in range(len(services))]
    executors = []
    vm_names = []
    for index, (service, workspace) in enumerate(zip(services, workspaces, strict=True)):
        workspace.mkdir()
        (workspace / "owner.txt").write_text(str(index), encoding="utf-8")
        service.value = index * 100
        executors.append(
            SandboxedExecutor(
                service,
                SandboxConfig(backend="microsandbox", workspace=str(workspace)),
                cell_timeout=15,
                framework_builtins={
                    "worker_id": index,
                    "state_path": workspace / "state.txt",
                },
            )
        )

    async def exercise(index, executor):
        for step in range(1, rounds + 1):
            result = await executor.run_cell(
                "assert Path('owner.txt').read_text() == str(worker_id)\n"
                "counter += 1\n"
                "value = await self.bump_async()\n"
                "assert value == worker_id * 100 + counter\n"
                "payload = f'{worker_id}:{counter}:{value}'\n"
                "state_path.write_text(payload, encoding='utf-8')\n"
                "(counter, value, self.read_path(state_path))",
                execution_count=step + 1,
            )
            assert result.error is None, result.error
            assert result.returned_value == (
                step,
                index * 100 + step,
                f"{index}:{step}:{index * 100 + step}",
            )

    try:
        initialized = await asyncio.gather(
            *(executor.run_cell("from pathlib import Path\ncounter = 0") for executor in executors),
            return_exceptions=True,
        )
        for result in initialized:
            if isinstance(result, BaseException):
                raise result
            assert result.error is None, result.error
        vm_names = await asyncio.gather(*(executor._vm.name for executor in executors))
        outcomes = await asyncio.gather(
            *(exercise(index, executor) for index, executor in enumerate(executors)),
            return_exceptions=True,
        )
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
        assert len(set(vm_names)) == len(executors)
        for index, (service, workspace) in enumerate(zip(services, workspaces, strict=True)):
            assert service.value == index * 100 + rounds
            assert (workspace / "owner.txt").read_text(encoding="utf-8") == str(index)
            assert (workspace / "state.txt").read_text(encoding="utf-8") == (
                f"{index}:{rounds}:{index * 100 + rounds}"
            )
    finally:
        closed = await asyncio.gather(
            *(executor.aclose() for executor in executors), return_exceptions=True
        )
        for outcome in closed:
            if isinstance(outcome, BaseException):
                raise outcome
    for name in vm_names:
        with pytest.raises(sdk.SandboxNotFoundError):
            await sdk.Sandbox.get(name)


async def test_real_vm_does_not_inherit_or_mutate_host_environment(tmp_path, monkeypatch):
    import os

    variable = "ASTER_TEST_HOST_ONLY_SECRET"
    monkeypatch.setenv(variable, "synthetic-host-secret")
    executor = SandboxedExecutor(
        Service(),
        SandboxConfig(backend="microsandbox", workspace=str(tmp_path)),
        cell_timeout=15,
        framework_builtins={"variable": variable},
    )
    try:
        result = await executor.run_cell(
            "import os\nassert variable not in os.environ\nos.environ[variable] = 'guest-only'"
        )
        assert result.error is None, result.error
        result = await executor.run_cell("os.environ[variable]")
        assert result.error is None, result.error
        assert result.returned_value == "guest-only"
        assert os.environ[variable] == "synthetic-host-secret"
    finally:
        await executor.aclose()


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
async def test_real_codeact_returns_guest_result(tmp_path, strategy_type):
    def response(code):
        return LLMResponse(
            raw_response=None,
            content="",
            finish_reason="tool_calls",
            tool_calls=[
                ToolCall(
                    id=str(len(code)),
                    name="python_cell" if strategy_type is CodeActV2 else "execute_python",
                    arguments=json.dumps({"code": code}),
                )
            ],
        )

    final_cell = "assert 'litellm' not in sys.modules\nreturn_result(GuestResult(value=value * 7))"
    if strategy_type is CodeActV2:
        final_cell = (
            "assert python_cell_state()['cell_locals'] == {'seed': 'int', 'value': 'int'}\n"
            + final_cell
        )
    llm = FakeLLMClient(scripted_responses=[response("value = seed"), response(final_cell)])

    class Calculator(Agent, llm=llm):
        @strategy(
            strategy_type(
                config=CodeActConfig(
                    execution_backend="sandbox",
                    sandbox=SandboxConfig(backend="microsandbox", workspace=str(tmp_path)),
                )
            )
        )
        async def calculate(self, seed: int) -> GuestResult:
            """Compute the answer."""
            ...

    calculator = Calculator()
    try:
        assert await calculator.calculate(6) == GuestResult(value=42)
        prefills = [
            event
            for event in calculator.event_manager.all_events()
            if isinstance(event, PythonOutput)
            and event.metadata.get("prefill_type") == "inspect_inputs"
        ]
        assert len(prefills) == 1
        output = prefills[0]
        assert output.execution_status is ResultStatus.COMPLETE, output.error
        assert not output.error
        assert "seed (int):\n6" in output.stdout
        assert "Return type:" in output.stdout
        assert "GuestResult" in output.stdout
        assert "value: int" in output.stdout
    finally:
        await calculator.aclose()


async def test_framework_source_mount_remains_read_only(tmp_path):
    executor = SandboxedExecutor(
        Service(), SandboxConfig(backend="microsandbox", workspace=str(tmp_path)), cell_timeout=15
    )
    try:
        code = (
            "import errno\nimport os\nimport aster.agentdoc.registry as registry\n"
            "source = registry.__file__\n"
            "assert Path(source).is_file()\n"
            "assert os.statvfs(source).f_flag & os.ST_RDONLY\n"
            "try:\n"
            "    with open(source, 'r+b'):\n"
            "        pass\n"
            "except OSError as error:\n"
            "    assert error.errno in (errno.EROFS, errno.EACCES)\n"
            "else:\n"
            "    raise AssertionError('framework source mount is writable')"
        )
        result = await executor.run_cell(code)
        assert result.error is None, result.error
        assert executor.degraded_guards == []
    finally:
        await executor.aclose()


def test_framework_read_grants_respect_system_paths_opt_out(tmp_path):
    import microsandbox as sdk

    executor = SandboxedExecutor(
        Service(),
        SandboxConfig(backend="microsandbox", workspace=str(tmp_path), system_paths=False),
        cell_timeout=15,
    )
    try:
        executor._mounts(sdk)
        permissions = executor._bootstrap()["permissions"]
        assert permissions["system_paths"] is False
        assert permissions["allow"] == []
    finally:
        executor.close_sync()


async def test_async_tools_are_lazy_and_host_paths_round_trip(tmp_path):
    workspace = tmp_path / "工作区 with spaces"
    workspace.mkdir()
    path = workspace / "输入 with spaces.txt"
    path.write_text("你好", encoding="utf-8")
    service = Service()
    executor = SandboxedExecutor(
        service,
        SandboxConfig(workspace=str(workspace)),
        cell_timeout=15,
        framework_builtins={"input_path": path},
    )
    try:
        result = await executor.run_cell(
            "pending = self.bump_async()\nassert self.value == 2\nawait pending\n"
            "assert self.value == 3\nprint(input_path.read_text(encoding='utf-8'))\n"
            "print(self.read_path(input_path))\n"
            "output_path = input_path.with_name('输出 # [1].txt')\n"
            "output_path.write_text('往返成功', encoding='utf-8')\n"
            "assert self.read_path(output_path) == '往返成功'\n"
            "output_path"
        )
        assert result.error is None, result.error
        assert result.stdout.splitlines() == ["你好", "你好"]
        output_path = workspace / "输出 # [1].txt"
        assert result.returned_value == output_path
        assert output_path.read_text(encoding="utf-8") == "往返成功"
    finally:
        await executor.aclose()


@pytest.mark.parametrize("nested_grant", [False, True], ids=["external-file", "workspace-file"])
async def test_guest_file_and_network_limits(tmp_path, nested_grant):
    from aster.runtime.sandbox.config import FileRule

    workspace = tmp_path / "job"
    workspace.mkdir()
    secret = workspace / "nested" / "read-only.txt" if nested_grant else tmp_path / "read-only.txt"
    secret.parent.mkdir(exist_ok=True)
    secret.write_text("allowed", encoding="utf-8")
    workspace_mode = workspace.stat().st_mode
    parent_mode = secret.parent.stat().st_mode
    executor = SandboxedExecutor(
        Service(),
        SandboxConfig(
            backend="microsandbox", workspace=str(workspace), allow=(FileRule(path=str(secret)),)
        ),
        cell_timeout=15,
        framework_builtins={"allowed_file": secret},
    )
    try:
        result = await executor.run_cell(
            "from pathlib import Path\nimport socket\n"
            "assert allowed_file.read_text() == 'allowed'\n"
            "list(Path.cwd().iterdir())\n"
            "(Path.cwd() / 'result.txt').write_text('saved')\n"
            "try:\n    allowed_file.write_text('changed')\nexcept OSError:\n    pass\nelse:\n    raise AssertionError('read-only file was writable')\n"
            "try:\n    socket.socket(socket.AF_INET, socket.SOCK_STREAM)\nexcept PermissionError:\n    pass\nelse:\n    raise AssertionError('internet socket was allowed')"
        )
        assert result.error is None, result.error
        assert secret.read_text() == "allowed"
        assert (workspace / "result.txt").read_text() == "saved"
        assert workspace.stat().st_mode == workspace_mode
        assert secret.parent.stat().st_mode == parent_mode
    finally:
        await executor.aclose()


async def test_timeout_restarts_empty_and_close_wakes_unbounded_cell(tmp_path):
    from aster.runtime.sandbox.errors import CellTimeoutError, WorkerDiedError

    executor = SandboxedExecutor(
        Service(),
        SandboxConfig(backend="microsandbox", workspace=str(tmp_path), timeout_grace_s=0),
        cell_timeout=0.3,
    )
    try:
        assert (await executor.run_cell("remembered = 9")).error is None
        killed = await executor.run_cell("while True:\n    pass")
        assert isinstance(killed.error, CellTimeoutError)
        fresh = await executor.run_cell("assert 'remembered' not in globals()\nprint('fresh')")
        assert fresh.error is None, fresh.error
        assert fresh.stdout.strip() == "fresh"
        await executor.aclose()
        executor = SandboxedExecutor(
            Service(),
            SandboxConfig(backend="microsandbox", workspace=str(tmp_path)),
            cell_timeout=None,
        )
        assert (await executor.run_cell("1")).error is None
        pending = asyncio.create_task(executor.run_cell("while True:\n    pass"))
        await asyncio.sleep(0.1)
        await asyncio.wait_for(executor.aclose(), 10)
        result = await asyncio.wait_for(pending, 2)
        assert isinstance(result.error, WorkerDiedError)
        with pytest.raises(WorkerDiedError):
            await executor.run_cell("1")
    finally:
        await executor.aclose()


async def test_output_capture_is_bounded(tmp_path):
    from aster.config.truncation_config import CaptureConfig, TruncationConfig

    capture = TruncationConfig(capture=CaptureConfig(max_stdout=64, max_stderr=32))
    executor = SandboxedExecutor(
        Service(),
        SandboxConfig(backend="microsandbox", workspace=str(tmp_path)),
        cell_timeout=15,
        truncation_config=capture,
    )
    try:
        result = await executor.run_cell("print('HEAD' + 'x'*10000 + 'TAIL')")
        assert result.error is None, result.error
        assert len(result.stdout) < 1000
        assert "HEAD" in result.stdout and "TAIL" in result.stdout
        assert "max_string" in result.truncation_reasons
    finally:
        await executor.aclose()


async def test_cpu_and_memory_limits(tmp_path):
    from aster.runtime.sandbox.errors import CellTimeoutError

    cpu = SandboxedExecutor(
        Service(),
        # Let the kernel limit fire before the host watchdog can observe usage.
        SandboxConfig(
            backend="microsandbox", workspace=str(tmp_path), max_cpu_seconds=1, rss_poll_s=60
        ),
        cell_timeout=None,
    )
    try:
        result = await cpu.run_cell("while True:\n    pass")
        assert isinstance(result.error, CellTimeoutError), result.error
    finally:
        await cpu.aclose()
    memory = SandboxedExecutor(
        Service(),
        SandboxConfig(backend="microsandbox", workspace=str(tmp_path), max_memory_mb=32),
        cell_timeout=10,
    )
    try:
        result = await memory.run_cell("data = bytearray(128 * 1024 * 1024)")
        assert result.error is not None
        assert "Memory" in str(result.error)
    finally:
        await memory.aclose()


async def test_local_parent_module_and_imported_numpy_function(tmp_path):
    import types

    from numpy import array

    parent = types.ModuleType("aster_local_parent_fixture")
    exec(
        "class Parent:\n    value = 5\n    def increment(self, number):\n        return number + self.value",
        parent.__dict__,
    )
    sys.modules[parent.__name__] = parent

    class Child(parent.Parent):
        pass

    executor = SandboxedExecutor(
        Child(),
        SandboxConfig(backend="microsandbox", workspace=str(tmp_path)),
        cell_timeout=15,
        framework_builtins={"array": array},
    )
    try:
        result = await executor.run_cell("result = array([self.increment(1), 7])\nreturn result")
        assert result.error is None, result.error
        assert result.returned_value.tolist() == [6, 7]
    finally:
        await executor.aclose()
        sys.modules.pop(parent.__name__)
