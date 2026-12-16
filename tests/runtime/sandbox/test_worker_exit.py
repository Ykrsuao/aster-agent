# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guest signal exits preserve resource failures without hiding unrelated kills."""

from __future__ import annotations

import asyncio
import sys
from importlib.machinery import ModuleSpec
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgpack
import pytest

from aster.runtime.sandbox.config import SandboxConfig
from aster.runtime.sandbox.errors import CellMemoryError, CellTimeoutError, WorkerDiedError
from aster.runtime.sandbox.executor import SandboxedExecutor
from aster.runtime.sandbox.protocol import frame


@pytest.mark.parametrize(
    ("signum", "cpu_seconds", "cpu_limit", "error_type"),
    [
        pytest.param(9, 2.0, 1, CellTimeoutError, id="hard-cpu-limit"),
        pytest.param(24, 2.0, 1, CellTimeoutError, id="soft-cpu-limit"),
        pytest.param(9, 0.5, 1, WorkerDiedError, id="kill-before-budget"),
        pytest.param(9, 1.75, 1, WorkerDiedError, id="kill-before-kernel-limit"),
        pytest.param(9, 2.0, 0, WorkerDiedError, id="kill-without-cpu-limit"),
        pytest.param(9, None, 1, WorkerDiedError, id="kill-with-unknown-cpu-usage"),
        pytest.param(15, 2.0, 1, WorkerDiedError, id="unrelated-signal"),
    ],
)
async def test_guest_signal_exit_cause(signum, cpu_seconds, cpu_limit, error_type):
    executor = SandboxedExecutor(
        object(),
        SandboxConfig(backend="microsandbox", max_cpu_seconds=cpu_limit),
        cell_timeout=None,
    )
    ready = {"type": "ready", "cpu_limit": 2 if cpu_limit else 0}
    payload = msgpack.packb({"type": "worker_exit", "signal": signum, "cpu_seconds": cpu_seconds})
    assert isinstance(payload, bytes)

    async def events():
        yield SimpleNamespace(
            event_type="stdout", data=frame(msgpack.packb(ready)) + frame(payload)
        )
        yield SimpleNamespace(event_type="exited", code=-1)

    executor._stream = events()
    executor._messages = asyncio.Queue()
    try:
        await executor._read_events()
        assert executor._messages.get_nowait() == ready
        error = executor._messages.get_nowait()
        assert type(error) is error_type
        assert executor._worker_failure is error
    finally:
        await executor.aclose()


@pytest.mark.parametrize("baseline", [0.0, 1.99999, 2.0, 2.00001])
@pytest.mark.parametrize("budget", [0, 1])
def test_guest_reports_installed_cpu_limit(monkeypatch, baseline, budget):
    from aster.runtime.sandbox.guest import apply_limits

    resource = SimpleNamespace(
        RUSAGE_SELF=0,
        RLIMIT_CPU=0,
        getrusage=Mock(return_value=SimpleNamespace(ru_utime=baseline, ru_stime=0.0)),
        setrlimit=Mock(),
    )
    monkeypatch.setitem(sys.modules, "resource", resource)
    installed_limit = apply_limits({"max_memory_mb": 0, "max_cpu_seconds": budget})
    if budget:
        resource.setrlimit.assert_called_once_with(
            resource.RLIMIT_CPU, (installed_limit, installed_limit)
        )
        assert type(installed_limit) is int
        assert installed_limit >= baseline + budget
        assert installed_limit < baseline + budget + 1
    else:
        assert installed_limit == 0
        resource.setrlimit.assert_not_called()


@pytest.mark.parametrize("batch_exit", [False, True], ids=["after-ready", "same-frame-batch"])
async def test_cpu_exit_uses_installed_limit_when_ready_crosses_cpu_second(monkeypatch, batch_exit):
    from aster.runtime.sandbox import executor as executor_mod
    from aster.runtime.sandbox import microsandbox_executor as backend

    executor = SandboxedExecutor(
        object(),
        SandboxConfig(
            backend="microsandbox", max_cpu_seconds=1, prepare_environment=False, rss_poll_s=60
        ),
        cell_timeout=None,
    )
    ready = {"type": "ready", "pid": 123, "cpu_baseline": 2.00001, "cpu_limit": 3}
    exited = {"type": "worker_exit", "signal": 9, "cpu_seconds": 3.0}
    release_exit = asyncio.Event()

    async def events():
        ready_frame, exit_frame = frame(msgpack.packb(ready)), frame(msgpack.packb(exited))
        yield SimpleNamespace(
            event_type="stdout", data=ready_frame + exit_frame if batch_exit else ready_frame
        )
        if not batch_exit:
            await release_exit.wait()
            yield SimpleNamespace(event_type="stdout", data=exit_frame)

    class Stream:
        def __aiter__(self):
            return events()

        def take_stdin(self):
            return SimpleNamespace(write=AsyncMock())

    vm = SimpleNamespace(exec_stream=AsyncMock(return_value=Stream()), destroy=AsyncMock())
    sdk = SimpleNamespace(
        Sandbox=SimpleNamespace(create=AsyncMock(return_value=vm)),
        Network=SimpleNamespace(allow_all=Mock(), none=Mock()),
        SecurityProfile=SimpleNamespace(DEFAULT=object()),
        Stdin=SimpleNamespace(pipe=Mock()),
    )
    monkeypatch.setitem(sys.modules, "microsandbox", sdk)
    # Serialization is mocked below; this protocol test needs no sandbox extras.
    original_find_spec = backend.importlib.util.find_spec

    def find_spec(name, package=None):
        if name == "cloudpickle":
            return ModuleSpec(name, loader=None)
        return original_find_spec(name, package)

    monkeypatch.setattr(backend.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(executor, "_mounts", Mock(return_value=[]))
    monkeypatch.setattr(executor, "_bootstrap", Mock(return_value={}))
    monkeypatch.setattr(executor, "_modules", Mock(return_value=[]))
    monkeypatch.setattr(executor_mod, "dumps_namespace", Mock(return_value=b"init"))
    executor._cpu_limit = 99
    executor._resource_error = CellMemoryError("previous worker memory limit")
    try:
        await executor._start()
        release_exit.set()
        error = await asyncio.wait_for(executor._messages.get(), timeout=1)
        assert isinstance(error, CellTimeoutError), error
        assert executor._worker_failure is error
    finally:
        await executor.aclose()


def test_guest_does_not_report_a_limit_that_failed_to_install(monkeypatch):
    from aster.runtime.sandbox.guest import apply_limits

    resource = SimpleNamespace(
        RUSAGE_SELF=0,
        RLIMIT_CPU=0,
        getrusage=Mock(return_value=SimpleNamespace(ru_utime=0.5, ru_stime=0.0)),
        setrlimit=Mock(side_effect=OSError("cannot install CPU limit")),
    )
    monkeypatch.setitem(sys.modules, "resource", resource)
    with pytest.raises(OSError, match="cannot install CPU limit"):
        apply_limits({"max_memory_mb": 0, "max_cpu_seconds": 1})


@pytest.mark.parametrize("limit", [None, True, -1, 0, 3.0, "3", float("nan"), float("inf")])
async def test_invalid_cpu_limit_is_a_malformed_message(limit):
    executor = SandboxedExecutor(
        object(), SandboxConfig(backend="microsandbox", max_cpu_seconds=1), cell_timeout=None
    )

    async def events():
        yield SimpleNamespace(
            event_type="stdout", data=frame(msgpack.packb({"type": "ready", "cpu_limit": limit}))
        )

    executor._stream = events()
    executor._messages = asyncio.Queue()
    try:
        await executor._read_events()
        error = executor._messages.get_nowait()
        assert isinstance(error, WorkerDiedError)
        assert "malformed message" in str(error)
    finally:
        await executor.aclose()


@pytest.mark.parametrize(
    "cpu", [pytest.param(None, id="missing"), True, -1, "3", float("nan"), float("inf")]
)
async def test_invalid_exit_cpu_is_a_malformed_message(cpu):
    executor = SandboxedExecutor(
        object(), SandboxConfig(backend="microsandbox", max_cpu_seconds=1), cell_timeout=None
    )

    async def events():
        for message in (
            {"type": "ready", "cpu_limit": 3},
            {"type": "worker_exit", "signal": 9, "cpu_seconds": cpu},
        ):
            if cpu is None:
                message.pop("cpu_seconds", None)
            yield SimpleNamespace(event_type="stdout", data=frame(msgpack.packb(message)))

    executor._stream = events()
    executor._messages = asyncio.Queue()
    try:
        await executor._read_events()
        executor._messages.get_nowait()
        error = executor._messages.get_nowait()
        assert isinstance(error, WorkerDiedError)
        assert "malformed message" in str(error)
    finally:
        await executor.aclose()


@pytest.mark.parametrize("cpu_seconds", [2.0, None])
async def test_signal_exit_preserves_observed_memory_failure(cpu_seconds):
    executor = SandboxedExecutor(
        object(),
        SandboxConfig(backend="microsandbox", max_cpu_seconds=1, max_memory_mb=32),
        cell_timeout=None,
    )
    memory_error = CellMemoryError("cell exceeded the worker memory budget")
    executor._resource_error = memory_error

    async def events():
        for message in (
            {"type": "ready", "cpu_limit": 2},
            {"type": "worker_exit", "signal": 9, "cpu_seconds": cpu_seconds},
        ):
            yield SimpleNamespace(event_type="stdout", data=frame(msgpack.packb(message)))

    executor._stream = events()
    executor._messages = asyncio.Queue()
    try:
        await executor._read_events()
        executor._messages.get_nowait()
        assert executor._messages.get_nowait() is memory_error
        assert executor._worker_failure is memory_error
    finally:
        await executor.aclose()
