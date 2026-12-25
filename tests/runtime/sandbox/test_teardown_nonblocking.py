# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sandbox teardown must let concurrent sessions keep making progress.

Asynchronous backend cleanup may take time to finish. Simulated slow handles
check event-loop progress, retry semantics, and both public close entry points.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from aster import Agent
from aster.runtime.sandbox.config import SandboxConfig
from aster.runtime.sandbox.executor import SandboxedExecutor
from aster.unifiedllm import FakeLLMClient


class _Agent(Agent, llm=FakeLLMClient()):
    pass


class _SlowHandle:
    """Stands in for a backend resource whose asynchronous cleanup takes time."""

    DESTROY_S = 0.2

    def __init__(self) -> None:
        self.destroyed = False
        self.calls = 0

    async def destroy(self) -> None:
        self.calls += 1
        await asyncio.sleep(self.DESTROY_S)
        self.destroyed = True


class _GatedHandle(_SlowHandle):
    """Cleanup can finish only after another coroutine releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def destroy(self) -> None:
        self.calls += 1
        self.entered.set()
        await self.release.wait()
        self.destroyed = True


class _StubExecutor(SandboxedExecutor):
    def _init_backend(self) -> None:
        self._handle: _SlowHandle | None = None

    def _is_started(self) -> bool:
        return self._handle is not None

    async def _destroy(self) -> None:
        if self._handle is not None:
            await self._handle.destroy()
            self._handle = None


@pytest.mark.asyncio
async def test_async_teardown_does_not_block_the_event_loop():
    ex = _StubExecutor(_Agent(), SandboxConfig(require=False), cell_timeout=10.0)
    handle = _GatedHandle()
    ex._handle = handle
    closing = asyncio.create_task(ex.aclose())
    try:
        await asyncio.wait_for(handle.entered.wait(), timeout=10)
        # This coroutine must run while destruction is still waiting for us.
        assert not handle.destroyed, "cleanup blocked the event loop until destruction finished"
        assert not closing.done(), "close returned before destruction finished"
        assert ex._handle is handle
    finally:
        handle.release.set()
        await asyncio.wait_for(closing, timeout=10)

    assert handle.calls == 1 and handle.destroyed
    assert ex._handle is None and ex._closed


def test_close_sync_waits_for_cleanup_without_a_running_loop():
    """The synchronous public entry point completes the asynchronous cleanup."""
    ex = _StubExecutor(_Agent(), SandboxConfig(require=False), cell_timeout=10.0)
    handle = _SlowHandle()
    ex._handle = handle
    ex.close_sync()
    assert handle.calls == 1 and handle.destroyed
    assert ex._handle is None and ex._closed


async def test_failed_destroy_can_be_retried():
    class FlakyHandle(_SlowHandle):
        async def destroy(self) -> None:
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("temporary runtime failure")
            self.destroyed = True

    ex = _StubExecutor(_Agent(), SandboxConfig(), cell_timeout=10)
    handle = FlakyHandle()
    ex._handle = handle
    with pytest.raises(TimeoutError):
        await ex.aclose()
    assert ex._handle is handle
    await ex.aclose()
    assert handle.calls == 2 and handle.destroyed
    assert ex._handle is None


async def test_cancelled_close_shares_inflight_cleanup_with_next_close():
    ex = _StubExecutor(_Agent(), SandboxConfig(), cell_timeout=10)
    handle = _SlowHandle()
    ex._handle = handle
    closing = asyncio.create_task(ex.aclose())
    while handle.calls == 0:
        await asyncio.sleep(0)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    await ex.aclose()
    assert handle.destroyed and handle.calls == 1


@pytest.mark.asyncio
async def test_mxc_teardown_does_not_block_the_event_loop():
    entered = threading.Event()
    release = threading.Event()

    class _GatedMxcProc:
        def __init__(self) -> None:
            self.closed = False
            self.calls = 0

        def close(self) -> None:
            self.calls += 1
            entered.set()
            assert release.wait(timeout=10)
            self.closed = True

    ex = SandboxedExecutor(_Agent(), SandboxConfig(backend="mxc", require=False), cell_timeout=10.0)
    proc = _GatedMxcProc()
    ex._proc = proc
    closing = asyncio.create_task(ex.aclose())
    try:
        while not entered.is_set():
            await asyncio.sleep(0.01)
        assert not proc.closed, "MXC close blocked the event loop"
        assert not closing.done()
    finally:
        release.set()
        await asyncio.wait_for(closing, timeout=10)

    assert proc.calls == 1 and proc.closed
    assert ex._proc is None and ex._closed
