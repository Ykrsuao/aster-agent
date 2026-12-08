# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test BashSession resilience to event loop recreation (gl#212).

Reproduces the scenario where the TUI agent loop dies and is recreated,
leaving BashSession with stale subprocess pipes bound to the dead loop.
"""

import asyncio
import sys
import tempfile
from threading import Thread

import pytest

from aster.tools._bash_session import BashSession

pytestmark = pytest.mark.asyncio


@pytest.mark.skipif(sys.platform == "win32", reason="native POSIX pipe transports")
@pytest.mark.parametrize("owner", ["current", "running", "stopped", "closed"])
@pytest.mark.parametrize("keep", [False, True])
async def test_close_releases_owner_loop_pipes(tmp_path, owner, keep):
    session = BashSession(cwd=tmp_path, keep_background_on_close=keep)
    loop = None
    thread = None

    def start_on_other_loop():
        nonlocal loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(session.run("echo ready"))
        finally:
            if owner == "closed":
                loop.close()
            asyncio.set_event_loop(None)

    try:
        if owner == "current":
            result = await session.run("echo ready")
        else:
            result = await asyncio.to_thread(start_on_other_loop)
            if owner == "running":
                thread = Thread(target=loop.run_forever)
                thread.start()
                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop))
        assert result == ("ready", "", 0)
        process = session._process
        native = process._transport.get_extra_info("subprocess")
        pipes = [
            process._transport.get_pipe_transport(fd).get_extra_info("pipe") for fd in (0, 1, 2)
        ]
        pipes.append(session._control_transport.get_extra_info("pipe"))
        await session.close()
        assert all(pipe.closed for pipe in pipes)
        assert native.returncode is not None
        assert process._transport.is_closing()
    finally:
        await session.close()
        if thread is not None:
            loop.call_soon_threadsafe(loop.stop)
            await asyncio.to_thread(thread.join)
        if loop is not None and not loop.is_closed():
            loop.close()


async def test_bash_session_survives_loop_change():
    """BashSession should auto-recover when the event loop changes.

    Simulates the TUI scenario:
    1. Start BashSession on loop A (agent loop)
    2. Kill loop A (dispatcher crash / Esc interrupt)
    3. Use BashSession on loop B (new agent loop)
    4. Should work (auto-reset) instead of raising RuntimeError
    """
    session = BashSession(cwd=tempfile.gettempdir())

    def run_on_new_loop(command):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(session.run(command))
        finally:
            loop.close()
            asyncio.set_event_loop(None)

    try:
        # Await actual completion; native shell startup can exceed five seconds.
        stdout, stderr, code = await asyncio.to_thread(run_on_new_loop, "echo loop_a_ok")
        assert stdout.splitlines() == ["loop_a_ok"]
        assert code == 0, stderr
        assert session._started is True
        first_loop = session._started_on_loop
        assert first_loop.is_closed()

        stdout, stderr, code = await asyncio.to_thread(run_on_new_loop, "echo loop_b_ok")
        assert stdout.splitlines() == ["loop_b_ok"]
        assert code == 0, stderr
        assert session._started_on_loop is not first_loop
    finally:
        await session.close()


async def test_bash_session_works_same_loop():
    """Baseline: BashSession works fine when used on the same loop throughout."""
    session = BashSession(cwd=tempfile.gettempdir())
    try:
        stdout, stderr, code = await session.run("echo hello")
        assert stdout.splitlines() == ["hello"]
        assert code == 0

        stdout2, stderr2, code2 = await session.run("echo world")
        assert stdout2.splitlines() == ["world"]
        assert code2 == 0
    finally:
        await session.close()
