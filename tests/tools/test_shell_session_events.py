# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shell sessions expose output before completion and preserve their result contract."""

import asyncio
import shlex
import sys
from contextlib import aclosing

import pytest

from aster.tools._bash_session import BashSession
from aster.tools._results import StreamDone, StreamEvent


def _python(code: str) -> str:
    code = "import sys; sys.stdout.reconfigure(newline='\\n'); " + code
    arguments = [sys.executable, "-X", "utf8", "-c", code]
    if sys.platform == "win32":
        return "& " + " ".join("'" + argument.replace("'", "''") + "'" for argument in arguments)
    return shlex.join(arguments)


@pytest.fixture
async def session(tmp_path):
    async with BashSession(cwd=tmp_path) as shell:
        yield shell


@pytest.mark.parametrize("legacy", [False, True], ids=["events", "legacy"])
async def test_output_arrives_before_command_can_finish(session, tmp_path, legacy):
    command = _python(
        "from pathlib import Path; import time; print('ready', flush=True)\n"
        "while not Path('release').exists(): time.sleep(0.01)\n"
        "print('complete', flush=True)"
    )
    stream = session.run_stream if legacy else session.stream
    async with aclosing(stream(command, timeout=10)) as events:
        first = await asyncio.wait_for(anext(events), timeout=3)
        assert (
            first == ("stdout", "ready\n") if legacy else first == StreamEvent("stdout", "ready\n")
        )
        (tmp_path / "release").touch()
        remaining = [event async for event in events]
    if legacy:
        assert remaining[-1] == ("__done__", "0,0")
        assert "".join(text for kind, text in remaining if kind == "stdout") == "complete\n"
    else:
        assert remaining[-1] == StreamDone("done", 0, False)
        assert sum(isinstance(event, StreamDone) for event in remaining) == 1
        assert "".join(event.text for event in remaining if event.kind == "stdout") == "complete\n"


@pytest.mark.parametrize("legacy", [False, True], ids=["events", "legacy"])
async def test_closing_stream_stops_command_and_releases_session(session, tmp_path, legacy):
    command = _python(
        "from pathlib import Path; import time; print('ready', flush=True)\n"
        "while not Path('release').exists(): time.sleep(0.01)\n"
        "Path('late-output').touch()"
    )
    stream = session.run_stream if legacy else session.stream
    events = stream(command, timeout=10)
    try:
        await asyncio.wait_for(anext(events), timeout=3)
    finally:
        await asyncio.wait_for(events.aclose(), timeout=10)
    (tmp_path / "release").touch()
    stdout, _, code = await asyncio.wait_for(session.run(_python("print('recovered')")), timeout=10)
    assert (stdout.strip(), code) == ("recovered", 0)
    assert not (tmp_path / "late-output").exists()


async def test_stream_stdin_and_temporary_directory_preserve_session_state(session, tmp_path):
    (tmp_path / "sub").mkdir()
    set_state = (
        "$env:ASTER_STREAM_STATE = 'saved'; "
        if sys.platform == "win32"
        else "export ASTER_STREAM_STATE=saved; "
    )
    command = set_state + _python(
        "import os, sys; print(os.path.basename(os.getcwd()), flush=True); "
        "sys.stdout.write(sys.stdin.read()); sys.stderr.write('problem'); sys.exit(7)"
    )
    payload = "quotes ' \" and Unicode 中文\n\n"
    events = [
        event async for event in session.stream(command, stdin=payload, cwd="sub", timeout=10)
    ]
    assert events[-1] == StreamDone("done", 7, False)
    assert "".join(event.text for event in events if event.kind == "stdout") == "sub\n" + payload
    assert "".join(event.text for event in events if event.kind == "stderr") == "problem"
    assert session.cwd == tmp_path
    out, _, code = await session.run(_python("import os; print(os.environ['ASTER_STREAM_STATE'])"))
    assert (out.strip(), code) == ("saved", 0)


async def test_stream_distinguishes_exit_124_from_timeout_and_recovers(session):
    natural = [event async for event in session.stream(_python("import sys; sys.exit(124)"))]
    assert natural == [StreamDone("done", 124, False)]
    timed = [
        event
        async for event in session.stream(
            _python("import time; print('partial', flush=True); time.sleep(10)"), timeout=1
        )
    ]
    assert timed[-1] == StreamDone("done", 124, True)
    assert "partial" in "".join(event.text for event in timed if event.kind == "stdout")
    assert (await session.run(_python("print('recovered')")))[0].strip() == "recovered"
