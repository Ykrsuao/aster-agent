# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execution-engine completion callbacks exclude cancellation and interrupts."""

import asyncio
import subprocess
import sys

import pytest

from eval_pipeline.concurrency import ConcurrencyConfig, ConcurrencyEngine


@pytest.mark.asyncio
async def test_completed_tasks_report_results_and_ordinary_exceptions():
    completed = {}
    failure = ValueError("task failed")

    async def run(task_id):
        if task_id == "failed":
            raise failure
        return 42

    results = await ConcurrencyEngine().run_tasks(
        ["ok", "failed"], run, ConcurrencyConfig(), on_task_complete=completed.__setitem__
    )

    assert results == [42, failure]
    assert completed == {"ok": 42, "failed": failure}


@pytest.mark.asyncio
async def test_timeout_reports_an_ordinary_failure_and_releases_the_task():
    released = asyncio.Event()
    completed = {}

    async def run(task_id):
        try:
            await asyncio.Event().wait()
        finally:
            released.set()

    results = await ConcurrencyEngine().run_tasks(
        ["timeout"],
        run,
        ConcurrencyConfig(timeout_seconds=0.01),
        on_task_complete=completed.__setitem__,
    )

    assert released.is_set()
    assert len(results) == 1 and isinstance(results[0], TimeoutError)
    assert completed == {"timeout": results[0]}


@pytest.mark.parametrize("timeout", [None, 5])
@pytest.mark.asyncio
async def test_cancelling_engine_does_not_report_unfinished_tasks_as_complete(timeout):
    started = asyncio.Event()
    released = asyncio.Event()
    completed = {}

    async def run(task_id):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            released.set()

    runner = asyncio.create_task(
        ConcurrencyEngine().run_tasks(
            ["cancelled", "queued"],
            run,
            ConcurrencyConfig(max_concurrent=1, timeout_seconds=timeout),
            on_task_complete=completed.__setitem__,
        )
    )
    try:
        await asyncio.wait_for(started.wait(), 5)
    finally:
        runner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await runner

    assert released.is_set()
    assert completed == {}


@pytest.mark.parametrize("interrupt", ["KeyboardInterrupt()", "SystemExit(17)"])
def test_process_interrupt_does_not_report_completion(interrupt):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import asyncio
from eval_pipeline.concurrency import ConcurrencyConfig, ConcurrencyEngine

async def run(task_id):
    raise {interrupt}

def complete(task_id, result):
    print('UNEXPECTED_COMPLETION', flush=True)

asyncio.run(ConcurrencyEngine().run_tasks(
    ['interrupted'], run, ConcurrencyConfig(), on_task_complete=complete
))
""",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode != 0
    if interrupt.startswith("SystemExit"):
        assert result.returncode == 17
    else:
        assert "KeyboardInterrupt" in result.stderr
    assert "UNEXPECTED_COMPLETION" not in result.stdout
