# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FIFO write and synchronization for the viewer and headless OTLP receivers."""

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import Executor

from fastapi.responses import JSONResponse

log = logging.getLogger("aster.viewer")
IngestQueue = asyncio.Queue[bytes | asyncio.Future[int]]
_MAX_BATCH = 32


async def run_worker(
    queue: IngestQueue, executor: Executor, write: Callable[[list[bytes]], list]
) -> None:
    """Report failures at the next barrier, including partial batch rollbacks."""
    loop = asyncio.get_running_loop()
    failed = 0
    reported = False
    while True:
        batch: list[bytes] = []
        item = await queue.get()
        while isinstance(item, bytes):
            batch.append(item)
            if len(batch) == _MAX_BATCH or queue.empty():
                break
            item = queue.get_nowait()

        if batch:
            # Adjacent barriers observe the same result. A new write after an
            # acknowledged failure starts a fresh synchronization interval.
            if reported:
                failed = 0
                reported = False
            started = time.monotonic()
            try:
                results = await loop.run_in_executor(executor, write, batch)
                failed += len(batch) - len(results)
            except Exception:
                failed += len(batch)
                log.exception("Failed to write batch of %d to SQLite", len(batch))
            finally:
                elapsed_ms = (time.monotonic() - started) * 1000
                if queue.qsize() or elapsed_ms > 500:
                    log.info(
                        "[ingest_worker] batch=%d queued=%d write=%.0fms",
                        len(batch),
                        queue.qsize(),
                        elapsed_ms,
                    )
                for _ in range(len(batch)):
                    queue.task_done()
        if isinstance(item, asyncio.Future):
            if not item.cancelled():
                item.set_result(failed)
                reported = True
            queue.task_done()
        del item


async def sync(queue: IngestQueue) -> JSONResponse:
    """Wait only for writes enqueued before this request."""
    barrier = asyncio.get_running_loop().create_future()
    try:
        async with asyncio.timeout(30):
            await queue.put(barrier)
            failed = await barrier
    except TimeoutError:
        return JSONResponse(
            status_code=503,
            content={
                "synced": False,
                "error": "timeout waiting for queue drain",
                "queue_size": queue.qsize(),
            },
        )
    if failed:
        return JSONResponse(
            status_code=503,
            content={
                "synced": False,
                "error": "failed to write OTLP payloads",
                "failed": failed,
            },
        )
    return JSONResponse(content={"synced": True})
