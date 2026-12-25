# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real HTTP ingestion must survive concurrent clients and persist after shutdown."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from contextlib import asynccontextmanager, closing
from math import ceil
from pathlib import Path
from statistics import median

import httpx
import pytest

_SPANS_PER_BATCH = 10
_SERVER = """
import asyncio
import socket
import sys
from pathlib import Path

import uvicorn

async def main():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(
            "aster.viewer.main:app", access_log=False, lifespan="on", loop="asyncio",
        ))
        Path(sys.argv[1]).write_text(str(listener.getsockname()[1]), encoding="ascii")

        async def stop_on_stdin_close():
            await asyncio.to_thread(sys.stdin.buffer.read)
            server.should_exit = True

        stopping = asyncio.create_task(stop_on_stdin_close())
        try:
            await server.serve(sockets=[listener])
        finally:
            stopping.cancel()

asyncio.run(main())
"""


def _payload(agent: int, batch: int) -> dict:
    session = f"stress-{agent}"
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "aster-stress"}},
                        {"key": "session.id", "value": {"stringValue": session}},
                    ]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": f"{agent + 1:032x}",
                                "spanId": f"{batch * _SPANS_PER_BATCH + index + 1:016x}",
                                "name": f"load.{agent}.{batch}.{index}",
                                "kind": 1,
                                "startTimeUnixNano": "1700000000000000000",
                                "endTimeUnixNano": "1700000000000500000",
                                "attributes": [
                                    {"key": key, "value": {"stringValue": "x" * 4096}}
                                    for key in ("llm.input_messages", "llm.output_messages")
                                ],
                            }
                            for index in range(_SPANS_PER_BATCH)
                        ]
                    }
                ],
            }
        ]
    }


@asynccontextmanager
async def _viewer(tmp_path: Path):
    # Keep host credentials, proxies, .env and user configuration out of the child.
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP"}
    }
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHON_DOTENV_DISABLED="1",
        ASTER_MODEL_METADATA_REFRESH="False",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        ASTER_TRACE_DB=str(tmp_path / "traces.db"),
        TRACE_DIR=str(tmp_path / "traces"),
        ASTER_USER_DIR=str(tmp_path / "user"),
        ASTER_PROJECT_DIR=str(tmp_path / "project"),
        ASTER_SESSIONS_DIR=str(tmp_path / "sessions"),
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
    )
    port_file = tmp_path / "port"
    log_path = tmp_path / "viewer.log"
    with log_path.open("wb") as logs:
        kwargs = {}
        if sys.platform == "win32":
            import subprocess

            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _SERVER,
            str(port_file),
            cwd=tmp_path,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=logs,
            stderr=asyncio.subprocess.STDOUT,
            **kwargs,
        )
        try:
            async with asyncio.timeout(30):
                while True:
                    if process.returncode is not None:
                        pytest.fail(log_path.read_text(encoding="utf-8", errors="replace"))
                    if port_file.exists() and (port := port_file.read_text(encoding="ascii")):
                        break
                    await asyncio.sleep(0.05)
                url = f"http://127.0.0.1:{int(port)}"
                async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=2) as client:
                    while True:
                        try:
                            response = await client.post("/v1/sync")
                        except httpx.ConnectError, httpx.TimeoutException:
                            if process.returncode is not None:
                                pytest.fail(log_path.read_text(encoding="utf-8", errors="replace"))
                        else:
                            assert response.status_code == 200, response.text
                            break
                        await asyncio.sleep(0.05)
            yield url, process
        finally:
            # EOF requests normal lifespan shutdown on Windows as well as POSIX.
            if process.stdin is not None:
                process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), timeout=30)
            except TimeoutError:
                process.kill()
                await asyncio.wait_for(process.wait(), timeout=10)
                pytest.fail(f"Viewer did not shut down: {log_path.read_text(errors='replace')}")
    logs_text = log_path.read_text(encoding="utf-8", errors="replace")
    assert process.returncode == 0, logs_text
    assert "Application shutdown complete." in logs_text, logs_text


@pytest.mark.stress
@pytest.mark.parametrize("agents,batches", [(10, 5), (5, 4), (100, 5)])
async def test_real_http_sqlite_ingestion(tmp_path: Path, agents: int, batches: int):
    attempts = 0
    status_counts = Counter()
    first_attempt_status_counts = Counter()
    latencies = []
    async with _viewer(tmp_path) as (url, process):
        async with httpx.AsyncClient(
            base_url=url,
            trust_env=False,
            timeout=40,
            limits=httpx.Limits(max_connections=agents, max_keepalive_connections=agents),
        ) as client:

            async def send_batches(agent: int):
                nonlocal attempts

                for batch in range(batches):
                    body = json.dumps(_payload(agent, batch), separators=(",", ":")).encode()
                    # A full queue rejects before acceptance; retry only that explicit response.
                    # Use capped backoff with deterministic per-agent stagger so 100 concurrent
                    # agents don't wake in lockstep and exhaust retries during slow Windows CI
                    # SQLite flushes (the outer 90s timeout still catches a wedged consumer).
                    max_attempts = 60
                    for attempt in range(max_attempts):
                        attempts += 1
                        started = time.perf_counter()
                        response = await client.post(
                            "/v1/traces", content=body, headers={"content-type": "application/json"}
                        )
                        latencies.append((time.perf_counter() - started) * 1000)
                        status_counts[response.status_code] += 1
                        if attempt == 0:
                            first_attempt_status_counts[response.status_code] += 1
                        if response.status_code == 200:
                            assert response.json() == {"queued": True}
                            break
                        assert response.status_code == 503, response.text
                        assert response.json() == {"error": "ingest queue is full"}
                        stagger = ((agent + attempt) % 7) * 0.005
                        await asyncio.sleep(min(0.5, 0.01 * (attempt + 1)) + stagger)
                    else:
                        pytest.fail(f"Ingest queue remained full after {max_attempts} attempts")

            started = time.perf_counter()
            async with asyncio.timeout(90), asyncio.TaskGroup() as group:
                for agent in range(agents):
                    group.create_task(send_batches(agent))
            response = await client.post("/v1/sync")
            assert response.status_code == 200, response.text
            assert response.json() == {"synced": True}
            load_elapsed = time.perf_counter() - started

    database = tmp_path / "traces.db"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        rows = connection.execute("SELECT session_id, trace_id, span_id FROM spans").fetchall()
        sessions = connection.execute("SELECT session_id, span_count FROM sessions").fetchall()
        assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    expected = {
        (f"stress-{agent}", f"{agent + 1:032x}", f"{batch * _SPANS_PER_BATCH + index + 1:016x}")
        for agent in range(agents)
        for batch in range(batches)
        for index in range(_SPANS_PER_BATCH)
    }
    assert Counter(rows) == Counter(expected)
    assert dict(sessions) == {
        f"stress-{agent}": batches * _SPANS_PER_BATCH for agent in range(agents)
    }
    assert status_counts[200] == agents * batches
    # These observations describe this run; the test enforces correctness, not a latency SLA.
    print(
        "OTLP_STRESS_METRICS "
        + json.dumps(
            {
                "agents": agents,
                "batches_per_agent": batches,
                "logical_requests": agents * batches,
                "http_attempts": attempts,
                "http_status_counts": dict(status_counts),
                "first_attempt_status_counts": dict(first_attempt_status_counts),
                "queue_full_503": status_counts[503],
                "attempt_latency_ms": {
                    "p50": round(median(latencies), 3),
                    "p95": round(sorted(latencies)[ceil(len(latencies) * 0.95) - 1], 3),
                    "max": round(max(latencies), 3),
                },
                "load_elapsed_s": round(load_elapsed, 3),
                "persisted_spans": len(rows),
                "post_shutdown_integrity": "ok",
                "server_pid": process.pid,
                "server_exit_code": process.returncode,
                "server_reaped": True,
                "measurement": "correctness_only_no_latency_sla",
            },
            sort_keys=True,
        )
    )


@pytest.mark.stress
async def test_batch_exporter_retries_a_real_queue_rejection(tmp_path, monkeypatch):
    import urllib.error
    import urllib.request

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    from aster.tracing._otlp_http_exporter import OtlpJsonHttpExporter

    loop = asyncio.get_running_loop()
    rejected = asyncio.Event()
    send = urllib.request.urlopen

    def observe(*args, **kwargs):
        try:
            return send(*args, **kwargs)
        except urllib.error.HTTPError as error:
            if error.code == 503:
                loop.call_soon_threadsafe(rejected.set)
            raise

    async with _viewer(tmp_path) as (url, _):
        async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=35) as client:
            exporter = OtlpJsonHttpExporter(f"{url}/v1/traces")
            provider = TracerProvider(shutdown_on_exit=False)
            provider.add_span_processor(BatchSpanProcessor(exporter, max_export_batch_size=1))
            try:
                # Fill the actual HTTP queue while a different connection holds the writer lock.
                with closing(sqlite3.connect(tmp_path / "traces.db")) as blocker:
                    blocker.execute("BEGIN IMMEDIATE")
                    for batch in range(100):
                        response = await client.post("/v1/traces", json=_payload(0, batch))
                        if response.status_code == 503:
                            break
                        assert response.status_code == 200
                    assert response.json() == {"error": "ingest queue is full"}
                    monkeypatch.setattr(urllib.request, "urlopen", observe)
                    tracer = provider.get_tracer("stress")
                    with tracer.start_as_current_span("retry", attributes={"session.id": "retry"}):
                        pass
                    await asyncio.wait_for(rejected.wait(), timeout=5)
                    blocker.rollback()
                assert await asyncio.to_thread(provider.force_flush)
            finally:
                await asyncio.to_thread(provider.shutdown)
            assert (await client.post("/v1/sync")).status_code == 200
            assert exporter._dropped_spans == 0
            counts = await client.get("/api/trace-count", params={"session_id": "retry"})
            assert counts.json()["event_count"] == 1


@pytest.mark.stress
async def test_import_renamed_journal_preserves_calls_and_annotations(tmp_path):
    from aster_cli.commands import import_traces
    from click.testing import CliRunner

    from aster.tracing._journal_file_exporter import JournalFileWriter

    writer = JournalFileWriter(tmp_path)
    writer.append_blocks("first", [{"hash": "block", "content": "你好"}])
    writer.append_call(
        "first",
        {
            "call_id": "shared",
            "model": "model",
            "span_id": "0000000000000001",
            "input_skeleton": [{"role": "user", "parts": [{"block_hash": "block"}]}],
        },
    )
    payload = _payload(1, 0)
    scope = payload["resourceSpans"][0]["scopeSpans"][0]
    span = scope["spans"][0]
    span["attributes"] = [{"key": "openinference.span.kind", "value": {"stringValue": "LLM"}}]
    scope["spans"] = [span]
    writer.append("first", payload)
    writer.append("first", {"annotations": [{"session_id": "first", "name": "quality"}]})
    original = writer.path_for_session("first")
    copy = writer.path_for_session("副本")
    copy.write_bytes(original.read_bytes())
    async with _viewer(tmp_path) as (url, _):
        for path in (original, copy):
            result = await asyncio.to_thread(
                CliRunner().invoke, import_traces.command, [str(path), "--endpoint", url]
            )
            assert result.exit_code == 0, result.output
        async with httpx.AsyncClient(base_url=url, trust_env=False) as client:
            for session in ("first", "副本"):
                [call] = (await client.get(f"/api/traces/{session}/calls")).json()
                [annotation] = (await client.get(f"/api/traces/{session}/annotations")).json()
                assert call["call_id"] == "shared"
                assert call["session_id"] == annotation["session_id"] == session
                assert annotation["name"] == "quality"
                download = await client.get("/api/trace/export", params={"session_id": session})
                assert download.status_code == 200
                trace = json.loads(download.text.splitlines()[0])
                span = trace["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
                assert any(a["value"].get("stringValue") == "你好" for a in span["attributes"])
