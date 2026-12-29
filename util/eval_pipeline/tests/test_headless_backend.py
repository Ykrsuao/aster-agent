# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Headless scoring waits for committed traces and releases its own database."""

import asyncio
import json
import socket
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from aster.viewer import otlp_store
from eval_pipeline.headless_backend import HeadlessOtlpBackend, _bind_listener, _make_headless_app


def test_listener_keeps_its_selected_port_bound():
    listener = _bind_listener()
    try:
        port = listener.getsockname()[1]
        contender = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(OSError):
                contender.bind(("127.0.0.1", port))
        finally:
            contender.close()
    finally:
        listener.close()


@pytest.mark.asyncio
async def test_sync_waits_for_the_batch_before_its_marker(monkeypatch):
    first_started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()
    release_second = threading.Event()
    committed = []

    def write(batch):
        if batch == [b"first"]:
            first_started.set()
            assert release_first.wait(5)
        else:
            second_started.set()
            assert release_second.wait(5)
        committed.extend(batch)
        return [{} for _ in batch]

    monkeypatch.setattr(otlp_store, "init_db", lambda: None)
    monkeypatch.setattr(otlp_store, "ingest_batch_write_bytes", write)
    app = _make_headless_app()
    sync_endpoint = next(
        route.endpoint for route in app.routes if getattr(route, "path", None) == "/v1/sync"
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            try:
                assert (await client.post("/v1/traces", content=b"first")).status_code == 200
                assert await asyncio.to_thread(first_started.wait, 5)
                assert (await client.post("/v1/traces", content=b"second")).status_code == 200
                sync = asyncio.create_task(sync_endpoint())
                await asyncio.sleep(0)
                release_first.set()
                assert await asyncio.to_thread(second_started.wait, 5)
                await asyncio.sleep(0)
                assert not sync.done(), "sync returned before its preceding batch committed"
                release_second.set()
                assert json.loads((await asyncio.wait_for(sync, 5)).body) == {"synced": True}
                assert committed == [b"first", b"second"]
            finally:
                release_first.set()
                release_second.set()


def test_concurrent_headless_servers_isolate_reads_and_writes():
    first, second = HeadlessOtlpBackend(), HeadlessOtlpBackend()
    previous = otlp_store.DB_PATH
    resource = {"attributes": [{"key": "session.id", "value": {"stringValue": "one"}}]}
    spans = [{"spanId": "01" * 8, "traceId": "01" * 16, "name": "only-first"}]
    payload = {"resourceSpans": [{"resource": resource, "scopeSpans": [{"spans": spans}]}]}
    try:
        url1, url2 = first.start(), second.start()
        with httpx.Client(trust_env=False) as client:
            client.post(url1 + "/v1/traces", json=payload).raise_for_status()
            client.post(url1 + "/v1/sync").raise_for_status()
            query = "/api/trace?session_id=one"
            assert client.get(url1 + query).json()["total_count"] == 1
            assert client.get(url2 + query).status_code == 404
            assert otlp_store.DB_PATH == previous
            first.stop()
            assert client.get(url2 + "/api/traces").status_code == 200
    finally:
        second.stop()
        first.stop()


@pytest.mark.parametrize("failure", ["tracing", "writer"])
@pytest.mark.asyncio
async def test_setup_failure_stops_backend(monkeypatch, failure):
    from aster import tracing
    from eval_pipeline import evaluator, headless_backend

    backend = HeadlessOtlpBackend()
    monkeypatch.setattr(headless_backend, "HeadlessOtlpBackend", lambda: backend)
    monkeypatch.setattr(evaluator, "_probe_otlp", lambda endpoint: False)

    def fail(*args, **kwargs):
        raise RuntimeError("setup failed")

    if failure == "tracing":
        monkeypatch.setattr(tracing, "enable_tracing", fail)
    monkeypatch.setattr(evaluator.NullExperimentWriter, "start", fail)
    try:
        with pytest.raises(RuntimeError, match="setup failed"):
            await evaluator.Evaluator().run(no_files=True)
        assert backend._thread is not None and not backend._thread.is_alive()
        assert backend._tmpdir is None
    finally:
        backend.stop()


@pytest.mark.asyncio
async def test_overlapping_evaluators_preserve_the_first_trace_destination(monkeypatch):
    from eval_pipeline import evaluator

    entered = asyncio.Event()
    finish = asyncio.Event()

    async def run_batch(*args, **kwargs):
        if entered.is_set():
            pytest.fail("a second evaluation replaced the active trace destination")
        entered.set()
        await finish.wait()
        return []

    monkeypatch.setattr(evaluator, "_probe_otlp", lambda endpoint: False)
    monkeypatch.setattr(evaluator, "run_evaluation", run_batch)
    first = asyncio.create_task(evaluator.Evaluator().run(no_files=True))
    try:
        await asyncio.wait_for(entered.wait(), 10)
        with pytest.raises(RuntimeError, match="evaluation is already running"):
            await evaluator.Evaluator().run(no_files=True)
    finally:
        finish.set()
        await first


@pytest.mark.asyncio
async def test_sequential_evaluations_export_their_own_experiment(tmp_path, monkeypatch):
    from opentelemetry import trace

    from aster.otlp import otlp_attrs_to_dict
    from eval_pipeline import evaluator

    async def record(*args, **kwargs):
        with trace.get_tracer(__name__).start_as_current_span("probe"):
            pass
        return []

    monkeypatch.setattr(evaluator, "_probe_otlp", lambda endpoint: False)
    monkeypatch.setattr(evaluator, "run_evaluation", record)
    runner = evaluator.Evaluator(output_dir=tmp_path)
    for _ in range(2):
        result = await runner.run(quiet=True)
        directory = result.output_file.parent
        (path,) = (directory / "traces").glob("*.jsonl")
        payload = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        attrs = payload["resourceSpans"][0]["resource"]["attributes"]
        assert otlp_attrs_to_dict(attrs)["experiment"] == directory.name


@pytest.mark.asyncio
async def test_failed_run_restores_tracing_and_marks_report_failed(tmp_path, monkeypatch):
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from aster import tracing
    from eval_pipeline import evaluator

    original = InMemorySpanExporter()
    original.synchronous = True
    caller_files = tmp_path / "caller"
    tracing.enable_tracing(exporters=[original, tracing.exporters.journal_file(caller_files)])
    tracer = trace.get_tracer(__name__)
    monkeypatch.setattr(evaluator, "_probe_otlp", lambda endpoint: False)

    async def fail(*args, **kwargs):
        tracing.journal_llm_call(
            model="test", messages=[{"role": "user", "content": "during-run"}], session_id="eval"
        )
        with tracer.start_as_current_span("during-run"):
            pass
        raise RuntimeError("batch failed")

    monkeypatch.setattr(evaluator, "run_evaluation", fail)
    try:
        with pytest.raises(RuntimeError, match="batch failed"):
            await evaluator.Evaluator(output_dir=tmp_path).run()
        with tracer.start_as_current_span("after-run"):
            pass
        assert [span.name for span in original.get_finished_spans()] == ["after-run"]
        assert not (caller_files / "eval.aster.jsonl").exists()
        tracing.journal_llm_call(
            model="test", messages=[{"role": "user", "content": "after-run"}], session_id="caller"
        )
        assert (caller_files / "caller.aster.jsonl").exists()
        (report,) = tmp_path.glob("*/*.aster-eval.jsonl")
        assert json.loads(report.read_text(encoding="utf-8").splitlines()[-1])["status"] == "failed"
    finally:
        tracing.enable_tracing(exporters=[])


def test_stop_closes_only_the_headless_database(tmp_path, monkeypatch):
    previous_path = otlp_store.DB_PATH
    previous_db = otlp_store._db
    live_path = tmp_path / "live-viewer.db"
    monkeypatch.setattr(otlp_store, "DB_PATH", live_path)
    otlp_store.init_db()
    previous_live_db = otlp_store._db
    live_db = otlp_store._get_db()
    backend = HeadlessOtlpBackend()
    try:
        endpoint = backend.start()
        temporary = Path(backend._tmpdir.name)
        assert otlp_store._db is previous_live_db
        with httpx.Client(base_url=endpoint) as client:
            assert client.post("/v1/traces", content=b"{").status_code == 200
            error = client.post("/v1/sync")
            assert error.status_code == 503
            assert error.json()["synced"] is False
            assert client.post("/v1/traces", json={"resourceSpans": []}).status_code == 200
            assert client.post("/v1/sync").status_code == 200
            assert client.get("/api/traces").status_code == 200
        owned = [
            connection
            for connection, path in otlp_store._connections.items()
            if path == (temporary / "eval_traces.db").resolve()
        ]
        assert len(owned) >= 3, "exercise schema, writer and request-thread connections"
        backend.stop()
        assert not temporary.exists()
        for connection in owned:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")
        assert otlp_store.DB_PATH == live_path
        assert live_db.execute("SELECT 1").fetchone()[0] == 1
        assert otlp_store._get_db() is live_db
        backend.stop()
    finally:
        backend.stop()
        otlp_store.close_db(live_path)
        otlp_store.DB_PATH = previous_path
        otlp_store._db = previous_db


def test_stop_preserves_database_while_server_is_alive(tmp_path):
    backend = HeadlessOtlpBackend()
    backend._server = SimpleNamespace(should_exit=False)
    backend._thread = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True)
    cleaned = []
    backend._tmpdir = SimpleNamespace(name=str(tmp_path), cleanup=lambda: cleaned.append(True))
    with pytest.raises(RuntimeError, match="database was preserved"):
        backend.stop()
    assert backend._server.should_exit
    assert not cleaned


def test_start_failure_closes_listener_and_restores_database(monkeypatch):
    previous_path = otlp_store.DB_PATH
    previous_db = otlp_store._db
    backend = HeadlessOtlpBackend()

    def fail_readiness_check():
        raise RuntimeError("no")

    monkeypatch.setattr(backend, "_wait_ready", fail_readiness_check)

    with pytest.raises(RuntimeError, match="no"):
        backend.start()

    assert backend._listener is None
    assert backend._tmpdir is None
    assert otlp_store.DB_PATH == previous_path
    assert otlp_store._db is previous_db
