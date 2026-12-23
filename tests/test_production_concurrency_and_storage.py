# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Stage 3 concurrency, storage, backpressure, and sandbox wire hardening."""

from __future__ import annotations

import asyncio
import errno
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgpack
import pytest
from aster_memory import (
    HashingEmbedder,
    Memory,
    MemoryConfig,
    MemoryManager,
    MemoryStore,
    MemoryType,
    ReflectionPolicy,
)
from aster_memory.reflection import ReflectionReport
from starlette.testclient import TestClient

from aster import Agent
from aster.runtime.sandbox.errors import CellSerializationError
from aster.runtime.sandbox.wire import _MAX_DECODE_DEPTH, _NDARRAY, _TUPLE, Codec
from aster.tracing import _litellm_journal as journal_mod
from aster.unifiedllm import FakeLLMClient
from aster.viewer import main as viewer_main
from aster.viewer import otlp_store


class TestJournalBoundedFifoQueue:
    def test_queue_enforces_fifo_order_and_drops_when_full(self, monkeypatch):
        journal_mod.flush_pending(timeout=5)
        order: list[int] = []
        started = threading.Event()
        release = threading.Event()

        def fake_urlopen(req, timeout=15.0):
            body = req.data.decode("utf-8")
            idx = int(body.split(":")[1].rstrip("}"))
            if idx == 0:
                started.set()
                release.wait(timeout=5)
            order.append(idx)
            resp = MagicMock()
            resp.status = 200
            resp.__enter__ = lambda s: s
            resp.__exit__ = lambda *a: False
            return resp

        monkeypatch.setattr(journal_mod, "_POST_QUEUE_MAXSIZE", 2)
        dropped_before = journal_mod._DROPPED_POSTS
        with patch(
            "aster.tracing._litellm_journal.urllib.request.urlopen", side_effect=fake_urlopen
        ):
            # 0 starts immediately in worker; 1 and 2 fill the queue; 3 and 4 must be dropped
            journal_mod._post_json("http://example.invalid/0", {"n": 0})
            assert started.wait(timeout=2)
            journal_mod._post_json("http://example.invalid/1", {"n": 1})
            journal_mod._post_json("http://example.invalid/2", {"n": 2})
            journal_mod._post_json("http://example.invalid/3", {"n": 3})
            journal_mod._post_json("http://example.invalid/4", {"n": 4})
            release.set()
            journal_mod.flush_pending(timeout=5)

        assert order == [0, 1, 2]
        assert journal_mod._DROPPED_POSTS >= dropped_before + 2


class TestTraceSqliteHardening:
    @pytest.fixture
    def viewer_client(self, tmp_path, monkeypatch):
        monkeypatch.setattr(otlp_store, "DB_PATH", tmp_path / "traces.db")
        monkeypatch.setattr(otlp_store, "_db", None)
        monkeypatch.setattr(
            viewer_main,
            "_ingest_queue",
            asyncio.Queue(maxsize=viewer_main._INGEST_QUEUE_MAX_ITEMS),
        )
        monkeypatch.setattr(
            viewer_main,
            "_write_executor",
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="sqlite-writer-s3-test"),
        )
        if hasattr(otlp_store._read_tls, "conn"):
            del otlp_store._read_tls.conn
        if hasattr(otlp_store._write_tls, "conn"):
            del otlp_store._write_tls.conn
        with TestClient(
            viewer_main.app, base_url="http://localhost", client=("127.0.0.1", 54321)
        ) as client:
            yield client
        if hasattr(otlp_store._read_tls, "conn"):
            del otlp_store._read_tls.conn
        if hasattr(otlp_store._write_tls, "conn"):
            del otlp_store._write_tls.conn

    def test_wal_journal_size_limit_is_configured(self, viewer_client):
        db = otlp_store._get_db()
        limit = db.execute("PRAGMA journal_size_limit").fetchone()[0]
        assert limit == otlp_store._WAL_JOURNAL_SIZE_LIMIT

    def test_delete_session_is_atomic_on_mid_delete_failure(self, viewer_client):
        otlp_store.ingest(
            {
                "resourceSpans": [
                    {
                        "resource": {
                            "attributes": [
                                {"key": "session.id", "value": {"stringValue": "atomic-sess"}}
                            ]
                        },
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "traceId": "11" * 16,
                                        "spanId": "22" * 8,
                                        "name": "root",
                                        "startTimeUnixNano": "1000",
                                        "endTimeUnixNano": "2000",
                                    }
                                ]
                            }
                        ],
                    }
                ]
            }
        )
        db = otlp_store._get_db()
        # Trigger an error when deleting from the sessions table after spans were deleted
        db.execute(
            "CREATE TRIGGER fail_session_delete BEFORE DELETE ON sessions "
            "BEGIN SELECT RAISE(ABORT, 'injected failure'); END;"
        )
        with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
            otlp_store.delete_session("atomic-sess")
        # Transaction must have rolled back so spans were NOT lost
        assert len(otlp_store.get_session_spans("atomic-sess")) == 1

    def test_experiment_traces_endpoint_supports_bounded_pagination(self, viewer_client):
        for i in range(3):
            otlp_store.ingest(
                {
                    "resourceSpans": [
                        {
                            "resource": {
                                "attributes": [
                                    {"key": "session.id", "value": {"stringValue": f"exp-s-{i}"}},
                                    {"key": "experiment", "value": {"stringValue": "exp-bounded"}},
                                ]
                            },
                            "scopeSpans": [
                                {
                                    "spans": [
                                        {
                                            "traceId": f"{i + 1:032x}",
                                            "spanId": f"{i + 1:016x}",
                                            "name": "root",
                                            "startTimeUnixNano": "1000",
                                            "endTimeUnixNano": "2000",
                                        }
                                    ]
                                }
                            ],
                        }
                    ]
                }
            )
        resp = viewer_client.get("/api/experiment/exp-bounded/traces?limit=2&offset=0")
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["sessions"]) == 2
        assert body["total_sessions"] == 3
        assert body["has_more"] is True


class TestMemoryConcurrencyAndStorage:
    def test_uninstall_waits_for_in_flight_consolidation_before_closing_store(self, tmp_path):
        llm = FakeLLMClient()

        class A(Agent, llm=llm):
            pass

        cfg = MemoryConfig(
            enabled=True,
            storage_path=str(tmp_path / "mem.sqlite"),
            reflection=ReflectionPolicy(background=True),
        )
        agent = A()
        mgr = MemoryManager(agent, cfg, embedder=HashingEmbedder(dim=16))
        started = threading.Event()
        errors: list[BaseException] = []

        def slow_consolidate(**_kwargs):
            started.set()
            time.sleep(0.15)
            # Access store near the end of consolidation — must still be open!
            try:
                mgr.store.count()
            except BaseException as exc:
                errors.append(exc)
            return ReflectionReport()

        mgr.reflection_engine.consolidate_interruptible = slow_consolidate  # type: ignore[method-assign]
        t = threading.Thread(
            target=mgr._consolidate_after_task,
            args=(SimpleNamespace(method_name="task", result="ok"),),
            daemon=True,
        )
        t.start()
        assert started.wait(timeout=2)

        mgr.uninstall()
        t.join(timeout=2)
        assert not errors

    def test_manual_reflect_and_auto_consolidation_are_mutually_exclusive(self, tmp_path):
        llm = FakeLLMClient()

        class A(Agent, llm=llm):
            pass

        cfg = MemoryConfig(
            enabled=True,
            storage_path=str(tmp_path / "mem_mutex.sqlite"),
            reflection=ReflectionPolicy(background=True),
        )
        agent = A()
        mgr = MemoryManager(agent, cfg, embedder=HashingEmbedder(dim=16))
        entered = threading.Event()
        release = threading.Event()
        calls = 0

        def blocking_consolidate(**_kwargs):
            nonlocal calls
            calls += 1
            entered.set()
            release.wait(timeout=5)
            return ReflectionReport()

        mgr.reflection_engine.consolidate_interruptible = blocking_consolidate  # type: ignore[method-assign]
        try:
            mgr.reflect(trigger="manual")
            assert entered.wait(timeout=2)
            # Second concurrent automatic consolidation must be skipped cleanly
            mgr._consolidate_after_task(SimpleNamespace(method_name="task", result="ok"))
            assert calls == 1
        finally:
            release.set()
            mgr.uninstall()

    def test_rebuild_embeddings_falls_back_when_hardlinks_unsupported(self, tmp_path):
        src = tmp_path / "src.sqlite"
        dst = tmp_path / "dst.sqlite"
        emb1 = HashingEmbedder(dim=16)
        emb2 = HashingEmbedder(dim=32)
        store = MemoryStore(src, embedding_identity=emb1.identity, embedding_dim=emb1.dim)
        try:
            store.add(
                Memory(content="hello world", type=MemoryType.INFO),
                embedding=emb1.embed("hello world"),
            )
            with patch(
                "os.link",
                side_effect=OSError(errno.EPERM, "Operation not permitted"),
            ):
                out = store.rebuild_embeddings(emb2, destination=dst)
            assert out == dst and dst.exists()
            with pytest.raises(FileExistsError):
                store.rebuild_embeddings(emb2, destination=dst)
        finally:
            store.close()


class TestSandboxWireHardening:
    def test_codec_rejects_excessive_ext_nesting_depth(self):
        codec = Codec()
        payload = msgpack.packb(1)
        for _ in range(_MAX_DECODE_DEPTH + 5):
            payload = msgpack.packb(msgpack.ExtType(_TUPLE, payload))
        with pytest.raises(CellSerializationError, match="nesting depth"):
            codec.loads(payload)

    def test_codec_rejects_malformed_ndarray_shape_and_size(self):
        codec = Codec()
        bad_neg = msgpack.packb(msgpack.ExtType(_NDARRAY, msgpack.packb(["<i4", [-1, 2], b""])))
        with pytest.raises(CellSerializationError, match="non-negative"):
            codec.loads(bad_neg)

        bad_size = msgpack.packb(
            msgpack.ExtType(_NDARRAY, msgpack.packb(["<i4", [100, 100], b"\x00\x00\x00\x00"]))
        )
        with pytest.raises(CellSerializationError, match="buffer size"):
            codec.loads(bad_size)

        bad_zero_itemsize = msgpack.packb(
            msgpack.ExtType(_NDARRAY, msgpack.packb(["|V0", [10, 10], b""]))
        )
        with pytest.raises(CellSerializationError, match="positive itemsize"):
            codec.loads(bad_zero_itemsize)

        bad_huge_shape = msgpack.packb(
            msgpack.ExtType(_NDARRAY, msgpack.packb(["<i4", [10**6, 10**6], b""]))
        )
        with pytest.raises(CellSerializationError, match="maximum allowed"):
            codec.loads(bad_huge_shape)
        assert not hasattr(codec, "_decode_depth")

    def test_delete_session_respects_outer_transaction(self, tmp_path):
        db_file = tmp_path / "outer_tx.db"
        orig_path = otlp_store.DB_PATH
        otlp_store.DB_PATH = db_file
        try:
            otlp_store.init_db()
            otlp_store.ingest(
                {
                    "resourceSpans": [
                        {
                            "resource": {
                                "attributes": [
                                    {"key": "session.id", "value": {"stringValue": "outer-s1"}}
                                ]
                            },
                            "scopeSpans": [
                                {
                                    "spans": [
                                        {
                                            "traceId": "aa" * 16,
                                            "spanId": "bb" * 8,
                                            "name": "root",
                                            "startTimeUnixNano": "1000",
                                            "endTimeUnixNano": "2000",
                                        }
                                    ]
                                }
                            ],
                        }
                    ]
                }
            )
            conn = otlp_store._get_db()
            conn.execute("BEGIN IMMEDIATE")
            assert otlp_store.delete_session("outer-s1") is True
            # Outer transaction still owns commit/rollback.
            assert conn.in_transaction
            conn.rollback()
            assert otlp_store.get_session_spans("outer-s1")
        finally:
            otlp_store.close_db(db_file)
            otlp_store.DB_PATH = orig_path

    def test_memory_reflect_rolls_back_on_thread_start_error_and_rebuild_unlinks_partial(
        self, tmp_path
    ):
        import shutil

        class _MemAgent(Agent, llm=FakeLLMClient()):
            pass

        cfg = MemoryConfig(
            enabled=True,
            db_path=tmp_path / "mem_err.sqlite",
            reflection=ReflectionPolicy(enabled=True, background=True, trigger="manual"),
        )
        mgr = MemoryManager(_MemAgent(), cfg, embedder=HashingEmbedder(dim=16))
        try:
            with patch("threading.Thread.start", side_effect=RuntimeError("thread limit")):
                with pytest.raises(RuntimeError, match="thread limit"):
                    mgr.reflect(trigger="manual")
            assert mgr._reflecting is False
            assert mgr._reflect_idle.is_set()
        finally:
            mgr.uninstall()

        src = tmp_path / "src_fail.sqlite"
        dst = tmp_path / "dst_fail.sqlite"
        emb1 = HashingEmbedder(dim=16)
        emb2 = HashingEmbedder(dim=32)
        store = MemoryStore(src, embedding_identity=emb1.identity, embedding_dim=emb1.dim)
        try:
            store.add(
                Memory(content="hello", type=MemoryType.INFO),
                embedding=emb1.embed("hello"),
            )
            with (
                patch("os.link", side_effect=OSError(errno.EPERM, "no link")),
                patch.object(shutil, "copyfileobj", side_effect=OSError(errno.ENOSPC, "disk full")),
            ):
                with pytest.raises(OSError, match="disk full"):
                    store.rebuild_embeddings(emb2, destination=dst)
            assert not dst.exists()
        finally:
            store.close()

    def test_journal_post_rolls_back_pending_when_worker_start_fails(self, monkeypatch):
        journal_mod.flush_pending(timeout=5)
        monkeypatch.setattr(journal_mod, "_POST_WORKER", None)
        with patch("threading.Thread.start", side_effect=RuntimeError("cannot start thread")):
            with pytest.raises(RuntimeError, match="cannot start thread"):
                journal_mod._post_json("http://127.0.0.1:9/fail", {"x": 1}, timeout=1.0)
        assert not journal_mod._PENDING_THREADS
        assert not journal_mod._POST_QUEUE
