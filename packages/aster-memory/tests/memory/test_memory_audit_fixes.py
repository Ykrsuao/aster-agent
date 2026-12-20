# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for aster-memory store, references, and background reflection fixes."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from aster_memory.config import MemoryConfig, ReflectionPolicy
from aster_memory.manager import MemoryManager
from aster_memory.references import _MAX_FILE_CHARS, resolve
from aster_memory.schema import Memory, MemoryRef, MemoryType
from aster_memory.store import MemoryStore


def test_store_save_unarchive_restores_vector_index(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "mem.sqlite"), embedding_dim=4)
    try:
        vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        m = Memory(type=MemoryType.INFO, content="remember me")
        store.add(m, vec)
        assert [mid for mid, _ in store.knn(vec, 5)] == [m.id]

        store.archive(m.id)
        assert store.knn(vec, 5) == []

        loaded = store.get(m.id)
        assert loaded is not None and loaded.archived is True
        loaded.archived = False
        store.save(loaded)

        assert [mid for mid, _ in store.knn(vec, 5)] == [m.id]
    finally:
        store.close()


def test_store_owned_ids_handles_more_than_sqlite_variable_limit(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "mem.sqlite"), embedding_dim=4)
    try:
        vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        m = Memory(type=MemoryType.INFO, content="owned", owner="coder")
        store.add(m, vec)
        ids = [f"fake-{i}" for i in range(35_000)] + [m.id]
        assert store._owned_ids(ids, "coder") == {m.id}
    finally:
        store.close()


def test_references_reads_only_bounded_prefix(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    big = tmp_path / "huge.txt"
    big.write_text("A" * (_MAX_FILE_CHARS * 5), encoding="utf-8")

    # Ensure path.read_text() is NOT used to read the whole file
    def _forbid_read_text(*args, **kwargs):
        raise AssertionError("read_text() reads the entire file into RAM")

    monkeypatch.setattr(Path, "read_text", _forbid_read_text)
    res = resolve(MagicMock(), MagicMock(), MemoryRef(kind="file", key="huge.txt"))
    assert res.status == "LIVE"
    assert res.value_repr is not None and len(res.value_repr) <= 500


def test_uninstall_stops_background_reflection_before_closing_store(tmp_path: Path) -> None:
    started = threading.Event()
    crashed: list[BaseException] = []

    agent = MagicMock()
    agent.event_manager = MagicMock()
    agent.event_manager.on.return_value = lambda: None
    agent.context_manager = MagicMock()

    cfg = MemoryConfig(
        path=str(tmp_path / "bg.sqlite"),
        instruct=False,
        reflection=ReflectionPolicy(background=True),
    )
    mgr = MemoryManager(agent, config=cfg)

    def _slow_consolidate(*, should_stop, **kwargs):
        started.set()
        for _ in range(50):
            if should_stop():
                break
            time.sleep(0.02)
        # Touch store to verify it has NOT been closed out from under us
        try:
            mgr.store.count()
        except BaseException as exc:
            crashed.append(exc)
            raise
        from aster_memory.reflection import ReflectionReport

        return ReflectionReport()

    mgr.reflection_engine.consolidate_interruptible = _slow_consolidate  # type: ignore[method-assign]
    mgr.reflect()
    assert started.wait(timeout=2.0)
    mgr.uninstall()
    assert not crashed
