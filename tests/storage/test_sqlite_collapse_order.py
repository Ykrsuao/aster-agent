# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SQLite keeps active history order after earlier collapses leave position gaps."""

import sqlite3

import pytest

from aster.context_blocks import EventStatus, UserEvent
from aster.events import Summary
from aster.runtime.event_backend import InMemoryBackend
from aster.runtime.event_manager import EventManager
from aster.storage import SQLiteStorageManager
from aster.storage.sqlite import SQLiteEventBackend


def test_repeated_collapses_and_recollapse_keep_order(sqlite_conn):
    backends = [InMemoryBackend(), SQLiteEventBackend(sqlite_conn)]
    managers = [EventManager(backend) for backend in backends]
    for manager in managers:
        for i in range(20):
            manager.add(UserEvent(content=f"message {i + 1}"))

    for start, end in (("3", "6"), ("12", "15"), ("17", "18")):
        for manager in managers:
            manager.collapse(start, end, summary_text="original summary")
        assert backends[1].active_tags() == backends[0].active_tags()

    expected = ["1", "2", "3..6", "7", "8", "9", "10", "11", "12..15", "16", "17..18", "19", "20"]
    assert backends[1].active_tags() == expected
    for manager, backend in zip(managers, backends, strict=True):
        assert manager.collapse("12", "15", summary_text="revised summary") == "12..15"
        summary = backend.get("12..15")
        assert isinstance(summary, Summary)
        assert summary.children_tags == ["12", "13", "14", "15"]
        assert summary.summary_text == "revised summary"
        assert backend.active_tags() == expected


def test_collapses_and_tail_append_keep_order_across_reopen(tmp_path):
    path = tmp_path / "history.db"
    with SQLiteStorageManager(path) as storage:
        manager = EventManager(storage.event_backend)
        for i in range(20):
            manager.add(UserEvent(content=f"message {i + 1}"))
        manager.collapse("3", "6", summary_text="first summary")

    with SQLiteStorageManager(path) as storage:
        manager = EventManager(storage.event_backend)
        manager.collapse("12", "15", summary_text="second summary")
        manager.collapse("17", "18", summary_text="third summary")
        assert manager.add(UserEvent(content="tail message")) == "21"
        manager.collapse("19", "21", summary_text="tail summary")

    with SQLiteStorageManager(path) as storage:
        assert storage.event_backend.active_tags() == [
            "1",
            "2",
            "3..6",
            "7",
            "8",
            "9",
            "10",
            "11",
            "12..15",
            "16",
            "17..18",
            "19..21",
        ]
        original = storage.event_backend.get("12")
        assert isinstance(original, UserEvent)
        assert original.content == "message 12"
        assert original.status == EventStatus.ARCHIVED
        tail = storage.event_backend.get("19..21")
        assert isinstance(tail, Summary)
        assert tail.children_tags == ["19", "20", "21"]


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        (0, ["6", "1", "4", "5"]),
        (1, ["1", "6", "4", "5"]),
        (2, ["1", "4", "6", "5"]),
        (3, ["1", "4", "5", "6"]),
        (99, ["1", "4", "5", "6"]),
        (-1, ["1", "4", "6", "5"]),
        (-3, ["6", "1", "4", "5"]),
        (-99, ["6", "1", "4", "5"]),
    ],
)
def test_insert_active_tag_uses_list_index_after_removals(sqlite_conn, index, expected):
    backend = SQLiteEventBackend(sqlite_conn)
    for i in range(1, 7):
        backend.store(str(i), UserEvent(content=f"message {i}"))
    for tag in ("2", "3", "6"):
        backend.remove_active_tag(tag)

    backend.insert_active_tag("6", index)

    assert backend.active_tags() == expected


@pytest.mark.parametrize("index", [0, 99, -1])
def test_insert_active_tag_into_empty_history(sqlite_conn, index):
    backend = SQLiteEventBackend(sqlite_conn)
    backend.store("1", UserEvent(content="message"))
    backend.remove_active_tag("1")

    backend.insert_active_tag("1", index)

    assert backend.active_tags() == ["1"]


@pytest.mark.parametrize("use_sqlite", [False, True])
def test_invalid_summary_preserves_history(sqlite_conn, use_sqlite):
    backend = SQLiteEventBackend(sqlite_conn) if use_sqlite else InMemoryBackend()
    manager = EventManager(backend)
    for _ in range(3):
        manager.add(UserEvent(content="original"))
    original = [event.model_dump() for event in backend.all_events()]

    with pytest.raises(TypeError, match="summary_text"):
        manager.collapse("1", "2", summary_text={"invalid": "summary"})

    assert backend.active_tags() == ["1", "2", "3"]
    assert [event.model_dump() for event in backend.all_events()] == original


@pytest.mark.parametrize("failure", ["ABORT", "ROLLBACK"])
def test_failed_sqlite_collapse_rolls_back_across_reopen(tmp_path, failure):
    path = tmp_path / "history.db"
    with SQLiteStorageManager(path) as storage:
        backend = storage.event_backend
        manager = EventManager(backend)
        for _ in range(3):
            manager.add(UserEvent(content="original"))
        original = [event.model_dump() for event in backend.all_events()]
        storage._conn.execute(
            "CREATE TRIGGER fail_archive BEFORE UPDATE OF status ON events "
            f"WHEN NEW.tag = '2' BEGIN SELECT RAISE({failure}, 'archive failed'); END"
        )
        emitted = []
        manager.on("Summary", emitted.append)
        with pytest.raises(sqlite3.IntegrityError, match="archive failed"):
            manager.collapse("1", "2", summary_text="summary")
        assert not emitted

    with SQLiteStorageManager(path) as storage:
        assert storage.event_backend.active_tags() == ["1", "2", "3"]
        assert [event.model_dump() for event in storage.event_backend.all_events()] == original
        assert storage.event_backend.get("1..2") is None
        storage._conn.execute("DROP TRIGGER fail_archive")
        manager = EventManager(storage.event_backend)
        assert manager.collapse("1", "2", summary_text="summary") == "1..2"
        assert manager.add(UserEvent(content="after retry")) == "4"


@pytest.mark.parametrize("legacy", [False, True])
def test_failed_in_memory_collapse_restores_original_objects(monkeypatch, legacy):
    backend = InMemoryBackend()

    class LegacyBackend:
        def active_tags(self):
            return backend._active_tags

        def __getattr__(self, name):
            if name == "transaction":
                raise AttributeError(name)
            return getattr(backend, name)

    manager = EventManager(LegacyBackend() if legacy else backend)
    events = [UserEvent(content="original") for _ in range(3)]
    for event in events:
        manager.add(event)
    original = [event.model_dump() for event in events]
    set_status = backend.set_status

    def fail_after_write(tag, status):
        result = set_status(tag, status)
        if tag == "2":
            raise OSError("archive failed")
        return result

    monkeypatch.setattr(backend, "set_status", fail_after_write)
    with pytest.raises(OSError, match="archive failed"):
        manager.collapse("1", "2", summary_text="summary")

    assert backend.active_tags() == ["1", "2", "3"]
    assert [event.model_dump() for event in backend.all_events()] == original
    assert all(backend.get(str(index)) is event for index, event in enumerate(events, 1))


@pytest.mark.parametrize("connection_rollback_fails", [False, True])
def test_rollback_io_failure_never_commits_partial_collapse(tmp_path, connection_rollback_fails):
    class FaultConnection(sqlite3.Connection):
        failed = False
        armed = False

        def execute(self, sql, parameters=()):
            if self.failed:
                raise sqlite3.OperationalError("persistent rollback I/O failure")
            if self.armed and sql.startswith("UPDATE events SET data") and parameters[-1] == "2":
                self.failed = True
                raise sqlite3.OperationalError("original archive I/O failure")
            return super().execute(sql, parameters)

        def rollback(self):
            if connection_rollback_fails:
                raise sqlite3.OperationalError("connection rollback I/O failure")
            return super().rollback()

    path = tmp_path / "history.db"
    with SQLiteStorageManager(path) as storage:
        backend = storage.event_backend
        manager = EventManager(backend)
        for _ in range(3):
            manager.add(UserEvent(content="original"))
        original = [event.model_dump() for event in backend.all_events()]
        storage._conn.close()
        storage._conn = conn = sqlite3.connect(path, factory=FaultConnection)
        backend._conn = conn
        conn.armed = True

        with pytest.raises(sqlite3.OperationalError, match="original archive I/O failure") as exc:
            manager.collapse("1", "2", summary_text="summary")

        assert "Savepoint rollback failed" in exc.value.__notes__[0]
        assert backend._transaction_depth == 0
        if connection_rollback_fails:
            with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                conn.commit()
        else:
            assert not conn.in_transaction
        conn.failed = conn.armed = False

    with SQLiteStorageManager(path) as storage:
        assert storage.event_backend.active_tags() == ["1", "2", "3"]
        assert [event.model_dump() for event in storage.event_backend.all_events()] == original


def test_nested_rollback_clears_writes_after_inner_transaction_aborts(tmp_path):
    path = tmp_path / "history.db"
    with SQLiteStorageManager(path) as storage:
        backend = storage.event_backend
        manager = EventManager(backend)
        for _ in range(3):
            manager.add(UserEvent(content="original"))
        original = [event.model_dump() for event in backend.all_events()]
        storage._conn.execute(
            "CREATE TRIGGER fail_archive BEFORE UPDATE OF status ON events "
            "WHEN NEW.tag = '2' BEGIN SELECT RAISE(ROLLBACK, 'archive failed'); END"
        )

        with pytest.raises(sqlite3.OperationalError, match="no such savepoint"):
            with backend.transaction():
                manager.add(UserEvent(content="outer write"))
                with pytest.raises(sqlite3.IntegrityError, match="archive failed"):
                    manager.collapse("1", "2", summary_text="summary")
                manager.add(UserEvent(content="write after inner rollback"))

        assert not storage._conn.in_transaction
        assert backend._transaction_depth == 0

    with SQLiteStorageManager(path) as storage:
        assert storage.event_backend.active_tags() == ["1", "2", "3"]
        assert [event.model_dump() for event in storage.event_backend.all_events()] == original
