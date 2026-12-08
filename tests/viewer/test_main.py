# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HTTP-layer tests for the journal endpoints in main.py.

Uses Starlette TestClient to exercise the full FastAPI request/response cycle,
including input validation (400), session-existence checks (404), and happy paths.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import pytest
from starlette.testclient import TestClient

from aster.viewer import main as main_module
from aster.viewer import otlp_store
from aster.viewer.main import app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_db() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE llm_calls (
            call_id          TEXT PRIMARY KEY,
            session_id       TEXT NOT NULL,
            span_id          TEXT,
            model            TEXT,
            ts_start         REAL,
            ts_end           REAL,
            input_skeleton   TEXT NOT NULL,
            output_messages  TEXT NOT NULL,
            tokens           TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_llm_calls_session ON llm_calls(session_id);
        CREATE INDEX IF NOT EXISTS idx_llm_calls_span ON llm_calls(span_id);

        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            experiment TEXT NOT NULL,
            span_count INTEGER DEFAULT 0,
            modified REAL DEFAULT 0,
            resource_attrs TEXT,
            eval_passed INTEGER,
            eval_metadata TEXT
        );

        CREATE TABLE spans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            trace_id TEXT,
            span_id TEXT,
            parent_span_id TEXT,
            name TEXT,
            kind INTEGER,
            start_time_ns INTEGER,
            end_time_ns INTEGER,
            status_code INTEGER,
            status_message TEXT,
            attributes TEXT,
            resource TEXT,
            events TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_spans_session ON spans(session_id);

        CREATE TABLE IF NOT EXISTS annotations (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            span_id TEXT,
            target TEXT,
            name TEXT NOT NULL,
            score REAL,
            label TEXT,
            comment TEXT,
            tags TEXT,
            created_at TEXT NOT NULL,
            author_id TEXT,
            source TEXT NOT NULL DEFAULT 'human',
            metadata TEXT
        );
    """)
    db.commit()
    return db


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient backed by a fresh temporary DB.

    Redirects ``DB_PATH`` to a temp file so the lifespan's ``init_db()``
    creates a clean schema without touching the production ``traces.db``.
    Resets ``_db`` to ``None`` so ``init_db()`` re-creates it at the new path.

    After startup, patches the thread-local read/write connections to use
    the same ``_db`` connection so writes from the async handler (event loop
    thread) are visible to reads from the test thread without WAL lag.
    """
    monkeypatch.setattr(otlp_store, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(otlp_store, "_db", None)
    monkeypatch.setattr(
        main_module, "_ingest_queue", asyncio.Queue(maxsize=main_module._INGEST_QUEUE_MAX_ITEMS)
    )
    # Replace the module-level write executor with a fresh one so that the
    # lifespan shutdown (which calls .shutdown()) doesn't poison other tests.
    monkeypatch.setattr(
        main_module,
        "_write_executor",
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="sqlite-writer-test"),
    )
    # Clear any stale thread-local connections
    if hasattr(otlp_store._read_tls, "conn"):
        del otlp_store._read_tls.conn
    if hasattr(otlp_store._write_tls, "conn"):
        del otlp_store._write_tls.conn
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 54321)) as c:
        # After init_db(), share the _db connection across all threads
        db = otlp_store._db
        otlp_store._read_tls.conn = db
        otlp_store._write_tls.conn = db
        yield c
    # Clean up thread-local state
    if hasattr(otlp_store._read_tls, "conn"):
        del otlp_store._read_tls.conn
    if hasattr(otlp_store._write_tls, "conn"):
        del otlp_store._write_tls.conn


def _remote_client() -> TestClient:
    """A client whose requests arrive from a non-loopback address."""
    return TestClient(app, base_url="http://localhost", client=("10.9.9.9", 54321))


async def test_lifespan_closes_schema_read_and_write_connections(tmp_path, monkeypatch):
    path = tmp_path / "shutdown.db"
    monkeypatch.setattr(otlp_store, "DB_PATH", path)
    monkeypatch.setattr(otlp_store, "_db", None)
    monkeypatch.setattr(main_module, "_ingest_queue", asyncio.Queue())
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(main_module, "_write_executor", executor)
        try:
            async with main_module.lifespan(app):
                loop = asyncio.get_running_loop()
                connections = [
                    otlp_store._db,
                    await asyncio.to_thread(otlp_store._get_db),
                    await loop.run_in_executor(executor, otlp_store._get_write_db),
                ]
            for connection in connections:
                with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                    connection.execute("SELECT 1")
        finally:
            otlp_store.close_db(path)


def test_loopback_is_allowed_without_a_token(client, monkeypatch):
    monkeypatch.delenv("ASTER_VIEWER_AUTH_TOKEN", raising=False)
    assert client.get("/api/version").status_code == 200


def test_configured_token_is_required_even_on_loopback(client, monkeypatch):
    """A local reverse proxy must not turn remote users into trusted clients."""
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    assert client.get("/api/version").status_code == 401
    assert (
        client.get(
            "/api/version", headers={"Authorization": "Bearer test-viewer-token"}
        ).status_code
        == 200
    )
    client.cookies.set(main_module.SESSION_COOKIE, "test-viewer-token")
    assert client.get("/api/version").status_code == 200


def test_remote_without_token_configured_is_refused(client, monkeypatch):
    monkeypatch.delenv("ASTER_VIEWER_AUTH_TOKEN", raising=False)
    with _remote_client() as remote:
        assert remote.get("/api/version").status_code == 403


def test_remote_requires_credentials_when_token_configured(client, monkeypatch):
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    with _remote_client() as remote:
        unauthorized = remote.get("/api/version")
        assert unauthorized.status_code == 401
        assert unauthorized.headers["www-authenticate"] == "Bearer"

        assert remote.post("/api/refresh").status_code == 401

        by_header = remote.get(
            "/api/version", headers={"Authorization": "Bearer test-viewer-token"}
        )
        assert by_header.status_code == 200


def test_remote_authenticates_with_session_cookie(client, monkeypatch):
    """The browser path: the SPA cannot set an Authorization header."""
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    with _remote_client() as remote:
        remote.cookies.set(main_module.SESSION_COOKIE, "test-viewer-token")
        assert remote.get("/api/version").status_code == 200

    with _remote_client() as remote:
        remote.cookies.set(main_module.SESSION_COOKIE, "wrong-token")
        assert remote.get("/api/version").status_code == 401


def test_token_query_param_is_exchanged_for_a_cookie_and_stripped(client, monkeypatch):
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    with _remote_client() as remote:
        resp = remote.get(
            "/trace/abc123",
            params={"token": "test-viewer-token", "tab": "spans"},
            follow_redirects=False,
        )
        assert resp.status_code == 303
        # The token must not survive into the URL the browser ends up on, so
        # deep links shared afterwards carry no secret.
        assert resp.headers["location"] == "/trace/abc123?tab=spans"
        assert resp.headers["cache-control"] == "no-store"
        assert resp.headers["referrer-policy"] == "no-referrer"

        cookie = resp.headers["set-cookie"]
        assert "aster_viewer_session=test-viewer-token" in cookie
        assert "HttpOnly" in cookie
        assert "samesite=lax" in cookie.lower()


def test_wrong_token_query_param_issues_no_cookie(client, monkeypatch):
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    with _remote_client() as remote:
        resp = remote.get("/", params={"token": "guessed"}, follow_redirects=False)
        assert resp.status_code == 200
        assert "set-cookie" not in resp.headers


@pytest.mark.parametrize("path", ["/%2Foutside.example/path", "/%5Coutside.example/path"])
def test_token_bootstrap_redirect_stays_on_the_viewer(client, monkeypatch, path):
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    response = client.get(path, params={"token": "test-viewer-token"}, follow_redirects=False)
    assert response.status_code == 303
    target = response.headers["location"]
    assert target.startswith("/") and not target.startswith("//")
    assert not urlsplit(target).netloc
    assert "\\" not in target


@pytest.mark.parametrize("key", ["token", "to%6ben"])
def test_error_access_logs_redact_bootstrap_tokens(key):
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        "",
        0,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "GET", f"/?{key}=private-marker&tab=spans", "1.1", 400),
        None,
    )
    assert main_module._QuietAccessFilter().filter(record)
    assert "private-marker" not in record.getMessage()
    assert "tab=spans" in record.getMessage()


# ---------------------------------------------------------------------------
# DNS-rebinding guard
#
# A rebound request arrives from loopback and so passes the loopback allowance
# with no credential, and same-origin policy lets the attacker's script read
# the response. Binding to localhost does not help — loopback is the target.
# ---------------------------------------------------------------------------

# What a browser sends and urllib/requests do not.
_BROWSER = {"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors"}


def test_rebinding_shaped_request_is_rejected(client, monkeypatch):
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    resp = client.get("/api/version", headers={"Host": "evil.example", **_BROWSER})
    assert resp.status_code == 400
    assert "ASTER_VIEWER_ALLOWED_HOSTS" in resp.json()["detail"]


def test_hostname_prefix_does_not_authorize_an_unrelated_domain(client, monkeypatch):
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "synthetic-viewer-token")
    response = client.get(
        "/api/version",
        headers={"Host": f"{main_module._OWN_HOSTNAME}.attacker.example", **_BROWSER},
    )
    assert response.status_code == 400


@pytest.mark.parametrize("authorization", [None, "Bearer wrong-token"])
def test_unknown_host_without_browser_headers_cannot_read_traces(
    client, monkeypatch, authorization
):
    """Missing Fetch Metadata headers do not establish a trusted client."""
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    _seed_session(otlp_store._db)
    headers = {"Host": "untrusted.example"}
    if authorization is not None:
        headers["Authorization"] = authorization
    response = client.get("/api/traces/sess1/calls", headers=headers)
    assert response.status_code == 400


def test_session_cookie_does_not_bypass_host_validation(client, monkeypatch):
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    client.cookies.set(main_module.SESSION_COOKIE, "test-viewer-token")
    response = client.get("/api/version", headers={"Host": "untrusted.example"})
    assert response.status_code == 400


def test_authenticated_exporter_accepts_an_unlisted_hostname(client, monkeypatch):
    """Exporters can authenticate explicitly when using an unlisted alias."""
    from aster.tracing._viewer_auth import apply_viewer_auth

    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    response = client.post(
        "/v1/traces",
        headers=apply_viewer_auth({"Host": "traces.internal"}),
        json={"resourceSpans": []},
    )
    assert response.status_code == 200
    assert response.json() == {"queued": True}


def test_unknown_host_cannot_queue_unauthenticated_spans(client, monkeypatch):
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("ASTER_VIEWER_AUTH_TOKEN", raising=False)
    response = client.post(
        "/v1/traces", headers={"Host": "untrusted.example"}, json={"resourceSpans": []}
    )
    assert response.status_code == 400


@pytest.mark.parametrize("host", ["", " "])
def test_empty_host_is_rejected(client, monkeypatch, host):
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    assert client.get("/api/version", headers={"Host": host}).status_code == 400


def test_multiple_host_headers_are_rejected(client, monkeypatch):
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    response = client.get(
        "/api/version", headers=[("Host", "localhost"), ("Host", "untrusted.example")]
    )
    assert response.status_code == 400


@pytest.mark.parametrize("host", ["[::1]suffix", "localhost:invalid", "localhost:65536"])
def test_invalid_host_authority_is_rejected(client, monkeypatch, host):
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    assert client.get("/api/version", headers={"Host": host}).status_code == 400


def test_non_ascii_invalid_token_is_refused_without_an_error(client, monkeypatch):
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    response = client.get("/api/version", headers=[(b"Authorization", b"Bearer invalid-\xff")])
    assert response.status_code == 401
    response = client.get("/", params={"token": "invalid-\u00ff"}, follow_redirects=False)
    assert response.status_code == 200
    assert "set-cookie" not in response.headers


def test_dns_search_domain_qualified_name_is_accepted(client, monkeypatch):
    """Accept the machine's actual qualified name without trusting arbitrary suffixes."""
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    qualified = f"{main_module._OWN_HOSTNAME}.corp.example.com"
    monkeypatch.setattr(main_module, "_OWN_FQDN", qualified)
    assert client.get("/api/version", headers={"Host": qualified, **_BROWSER}).status_code == 200
    assert (
        client.get(
            "/api/version", headers={"Host": main_module._OWN_HOSTNAME, **_BROWSER}
        ).status_code
        == 200
    )


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "10.21.85.96", "[::1]"])
def test_local_names_and_ip_literals_are_accepted(client, monkeypatch, host):
    """IP literals are safe: rebinding needs a name whose DNS the attacker
    controls, and nobody can make a bare address their page's origin."""
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    assert client.get("/api/version", headers={"Host": host, **_BROWSER}).status_code == 200


def test_extra_hosts_can_be_allowed_and_check_disabled(client, monkeypatch):
    monkeypatch.setenv("ASTER_VIEWER_ALLOWED_HOSTS", "traces.internal")
    assert (
        client.get("/api/version", headers={"Host": "traces.internal", **_BROWSER}).status_code
        == 200
    )
    assert (
        client.get("/api/version", headers={"Host": "evil.example", **_BROWSER}).status_code == 400
    )

    monkeypatch.setenv("ASTER_VIEWER_ALLOWED_HOSTS", "*")
    assert (
        client.get("/api/version", headers={"Host": "evil.example", **_BROWSER}).status_code == 200
    )


def test_explicit_public_host_can_bootstrap_authentication(client, monkeypatch):
    monkeypatch.delenv("ASTER_VIEWER_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("ASTER_VIEWER_PUBLIC_HOST", "traces.internal")
    monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "test-viewer-token")
    response = client.get(
        "/",
        params={"token": "test-viewer-token"},
        headers={"Host": "traces.internal"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert "set-cookie" in response.headers


def test_cors_rejects_unconfigured_origin(client):
    response = client.options(
        "/api/version",
        headers={
            # A local Host, so the rebinding guard passes and CORS is what
            # rejects this — otherwise the assertion below would hold for the
            # wrong reason and stop testing CORS at all.
            "Host": "localhost",
            "Origin": "https://attacker.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def _seed_session(db: sqlite3.Connection, session_id: str = "sess1") -> None:
    db.execute(
        "INSERT INTO sessions (session_id, experiment, span_count, modified) VALUES (?, 'default', 0, 0)",
        (session_id,),
    )
    db.commit()


def _ingest_eval_session(session_id: str, experiment: str, spans: list[tuple[int, int]]) -> None:
    """Ingest an eval session with the given (start_ns, end_ns) spans."""
    otlp_store.ingest(
        {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "session.id", "value": {"stringValue": session_id}},
                            {"key": "experiment", "value": {"stringValue": experiment}},
                            {"key": "eval.passed", "value": {"boolValue": True}},
                            {"key": "eval.test_id", "value": {"stringValue": session_id}},
                        ]
                    },
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "traceId": f"t-{session_id}",
                                    "spanId": f"s-{session_id}-{i}",
                                    "name": "test.span",
                                    "kind": 1,
                                    "startTimeUnixNano": str(start),
                                    "endTimeUnixNano": str(end),
                                    "attributes": [],
                                }
                                for i, (start, end) in enumerate(spans)
                            ]
                        }
                    ],
                }
            ]
        }
    )


# ---------------------------------------------------------------------------
# GET /api/eval/experiment/{experiment_id}
# ---------------------------------------------------------------------------


class TestEvalExperimentEndpoint:
    def test_rows_include_trace_metrics_and_can_sort_by_duration(self, client):
        _ingest_eval_session("fast", "exp-metrics", [(1_000_000_000, 1_050_000_000)])
        _ingest_eval_session(
            "slow",
            "exp-metrics",
            [
                (1_000_000_000, 1_500_000_000),
                (2_000_000_000, 3_500_000_000),
                (1_500_000_000, 1_750_000_000),
            ],
        )

        resp = client.get("/api/eval/experiment/exp-metrics?sort_by=duration_ms&sort_dir=desc")

        assert resp.status_code == 200
        results = resp.json()["results"]
        assert [r["session_id"] for r in results] == ["slow", "fast"]
        assert (results[0]["span_count"], results[0]["duration_ms"]) == (3, 2500.0)
        assert (results[1]["span_count"], results[1]["duration_ms"]) == (1, 50.0)


# ---------------------------------------------------------------------------
# POST /v1/journal/messages
# ---------------------------------------------------------------------------


class TestJournalMessagesEndpoint:
    def test_happy_path_returns_stored_zero(self, client):
        """Journal v3 stores messages inline in llm_calls; the messages
        endpoint is a backward-compat no-op that acknowledges without persisting."""
        payload = [
            {"h": "sha256:aaa", "msg": {"role": "user", "content": "hi"}},
            {"h": "sha256:bbb", "msg": {"role": "assistant", "content": "hello"}},
        ]
        resp = client.post("/v1/journal/messages", json=payload)
        assert resp.status_code == 200
        assert resp.json() == {"stored": 0}

    def test_empty_list_returns_stored_zero(self, client):
        resp = client.post("/v1/journal/messages", json=[])
        assert resp.status_code == 200
        assert resp.json() == {"stored": 0}

    def test_dedup_idempotent(self, client):
        """Repeated POSTs are fine — endpoint is a no-op."""
        payload = [{"h": "sha256:dup", "msg": {"role": "user", "content": "x"}}]
        r1 = client.post("/v1/journal/messages", json=payload)
        r2 = client.post("/v1/journal/messages", json=payload)
        assert r1.status_code == 200
        assert r2.status_code == 200

    def test_oversized_body_is_rejected_before_json_decode(self, client, monkeypatch):
        monkeypatch.setattr(main_module, "_INGEST_MAX_BODY_BYTES", 32)

        response = client.post(
            "/v1/journal/messages",
            content=b"x" * 33,
            headers={"Content-Type": "application/json"},
        )

        assert response.status_code == 413


# ---------------------------------------------------------------------------
# POST /v1/journal/calls
# ---------------------------------------------------------------------------


class TestJournalCallsEndpoint:
    def test_happy_path(self, client):
        db = otlp_store._get_db()
        payload = {
            "call_id": "cid1",
            "session_id": "sess_x",
            "model": "gpt-4o",
            "ts_start": 1.0,
            "ts_end": 2.0,
            "input_skeleton": [],
            "output_messages": [],
        }
        resp = client.post("/v1/journal/calls", json=payload)
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        row = db.execute("SELECT call_id FROM llm_calls WHERE call_id='cid1'").fetchone()
        assert row is not None

    def test_missing_call_id_returns_400(self, client):
        resp = client.post(
            "/v1/journal/calls",
            json={"session_id": "s1", "input_skeleton": [], "output_messages": []},
        )
        assert resp.status_code == 400
        assert "call_id" in resp.json()["error"]

    def test_empty_string_call_id_returns_400(self, client):
        resp = client.post(
            "/v1/journal/calls",
            json={"call_id": "", "session_id": "s1", "input_skeleton": [], "output_messages": []},
        )
        assert resp.status_code == 400

    def test_missing_session_id_returns_400(self, client):
        resp = client.post(
            "/v1/journal/calls",
            json={"call_id": "cid2", "input_skeleton": [], "output_messages": []},
        )
        assert resp.status_code == 400
        assert "session_id" in resp.json()["error"]

    def test_non_dict_body_returns_400(self, client):
        resp = client.post("/v1/journal/calls", json=["not", "a", "dict"])
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# GET /api/traces/{session_id}/calls
# ---------------------------------------------------------------------------


class TestGetSessionCallsEndpoint:
    def test_unknown_session_returns_404(self, client):
        resp = client.get("/api/traces/no-such-session/calls")
        assert resp.status_code == 404
        assert "not found" in resp.json()["error"].lower()

    def test_known_session_with_no_calls_returns_200_empty(self, client):
        db = otlp_store._get_db()
        _seed_session(db, "sess_empty")
        resp = client.get("/api/traces/sess_empty/calls")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_known_session_with_calls_returns_records(self, client):
        db = otlp_store._get_db()
        _seed_session(db, "sess_calls")
        otlp_store.ingest_journal_call(
            {
                "call_id": "c1",
                "session_id": "sess_calls",
                "model": "gpt-4o",
                "ts_start": 1.0,
                "ts_end": 2.0,
                "input_skeleton": [{"role": "user", "content": "hi"}],
                "output_messages": [],
            }
        )
        resp = client.get("/api/traces/sess_calls/calls")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["call_id"] == "c1"
        assert data[0]["input_skeleton"] == [{"role": "user", "content": "hi"}]
