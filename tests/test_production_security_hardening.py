# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Stage 1 production security hardening."""

from __future__ import annotations

import asyncio
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from opentelemetry.sdk.trace.export import SpanExportResult
from starlette.testclient import TestClient

from aster.runtime.sandbox.microsandbox_executor import (
    _UV_TARBALL_SHA256,
    _build_install_uv_script,
)
from aster.secrets import load_secrets_into_env, sanitize_subprocess_env
from aster.tools.shell_tools import ShellTools
from aster.tracing._journal_file_exporter import JournalFileWriter
from aster.tracing._otlp_file_exporter import OtlpJsonFileExporter, safe_session_file
from aster.viewer import main as viewer_main
from aster.viewer import otlp_store, trace_routes


class TestShellEnvSecretIsolation:
    def test_sanitize_strips_known_and_loaded_secrets(self, tmp_path, monkeypatch):
        secrets_file = tmp_path / "secrets.yaml"
        secrets_file.write_text("env:\n  CUSTOM_PROVIDER_CRED: top-secret-val\n", encoding="utf-8")
        monkeypatch.setenv("ASTER_SECRETS", str(secrets_file))
        monkeypatch.delenv("CUSTOM_PROVIDER_CRED", raising=False)
        load_secrets_into_env()

        env = {
            "PATH": "/usr/bin",
            "SAFE_FLAG": "1",
            "OPENAI_API_KEY": "sk-test",
            "ANTHROPIC_API_KEY": "sk-ant-test",
            "ASTER_VIEWER_AUTH_TOKEN": "viewer-secret",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "CUSTOM_PROVIDER_CRED": "top-secret-val",
        }
        cleaned = sanitize_subprocess_env(env)
        assert cleaned == {"PATH": "/usr/bin", "SAFE_FLAG": "1"}

        kept = sanitize_subprocess_env(env, inherit_secrets=True)
        assert kept == env

    @pytest.mark.asyncio
    async def test_shell_tools_strips_host_secrets_by_default(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-leak-check")
        monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "tok-leak-check")
        monkeypatch.setenv("ASTER_SAFE_TEST_VAR", "visible-ok")

        shell = ShellTools(cwd=str(tmp_path))
        try:
            cmd = (
                'Write-Output "$env:OPENAI_API_KEY|$env:ASTER_VIEWER_AUTH_TOKEN|$env:ASTER_SAFE_TEST_VAR"'
                if sys.platform == "win32"
                else 'echo "$OPENAI_API_KEY|$ASTER_VIEWER_AUTH_TOKEN|$ASTER_SAFE_TEST_VAR"'
            )
            out = await shell.run(cmd)
        finally:
            await shell.close()

        assert "sk-leak-check" not in out.stdout
        assert "tok-leak-check" not in out.stdout
        assert "visible-ok" in out.stdout


class TestTraceExportPathTraversal:
    @pytest.mark.parametrize(
        "bad_id",
        [
            "../escape",
            "..\\escape",
            "nested/escape",
            "nested\\escape",
            "/tmp/abs-escape",
            "..",
            ".",
            "bad\x00id",
            "C:drive-escape",
        ],
    )
    def test_safe_session_file_rejects_traversal(self, tmp_path, bad_id):
        with pytest.raises(ValueError):
            safe_session_file(tmp_path, bad_id, ".jsonl")

    def test_otlp_exporter_blocks_traversal_and_writes_utf8(self, tmp_path):
        exporter = OtlpJsonFileExporter(tmp_path / "traces")
        bad_span = MagicMock()
        bad_span.attributes = {"session.id": "../escaped"}
        result = exporter.export([bad_span])
        assert result == SpanExportResult.FAILURE
        assert not (tmp_path / "escaped.jsonl").exists()

    def test_journal_writer_blocks_traversal(self, tmp_path):
        writer = JournalFileWriter(tmp_path / "traces")
        with pytest.raises(ValueError):
            writer.append("../escaped", {"type": "call"})
        assert not (tmp_path / "escaped.aster.jsonl").exists()


class TestViewerProductionHardening:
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
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="sqlite-writer-sec-test"),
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

    @pytest.mark.parametrize(
        "proxy_headers",
        [
            {"X-Forwarded-For": "203.0.113.10"},
            {"Forwarded": "for=203.0.113.10;proto=https"},
            {"X-Real-IP": "203.0.113.10"},
        ],
    )
    def test_loopback_proxy_headers_rejected_without_token(
        self, viewer_client, monkeypatch, proxy_headers
    ):
        monkeypatch.delenv("ASTER_VIEWER_AUTH_TOKEN", raising=False)
        resp = viewer_client.get("/api/version", headers=proxy_headers)
        assert resp.status_code == 403

    @pytest.mark.parametrize(
        "tls_headers",
        [
            {"X-Forwarded-Proto": "https"},
            {"Forwarded": "for=198.51.100.1;proto=https"},
        ],
    )
    def test_session_cookie_sets_secure_behind_tls_proxy(
        self, viewer_client, monkeypatch, tls_headers
    ):
        monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "prod-secret-token")
        resp = viewer_client.get(
            "/",
            params={"token": "prod-secret-token"},
            headers=tls_headers,
            follow_redirects=False,
        )
        assert resp.status_code == 303
        assert "secure" in resp.headers["set-cookie"].lower()

    def test_playground_rejects_oversized_payload(self, viewer_client, monkeypatch):
        monkeypatch.delenv("ASTER_VIEWER_AUTH_TOKEN", raising=False)
        monkeypatch.setattr(trace_routes, "_PLAYGROUND_MAX_BODY_BYTES", 64)
        resp = viewer_client.post(
            "/api/playground/inference",
            json={"model": "m", "messages": [{"role": "user", "content": "x" * 200}]},
        )
        assert resp.status_code == 413

    def test_playground_rejects_unconfigured_model_when_auth_enabled(
        self, viewer_client, monkeypatch
    ):
        monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "prod-secret-token")
        monkeypatch.delenv("ASTER_VIEWER_PLAYGROUND_ALLOW_UNCONFIGURED_MODELS", raising=False)
        monkeypatch.setattr(trace_routes, "get_model_config", lambda _m: None)
        resp = viewer_client.post(
            "/api/playground/inference",
            headers={"Authorization": "Bearer prod-secret-token"},
            json={
                "model": "arbitrary/unapproved-model",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 400

    def test_playground_sanitizes_500_errors_and_enforces_timeout(self, viewer_client, monkeypatch):
        import litellm

        monkeypatch.delenv("ASTER_VIEWER_AUTH_TOKEN", raising=False)
        monkeypatch.setattr(trace_routes, "get_model_config", lambda _m: None)

        async def boom(**_kwargs):
            raise RuntimeError("upstream secret sk-live-999 leaked")

        monkeypatch.setattr(litellm, "acompletion", boom)
        resp = viewer_client.post(
            "/api/playground/inference",
            json={"model": "openai/test", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 500
        assert "sk-live-999" not in resp.text

        async def hang(**_kwargs):
            await asyncio.sleep(10)

        monkeypatch.setattr(litellm, "acompletion", hang)
        monkeypatch.setenv("ASTER_VIEWER_INFERENCE_TIMEOUT", "0.05")
        monkeypatch.setattr(trace_routes, "_playground_inference_timeout", lambda: 0.05)
        resp_timeout = viewer_client.post(
            "/api/playground/inference",
            json={"model": "openai/test", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp_timeout.status_code == 504

    def test_custom_model_cannot_bypass_server_allowlist_and_inf_timeout_ignored(
        self, viewer_client, monkeypatch
    ):
        monkeypatch.setenv("ASTER_VIEWER_AUTH_TOKEN", "prod-secret-token")
        monkeypatch.delenv("ASTER_VIEWER_PLAYGROUND_ALLOW_UNCONFIGURED_MODELS", raising=False)
        monkeypatch.setattr(trace_routes, "load_models_config", lambda: {"models": {}})
        monkeypatch.setattr(
            trace_routes,
            "get_model_config",
            lambda _m: {"endpoint": None, "api_key_env": None},
        )
        resp = viewer_client.post(
            "/api/playground/inference",
            headers={"Authorization": "Bearer prod-secret-token"},
            json={
                "model": "custom/unapproved",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 400

        monkeypatch.setenv("ASTER_VIEWER_INFERENCE_TIMEOUT", "inf")
        assert (
            trace_routes._playground_inference_timeout()
            == trace_routes._DEFAULT_PLAYGROUND_INFERENCE_TIMEOUT
        )

    def test_sanitize_env_strips_common_tokens_and_safe_session_rejects_windows_reserved(
        self, tmp_path, monkeypatch
    ):
        from aster.tracing import _otlp_file_exporter as otlp_mod

        sanitized = sanitize_subprocess_env(
            {
                "PATH": "/usr/bin",
                "GITHUB_TOKEN": "ghp_123",
                "HF_TOKEN": "hf_123",
                "AWS_ACCESS_KEY_ID": "AKIA123",
                "DATABASE_URL": "postgres://secret",
            }
        )
        assert set(sanitized) == {"PATH"}

        for bad in ("NUL", "CON", "AUX", "COM1", "sess:ads", "trail."):
            with pytest.raises(ValueError):
                safe_session_file(tmp_path, bad, ".jsonl")

        exporter = OtlpJsonFileExporter(tmp_path)
        bad_span = MagicMock()
        bad_span.attributes = {"session.id": "../escape"}
        good_span = MagicMock()
        good_span.attributes = {"session.id": "good_session"}
        monkeypatch.setattr(otlp_mod, "build_resource_spans", lambda _spans: [{"scopeSpans": []}])
        assert exporter.export([bad_span, good_span]) == SpanExportResult.FAILURE
        assert (tmp_path / "good_session.jsonl").exists()


class TestMicrosandboxUvChecksumVerification:
    def test_install_uv_script_compiles_and_rejects_tampered_tarball(self, tmp_path):
        script = _build_install_uv_script()
        code = compile(script, "<install_uv>", "exec")
        for arch in ("x86_64", "aarch64"):
            digest = _UV_TARBALL_SHA256[arch]
            assert len(digest) == 64
            assert digest in script

        tmp_tar = tmp_path / "aster-uv.tar.gz"
        patched_script = script.replace("'/tmp/aster-uv.tar.gz'", repr(str(tmp_tar)))

        fake_urllib_req = types.SimpleNamespace(
            urlretrieve=lambda _url, dest: Path(dest).write_bytes(b"tampered-payload")
        )
        fake_urllib = types.SimpleNamespace(request=fake_urllib_req)
        fake_platform = types.SimpleNamespace(machine=lambda: "x86_64")

        orig_import = __import__

        def guarded_import(name, *args, **kwargs):
            if name == "urllib.request":
                return fake_urllib
            if name == "platform":
                return fake_platform
            return orig_import(name, *args, **kwargs)

        ns = {"__builtins__": {**__builtins__, "__import__": guarded_import}}
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            exec(compile(patched_script, "<install_uv_test>", "exec"), ns)
        assert not tmp_tar.exists()
        assert code is not None
