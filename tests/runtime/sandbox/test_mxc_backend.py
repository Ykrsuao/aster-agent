# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and live tests for the MXC OS-native sandbox backend."""

from __future__ import annotations

import asyncio
import importlib.util
import sys

import pytest
from pydantic import ValidationError

from aster.runtime.sandbox.config import FileRule, SandboxConfig
from aster.runtime.sandbox.errors import (
    CellMemoryError,
    CellSerializationError,
    CellTimeoutError,
    SandboxExecutionError,
    SandboxUnavailable,
)
from aster.runtime.sandbox.executor import SandboxedExecutor, check_enforceable
from aster.runtime.sandbox.mxc_executor import MxcExecutor


def test_default_backend_dispatches_to_mxc():
    ex = SandboxedExecutor(object(), SandboxConfig(), cell_timeout=5.0)
    assert isinstance(ex, MxcExecutor)


def test_unknown_backend_rejected():
    with pytest.raises(ValidationError):
        SandboxConfig(backend="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="backend='microsandbox' was removed"):
        SandboxConfig(backend="microsandbox")  # type: ignore[arg-type]


def test_homebrew_shared_lib_paths_includes_opt_cellar_and_lib(tmp_path):
    from aster.runtime.sandbox.mxc_executor import _homebrew_shared_lib_paths

    brew = tmp_path / "homebrew"
    py_dir = brew / "Cellar" / "python@3.15" / "3.15.3" / "Frameworks"
    py_dir.mkdir(parents=True)
    opt_dir = brew / "opt"
    opt_dir.mkdir()
    lib_dir = brew / "lib"
    lib_dir.mkdir()

    found = _homebrew_shared_lib_paths([str(py_dir)])
    assert str(opt_dir) in found
    assert str(brew / "Cellar") in found
    assert str(lib_dir) in found
    assert _homebrew_shared_lib_paths([str(tmp_path / "standalone" / "bin")]) == []


def test_check_enforceable_reports_missing_aster_mxc(monkeypatch):
    original = importlib.util.find_spec

    def missing(name, package=None):
        if name == "aster_mxc":
            return None
        return original(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", missing)
    issues = check_enforceable(SandboxConfig(backend="mxc"))
    assert any("aster-mxc" in item for item in issues)


def test_check_enforceable_rejects_macos_memory_limit_when_required(monkeypatch):
    from types import SimpleNamespace

    from aster.runtime.sandbox import mxc_executor

    monkeypatch.setattr(mxc_executor.sys, "platform", "darwin")
    fake_mxc = SimpleNamespace(platform_support=lambda: {"is_supported": True})
    monkeypatch.setitem(sys.modules, "aster_mxc", fake_mxc)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: object() if name in {"cloudpickle", "aster_mxc"} else None,
    )

    issues = check_enforceable(SandboxConfig(backend="mxc", max_memory_mb=64, require=True))
    assert any("macOS" in item for item in issues)
    assert check_enforceable(SandboxConfig(backend="mxc", max_memory_mb=64, require=False)) == []


def test_filesystem_policy_never_grants_root_rw_and_enforces_allow_rules(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    rw_dir = tmp_path / "rw"
    rw_dir.mkdir()

    # filesystem=False must not pass "/" as readwrite_paths (breaks Linux delegation check).
    unrestricted = MxcExecutor(
        object(), SandboxConfig(backend="mxc", filesystem=False, workspace=str(ws)), cell_timeout=5
    )
    rw, ro = unrestricted._filesystem_policy(str(ws))
    assert "/" not in rw
    assert str(ws.resolve()) in rw
    assert ro  # framework and interpreter paths remain readable

    # filesystem=True with missing allow path fails closed.
    missing = MxcExecutor(
        object(),
        SandboxConfig(
            backend="mxc", workspace=str(ws), allow=(FileRule(path=str(tmp_path / "no")),)
        ),
        cell_timeout=5,
    )
    with pytest.raises(SandboxUnavailable, match="does not exist"):
        missing._filesystem_policy(str(ws))

    # filesystem=True honors read vs read_write and deduplicates RW over RO.
    confined = MxcExecutor(
        object(),
        SandboxConfig(
            backend="mxc",
            workspace=str(ws),
            allow=(
                FileRule(path=str(ro_dir), access="read"),
                FileRule(path=str(rw_dir), access="read_write"),
                FileRule(path=str(ws), access="read"),
            ),
        ),
        cell_timeout=5,
    )
    rw2, ro2 = confined._filesystem_policy(str(ws))
    assert str(ws.resolve()) in rw2
    assert str(rw_dir.resolve()) in rw2
    assert str(ro_dir.resolve()) in ro2
    assert str(ws.resolve()) not in ro2


def test_classify_windows_exit_uses_budget_above_baseline():
    ex = MxcExecutor(
        object(),
        SandboxConfig(backend="mxc", max_memory_mb=32, max_cpu_seconds=2),
        cell_timeout=5,
    )
    ex._win_baseline_commit = 200 * 1024 * 1024

    # Normal usage right above baseline (still well below 32 MiB budget) must not misclassify.
    assert ex._classify_windows_exit({"job_peak_memory_bytes": 205 * 1024 * 1024}) is None
    # Approaching baseline + 32 MiB budget classifies as CellMemoryError.
    mem_err = ex._classify_windows_exit({"job_peak_memory_bytes": 231 * 1024 * 1024})
    assert isinstance(mem_err, CellMemoryError)
    # Approaching CPU budget classifies as CellTimeoutError.
    cpu_err = ex._classify_windows_exit({"job_user_cpu_seconds": 1.96})
    assert isinstance(cpu_err, CellTimeoutError)


async def test_install_windows_limits_respects_require_flag():
    class _FailingProc:
        def resource_usage(self, pid=None):
            return {"commit_bytes": 1024, "working_set_bytes": 1024}

        def apply_limits(self, mem, cpu, pid=None):
            raise RuntimeError("job denied")

    required = MxcExecutor(
        object(), SandboxConfig(backend="mxc", max_memory_mb=32, require=True), cell_timeout=5
    )
    required._proc = _FailingProc()
    required._worker_pid = 123
    with pytest.raises(SandboxUnavailable, match="Windows Job limits"):
        await required._install_windows_limits()

    optional = MxcExecutor(
        object(), SandboxConfig(backend="mxc", max_memory_mb=32, require=False), cell_timeout=5
    )
    optional._proc = _FailingProc()
    optional._worker_pid = 123
    await optional._install_windows_limits()
    assert "memory/cpu limits" in optional.degraded_guards


def test_mxc_handle_stdout_frame_rejects_malformed_messages():
    ex = MxcExecutor(object(), SandboxConfig(backend="mxc", max_cpu_seconds=2), cell_timeout=5)
    bad_ready = ex._codec.dumps({"type": "ready", "cpu_limit": "invalid"})
    with pytest.raises(CellSerializationError, match="invalid guest CPU limit"):
        ex._handle_stdout_frame(bad_ready)
    bad_exit = ex._codec.dumps({"type": "worker_exit", "signal": 9, "cpu_seconds": float("nan")})
    with pytest.raises(CellSerializationError, match="invalid guest exit information"):
        ex._handle_stdout_frame(bad_exit)


@pytest.mark.sandbox
async def test_mxc_isolates_workspace_env_and_network(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("host-only-secret", encoding="utf-8")
    monkeypatch.setenv("ASTER_MXC_TEST_CANARY", "must-not-leak")

    ex = SandboxedExecutor(
        object(),
        SandboxConfig(backend="mxc", workspace=str(workspace), network=False),
        cell_timeout=10.0,
    )
    try:
        # Workspace read/write works using native host paths, and core C extensions
        # (_ssl, _ctypes, sqlite3) load cleanly inside the OS sandbox.
        r1 = await ex.run_cell(
            "import _ctypes, _ssl, os, sqlite3\nfrom pathlib import Path\n"
            "Path('note.txt').write_text('hello-mxc', encoding='utf-8')\n"
            "('ASTER_MXC_TEST_CANARY' in os.environ, Path('note.txt').read_text(encoding='utf-8'), bool(_ssl.OPENSSL_VERSION))"
        )
        assert r1.error is None, r1.error
        assert r1.returned_value == (False, "hello-mxc", True)
        assert (workspace / "note.txt").read_text(encoding="utf-8") == "hello-mxc"

        # Files outside workspace cannot be read.
        r2 = await ex.run_cell(f"open({str(outside)!r}).read()", execution_count=2)
        assert isinstance(r2.error, SandboxExecutionError)
        assert isinstance(r2.error.original_error, (PermissionError, FileNotFoundError))

        # Network egress is denied by the OS sandbox (PermissionError on Windows/macOS,
        # ENETUNREACH OSError inside Linux Bubblewrap's --unshare-net namespace).
        r3 = await ex.run_cell(
            "import socket\nsocket.create_connection(('1.1.1.1', 80), timeout=2)",
            execution_count=3,
        )
        assert isinstance(r3.error, SandboxExecutionError)
        assert isinstance(r3.error.original_error, OSError)
        if sys.platform == "win32":
            assert isinstance(r3.error.original_error, PermissionError)
    finally:
        await ex.aclose()


@pytest.mark.sandbox
@pytest.mark.stress
async def test_mxc_concurrent_executors_keep_workspace_isolation(tmp_path):
    first_workspace = tmp_path / "first"
    second_workspace = tmp_path / "second"
    first_workspace.mkdir()
    second_workspace.mkdir()

    async def run(workspace, marker, other_workspace):
        executor = SandboxedExecutor(
            object(),
            SandboxConfig(backend="mxc", workspace=str(workspace), network=False),
            cell_timeout=15.0,
        )
        try:
            code = (
                "from pathlib import Path\n"
                f"Path('marker.txt').write_text({marker!r}, encoding='utf-8')\n"
                f"other = Path({str(other_workspace / 'marker.txt')!r})\n"
                "try:\n"
                "    other.read_text(encoding='utf-8')\n"
                "except OSError:\n"
                "    other_isolated = True\n"
                "else:\n"
                "    other_isolated = False\n"
                "(Path('marker.txt').read_text(encoding='utf-8'), other_isolated)"
            )
            result = await executor.run_cell(code)
            assert result.error is None, result.error
            return result.returned_value
        finally:
            await executor.aclose()

    first, second = await asyncio.gather(
        run(first_workspace, "first", second_workspace),
        run(second_workspace, "second", first_workspace),
    )
    assert first == ("first", True)
    assert second == ("second", True)
    assert (first_workspace / "marker.txt").read_text(encoding="utf-8") == "first"
    assert (second_workspace / "marker.txt").read_text(encoding="utf-8") == "second"


@pytest.mark.sandbox
async def test_mxc_enforces_memory_and_cpu_limits(tmp_path):
    enforce_mem = sys.platform != "darwin"
    ex = SandboxedExecutor(
        object(),
        SandboxConfig(
            backend="mxc",
            workspace=str(tmp_path),
            max_memory_mb=32 if enforce_mem else 0,
            max_cpu_seconds=1,
            rss_poll_s=0.2,
        ),
        cell_timeout=15.0,
    )
    try:
        if enforce_mem:
            mem = await ex.run_cell("bytearray(128 * 1024 * 1024)")
            assert isinstance(mem.error, SandboxExecutionError), mem.error
            assert isinstance(mem.error.original_error, MemoryError), mem.error

        # Worker stays alive after MemoryError (where supported) and enforces CPU budget.
        cpu = await ex.run_cell(
            "import time\nstart = time.process_time()\n"
            "while time.process_time() - start < 5:\n"
            "    for _ in range(100_000):\n"
            "        pass\n",
            execution_count=2,
        )
        assert isinstance(cpu.error, CellTimeoutError), cpu.error
        assert "worker CPU budget" in str(cpu.error)
    finally:
        await ex.aclose()


@pytest.mark.sandbox
async def test_mxc_platform_check_passes_on_host():
    assert check_enforceable(SandboxConfig(backend="mxc")) == []
    if sys.platform == "win32":
        import aster_mxc

        assert aster_mxc.platform_support()["is_supported"] is True
        probe = aster_mxc.probe_process_container()
        assert probe is not None and probe["error"] is None


@pytest.mark.sandbox
async def test_mxc_process_class_is_cloudpickle_safe_in_exec_globals(tmp_path, monkeypatch):
    """Importing aster_mxc at module level must not break MXC worker startup via cloudpickle."""
    import types

    import aster_mxc
    import cloudpickle

    assert aster_mxc.MxcProcess.__module__ == "aster_mxc._aster_mxc"
    assert cloudpickle.loads(cloudpickle.dumps(aster_mxc.MxcProcess)) is aster_mxc.MxcProcess

    mod = types.ModuleType("_test_mxc_user_mod")
    mod.aster_mxc = aster_mxc
    mod.MxcProcess = aster_mxc.MxcProcess
    monkeypatch.setitem(sys.modules, mod.__name__, mod)

    class _DummyAgent:
        pass

    _DummyAgent.__module__ = mod.__name__
    mod._DummyAgent = _DummyAgent

    ex = SandboxedExecutor(
        _DummyAgent(),
        SandboxConfig(backend="mxc", workspace=str(tmp_path)),
        cell_timeout=10.0,
    )
    try:
        res = await ex.run_cell("40 + 2")
        assert res.error is None, res.error
        assert res.returned_value == 42
    finally:
        await ex.aclose()
