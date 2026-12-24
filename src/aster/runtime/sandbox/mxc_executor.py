# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CodeAct execution in Microsoft eXecution Container (MXC) OS-native sandboxes."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from aster.runtime.sandbox.config import _interpreter_read_paths
from aster.runtime.sandbox.errors import (
    CellMemoryError,
    CellSerializationError,
    CellTimeoutError,
    SandboxUnavailable,
    WorkerDiedError,
)
from aster.runtime.sandbox.executor import SandboxedExecutor
from aster.runtime.sandbox.paths import PathMap
from aster.runtime.sandbox.protocol import FrameReader

logger = logging.getLogger(__name__)

_WINDOWS_SYSTEM_ENV_KEYS = (
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "OS",
    "PROCESSOR_ARCHITECTURE",
    "NUMBER_OF_PROCESSORS",
    "SYSTEMDRIVE",
)


def _norm_key(path: str) -> str:
    norm = os.path.normpath(path)
    return os.path.normcase(norm) if sys.platform == "win32" else norm


def _dedup_paths(paths: list[str], *, exclude: set[str] | None = None) -> list[str]:
    seen = set(exclude) if exclude else set()
    result: list[str] = []
    for raw in paths:
        if not raw:
            continue
        key = _norm_key(raw)
        if key in seen:
            continue
        seen.add(key)
        result.append(os.path.normpath(raw))
    return result


def _find_linux_worker_pid(root_pid: int) -> int | None:
    """Return the deepest host descendant PID under ``root_pid`` via ``/proc``."""
    current = root_pid
    seen: set[int] = set()
    while current not in seen:
        seen.add(current)
        children: list[int] = []
        task_dir = Path(f"/proc/{current}/task")
        if not task_dir.is_dir():
            break
        for child_file in task_dir.glob("*/children"):
            try:
                children.extend(int(tok) for tok in child_file.read_text(encoding="utf-8").split())
            except OSError, ValueError:
                continue
        if not children:
            break
        current = children[-1]
    return current if current != root_pid else None


def check_enforceable(config: Any, caps: Any = None) -> list[str]:
    """Return missing prerequisites for the MXC OS-native sandbox backend."""
    missing: list[str] = []
    if importlib.util.find_spec("cloudpickle") is None:
        missing.append("cloudpickle (install aster[sandbox])")
    if importlib.util.find_spec("aster_mxc") is None:
        missing.append("aster-mxc native extension (install aster[sandbox])")
        return missing

    import aster_mxc  # type: ignore[import-not-found]

    support = aster_mxc.platform_support()
    if not support.get("is_supported"):
        missing.append(support.get("reason") or "MXC is not supported on this platform")
        return missing

    if sys.platform == "win32" and getattr(config, "require", True):
        probe = aster_mxc.probe_process_container()
        if probe is None:
            missing.append("Windows ProcessContainer probe unavailable")
        elif probe.get("error"):
            missing.append(f"Windows ProcessContainer unavailable: {probe['error']}")
    elif (
        sys.platform == "darwin"
        and getattr(config, "max_memory_mb", 0)
        and getattr(config, "require", True)
    ):
        missing.append(
            "MXC memory limit enforcement is not supported on macOS "
            "(set require=False or use backend='microsandbox')"
        )
    return missing


def _homebrew_shared_lib_paths(paths: list[str]) -> list[str]:
    """Return Homebrew shared-library roots when the interpreter lives in a Cellar."""
    extra: list[str] = []
    seen_prefixes: set[str] = set()
    for raw in paths:
        cur = Path(raw)
        for parent in (cur, *cur.parents):
            if parent.name != "Cellar":
                continue
            brew_prefix = parent.parent
            key = str(brew_prefix)
            if key in seen_prefixes:
                break
            seen_prefixes.add(key)
            for subdir in ("opt", "Cellar", "lib"):
                candidate = brew_prefix / subdir
                if candidate.exists():
                    extra.append(str(candidate))
            break
    return extra


class MxcExecutor(SandboxedExecutor):
    """Persistent host-Python interpreter isolated by MXC OS-native sandboxing."""

    _backend_name = "mxc"

    def _init_backend(self) -> None:
        self._proc: Any = None
        self._session_home: Path | None = None
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._win_baseline_commit: int = 0

    def _init_paths(self) -> None:
        # MXC runs the host Python directly without VM path remapping.
        self._paths = PathMap([], windows=sys.platform == "win32")
        if self._config.workspace:
            ws = Path(self._config.workspace).resolve()
            ws.mkdir(parents=True, exist_ok=True)
            self._guest_cwd = str(ws)
        else:
            self._guest_cwd = ""

    def _is_started(self) -> bool:
        return self._proc is not None

    def _expect_guest_cpu_limit(self) -> bool:
        return sys.platform != "win32"

    def _bootstrap_extras(self) -> dict[str, Any]:
        return {
            # MXC enforces filesystem and network policies at the OS/kernel level.
            "apply_guest_policy": False,
            # POSIX uses guest RLIMIT_AS / RLIMIT_CPU; Windows uses host Job Objects.
            "apply_guest_rlimits": sys.platform != "win32",
        }

    async def _write_frame(self, data: bytes) -> None:
        proc = self._proc
        if proc is None:
            raise WorkerDiedError("MXC sandbox process is not running")
        await asyncio.to_thread(proc.write_stdin, data)

    def _framework_source_roots(self) -> list[str]:
        roots: list[str] = [str(Path(__file__).resolve().parents[3])]
        for package in ("aster_memory", "aster_acp", "aster_cli", "aster_bench", "aster_mxc"):
            spec = importlib.util.find_spec(package)
            if spec and spec.submodule_search_locations:
                pkg_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
                roots.append(str(pkg_dir.parent))
        return _dedup_paths([r for r in roots if Path(r).exists()])

    def _interpreter_read_paths(self) -> list[str]:
        candidates: list[str] = []
        for raw in _interpreter_read_paths():
            if not raw or not Path(raw).exists():
                continue
            # Keep both unresolved and resolved paths so Bubblewrap/Seatbelt can
            # follow symlinks (e.g., uv venvs pointing into a managed Python dir).
            candidates.append(os.path.abspath(raw))
            candidates.append(str(Path(raw).resolve()))
        cur = Path(sys.executable)
        seen_links: set[str] = set()
        while str(cur) not in seen_links:
            seen_links.add(str(cur))
            if cur.parent.exists():
                candidates.append(str(cur.parent))
            if cur.is_symlink():
                target = Path(os.readlink(cur))
                cur = target if target.is_absolute() else (cur.parent / target)
                cur = Path(os.path.normpath(str(cur)))
            else:
                if len(cur.parents) > 1 and cur.parents[1].exists():
                    candidates.append(str(cur.parents[1]))
                break
        if sys.platform == "darwin":
            # Homebrew Python C extensions (e.g. _sqlite3) dlopen sibling keg
            # dylibs under <prefix>/opt/<dep>/lib -> <prefix>/Cellar/<dep>/...
            candidates.extend(_homebrew_shared_lib_paths(candidates))
        return candidates

    def _filesystem_policy(self, cwd: str) -> tuple[list[str], list[str]]:
        if not self._config.filesystem:
            # Avoid passing "/" as readwrite_paths: non-root users on Linux fail
            # mxc-sdk's delegation check on "/", and Windows ProcessContainer
            # needs explicit runtime/temp/workspace paths.
            rw_raw = [cwd, tempfile.gettempdir()]
            if self._session_home is not None:
                rw_raw.append(str(self._session_home))
            if self._config.workspace:
                ws = Path(self._config.workspace).resolve()
                ws.mkdir(parents=True, exist_ok=True)
                rw_raw.append(str(ws))
            for rule in self._config.allow:
                target = Path(rule.path).resolve()
                if target.exists():
                    rw_raw.append(str(target))
            ro_raw = self._framework_source_roots() + self._interpreter_read_paths()
            rw_paths = _dedup_paths(rw_raw)
            ro_paths = _dedup_paths(ro_raw, exclude={_norm_key(p) for p in rw_paths})
            return rw_paths, ro_paths

        rw_raw = []
        ro_raw = []

        if self._config.workspace:
            ws = Path(self._config.workspace).resolve()
            ws.mkdir(parents=True, exist_ok=True)
            rw_raw.append(str(ws))
            if self._session_home is not None:
                rw_raw.append(str(self._session_home))
        elif cwd:
            # No workspace configured -> keep cwd traversable/readable only.
            ro_raw.append(cwd)

        for rule in self._config.allow:
            target = Path(rule.path).resolve()
            if not target.exists():
                raise SandboxUnavailable(f"sandbox allow path does not exist: {target}")
            if rule.access == "read_write":
                rw_raw.append(str(target))
            else:
                ro_raw.append(str(target))

        # Framework sources must remain readable so guest.py can import aster.
        ro_raw.extend(self._framework_source_roots())
        if self._config.system_paths:
            # Bubblewrap and Seatbelt already mount isolated baseline OS paths
            # (/usr, /lib, /dev, /proc); only grant the active Python install.
            ro_raw.extend(self._interpreter_read_paths())

        rw_paths = _dedup_paths(rw_raw)
        rw_keys = {_norm_key(p) for p in rw_paths}
        ro_paths = _dedup_paths(ro_raw, exclude=rw_keys)
        return rw_paths, ro_paths

    def _build_env(self, cwd: str) -> list[tuple[str, str]]:
        pythonpath = os.pathsep.join(self._framework_source_roots())
        env: dict[str, str] = {
            "PYTHONPATH": pythonpath,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        exe_dir = str(Path(sys.executable).resolve().parent)
        home_dir = str(self._session_home) if self._session_home is not None else cwd
        if sys.platform == "win32":
            for key in _WINDOWS_SYSTEM_ENV_KEYS:
                val = os.environ.get(key)
                if val:
                    env[key] = val
            sysroot = os.environ.get("SYSTEMROOT", r"C:\Windows")
            env["PATH"] = os.pathsep.join([exe_dir, os.path.join(sysroot, "System32"), sysroot])
            env["USERPROFILE"] = home_dir
            env["HOME"] = home_dir
            env["LOCALAPPDATA"] = home_dir
            env["APPDATA"] = home_dir
            env["TEMP"] = home_dir
            env["TMP"] = home_dir
        else:
            env["PATH"] = os.pathsep.join([exe_dir, "/usr/local/bin", "/usr/bin", "/bin"])
            env["HOME"] = home_dir
            env["LANG"] = "C.UTF-8"
        return list(env.items())

    def _build_command(self) -> str:
        script_name = "guest.py" if sys.platform == "win32" else "guest_launcher.py"
        script = str(Path(__file__).resolve().with_name(script_name))
        argv = [sys.executable, "-u", script]
        return subprocess.list2cmdline(argv) if sys.platform == "win32" else shlex.join(argv)

    async def _start(self) -> None:
        missing = check_enforceable(self._config)
        if missing:
            raise SandboxUnavailable("; ".join(missing))

        import aster_mxc  # type: ignore[import-not-found]

        try:
            self._session_home = Path(tempfile.mkdtemp(prefix="aster-mxc-")).resolve()
            if self._config.workspace:
                ws = Path(self._config.workspace).resolve()
                ws.mkdir(parents=True, exist_ok=True)
                self._guest_cwd = str(ws)
            else:
                self._guest_cwd = str(self._session_home)

            rw_paths, ro_paths = self._filesystem_policy(self._guest_cwd)
            command = self._build_command()
            env = self._build_env(self._guest_cwd)

            self._proc = await asyncio.to_thread(
                aster_mxc.spawn,
                command,
                cwd=self._guest_cwd,
                env=env,
                inherit_default_env=False,
                readwrite_paths=rw_paths,
                readonly_paths=ro_paths,
                denied_paths=[],
                network=self._config.network,
                timeout_ms=None,
            )
            self._messages = asyncio.Queue(maxsize=8)
            self._worker_failure = None
            self._resource_error = None
            self._cpu_limit = 0
            self._win_baseline_commit = 0
            self._diagnostic = ""
            self._stdout_task = asyncio.create_task(self._read_stdout())
            self._stderr_task = asyncio.create_task(self._read_stderr())

            try:
                await self._write_frame(self._pack_namespace(self._bootstrap()))
            except OSError as exc:
                if self._stderr_task is not None:
                    try:
                        await asyncio.wait_for(asyncio.shield(self._stderr_task), timeout=1.0)
                    except TimeoutError:
                        pass
                detail = self._diagnostic.strip()
                raise SandboxUnavailable(f"{exc}: {detail}" if detail else str(exc)) from exc
            ready = await self._messages.get()
            if isinstance(ready, BaseException):
                raise ready
            if ready.get("type") != "ready":
                raise SandboxUnavailable(ready.get("error", "guest worker did not initialize"))
            self._worker_pid = ready["pid"]
            self._degraded = list(ready.get("degraded", []))

            if sys.platform == "win32":
                await self._install_windows_limits()
            elif self._config.max_memory_mb or self._config.max_cpu_seconds:
                self._watchdog = asyncio.create_task(self._watch_posix_resources(ready))

            if self._degraded:
                logger.warning(
                    "MXC sandbox worker has unavailable limits: %s", ", ".join(self._degraded)
                )
        except BaseException as exc:
            if self._cleanup_task is None or self._cleanup_task.done():
                await self._dispose(after_cancel=isinstance(exc, asyncio.CancelledError))
            raise

    async def _install_windows_limits(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if not (self._config.max_memory_mb or self._config.max_cpu_seconds):
            return
        baseline = await asyncio.to_thread(proc.resource_usage, self._worker_pid) or {}
        baseline_commit = int(baseline.get("commit_bytes", 0))
        baseline_ws = int(baseline.get("working_set_bytes", 0))
        mem_limit_bytes = (
            baseline_commit + self._config.max_memory_mb * 1024 * 1024
            if self._config.max_memory_mb
            else None
        )
        cpu_limit_secs = (
            float(self._config.max_cpu_seconds) if self._config.max_cpu_seconds else None
        )
        self._win_baseline_commit = baseline_commit
        try:
            applied = await asyncio.to_thread(
                proc.apply_limits, mem_limit_bytes, cpu_limit_secs, self._worker_pid
            )
        except Exception as exc:
            if self._config.require:
                raise SandboxUnavailable(f"failed to apply Windows Job limits: {exc}") from exc
            self._degraded.append("memory/cpu limits")
            return
        if not applied:
            if self._config.require:
                raise SandboxUnavailable("Windows Job Object limits could not be applied")
            self._degraded.append("memory/cpu limits")
            return
        self._watchdog = asyncio.create_task(self._watch_windows_resources(baseline_ws=baseline_ws))

    async def _watch_windows_resources(self, *, baseline_ws: int) -> None:
        proc = self._proc
        mem_budget = self._config.max_memory_mb * 1024 * 1024
        consecutive_errors = 0
        while self._proc is proc and self._worker_failure is None:
            await asyncio.sleep(self._config.rss_poll_s)
            try:
                usage = await asyncio.to_thread(proc.resource_usage, self._worker_pid)
                if not usage:
                    return
                consecutive_errors = 0
                if self._config.max_cpu_seconds:
                    cpu = float(usage.get("job_user_cpu_seconds", 0.0))
                    if cpu >= self._config.max_cpu_seconds:
                        self._resource_error = CellTimeoutError(
                            "cell exceeded the worker CPU budget"
                        )
                if self._config.max_memory_mb and self._resource_error is None:
                    ws = int(usage.get("working_set_bytes", 0))
                    if ws - baseline_ws > mem_budget:
                        self._resource_error = CellMemoryError(
                            "cell exceeded the worker memory budget"
                        )
                if self._resource_error is not None:
                    self._worker_failure = self._resource_error
                    await asyncio.to_thread(proc.kill)
                    await self._messages.put(self._resource_error)
                    return
            except asyncio.CancelledError:
                return
            except FileNotFoundError, ProcessLookupError:
                return
            except Exception as exc:
                consecutive_errors += 1
                if consecutive_errors >= 5:
                    logger.warning(
                        "Windows MXC resource watchdog stopping after %d errors: %s",
                        consecutive_errors,
                        exc,
                    )
                    return
                logger.debug("Transient Windows MXC watchdog error: %s", exc)

    async def _watch_posix_resources(self, ready: dict[str, Any]) -> None:
        if sys.platform != "linux" or self._proc is None:
            return
        proc = self._proc
        # Bubblewrap runs in an unshared PID namespace, so ready["pid"] is not a
        # host PID. Resolve the actual host worker PID under the bwrap process.
        pid = _find_linux_worker_pid(proc.pid)
        if pid is None:
            return
        consecutive_errors = 0
        while self._proc is proc and self._worker_failure is None:
            await asyncio.sleep(self._config.rss_poll_s)
            try:
                if self._config.max_cpu_seconds and ready.get("clock_ticks"):
                    text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                    fields = text.rsplit(")", 1)[1].split()
                    cpu = (int(fields[11]) + int(fields[12])) / ready["clock_ticks"]
                    if cpu - ready["cpu_baseline"] >= self._config.max_cpu_seconds:
                        self._resource_error = CellTimeoutError(
                            "cell exceeded the worker CPU budget"
                        )
                if self._config.max_memory_mb and self._resource_error is None:
                    text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
                    rss = next(
                        int(line.split()[1]) * 1024
                        for line in text.splitlines()
                        if line.startswith("VmRSS:")
                    )
                    if rss - ready["rss_baseline"] > self._config.max_memory_mb * 1024 * 1024:
                        self._resource_error = CellMemoryError(
                            "cell exceeded the worker memory budget"
                        )
                consecutive_errors = 0
                if self._resource_error is not None:
                    self._worker_failure = self._resource_error
                    await asyncio.to_thread(proc.kill)
                    await self._messages.put(self._resource_error)
                    return
            except asyncio.CancelledError:
                return
            except FileNotFoundError, ProcessLookupError:
                return
            except Exception as exc:
                consecutive_errors += 1
                if consecutive_errors >= 5:
                    logger.warning(
                        "Linux MXC resource watchdog stopping after %d errors: %s",
                        consecutive_errors,
                        exc,
                    )
                    return
                logger.debug("Transient Linux MXC watchdog error: %s", exc)

    def _classify_windows_exit(self, usage: dict[str, Any] | None) -> Exception | None:
        if not usage:
            return None
        if self._config.max_cpu_seconds:
            job_cpu = float(usage.get("job_user_cpu_seconds", 0.0))
            # Allow 50ms slack for Windows 15.6ms timer tick quantization.
            if job_cpu >= max(0.0, self._config.max_cpu_seconds - 0.05):
                return CellTimeoutError("cell exceeded the worker CPU budget")
        if self._config.max_memory_mb:
            peak = int(usage.get("job_peak_memory_bytes", 0))
            threshold = self._win_baseline_commit + int(
                self._config.max_memory_mb * 1024 * 1024 * 0.95
            )
            if peak >= threshold:
                return CellMemoryError("cell exceeded the worker memory budget")
        return None

    async def _read_stdout(self) -> None:
        proc = self._proc
        reader = FrameReader()
        failure: BaseException | None = None
        try:
            while proc is not None:
                chunk = await asyncio.to_thread(proc.read_stdout)
                if not chunk:
                    reader.finish()
                    if self._proc is None:
                        return
                    exit_info = await asyncio.to_thread(proc.wait)
                    if self._resource_error is not None:
                        failure = self._resource_error
                    else:
                        win_err = (
                            self._classify_windows_exit(
                                await asyncio.to_thread(proc.resource_usage, self._worker_pid)
                            )
                            if sys.platform == "win32"
                            else None
                        )
                        failure = win_err or WorkerDiedError(
                            f"guest worker exited ({exit_info.get('code')}): {self._diagnostic}"
                        )
                    break
                for data in reader.feed(chunk):
                    await self._messages.put(self._handle_stdout_frame(data))
        except asyncio.CancelledError:
            return
        except (CellSerializationError, ValueError) as exc:
            failure = WorkerDiedError(f"malformed message from sandbox interpreter: {exc}")
        except BaseException as exc:
            failure = exc
        self._worker_failure = failure or WorkerDiedError("guest execution stream closed")
        await self._messages.put(self._worker_failure)

    async def _read_stderr(self) -> None:
        proc = self._proc
        try:
            while proc is not None:
                chunk = await asyncio.to_thread(proc.read_stderr)
                if not chunk:
                    return
                self._diagnostic = (self._diagnostic + chunk.decode(errors="replace"))[-4000:]
        except asyncio.CancelledError:
            return
        except Exception:
            return

    async def _destroy(self) -> None:
        proc, self._proc = self._proc, None
        watchdog, self._watchdog = self._watchdog, None
        stdout_task, self._stdout_task = self._stdout_task, None
        stderr_task, self._stderr_task = self._stderr_task, None

        if watchdog and watchdog is not asyncio.current_task():
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)

        if proc is not None:
            try:
                await asyncio.to_thread(proc.close)
            except Exception:
                logger.debug("MXC process close failed during teardown", exc_info=True)

        if self._messages is not None:
            while not self._messages.empty():
                self._messages.get_nowait()
            self._messages.put_nowait(WorkerDiedError("sandbox interpreter stopped"))

        loop = asyncio.get_running_loop()
        for task in (stdout_task, stderr_task):
            if task and task is not asyncio.current_task() and task.get_loop() is loop:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        session_home, self._session_home = self._session_home, None
        if session_home is not None:
            shutil.rmtree(session_home, ignore_errors=True)


__all__ = ["MxcExecutor", "check_enforceable"]
