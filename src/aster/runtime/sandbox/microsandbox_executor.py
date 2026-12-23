# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CodeAct execution in microsandbox; no host worker or unguarded fallback."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import importlib.metadata
import importlib.util
import logging
import os
import platform
import sys
import uuid
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from aster.runtime.sandbox.dependencies import packages_distributions
from aster.runtime.sandbox.errors import (
    CellMemoryError,
    CellSerializationError,
    CellTimeoutError,
    SandboxUnavailable,
    WorkerDiedError,
)
from aster.runtime.sandbox.executor import _CLEANUP_TIMEOUT_S
from aster.runtime.sandbox.executor import SandboxedExecutor as _BaseSandboxedExecutor
from aster.runtime.sandbox.paths import PathMap
from aster.runtime.sandbox.protocol import FrameReader

logger = logging.getLogger(__name__)
_SNAPSHOT_GROUP = "aster-runtime"
_UV_VERSION = "0.11.2"
# Official SHA-256 checksums published with astral-sh/uv release 0.11.2.
_UV_TARBALL_SHA256: dict[str, str] = {
    "x86_64": "7ac2ca0449c8d68dae9b99e635cd3bc9b22a4cb1de64b7c43716398447d42981",
    "aarch64": "04792cac761c4a6ba78267f36f2af541b7f92196d42ac55d21d3ff6b0f5ab6a5",
}


def _build_install_uv_script() -> str:
    """Return a guest Python snippet that downloads, verifies, and installs uv."""
    return (
        "import hashlib, hmac, os, platform, tarfile, urllib.request\n"
        f"checksums = {_UV_TARBALL_SHA256!r}\n"
        "arch = {'x86_64': 'x86_64', 'aarch64': 'aarch64'}[platform.machine()]\n"
        f"url = f'https://github.com/astral-sh/uv/releases/download/{_UV_VERSION}/uv-{{arch}}-unknown-linux-gnu.tar.gz'\n"
        "tmp = '/tmp/aster-uv.tar.gz'\n"
        "try:\n"
        "    urllib.request.urlretrieve(url, tmp)\n"
        "    with open(tmp, 'rb') as fh:\n"
        "        digest = hashlib.sha256(fh.read()).hexdigest()\n"
        "    expected = checksums[arch]\n"
        "    if not hmac.compare_digest(digest, expected):\n"
        "        raise RuntimeError(f'uv tarball SHA-256 mismatch: got {digest}, expected {expected}')\n"
        "    with tarfile.open(tmp, 'r:gz') as archive:\n"
        "        member = next(m for m in archive.getmembers() if m.isfile() and m.name.endswith('/uv'))\n"
        "        extracted = archive.extractfile(member)\n"
        "        if extracted is None:\n"
        "            raise RuntimeError('uv binary missing from archive')\n"
        "        with open('/usr/local/bin/uv', 'wb') as out:\n"
        "            out.write(extracted.read())\n"
        "    os.chmod('/usr/local/bin/uv', 0o755)\n"
        "finally:\n"
        "    if os.path.exists(tmp):\n"
        "        os.unlink(tmp)\n"
    )


def _try_environment_lock(fd: int) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EAGAIN):
            raise
        return False
    return True


@asynccontextmanager
async def _environment_lock(key: str) -> AsyncIterator[None]:
    """Serialize preparation across processes sharing the same snapshot store."""
    home = Path(os.environ.get("MSB_HOME") or Path.home() / ".microsandbox")
    locks = home / "aster-runtime-locks"
    locks.mkdir(parents=True, exist_ok=True)
    # Closing releases the native lock, even on cancellation. Keep the file:
    # unlinking it would let two processes lock different files at this path.
    with (locks / f"{key}.lock").open("a+b") as lock:
        while not _try_environment_lock(lock.fileno()):
            await asyncio.sleep(0.05)
        yield


def check_enforceable(config: Any, caps: Any = None) -> list[str]:
    return (
        []
        if importlib.util.find_spec("microsandbox")
        else ["microsandbox SDK (install aster[microsandbox])"]
    )


class MicrosandboxExecutor(_BaseSandboxedExecutor):
    """A persistent guest interpreter, owning its entire microVM lifecycle."""

    _backend_name = "microsandbox"

    def _init_backend(self) -> None:
        self._vm_acquisition: asyncio.Future[Any] | None = None
        self._stream: Any = None
        self._sink: Any = None
        self._pump: asyncio.Task[None] | None = None

    def _init_paths(self) -> None:
        windows = sys.platform == "win32"
        entries = []
        self._guest_cwd = "/"
        if self._config.workspace:
            Path(self._config.workspace).mkdir(parents=True, exist_ok=True)
            host = str(Path(self._config.workspace).absolute())
            self._guest_cwd = "/workspace" if windows else host
            entries.append((host, self._guest_cwd))
        for index, rule in enumerate(self._config.allow):
            host = str(Path(rule.path).absolute())
            entries.append((host, f"/allowed/{index}" if windows else host))
        self._paths = PathMap(entries, windows=windows)

    def _cleanup_timeout(self) -> float:
        return _CLEANUP_TIMEOUT_S

    def _is_started(self) -> bool:
        return self._vm is not None

    def _bootstrap_extras(self) -> dict[str, Any]:
        return {
            "apply_guest_policy": True,
            "apply_guest_rlimits": True,
        }

    async def _write_frame(self, data: bytes) -> None:
        await self._sink.write(data)

    def _dependencies(self) -> list[str]:
        from packaging.requirements import Requirement

        env = {"sys_platform": "linux", "platform_system": "Linux", "os_name": "posix", "extra": ""}
        dependencies = {"cloudpickle": importlib.metadata.version("cloudpickle")}
        # NumPy is a built-in wire value type, even when an agent's module did
        # not import it. Preserve its host availability and exact version.
        try:
            dependencies["numpy"] = importlib.metadata.version("numpy")
        except importlib.metadata.PackageNotFoundError:
            pass
        for text in importlib.metadata.requires("aster") or []:
            requirement = Requirement(text)
            if requirement.marker is None or requirement.marker.evaluate(env):
                dependencies[requirement.name] = importlib.metadata.version(requirement.name)
        # Include distributions explicitly exposed as modules to the agent.
        from types import ModuleType

        from aster.agentdoc.visibility import filter_mro_module_globals

        values = (
            list(filter_mro_module_globals(type(self._agent)).values())
            + list(self._framework_builtins.values())
            + list(self._codec.types.values())
        )
        seen = set()
        roots: set[str] = set()
        while values:
            value = values.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if isinstance(value, dict):
                values.extend(value.values())
            elif isinstance(value, (list, tuple, set, frozenset)):
                values.extend(value)
            module_name = (
                value.__name__
                if isinstance(value, ModuleType)
                else getattr(value, "__module__", type(value).__module__)
            )
            if isinstance(module_name, str):
                roots.add(module_name.split(".")[0])
        for distributions in packages_distributions(roots).values():
            for distribution in distributions:
                if distribution not in dependencies and distribution not in {
                    "aster",
                    "aster-cli",
                    "aster-memory",
                    "aster-acp",
                    "aster-bench",
                    "aster-mxc",
                }:
                    dependencies[distribution] = importlib.metadata.version(distribution)
        return [f"{name}=={version}" for name, version in sorted(dependencies.items())]

    async def _prepare(self, sdk: Any, image: str) -> Any:
        dependencies = self._dependencies()
        key = hashlib.sha256(
            (image + "\nuv-0.11.2\n" + "\n".join(dependencies)).encode()
        ).hexdigest()[:24]
        snapshot_name = f"aster-runtime-{key}"
        async with _environment_lock(key):
            try:
                existing = await sdk.Snapshot.open(f"{_SNAPSHOT_GROUP}:{snapshot_name}")
            except FileNotFoundError:
                pass
            else:
                if existing.image_ref != image:
                    raise SandboxUnavailable("cached sandbox environment has a different image")
                return existing

            candidates = [
                item
                for item in await sdk.Snapshot.list()
                if item.name == snapshot_name
                and item.image_ref == image
                and (item.group or "").startswith("aster-prepare-")
            ]
            for item in sorted(candidates, key=lambda item: item.created_at, reverse=True):
                try:
                    return await item.open()
                except FileNotFoundError:
                    continue
            return await self._create_environment(sdk, image, dependencies, snapshot_name)

    async def _create_environment(
        self, sdk: Any, image: str, dependencies: list[str], snapshot_name: str
    ) -> Any:
        cancelled = False
        try:
            name = f"aster-prepare-{uuid.uuid4().hex}"
            vm = await self._acquire_vm(
                sdk.Sandbox.create(
                    name,
                    image=image,
                    memory=max(1024, self._config.vm_memory_mb),
                    cpus=self._config.cpus,
                    network=sdk.Network.allow_all(),
                ),
            )
            version = await vm.exec(
                "python", ["-c", "import platform; print(platform.python_version())"]
            )
            if version.stdout_text.strip() != platform.python_version():
                raise SandboxUnavailable("guest image must use the host's exact Python version")
            install_uv = _build_install_uv_script()
            result = await vm.exec(
                "python", ["-c", install_uv], timeout=self._config.startup_timeout_s
            )
            if result.exit_code:
                raise SandboxUnavailable("guest uv setup failed: " + result.stderr_text[-4000:])
            result = await vm.exec(
                "uv",
                ["pip", "install", "--system", *dependencies],
                timeout=self._config.startup_timeout_s,
            )
            if result.exit_code:
                raise SandboxUnavailable(
                    "guest dependency preparation failed: " + result.stderr_text[-4000:]
                )
            return await sdk.Snapshot.create(
                snapshot_name, from_sandbox=await vm.name, group=_SNAPSHOT_GROUP, full=False
            )
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            await self._dispose(after_cancel=cancelled)

    def _mounts(self, sdk: Any) -> dict[str, Any]:
        self._guest_allow = []
        entries = iter(self._paths.entries)
        mounts = {
            "/opt/aster-src/aster": sdk.Volume.bind(
                str(Path(__file__).resolve().parents[2]), readonly=True
            )
        }
        framework_paths = list(mounts)
        if self._config.workspace:
            host, guest = next(entries)
            Path(host).mkdir(parents=True, exist_ok=True)
            mounts[guest] = sdk.Volume.bind(host, uid=1000, gid=1000)
        for (host, guest), rule in zip(entries, self._config.allow, strict=True):
            if not Path(host).exists():
                raise SandboxUnavailable(f"sandbox allow path does not exist: {host}")
            mounts[guest] = sdk.Volume.bind(
                host, readonly=rule.access == "read", uid=1000, gid=1000
            )
            self._guest_allow.append({"path": guest, "access": rule.access})
        for package in ("aster_memory", "aster_acp", "aster_cli", "aster_bench"):
            spec = importlib.util.find_spec(package)
            if spec and spec.submodule_search_locations:
                guest = f"/opt/aster-src/{package}"
                mounts[guest] = sdk.Volume.bind(
                    str(next(iter(spec.submodule_search_locations))), readonly=True
                )
                framework_paths.append(guest)
        if self._config.system_paths:
            # The jail's /opt bind does not carry nested mounts. Retain each
            # framework source mount explicitly so lazy imports remain readable.
            self._guest_allow.extend({"path": guest, "access": "read"} for guest in framework_paths)
        return mounts

    async def _start(self) -> None:
        try:
            if importlib.util.find_spec("cloudpickle") is None:
                raise ImportError("cloudpickle is required for guest initialization")
            import microsandbox as sdk  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SandboxUnavailable(
                "Install aster[microsandbox] to enable microsandbox execution"
            ) from exc
        image = self._config.image or f"python:{platform.python_version()}-slim"
        try:
            mounts = self._mounts(sdk)
            name = f"aster-{uuid.uuid4().hex}"
            if self._config.prepare_environment:
                snapshot = await self._prepare(sdk, image)
                await self._acquire_vm(
                    sdk.Sandbox.restore(
                        snapshot,
                        name=name,
                        memory=max(self._config.vm_memory_mb, self._config.max_memory_mb + 512),
                        cpus=self._config.cpus,
                        user="0:0",
                        security=sdk.SecurityProfile.DEFAULT,
                        volumes=mounts,
                        disable_network=not self._config.network,
                        network_policy=sdk.NetworkPolicy.allow_all()
                        if self._config.network
                        else sdk.NetworkPolicy.none(),
                    ),
                )
            else:
                await self._acquire_vm(
                    sdk.Sandbox.create(
                        name,
                        image=image,
                        memory=self._config.vm_memory_mb,
                        cpus=self._config.cpus,
                        user="0:0",
                        security=sdk.SecurityProfile.DEFAULT,
                        volumes=mounts,
                        network=sdk.Network.allow_all()
                        if self._config.network
                        else sdk.Network.none(),
                    ),
                )
            self._stream = await self._vm.exec_stream(
                "python",
                [
                    "-u",
                    "/opt/aster-src/aster/runtime/sandbox/guest_launcher.py",
                ],
                env={"PYTHONPATH": "/opt/aster-src", "PYTHONDONTWRITEBYTECODE": "1"},
                cwd=self._guest_cwd,
                stdin=sdk.Stdin.pipe(),
                timeout=None,
                tty=False,
            )
            self._sink = self._stream.take_stdin()
            if self._sink is None:
                raise SandboxUnavailable("microsandbox did not provide the worker input stream")
            self._messages = asyncio.Queue(maxsize=8)
            self._worker_failure = None
            self._resource_error = None
            self._cpu_limit = 0
            self._pump = asyncio.create_task(self._read_events())
            await self._sink.write(self._pack_namespace(self._bootstrap()))
            ready = await self._messages.get()
            if isinstance(ready, BaseException):
                raise ready
            if ready.get("type") != "ready":
                raise SandboxUnavailable(ready.get("error", "guest worker did not initialize"))
            self._worker_pid = ready["pid"]
            self._degraded = ready.get("degraded", [])
            if self._degraded:
                logger.warning(
                    "microsandbox guest has unavailable limits: %s", ", ".join(self._degraded)
                )
            if self._config.max_memory_mb or self._config.max_cpu_seconds:
                self._watchdog = asyncio.create_task(self._watch_resources(ready))
        except BaseException as exc:
            if self._cleanup_task is None or self._cleanup_task.done():
                await self._dispose(after_cancel=isinstance(exc, asyncio.CancelledError))
            raise

    async def _acquire_vm(self, operation: Awaitable[Any]) -> Any:
        acquisition = asyncio.ensure_future(operation)
        self._vm_acquisition = acquisition
        self._vm = await asyncio.shield(acquisition)
        self._vm_acquisition = None
        return self._vm

    async def _read_events(self) -> None:
        reader = FrameReader()
        failure: BaseException | None = None
        try:
            async for event in self._stream:
                kind = str(event.event_type)
                if kind == "stdout":
                    for data in reader.feed(event.data or b""):
                        await self._messages.put(self._handle_stdout_frame(data))
                elif kind == "stderr":
                    self._diagnostic = (
                        self._diagnostic + (event.data or b"").decode(errors="replace")
                    )[-4000:]
                elif kind == "exited":
                    reader.finish()
                    failure = self._resource_error or WorkerDiedError(
                        f"guest worker exited ({event.code}): {self._diagnostic}"
                    )
                    break
        except asyncio.CancelledError:
            return
        except (CellSerializationError, ValueError) as exc:
            failure = WorkerDiedError(f"malformed message from sandbox interpreter: {exc}")
        except BaseException as exc:
            failure = exc
        self._worker_failure = failure or WorkerDiedError("guest execution stream closed")
        await self._messages.put(self._worker_failure)

    async def _watch_resources(self, ready: Any) -> None:
        vm = self._vm
        consecutive_errors = 0
        while self._vm is vm and self._worker_failure is None:
            await asyncio.sleep(self._config.rss_poll_s)
            try:
                if self._config.max_cpu_seconds:
                    text = await vm.fs.read_text(f"/proc/{self._worker_pid}/stat")
                    fields = text.rsplit(")", 1)[1].split()
                    cpu = (int(fields[11]) + int(fields[12])) / ready["clock_ticks"]
                    if cpu - ready["cpu_baseline"] >= self._config.max_cpu_seconds:
                        self._resource_error = CellTimeoutError(
                            "cell exceeded the worker CPU budget"
                        )
                if self._config.max_memory_mb:
                    text = await vm.fs.read_text(f"/proc/{self._worker_pid}/status")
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
                if self._resource_error:
                    self._worker_failure = self._resource_error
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
                        "Microsandbox resource watchdog stopping after %d errors: %s",
                        consecutive_errors,
                        exc,
                    )
                    return
                logger.debug("Transient microsandbox watchdog error: %s", exc)

    async def _destroy(self) -> None:
        acquisition = self._vm_acquisition
        if acquisition is not None:
            try:
                self._vm = await asyncio.shield(acquisition)
            finally:
                if acquisition.done() and self._vm_acquisition is acquisition:
                    self._vm_acquisition = None
        pump, vm = self._pump, self._vm
        self._pump = self._stream = self._sink = None
        watchdog, self._watchdog = self._watchdog, None
        if watchdog and watchdog is not asyncio.current_task():
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)
        if self._messages is not None:
            while not self._messages.empty():
                self._messages.get_nowait()
            self._messages.put_nowait(WorkerDiedError("sandbox interpreter stopped"))
        if pump and pump.get_loop() is asyncio.get_running_loop():
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
        if vm:
            await vm.destroy(force=True, timeout=self._cleanup_timeout())
            self._vm = None


# Backward-compatible alias for unit tests importing SandboxedExecutor directly.
SandboxedExecutor = MicrosandboxExecutor

__all__ = ["MicrosandboxExecutor", "SandboxedExecutor", "check_enforceable"]
