# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CodeAct sandbox executor and pluggable backend dispatch."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import secrets
import sys
import sysconfig
import time
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import Any, cast

from aster.errors.formatting import _hard_bound_text
from aster.events import ExecutionResult
from aster.runtime.sandbox import broker_policy, wire
from aster.runtime.sandbox.bootstrap import describe_call, dumps_namespace
from aster.runtime.sandbox.config import SandboxConfig
from aster.runtime.sandbox.errors import (
    CellSerializationError,
    CellTimeoutError,
    SandboxUnavailable,
    WorkerDiedError,
)
from aster.runtime.sandbox.paths import PathMap
from aster.runtime.sandbox.protocol import frame
from aster.runtime.sandbox.serialization import (
    _parent_error_token,
    dto_from_wire,
    dto_to_result,
    effective_error_limit,
    is_picklable,
)
from aster.task_budget import TaskBudgetError, current_task_budget

logger = logging.getLogger(__name__)
_CLEANUP_TIMEOUT_S = 10.0


def _bounded_text(value: Any, fallback: Any, *, limit: Any) -> str:
    try:
        text = str(value)
    except BaseException:
        text = fallback
    return _hard_bound_text(text, limit)


def check_enforceable(config: Any, caps: Any = None) -> list[str]:
    """Return missing prerequisites for the configured sandbox backend."""
    backend = getattr(config, "backend", "mxc")
    if backend == "mxc":
        from aster.runtime.sandbox.mxc_executor import check_enforceable as check_mxc

        return check_mxc(config, caps)
    if backend == "microsandbox":
        from aster.runtime.sandbox.microsandbox_executor import (
            check_enforceable as check_microsandbox,
        )

        return check_microsandbox(config, caps)
    return [f"unknown sandbox backend: {backend!r}"]


class SandboxedExecutor:
    """Persistent sandboxed interpreter with pluggable isolation backends.

    Instantiating ``SandboxedExecutor(agent, config, ...)`` dispatches to the
    backend selected by ``config.backend`` (``"mxc"`` by default, or
    ``"microsandbox"``). Shared broker, wire serialization, and cell-execution
    protocol logic lives here so both backends have identical semantics.
    """

    _backend_name: str = "sandbox"

    def __new__(
        cls,
        agent: Any,
        config: SandboxConfig,
        *args: Any,
        **kwargs: Any,
    ) -> SandboxedExecutor:
        if cls is SandboxedExecutor:
            backend = getattr(config, "backend", "mxc")
            if backend == "mxc":
                from aster.runtime.sandbox.mxc_executor import MxcExecutor

                return object.__new__(MxcExecutor)
            if backend == "microsandbox":
                from aster.runtime.sandbox.microsandbox_executor import MicrosandboxExecutor

                return object.__new__(MicrosandboxExecutor)
            raise SandboxUnavailable(f"unknown sandbox backend: {backend!r}")
        return super().__new__(cls)

    def __init__(
        self,
        agent: Any,
        config: SandboxConfig,
        *,
        cell_timeout: float | None,
        framework_builtins: dict[str, Any] | None = None,
        restrictions: Any = None,
        max_error: int | None = None,
        error_tail: int | None = None,
        truncation_config: Any = None,
    ) -> None:
        self._agent = agent
        self._config = config
        self._guest_cwd = "/"
        self._guest_allow: list[dict[str, str]] = []
        self._paths = PathMap([], windows=sys.platform == "win32")
        self._init_backend()
        self._init_paths()
        self._cell_timeout = cell_timeout
        self._framework_builtins = framework_builtins or {}
        self._restrictions = restrictions
        self._max_error = effective_error_limit(max_error)
        self._error_tail = error_tail
        from aster.config.truncation_config import DEFAULT_TRUNCATION_CONFIG

        self._truncation = truncation_config or DEFAULT_TRUNCATION_CONFIG
        self._codec = wire.Codec(wire.agent_types(agent), path_transform=self.host_path)
        self._lock = asyncio.Lock()
        self._closed = self._disabled = False
        self._vm: Any = None
        self._messages: Any = None
        self._req_id = 0
        self._worker_pid: int | None = None
        self._cpu_limit = 0
        self._worker_failure: BaseException | None = None
        self._startup_task: asyncio.Task[None] | None = None
        self._cleanup_task: asyncio.Task[None] | None = None
        self._broker_task: asyncio.Task[dict[str, Any]] | None = None
        self._watchdog: asyncio.Task[None] | None = None
        self._resource_error: Exception | None = None
        self._diagnostic = ""
        self._degraded: list[str] = []

    def _init_backend(self) -> None:
        """Initialize backend-specific fields before ``_init_paths``."""

    def _init_paths(self) -> None:
        """Initialize ``_guest_cwd`` and ``_paths`` for the concrete backend."""

    def _expect_guest_cpu_limit(self) -> bool:
        """Whether the guest worker enforces RLIMIT_CPU and reports a positive cpu_limit."""
        return True

    def _handle_stdout_frame(self, data: bytes) -> dict[str, Any]:
        """Decode and validate one framed wire message from the guest worker."""
        message = self._codec.loads(data, unmapped_fields=("error",))
        if not isinstance(message, dict):
            raise CellSerializationError("sandbox message must be an object")
        if message.get("type") == "ready":
            cpu_limit = message.get("cpu_limit")
            if not self._expect_guest_cpu_limit():
                if type(cpu_limit) is not int or cpu_limit != 0:
                    raise CellSerializationError("invalid guest CPU limit")
            elif (
                type(cpu_limit) is not int
                or cpu_limit < self._config.max_cpu_seconds
                or (not self._config.max_cpu_seconds and cpu_limit != 0)
            ):
                raise CellSerializationError("invalid guest CPU limit")
            self._cpu_limit = cpu_limit
        if message.get("type") == "worker_exit":
            signum, cpu = message.get("signal"), message.get("cpu_seconds")
            if (
                "cpu_seconds" not in message
                or type(signum) is not int
                or (
                    cpu is not None
                    and (
                        not isinstance(cpu, int | float)
                        or isinstance(cpu, bool)
                        or not math.isfinite(cpu)
                        or cpu < 0
                    )
                )
            ):
                raise CellSerializationError("invalid guest exit information")
            if self._resource_error is not None:
                raise self._resource_error
            # POSIX SIGKILL / SIGXCPU, independent of host platform.
            if signum in (9, 24) and self._cpu_limit and cpu is not None and cpu >= self._cpu_limit:
                raise CellTimeoutError("cell exceeded the worker CPU budget")
            raise WorkerDiedError(f"guest worker killed by signal {signum}: {self._diagnostic}")
        return message

    def _is_started(self) -> bool:
        raise NotImplementedError

    async def _start(self) -> None:
        raise NotImplementedError

    async def _write_frame(self, data: bytes) -> None:
        raise NotImplementedError

    async def _destroy(self) -> None:
        raise NotImplementedError

    def _bootstrap_extras(self) -> dict[str, Any]:
        return {}

    def host_path(self, path: str) -> str:
        """Translate a guest file path for host tools without starting the worker.

        Relative paths and paths outside the configured guest mounts are kept
        unchanged. The same mapping is used by the guest's tool-call broker.
        """
        return self._paths.to_host(path)

    @property
    def degraded_guards(self) -> list[str]:
        return list(self._degraded)

    def _modules(self) -> list[Any]:
        from types import ModuleType

        from aster.agentdoc.visibility import filter_mro_module_globals

        modules = []
        library_roots = tuple(
            Path(path).resolve()
            for name in ("purelib", "platlib")
            if (path := sysconfig.get_path(name))
        )

        def by_value(module: Any) -> bool:
            if module is None:
                return False
            name = module.__name__
            if (
                name.split(".")[0] in sys.stdlib_module_names
                or name == "aster"
                or name.startswith("aster.")
            ):
                return False
            location = getattr(module, "__file__", None)
            if location and location.endswith(tuple(EXTENSION_SUFFIXES)):
                return False
            # Installed libraries are available in the worker environment and
            # retain their normal class construction. Only user source needs
            # by-value reconstruction.
            return not (
                location
                and any(Path(location).resolve().is_relative_to(root) for root in library_roots)
            )

        values = [
            *type(self._agent).__mro__,
            *self._codec.types.values(),
            *filter_mro_module_globals(type(self._agent)).values(),
            # CodeAct exposes dynamically loaded tool classes through builtins,
            # without adding them to the agent's defining module.
            *(
                value
                for name, value in self._framework_builtins.items()
                if name not in {"return_result", "_call", "python_cell_state"}
            ),
        ]
        while values:
            value = values.pop()
            module = value if isinstance(value, ModuleType) else inspect.getmodule(value)
            if by_value(module) and module not in modules:
                modules.append(module)
                # A local helper may itself import another local helper. Keep
                # that dependency chain by value without copying installed libs.
                values.extend(vars(module).values())
        return modules

    def _bootstrap(self) -> dict[str, Any]:
        from aster.agentdoc.visibility import filter_mro_module_globals

        globals_ = self._paths.guest_values(filter_mro_module_globals(type(self._agent)))
        builtins = self._paths.guest_values(
            {
                k: v
                for k, v in self._framework_builtins.items()
                if k not in {"return_result", "_call", "python_cell_state"}
            }
        )
        call = self._framework_builtins.get("_call")
        payload: dict[str, Any] = {
            "globals": globals_,
            "task_budget_host_only": current_task_budget() is not None,
            "builtins": builtins,
            "call": describe_call(call),
            "cell_state_inputs": (list(call.bound_parameters()) if call is not None else [])
            if "python_cell_state" in self._framework_builtins
            else None,
            "restrictions": self._restrictions,
            "python_version": list(sys.version_info[:3]),
            "cwd": self._guest_cwd,
            "limits": {
                "max_memory_mb": self._config.max_memory_mb,
                "max_cpu_seconds": self._config.max_cpu_seconds,
            },
            "permissions": {
                "filesystem": self._config.filesystem,
                "system_paths": self._config.system_paths,
                "workspace": self._guest_cwd if self._config.workspace else None,
                "allow": self._guest_allow,
                "network": self._config.network,
                "require": self._config.require,
            },
            "max_error": self._max_error,
            "error_tail": self._error_tail,
            "truncation": self._truncation,
        }
        payload.update(self._bootstrap_extras())
        return payload

    def _pack_namespace(self, value: Any) -> bytes:
        return frame(dumps_namespace(value, modules=self._modules(), path_map=self._paths))

    async def _send(self, value: Any) -> None:
        mapped = self._paths.guest_values(value)
        if isinstance(value, dict) and value.get("parent_error_token"):
            # Path-looking rejection messages must survive the round trip byte
            # for byte; all other tool values retain normal path translation.
            mapped["error"] = value["error"]
        await self._write_frame(self._pack_namespace(mapped))

    def _synth_error(self, error: Any) -> ExecutionResult:
        return ExecutionResult(
            stdout="The sandbox interpreter stopped. Its variables and functions were cleared.\n",
            error=error,
            defined_methods={},
        )

    async def run_cell(self, code: str, *, execution_count: int = 1) -> ExecutionResult:
        if self._closed:
            raise WorkerDiedError("sandbox executor is closed")
        async with self._lock:
            if self._closed:
                raise WorkerDiedError("sandbox executor is closed")
            if self._disabled:
                return self._synth_error(WorkerDiedError("sandbox recovery is disabled"))
            if self._worker_failure is not None:
                await self._recover()
                if self._config.recovery == "disabled":
                    return self._synth_error(self._worker_failure)
            if not self._is_started():
                try:
                    self._startup_task = asyncio.create_task(self._start())
                    await asyncio.wait_for(self._startup_task, self._config.startup_timeout_s)
                except asyncio.CancelledError:
                    raise
                except SandboxUnavailable:
                    raise
                except Exception as exc:
                    raise SandboxUnavailable(
                        f"{self._backend_name} initialization failed: {exc}"
                    ) from exc
                finally:
                    self._startup_task = None
            # This cell's authentication key stays in the host stack and is never
            # included in the guest namespace, even after recovery or cancellation.
            parent_error_key = secrets.token_bytes(32)
            self._req_id += 1
            request_id = self._req_id
            try:
                await self._send(
                    {
                        "op": "run",
                        "id": request_id,
                        "code": code,
                        "execution_count": execution_count,
                    }
                )
                deadline = (
                    time.monotonic() + self._cell_timeout + self._config.timeout_grace_s
                    if self._cell_timeout
                    else None
                )
                while True:
                    timeout = max(0, deadline - time.monotonic()) if deadline else None
                    message = await asyncio.wait_for(self._messages.get(), timeout)
                    if self._closed:
                        raise WorkerDiedError("sandbox executor closed during execution")
                    if isinstance(message, BaseException):
                        raise message
                    if message.get("type") == "tool_call":
                        started = time.monotonic()
                        response = await self._service_tool_call(
                            message, parent_error_key=parent_error_key
                        )
                        await self._send(response)
                        if deadline:
                            deadline += time.monotonic() - started
                        continue
                    if message.get("type") != "response" or message.get("id") != request_id:
                        raise CellSerializationError("unexpected sandbox response")
                    return cast(
                        ExecutionResult,
                        dto_to_result(
                            dto_from_wire(message["result"]),
                            codec=self._codec,
                            signal_factory=self._signal_factory,
                            parent_error_key=parent_error_key,
                        ),
                    )
            except asyncio.CancelledError:
                await self._dispose(after_cancel=True)
                raise
            except TaskBudgetError:
                # This is a host decision. End the waiting guest without turning
                # the stop into correctable model feedback or trusting guest DTOs.
                await self._dispose(after_cancel=True)
                raise
            except TimeoutError:
                await self._recover()
                return self._synth_error(CellTimeoutError("cell exceeded its wall-clock deadline"))
            except Exception as exc:
                await self._recover()
                return self._synth_error(exc)

    async def _service_tool_call(
        self, message: dict[str, Any], *, parent_error_key: bytes | None = None
    ) -> dict[str, Any]:
        """Validate a guest request and reply without dispatching refused values."""
        try:
            if message.get("kind") == "introspect":
                response = await self._introspect(message)
            else:
                call = self._decode_tool_call(message)
                try:
                    self._broker_task = asyncio.create_task(
                        self._dispatch_tool_call(call, parent_error_key=parent_error_key)
                    )
                    response = await asyncio.wait_for(
                        self._broker_task, self._config.broker_timeout_s or None
                    )
                except TimeoutError:
                    raise CellTimeoutError(
                        "brokered self.* call exceeded "
                        f"broker_timeout_s={self._config.broker_timeout_s}s"
                    ) from None
                finally:
                    self._broker_task = None
        except CellSerializationError as exc:
            response = {
                "ok": False,
                "error_type": "CellSerializationError",
                "error": _bounded_text(exc, "sandbox broker decode failed", limit=self._max_error),
            }
        response.update(type="tool_result", tool_call_id=message.get("tool_call_id"))
        return response

    async def _introspect(self, message: Any) -> dict[str, Any]:
        from aster.agentdoc import doc
        from aster.agentdoc.introspect import methods, variables

        functions: dict[str, Any] = {"doc": doc, "methods": methods, "variables": variables}
        path = message.get("path")
        if (
            not isinstance(path, list)
            or not path
            or not all(isinstance(part, str) for part in path)
            or path[0] not in functions
        ):
            raise CellSerializationError("invalid sandbox introspection request")
        payload = message.get("payload")
        if not isinstance(payload, bytes):
            raise CellSerializationError("malformed sandbox introspection payload")
        value = self._codec.loads(payload)
        if not (
            isinstance(value, tuple)
            and len(value) == 2
            and isinstance(value[0], tuple)
            and isinstance(value[1], dict)
        ):
            raise CellSerializationError("malformed sandbox introspection arguments")
        args, kwargs = value
        try:
            target = self._walk_path(path[1:])
            return {"ok": True, "result": functions[path[0]](target, *args, **kwargs)}
        except Exception as exc:  # A stale target or invalid option must not retire the guest.
            return {
                "ok": False,
                "error_type": _bounded_text(type(exc).__name__, "Exception", limit=self._max_error),
                "error": _bounded_text(exc, type(exc).__name__, limit=self._max_error),
            }

    @staticmethod
    def _signal_factory(payload: Any) -> Any:
        from aster.strategies.codeact import _ReturnResultSignal

        return _ReturnResultSignal(result=payload)

    async def _recover(self) -> None:
        await self._dispose()
        self._disabled = self._config.recovery == "disabled"

    def _cleanup_timeout(self) -> float:
        return _CLEANUP_TIMEOUT_S

    async def _dispose(self, *, after_cancel: bool = False) -> None:
        # A bounded waiter can return while acquisition is still in flight.
        # A later run_cell must recover this cleanup before creating another worker.
        self._worker_failure = self._worker_failure or WorkerDiedError(
            "sandbox interpreter stopped"
        )
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._destroy())
        cleanup = self._cleanup_task
        try:
            await asyncio.wait_for(asyncio.shield(cleanup), timeout=self._cleanup_timeout())
        except TimeoutError:
            if not after_cancel:
                raise
            logger.warning("%s cleanup is still running after cancellation", self._backend_name)
        finally:
            if cleanup.done() and self._cleanup_task is cleanup:
                self._cleanup_task = None

    async def aclose(self) -> None:
        self._closed = True
        if self._startup_task and not self._startup_task.done():
            self._startup_task.cancel()
            await asyncio.gather(self._startup_task, return_exceptions=True)
        if self._broker_task and not self._broker_task.done():
            self._broker_task.cancel()
        await self._dispose()

    def close_sync(self) -> None:
        self._closed = True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._dispose())
        else:
            loop.create_task(self._dispose())

    def _decode_tool_call(self, msg: dict[str, Any]) -> dict[str, Any]:
        """Check the broker request shape and decode its cell-supplied payload."""
        kind, path = msg.get("kind"), msg.get("path") or []
        if kind not in ("call", "attr", "setattr", "iter", "bool"):
            raise CellSerializationError(f"malformed sandbox broker request: kind {kind!r}")
        if not isinstance(path, list) or not all(isinstance(p, str) for p in path):
            raise CellSerializationError("malformed sandbox broker request: bad path")
        call: dict[str, Any] = {"kind": kind, "path": path}
        if kind not in ("call", "setattr"):
            return call
        what = f"self.{'.'.join(path)}" + ("" if kind == "setattr" else "(...)")
        payload = msg.get("payload")
        if not isinstance(payload, bytes):
            raise CellSerializationError(f"malformed sandbox broker request for {what}")
        try:
            value = self._codec.loads(payload)
        except CellSerializationError as exc:
            raise CellSerializationError(
                f"Value passed to {what} cannot cross the sandbox boundary: {exc}. {wire.HINT}"
            ) from exc
        if kind == "setattr":
            call["value"] = value
        elif (
            isinstance(value, tuple)
            and len(value) == 2
            and isinstance(value[0], tuple)
            and isinstance(value[1], dict)
        ):
            call["args"], call["kwargs"] = value
        else:
            raise CellSerializationError(f"malformed sandbox broker request for {what}")
        return call

    def _walk_path(self, path: list[str], *, operator: bool = False) -> Any:
        """Resolve a dotted attribute path on the agent subject to broker policy."""
        return broker_policy.resolve(self._agent, path, operator=operator)

    async def _dispatch_tool_call(
        self, msg: dict[str, Any], *, parent_error_key: bytes | None = None
    ) -> dict[str, Any]:
        """Run a brokered ``self.<path>`` access against the parent's live agent."""
        from aster.events import ExecutionSignal
        from aster.interactive import AgentVars
        from aster.skill import Skill
        from aster.storage.persistent_vars import PersistentVars
        from aster.storage.snapshot_vars import SnapshotVars

        path = msg.get("path") or []
        display = ".".join(path)
        kind = msg.get("kind")
        target: Any = None
        try:
            if kind == "setattr":
                if not path:
                    raise CellSerializationError("malformed sandbox broker request: empty path")
                obj = self._walk_path(path[:-1])
                broker_policy.check_member(obj, path[-1], path)
                setattr(obj, path[-1], msg.get("value"))
                return {"ok": True, "result": None}
            if kind == "iter":
                items = list(self._walk_path(path))
                if not is_picklable(items):
                    return {
                        "ok": False,
                        "error_type": "CellSerializationError",
                        "error": (
                            f"iterating self.{display} produced non-picklable items that "
                            "cannot cross the sandbox boundary."
                        ),
                    }
                return {"ok": True, "result": items}
            target = self._walk_path(path, operator=kind == "call")
            if kind == "bool":
                return {"ok": True, "result": bool(target)}
            if kind == "attr":
                if callable(target) and not isinstance(target, type):
                    return {
                        "ok": True,
                        "result": None,
                        "proxy": True,
                        "callable": True,
                        "is_async": inspect.iscoroutinefunction(target)
                        or inspect.iscoroutinefunction(getattr(target, "__call__", None)),  # noqa: B004
                    }
                if isinstance(target, SnapshotVars | AgentVars | PersistentVars | Skill):
                    return {"ok": True, "result": None, "proxy": True}
                if is_picklable(target):
                    return {"ok": True, "result": target}
                return {"ok": True, "result": None, "proxy": True}
            args, kwargs = msg.get("args", ()), msg.get("kwargs", {})
            broker_policy.check_call(target, path, args, kwargs)
            value = target(*args, **kwargs)
            was_async = asyncio.iscoroutine(value) or asyncio.isfuture(value)
            if was_async:
                value = await value
            if not is_picklable(value):
                return {
                    "ok": False,
                    "error_type": "CellSerializationError",
                    "error": (
                        f"self.{display} returned a {type(value).__name__!r} that is not "
                        "picklable and cannot cross the sandbox boundary. Return a "
                        "picklable summary instead."
                    ),
                }
            return {"ok": True, "result": value, "was_async": was_async}
        except TaskBudgetError:
            raise
        except ExecutionSignal as sig:
            payload = getattr(sig, "result", None)
            payload_is_picklable = is_picklable(payload)
            return {
                "ok": False,
                "error_type": "ExecutionSignal",
                "error": _bounded_text(sig, "ExecutionSignal", limit=self._max_error),
                "signal_result": payload if payload_is_picklable else None,
                "signal_result_dropped": not payload_is_picklable,
            }
        except CellSerializationError as exc:
            return {
                "ok": False,
                "error_type": "CellSerializationError",
                "error": _bounded_text(exc, "CellSerializationError", limit=self._max_error),
            }
        except Exception as exc:  # noqa: BLE001 - surface tool errors to the cell
            from aster.errors.formatting import _bad_call_agentdoc
            from aster.unifiedllm import AdmissionQueueFullError

            call_hint = _bad_call_agentdoc(exc, target=target)
            response = {
                "ok": False,
                "error_type": _bounded_text(type(exc).__name__, "Exception", limit=self._max_error),
                "error": _bounded_text(exc, type(exc).__name__, limit=self._max_error),
            }
            if call_hint:
                response["call_hint"] = _bounded_text(call_hint, "", limit=self._max_error)
            if isinstance(exc, AdmissionQueueFullError) and parent_error_key is not None:
                response["error_type"] = "AdmissionQueueFullError"
                response["error"] = response["error"] or _bounded_text(
                    "AdmissionQueueFullError", "Exception", limit=self._max_error
                )
                response["parent_error_token"] = _parent_error_token(
                    response["error"], parent_error_key
                )
            return response


__all__ = ["SandboxedExecutor", "check_enforceable"]
