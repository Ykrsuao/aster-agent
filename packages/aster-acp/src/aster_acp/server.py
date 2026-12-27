# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ACP adapter for the host-neutral ASTER coding agent."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from acp import (
    PROTOCOL_VERSION,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    RequestError,
    run_agent,
    text_block,
    update_agent_message,
)
from acp.interfaces import Agent, Client
from acp.schema import (
    AgentCapabilities,
    AvailableCommand,
    AvailableCommandInput,
    CloseSessionResponse,
    Implementation,
    ListSessionsResponse,
    McpCapabilities,
    PromptCapabilities,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionInfoUpdate,
    SessionListCapabilities,
    SetSessionModeResponse,
    UnstructuredCommandInput,
)
from acp.schema import (
    SessionInfo as ACPSessionInfo,
)
lazy from acp.helpers import update_available_commands
lazy from aster_cli.coding.agent import CodingAgent
lazy from aster_cli.coding.project_memory import ProjectMemory
lazy from aster_cli.coding.reply_strategy import CodingReplyStrategy
lazy from aster_cli.coding.settings import load_coding_skills_dirs
lazy from aster_cli.coding.slash_commands import CodingSlashCommand, CodingSlashCommandRegistry
lazy from aster_cli.sessions import (
    InvalidSessionIdError,
    SessionCheckpointUnavailableError,
    SessionHandle,
    SessionInfo,
    SessionNotFoundError,
    SessionStore,
)

from aster_acp._runtime import (
    SessionBusyError,
    SessionRuntime,
    SessionRuntimeClosedError,
    SessionRuntimePool,
)
from aster_acp._startup import mark, phase
from aster_acp._stdio import diagnostic_stdout, protocol_streams
lazy from aster import workspace_trust
lazy from aster.agent import _defer_auto_tracing, _try_auto_enable_tracing
lazy from aster.config import CodeActConfig
lazy from aster.errors import GenerationError
lazy from aster.interactive import apply_model_limits
lazy from aster.paths import get_user_dir
lazy from aster.runtime.sandbox.config import SandboxConfig
lazy from aster.runtime.sandbox.errors import SandboxError
lazy from aster.skill_registry import SkillPackageConflictError
lazy from aster.slash_dispatch import CoercionError
lazy from aster.strategies.codeact import (
    MAX_ITERATIONS_MESSAGE,
    OUTPUT_TOKENS_EXHAUSTED_MESSAGE,
)
lazy from aster.task_budget import TaskBudgetError
lazy from aster.unifiedllm import UnifiedLLM
lazy from aster.unifiedllm._http_client import _defer_http
lazy from aster_acp._attachments import ParsedPrompt, parse_prompt
lazy from aster_acp._foreground_turn import ForegroundTurns, InvalidTurnIdError
lazy from aster_acp._input_history import HISTORY_SESSION_LIMIT, recent_inputs
lazy from aster_acp._mcp import SessionMCP
lazy from aster_acp._prompt import PromptProgress
lazy from aster_acp._session_replay import record_activity, transcript_updates
lazy from aster_acp._skills import skills_snapshot
lazy from aster_acp.dispatcher import InteractiveSessionDispatcher
lazy from aster_acp.event_bridge import ACPEventBridge
lazy from aster_acp.runtime_controls import RuntimeControls

if TYPE_CHECKING:
    # Aliases used in @_ACPSession fields so dataclasses' module-global lookup
    # does not resolve PEP 810 lazy imports at server import time.
    from aster_cli.coding.agent import CodingAgent as _CodingAgent
    from aster_cli.coding.slash_commands import (
        CodingSlashCommandRegistry as _CodingSlashCommandRegistry,
    )
    from aster_cli.sessions import SessionHandle as _SessionHandle

    from aster_acp._foreground_turn import ForegroundTurns as _ForegroundTurns
    from aster_acp._mcp import SessionMCP as _SessionMCP
    from aster_acp.dispatcher import InteractiveSessionDispatcher as _InteractiveSessionDispatcher
    from aster_acp.event_bridge import ACPEventBridge as _ACPEventBridge
    from aster_acp.runtime_controls import RuntimeControls as _RuntimeControls

logger = logging.getLogger(__name__)

_SESSION_PAGE_SIZE = 50


@dataclass(slots=True)
class _ACPSession:
    """Live resources owned by one ACP session runtime."""

    handle: _SessionHandle
    agent: _CodingAgent
    dispatcher: _InteractiveSessionDispatcher
    bridge: _ACPEventBridge
    commands: _CodingSlashCommandRegistry
    store_lock: asyncio.Lock
    foreground: _ForegroundTurns = field(init=False)
    mcp: _SessionMCP | None = None
    mcp_startup_task: asyncio.Task[None] | None = field(default=None, repr=False)
    model_startup_task: asyncio.Task[None] | None = field(default=None, repr=False)
    model_startup_error: str | None = None
    bootstrap_ready: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    controls: _RuntimeControls | None = None
    configuring: bool = False
    startup_warnings: tuple[str, ...] = ()
    trust_notice: str | None = None
    notification_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    commands_sent_on_prompt: bool = False
    unsubscribe_activity: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        self.foreground = ForegroundTurns(self.agent, self.handle, self.dispatcher, self.bridge)

    async def prepare_close(self) -> None:
        for startup in (self.model_startup_task, self.mcp_startup_task):
            if startup is not None and not startup.done():
                startup.cancel()
                await asyncio.gather(startup, return_exceptions=True)
        if self.mcp is not None:
            await self.mcp.close()
        await self.foreground.cancel()

    async def close(self) -> None:
        await self.prepare_close()
        self.foreground.close()
        for task in self.notification_tasks:
            task.cancel()
        if self.notification_tasks:
            await asyncio.gather(*self.notification_tasks, return_exceptions=True)
        self.notification_tasks.clear()
        try:
            await self.bridge.close()
        finally:
            try:
                self.commands.close()
            finally:
                try:
                    await self.dispatcher.close()
                finally:
                    if self.unsubscribe_activity is not None:
                        self.unsubscribe_activity()
                    async with self.store_lock:
                        self.handle.close()


class CodingACPAdapter:
    def __init__(
        self,
        llm_factory: Callable[[], UnifiedLLM],
        *,
        model_factory: Callable[[str], UnifiedLLM] | None = None,
        model: str | None = None,
        sandbox: bool = False,
        save_model: bool = True,
        sandbox_config: SandboxConfig | None = None,
        prepare_model: Callable[[], Awaitable[Callable[[], None] | None]] | None = None,
    ) -> None:
        self._prepare_model = prepare_model
        self._model_preparation: asyncio.Task[None] | None = None
        self._tracing_startup: asyncio.Task[None] | None = None
        self._warm_provider_cache: Callable[[], None] | None = None
        self._llm_factory = llm_factory
        self._model_factory = model_factory
        self._startup_model = model
        self._pending_model: str | None = None
        self._workspace_models: dict[Path, str] = {}
        self._save_model = save_model
        self._sandbox = sandbox
        self._sandbox_config: SandboxConfig | None = sandbox_config
        self._client: Client | None = None
        self._stream_messages = False
        self._structured_progress = False
        self._store_locks: dict[Path, asyncio.Lock] = {}
        self._sessions: SessionRuntimePool[_ACPSession] = SessionRuntimePool()

    def on_connect(self, conn: Client) -> None:
        self._client = conn

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any = None,
        client_info: Implementation | None = None,
        **kwargs: Any,
    ) -> InitializeResponse:
        mark("initialize")
        del protocol_version, client_capabilities, client_info
        options = kwargs.get("aster")
        self._stream_messages = (
            isinstance(options, dict) and options.get("messageStreaming") is True
        )
        self._structured_progress = isinstance(options, dict) and (
            options.get("structuredProgress") is True or options.get("runtimeControls") is True
        )
        try:
            package_version = version("aster-acp")
        except PackageNotFoundError:
            package_version = "0.0.0"
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            field_meta={
                "aster": {
                    "conversationRewind": True,
                    "sessionTree": True,
                    "sessionTreeSearch": True,
                    "userSteering": True,
                    "runtimeControls": True,
                    "structuredProgress": True,
                    "skills": True,
                    "mcp": True,
                    "contextInspection": True,
                    "modelSelection": True,
                    "attachments": True,
                }
            },
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=PromptCapabilities(image=True, embedded_context=True),
                # McpCapabilities defaults to all-false, and a client that
                # honours the handshake then filters its HTTP/SSE servers out of
                # session/new — so the agent receives no MCP servers at all,
                # however the user configured them. SessionMCP connects
                # both transports, so say so. `acp` stays off: it is unstable in
                # the spec and not implemented here.
                mcp_capabilities=McpCapabilities(http=True, sse=True),
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(),
                    close=SessionCloseCapabilities(),
                ),
            ),
            auth_methods=[],
            agent_info=Implementation(
                name="aster-acp",
                title="Aster",
                version=package_version,
            ),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[Any] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        options = kwargs.get("aster")
        provisional = isinstance(options, dict) and options.get("prepare") is True
        root = self._validate_workspace(cwd, additional_directories)
        with phase("session_model"):
            llm, model, defer_model = await self._new_llm(root, prepare=provisional)
        try:
            with phase("session_storage"):
                store = self._store(root)
                handle = store.create(
                    model=llm.model,
                    agent="CodingAgent",
                    working_directory=str(root),
                    origin="acp",
                    provisional=provisional,
                    check_same_thread=False,
                )
        except BaseException:
            await llm.aclose()
            raise
        runtime: SessionRuntime[_ACPSession] | None = None
        try:
            with phase("session_runtime"):
                runtime = await self._create_runtime(
                    handle, root, mcp_servers, llm=llm, model=model, defer_model=defer_model
                )
            self._remember_prepared_model(root, model)
        except BaseException:
            if runtime is not None:
                with suppress(KeyError):
                    await self._sessions.remove(handle.id, include_unavailable=True)
            async with self._store_lock(store.root):
                if runtime is None:
                    handle.close()
                store.delete(handle.id)
            raise
        self._defer_bootstrap_updates(runtime.value)
        mark("session_ready")
        controls = runtime.value.controls
        return NewSessionResponse(
            session_id=handle.id, modes=controls.mode_state() if controls is not None else None
        )

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[Any] | None = None,
        additional_directories: list[str] | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse:
        options = kwargs.get("aster")
        prepare = isinstance(options, dict) and options.get("prepare") is True
        root = self._validate_workspace(cwd, additional_directories)
        try:
            with phase("session_storage"):
                handle = self._store(root).open(session_id, check_same_thread=False)
        except InvalidSessionIdError, SessionNotFoundError:
            raise RequestError.resource_not_found(session_id) from None
        runtime: SessionRuntime[_ACPSession] | None = None
        try:
            with phase("session_model"):
                llm, model, defer_model = await self._new_llm(root, prepare=prepare)
            with phase("session_runtime"):
                runtime = await self._create_runtime(
                    handle,
                    root,
                    mcp_servers,
                    llm=llm,
                    model=model,
                    defer_model=defer_model,
                    available=False,
                )
            # After the replay, never during it: replay writes straight to the
            # client while the bridge pump drains bootstrap updates, so every
            # await here would otherwise let a commands update or an MCP warning
            # land in the middle of the restored conversation.
            with phase("session_replay"):
                await self._replay_session(handle)
            await self._sessions.publish(session_id)
            self._remember_prepared_model(root, model)
            self._defer_bootstrap_updates(runtime.value)
            mark("session_ready")
        except BaseException:
            if runtime is not None:
                with suppress(KeyError):
                    await self._sessions.remove(session_id, include_unavailable=True)
            else:
                async with self._store_lock(handle.path.parent):
                    handle.close()
            raise
        controls = runtime.value.controls
        return LoadSessionResponse(modes=controls.mode_state() if controls is not None else None)

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> ListSessionsResponse:
        options = kwargs.get("aster")
        include_history = isinstance(options, dict) and options.get("includeInputHistory") is True
        root = self._validate_workspace(cwd or str(Path.cwd()), None)
        try:
            offset = int(cursor) if cursor is not None else 0
        except ValueError:
            raise RequestError.invalid_params(
                {"cursor": cursor, "reason": "Invalid cursor"}
            ) from None
        if offset < 0:
            raise RequestError.invalid_params({"cursor": cursor, "reason": "Invalid cursor"})

        include_history = include_history and offset == 0
        store = self._store(root)
        limit = offset + _SESSION_PAGE_SIZE + 1
        if include_history:
            limit = max(limit, HISTORY_SESSION_LIMIT)

        def discover() -> tuple[list[SessionInfo], list[str] | None]:
            found = store.list(limit=limit)
            history = (
                recent_inputs(store, (info.id for info in found[:HISTORY_SESSION_LIMIT]))
                if include_history
                else None
            )
            return found, history

        lock = self._store_lock(store.root)
        await lock.acquire()
        scan = asyncio.create_task(asyncio.to_thread(discover))

        def scan_finished(done: asyncio.Task[tuple[list[SessionInfo], list[str] | None]]) -> None:
            lock.release()
            if not done.cancelled():
                done.exception()

        # Windows cannot delete an open SQLite file. Keep the guard until the
        # worker closes its connections, even if the list request is cancelled.
        scan.add_done_callback(scan_finished)
        found, history = await asyncio.shield(scan)
        page = found[offset : offset + _SESSION_PAGE_SIZE]
        sessions = [
            ACPSessionInfo(
                session_id=info.id,
                # This store belongs to the requested workspace. Historical
                # start metadata may name its location before a move or copy.
                cwd=str(root),
                title=info.title,
                updated_at=datetime.fromtimestamp(info.last_active, UTC).isoformat(),
            )
            for info in page
        ]
        next_cursor = str(offset + len(page)) if len(found) > offset + len(page) else None
        response = ListSessionsResponse(sessions=sessions, next_cursor=next_cursor)
        if history is not None:
            response.field_meta = {"aster": {"inputHistory": history}}
        return response

    async def close_session(self, session_id: str, **kwargs: Any) -> CloseSessionResponse:
        del kwargs
        try:
            await self._sessions.remove(session_id)
        except KeyError:
            raise RequestError.resource_not_found(session_id) from None
        return CloseSessionResponse()

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """ASTER extensions; the ACP router removes the leading `_`."""
        if method == "aster/models/list":
            from aster.unifiedllm.connect.configuration import saved_models

            return {"models": await asyncio.to_thread(saved_models)}
        if method == "aster/models/select":
            from aster.unifiedllm.connect.configuration import saved_models

            model = params.get("model")
            if not isinstance(model, str) or model not in {item["id"] for item in saved_models()}:
                raise RequestError.invalid_params({"reason": "Choose a configured model."})
            self._llm_factory = lambda: self._make_model(model)
            self._startup_model = model
            self._pending_model = model
            return {"model": model}
        if method not in {
            "aster/session/checkpoints",
            "aster/session/rewind",
            "aster/session/tree",
            "aster/session/navigate",
            "aster/session/steer",
            "aster/session/runtime",
            "aster/session/configure",
            "aster/session/tasks",
            "aster/session/stop_task",
            "aster/session/context",
            "aster/session/skills",
            "aster/session/mcp/status",
            "aster/session/mcp/reconnect",
        }:
            raise RequestError.method_not_found(f"_{method}")
        session_id = params.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            raise RequestError.invalid_params({"reason": "sessionId must be a nonempty string"})
        if method == "aster/session/skills" and "name" in params:
            name = params["name"]
            if not isinstance(name, str) or not name.strip() or len(name) > 256:
                raise RequestError.invalid_params(
                    {"reason": "name must be a nonempty skill name of at most 256 characters"}
                )
        if method == "aster/session/mcp/reconnect":
            name = params.get("name")
            if not isinstance(name, str) or not name.strip() or len(name) > 256:
                raise RequestError.invalid_params(
                    {"reason": "name must be a nonempty MCP server name of at most 256 characters"}
                )
        index = params.get("userMessageIndex")
        if method == "aster/session/rewind" and (type(index) is not int or index < 0):
            raise RequestError.invalid_params(
                {"reason": "userMessageIndex must be a non-negative integer"}
            )
        if method == "aster/session/tree" and "query" in params:
            query = params["query"]
            if not isinstance(query, str) or len(query) > 4096:
                raise RequestError.invalid_params(
                    {"reason": "query must be a string of at most 4096 characters"}
                )
        if method == "aster/session/context":
            for name in ("requestId", "category"):
                value = params.get(name)
                if not isinstance(value, str) or not value or len(value) > 128:
                    raise RequestError.invalid_params(
                        {"reason": f"{name} must be a nonempty string of at most 128 characters"}
                    )
            key = params.get("key")
            if key is not None and (not isinstance(key, str) or not key or len(key) > 120):
                raise RequestError.invalid_params(
                    {"reason": "key must be null or a nonempty string of at most 120 characters"}
                )
        if method == "aster/session/navigate":
            node_id = params.get("nodeId")
            if not isinstance(node_id, str) or not node_id or len(node_id) > 256:
                raise RequestError.invalid_params(
                    {"reason": "nodeId must be a nonempty string of at most 256 characters"}
                )
            expected = params.get("expectedCurrentNodeId")
            if "expectedCurrentNodeId" not in params or (
                expected is not None
                and (not isinstance(expected, str) or not expected or len(expected) > 256)
            ):
                raise RequestError.invalid_params(
                    {"reason": "expectedCurrentNodeId must be null or a nonempty node ID"}
                )
        runtime = await self._get_runtime(session_id)
        try:
            if method == "aster/session/configure" and params.keys() == {
                "sessionId",
                "permissionMode",
            }:
                async with runtime.access() as session:
                    if session.configuring:
                        raise RequestError.invalid_request(
                            {"reason": "Wait for the pending session settings change to finish."}
                        )
                    try:
                        return self._require_controls(session).set_permission_mode(
                            params["permissionMode"]
                        )
                    except ValueError as exc:
                        raise RequestError.invalid_params({"reason": str(exc)}) from exc
            if method in {
                "aster/session/runtime",
                "aster/session/tasks",
                "aster/session/stop_task",
                "aster/session/context",
                "aster/session/skills",
                "aster/session/mcp/status",
            }:
                async with runtime.access() as session:
                    if method == "aster/session/mcp/status":
                        return (
                            session.mcp.snapshot()
                            if session.mcp is not None
                            else {"servers": [], "warnings": []}
                        )
                    if method == "aster/session/skills":
                        try:
                            return skills_snapshot(session.agent.skills, params.get("name"))
                        except KeyError:
                            raise RequestError.resource_not_found(params["name"]) from None
                    if method == "aster/session/runtime":
                        return self._require_controls(session).status()
                    if method == "aster/session/tasks":
                        return session.bridge.task_snapshot()
                    if method == "aster/session/context":
                        try:
                            return session.bridge.inspect_context(
                                params["requestId"], params["category"], params.get("key")
                            )
                        except ValueError as exc:
                            raise RequestError.invalid_params({"reason": str(exc)}) from exc
                    task_id = params.get("taskId")
                    if not isinstance(task_id, str) or not task_id or len(task_id) > 256:
                        raise RequestError.invalid_params(
                            {"reason": "taskId must be a nonempty string"}
                        )
                # Cancellation targets the captured job, not the foreground lock.
                try:
                    return await session.bridge.stop_task(task_id)
                except ValueError as exc:
                    raise RequestError.invalid_params({"reason": str(exc)}) from exc
            if method == "aster/session/steer":
                for key in ("turnId", "messageId", "text"):
                    value = params.get(key)
                    limit = 20_000 if key == "text" else 256
                    if not isinstance(value, str) or not value.strip() or len(value) > limit:
                        raise RequestError.invalid_params(
                            {
                                "reason": f"{key} must be a nonempty string of at most {limit} characters"
                            }
                        )
                async with runtime.access() as session:
                    try:
                        return session.foreground.steer(
                            params["turnId"], params["messageId"], params["text"]
                        )
                    except ValueError as exc:
                        raise RequestError.invalid_request({"reason": str(exc)}) from exc
            async with runtime.turn() as session:
                if method == "aster/session/mcp/reconnect":
                    if session.agent.queue_manager.running_handles():
                        raise RequestError.invalid_request(
                            {"reason": "Stop or finish background jobs before reconnecting MCP."}
                        )
                    if session.mcp is None:
                        raise RequestError.resource_not_found(params["name"])
                    try:
                        await session.bootstrap_ready.wait()
                        startup = session.mcp_startup_task
                        if startup is not None:
                            # Request cancellation must not cancel shared startup discovery.
                            await asyncio.shield(startup)
                        if session.mcp.is_closed:
                            raise RequestError.resource_not_found(session_id)
                        return await session.mcp.reconnect(params["name"])
                    except KeyError:
                        raise RequestError.resource_not_found(params["name"]) from None
                    except asyncio.CancelledError:
                        task = asyncio.current_task()
                        startup = session.mcp_startup_task
                        if (
                            task is not None
                            and not task.cancelling()
                            and (
                                session.mcp.is_closed
                                or (startup is not None and startup.cancelled())
                            )
                        ):
                            raise RequestError.resource_not_found(session_id) from None
                        raise
                if method == "aster/session/configure":
                    if "permissionMode" in params and params.keys() - {
                        "sessionId",
                        "permissionMode",
                        "model",
                        "mode",
                        "approval",
                        "executionBackend",
                        "reasoningLevel",
                    }:
                        raise RequestError.invalid_params(
                            {"reason": "Unknown fields in permission configuration."}
                        )
                    changes = {}
                    for key in ("model", "mode", "approval", "permissionMode", "executionBackend"):
                        if key not in params:
                            continue
                        value = params[key]
                        if not isinstance(value, str) or not value or len(value) > 256:
                            raise RequestError.invalid_params(
                                {"reason": f"{key} must be a nonempty string"}
                            )
                        field_name = {
                            "permissionMode": "permission_mode",
                            "executionBackend": "execution_backend",
                        }.get(key, key)
                        changes[field_name] = value
                    if "reasoningLevel" in params:
                        level = params["reasoningLevel"]
                        if level is not None and (
                            not isinstance(level, str) or not level.strip() or len(level) > 256
                        ):
                            raise RequestError.invalid_params(
                                {"reason": "reasoningLevel must be null or a nonempty level name"}
                            )
                        changes["reasoning_level"] = level
                    controls = self._require_controls(session)
                    session.configuring = True
                    try:
                        if "model" in changes or "reasoning_level" in changes:
                            startup = session.model_startup_task
                            if startup is not None:
                                # Wait without propagating request cancellation to the session.
                                await asyncio.wait((startup,))
                                if startup.cancelled():
                                    raise RequestError.resource_not_found(session_id)
                                startup.result()
                            if session.model_startup_error and (
                                changes.get("model") in (None, controls.status()["model"])
                            ):
                                raise ValueError(session.model_startup_error)
                        result = await controls.configure(**changes)
                        if "model" in changes:
                            session.model_startup_error = None
                    except ValueError as exc:
                        raise RequestError.invalid_params({"reason": str(exc)}) from exc
                    finally:
                        session.configuring = False
                    session.bridge.refresh_usage()
                    return result
                if method == "aster/session/checkpoints":
                    return {
                        "checkpoints": [
                            {"userMessageIndex": index, "prompt": prompt}
                            for index, prompt in session.handle.checkpoints()
                        ]
                    }
                if method in {"aster/session/tree", "aster/session/navigate"}:
                    try:
                        if method == "aster/session/tree":
                            return session.handle.session_tree(query=params.get("query"))
                        if session.agent.queue_manager.running_handles():
                            raise RequestError.invalid_request(
                                {
                                    "reason": "Stop or finish background jobs before switching branches."
                                }
                            )
                        target, prompt = session.handle.navigate_tree(
                            params["nodeId"], params["expectedCurrentNodeId"]
                        )
                    except SessionCheckpointUnavailableError as exc:
                        raise RequestError.invalid_params({"reason": str(exc)}) from exc
                    return {"sessionId": target, "prompt": prompt}
                assert isinstance(index, int)
                try:
                    fork_id, prompt = session.handle.rewind(index)
                except SessionCheckpointUnavailableError as exc:
                    raise RequestError.invalid_params({"reason": str(exc)}) from exc
                return {"sessionId": fork_id, "prompt": prompt}
        except SessionBusyError:
            raise RequestError.invalid_request(
                {"sessionId": session_id, "reason": "Finish or cancel the current prompt first"}
            ) from None
        except SessionRuntimeClosedError:
            raise RequestError.resource_not_found(session_id) from None

    @staticmethod
    def _require_controls(session: _ACPSession) -> RuntimeControls:
        if session.controls is None:
            raise RequestError.internal_error({"reason": "Session has no execution controls"})
        return session.controls

    async def set_session_mode(
        self, session_id: str, mode_id: str, **kwargs: Any
    ) -> SetSessionModeResponse:
        del kwargs
        await self.ext_method("aster/session/configure", {"sessionId": session_id, "mode": mode_id})
        return SetSessionModeResponse()

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        received_at = perf_counter()
        options = kwargs.get("aster")
        turn_id = options.get("turnId", str(uuid4())) if isinstance(options, dict) else str(uuid4())
        if not isinstance(turn_id, str) or not turn_id.strip() or len(turn_id) > 256:
            raise RequestError.invalid_params({"reason": "turnId must be a nonempty string"})
        runtime = await self._get_runtime(session_id)
        try:
            async with runtime.turn() as session:
                # Preserve attached and replayed images; the provider decides image support.
                media_inputs = session.agent.llm.media_inputs
                if "image" not in media_inputs:
                    media_inputs = (*media_inputs, "image")
                try:
                    parsed = parse_prompt(prompt, media_inputs=media_inputs)
                except ValueError as exc:
                    raise RequestError.invalid_params({"reason": str(exc)}) from exc
                session.agent.llm.media_inputs = media_inputs
                strategy = session.dispatcher._strategy
                assert isinstance(strategy, CodingReplyStrategy)
                backend = strategy.config.execution_backend
                async with session.foreground.prompt(turn_id, received_at, backend) as turn:
                    response = await self._run_prompt(session, parsed, turn.progress, turn_id)
                    if response.stop_reason == "end_turn":
                        turn.complete()
            # The bridge has now flushed the reply to the client.
            if response.stop_reason == "end_turn" and self._warm_provider_cache is not None:
                warm_cache = self._warm_provider_cache
                self._warm_provider_cache = None
                asyncio.get_running_loop().call_soon(warm_cache)
            return response
        except InvalidTurnIdError as exc:
            raise RequestError.invalid_params({"reason": str(exc)}) from exc
        except SessionBusyError:
            raise RequestError.invalid_request(
                {"sessionId": session_id, "reason": "A prompt is already running"}
            ) from None
        except SessionRuntimeClosedError:
            # The session was closed between _get_runtime and the turn claim.
            # It is gone as far as the client is concerned, so say so rather
            # than letting this escape as an opaque internal error.
            raise RequestError.resource_not_found(session_id) from None

    async def _run_prompt(
        self, session: _ACPSession, parsed: ParsedPrompt, progress: PromptProgress, turn_id: str
    ) -> PromptResponse:
        text = parsed.text
        if session.agent._project_memory is not None:
            session.agent._project_memory.refresh()
        session.handle.record_user_message(text, turn_id=turn_id)
        if parsed.context is not None:
            session.agent.event_manager.add(parsed.context)
        try:
            if not await self._wait_for_prompt_bootstrap(session):
                progress.stop("cancelled")
                session.agent.message("Stopped at your request.")
                return PromptResponse(stop_reason="cancelled")
            if not session.commands_sent_on_prompt:
                session.bridge.publish(_available_commands_update(session.commands.commands()))
                session.commands_sent_on_prompt = True
            info = session.handle.info
            if info.turn_count == 1 and not info.title and not info.title_is_user_set:
                title_text = parsed.user_text if parsed.user_text.strip() else text
                title = " ".join(title_text.split())[:80]
                session.handle.set_title(title)
                session.bridge.publish(
                    SessionInfoUpdate(session_update="session_info_update", title=title)
                )
            # Text skills consume a user task, so attachments stay in the
            # Task context already recorded above. Never parse their rendered
            # manifest as command text or opt Python commands into attachments.
            slash = self._slash_invocation(session.commands, parsed.user_text)
            if parsed.has_attachments and slash is not None:
                command = session.commands.get(slash[0])
                if command is None or command.skill_name is None:
                    slash = None
            if slash is None:
                skill_results = session.commands.skill_mentions(parsed.user_text)
                if skill_results:
                    result = await session.dispatcher.submit(text, skill_results=skill_results)
                else:
                    result = await session.dispatcher.submit(text)
            else:
                name, raw_args = slash
                try:
                    submission = await session.dispatcher.invoke_slash(
                        session.commands, name, raw_args
                    )
                except CoercionError as exc:
                    message = f"/{name}: {exc.message}"
                    if exc.hint:
                        message += f"\n\nUsage: `/{name} {exc.hint}`"
                    progress.stop("command_error")
                    session.agent.message(message)
                    return PromptResponse(stop_reason="end_turn")
                except GenerationError, SandboxError, TaskBudgetError:
                    # Preserve generation limits and sandbox failures for the outer mapping.
                    raise
                except Exception as exc:
                    # Workspace/installed command failures still need a durable
                    # reply to the already-recorded user message.
                    logger.warning(
                        "Slash command /%s failed in session %s",
                        name,
                        session.bridge.session_id,
                        exc_info=True,
                    )
                    progress.stop("command_error")
                    session.agent.message(f"/{name} failed: {exc}")
                    return PromptResponse(stop_reason="end_turn")
                if submission is None:
                    result = None
                else:
                    slash_result, result = submission
                    if not slash_result.output_to_agent:
                        message = str(slash_result)
                        if message:
                            session.agent.message(message)
                        return PromptResponse(stop_reason="end_turn")
        except CoercionError as exc:
            progress.stop("command_error")
            session.agent.message(f"Skill selection: {exc.message}")
            return PromptResponse(stop_reason="end_turn")
        except TaskBudgetError as exc:
            message = str(exc)
            await session.agent.queue_manager.shutdown()
            await session.bridge.fail_open_tools(message, title="Task budget stopped")
            progress.stop("task_budget")
            session.agent.message(message)
            return PromptResponse(stop_reason="end_turn")
        except GenerationError as exc:
            # An interrupted strategy may have announced a tool without an output.
            await session.bridge.fail_open_tools("Did not finish.", title="Unfinished")
            message = str(exc)
            if message == OUTPUT_TOKENS_EXHAUSTED_MESSAGE:
                progress.stop("max_tokens")
                return PromptResponse(stop_reason="max_tokens")
            if message.startswith(MAX_ITERATIONS_MESSAGE.partition("{")[0]) and (
                "max_iterations=" in message or "max_retries=" in message
            ):
                progress.stop("max_turn_requests")
                return PromptResponse(stop_reason="max_turn_requests")
            raise RequestError(-32603, message, {"details": message}) from exc
        except SandboxError as exc:
            message = str(exc)
            await session.bridge.fail_open_tools(message, title="Sandbox failed")
            raise RequestError(-32603, message, {"details": message}) from exc
        finally:
            progress.mark("dispatch_end")
        if result is None:
            await session.foreground.wait_cancelled()
            # Keep the cancellation in durable history, but do not count this
            # host-authored note as the model's first answer.
            progress.stop("cancelled")
            session.agent.message("Stopped at your request.")
            return PromptResponse(stop_reason="cancelled")
        return PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        del kwargs
        runtime = await self._get_runtime(session_id)
        await runtime.value.foreground.cancel()

    def _make_model(self, model: str) -> UnifiedLLM:
        if self._model_factory is not None:
            return self._model_factory(model)
        from aster.unifiedllm import get_llm_client

        return get_llm_client(model)

    async def _new_llm(self, root: Path, *, prepare: bool) -> tuple[UnifiedLLM, str | None, bool]:
        if (prepare_model := self._prepare_model) is not None:
            if self._model_preparation is None:

                async def prepare_provider_cache() -> None:
                    self._warm_provider_cache = await prepare_model()

                self._model_preparation = asyncio.create_task(prepare_provider_cache())
            # Cancelling one session must not cancel another's shared preparation.
            await asyncio.shield(self._model_preparation)
        # The picker must initialize successfully before saving a selection.
        # All session factories validate settings on this loop, then build the
        # transport at refresh time so concurrent imports never block the loop.
        defer_model = prepare and self._pending_model is None
        with _defer_http.set(True):
            model = self._workspace_models.get(root)
            if model is not None and self._pending_model is None:
                return self._make_model(model), model, defer_model
            return self._llm_factory(), self._startup_model, defer_model

    def _remember_model(self, root: Path, model: str) -> None:
        if self._save_model:
            from aster_cli._tui_model import save_tui_model

            try:
                save_tui_model(root, model)
            except OSError:
                raise ValueError(
                    "Could not save the default model. Check permissions for Aster's settings directory."
                ) from None
        # New and loaded sessions in this workspace follow the last confirmed
        # choice. Other workspaces retain their own startup selection.
        self._workspace_models[root] = model

    def _remember_prepared_model(self, root: Path, model: str | None) -> None:
        if model is not None and self._pending_model == model:
            try:
                self._remember_model(root, model)
            except ValueError as exc:
                raise RequestError.invalid_params({"reason": str(exc)}) from exc
            self._pending_model = None

    async def _wait_for_prompt_bootstrap(self, session: _ACPSession) -> bool:
        cancelled = asyncio.create_task(session.foreground.wait_cancelled())
        bootstrap = asyncio.create_task(session.bootstrap_ready.wait())
        try:
            done, _ = await asyncio.wait(
                (bootstrap, cancelled), return_when=asyncio.FIRST_COMPLETED
            )
            if cancelled in done:
                return False
            for startup, reason in (
                (session.model_startup_task, "Preparing model"),
                (session.mcp_startup_task, "Connecting to MCP servers"),
            ):
                if startup is None:
                    continue
                if not startup.done():
                    session.bridge.set_wait_reason(reason)
                    await asyncio.wait((startup, cancelled), return_when=asyncio.FIRST_COMPLETED)
                if cancelled.done() or startup.cancelled():
                    return False
                startup.result()
                if session.model_startup_error:
                    raise GenerationError(session.model_startup_error)
            return True
        finally:
            session.bridge.set_wait_reason("")
            for task in (bootstrap, cancelled):
                if not task.done():
                    task.cancel()
            await asyncio.gather(bootstrap, cancelled, return_exceptions=True)

    async def _finish_model_startup(self, session: _ACPSession) -> None:
        # Session replay and the first HUD snapshot must use local settings.
        await session.bootstrap_ready.wait()
        # A reachable viewer installs a LiteLLM journal callback. Share the
        # probe across sessions and finish installing it before dispatch.
        if self._tracing_startup is None:
            self._tracing_startup = asyncio.create_task(asyncio.to_thread(_try_auto_enable_tracing))
        try:
            await asyncio.shield(self._tracing_startup)
        except Exception as exc:
            logger.warning("Automatic tracing unavailable (%s)", type(exc).__name__)
        try:
            llm = session.agent.llm
            previous_window = llm.context_window
            with phase("session_model_metadata"):
                await llm.refresh_model_info()
                apply_model_limits(session.agent)
            if llm.context_window != previous_window:
                self._require_controls(session).publish()
                session.bridge.refresh_usage()
        except Exception as exc:
            # SDK errors may include credentials or private endpoint URLs.
            logger.warning("Model initialization failed (%s)", type(exc).__name__)
            session.model_startup_error = (
                "Model initialization failed. Check the model settings or select another model."
            )
            session.bridge.publish_best_effort(_startup_diagnostic(session.model_startup_error))

    def _start_mcp_startup(self, session: _ACPSession) -> None:
        if session.mcp is None or session.mcp.is_closed or session.mcp_startup_task is not None:
            return
        task = asyncio.create_task(self._finish_mcp_startup(session), name="aster-acp-mcp-startup")
        session.mcp_startup_task = task
        session.notification_tasks.add(task)

        def _finished(done: asyncio.Task[None]) -> None:
            session.notification_tasks.discard(done)
            if done.cancelled():
                return
            if (error := done.exception()) is not None:
                logger.warning(
                    "MCP startup task failed for session %s",
                    session.bridge.session_id,
                    exc_info=(type(error), error, error.__traceback__),
                )

        task.add_done_callback(_finished)

    async def _finish_mcp_startup(self, session: _ACPSession) -> None:
        mcp = session.mcp
        if mcp is None:
            return
        try:
            with phase("session_mcp"):
                await mcp.start()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "MCP startup failed for session %s",
                session.bridge.session_id,
                exc_info=True,
            )
            warnings = mcp.startup_warnings() or (
                "MCP servers could not be initialized; see the agent log.",
            )
        else:
            warnings = mcp.startup_warnings()
        session.startup_warnings += warnings
        if warnings:
            details = "\n".join(f"- {warning}" for warning in warnings)
            session.bridge.publish_best_effort(
                _startup_diagnostic(
                    "Aster started without one or more MCP servers. The session is still "
                    f"usable.\n\n{details}"
                )
            )

    async def _create_runtime(
        self,
        handle: SessionHandle,
        root: Path,
        mcp_servers: list[Any] | None,
        *,
        llm: UnifiedLLM,
        model: str | None,
        defer_model: bool,
        available: bool = True,
    ) -> SessionRuntime[_ACPSession]:
        if self._client is None:
            await llm.aclose()
            raise RequestError.internal_error({"reason": "ACP client is not connected"})
        agent: CodingAgent | None = None
        mcp: SessionMCP | None = None
        bridge: ACPEventBridge | None = None
        commands: CodingSlashCommandRegistry | None = None
        value: _ACPSession | None = None
        try:
            if not defer_model:
                with phase("session_model_metadata"):
                    await llm.refresh_model_info()
            with phase("session_agent"), _defer_auto_tracing.set(defer_model):
                # Retain the owner so failed skill discovery can be closed asynchronously.
                agent = CodingAgent.__new__(CodingAgent)
                agent.__init__(
                    llm=llm,
                    cwd=root,
                    storage=handle.storage,
                    # Same anchoring as the session store above: one ACP process
                    # serves many workspaces, so project-local paths follow the
                    # session's workspace rather than the process.
                    libs_dir=root / ".aster" / "libs",
                    skills_dirs=load_coding_skills_dirs(root),
                )
                # Forks start at the selected pre-message state; ordinary loads
                # use their last completed state, never a pre-last-turn checkpoint.
                handle.restore_current_snapshot(agent)
                agent.bind_action_journal(handle.actions)
                # Saved conversations can come from another workspace or host.
                agent.refresh_host_context()
                memory = ProjectMemory(agent, root, session_ref=handle.id)
            mcp = SessionMCP(agent, root, mcp_servers)
            sandbox_config = self._sandbox_config or SandboxConfig()
            coding_strategy = CodingReplyStrategy(
                config=CodeActConfig(
                    cell_timeout=1800.0,
                    execution_backend="sandbox" if self._sandbox else "inprocess",
                    sandbox=sandbox_config.model_copy(update={"workspace": str(root)}),
                )
            )
            dispatcher = InteractiveSessionDispatcher(
                agent, strategy=coding_strategy, trace_session_id=handle.id if defer_model else None
            )
            bridge = ACPEventBridge(
                agent,
                self._client,
                handle.id,
                stream_messages=self._stream_messages,
                structured_progress=self._structured_progress,
            )
            mcp.on_change = bridge.refresh_usage
            # Every client gets execution approval. It uses the standard ACP
            # permission request, so it does not depend on an ASTER capability.
            controls = RuntimeControls(
                agent,
                self._client,
                handle.id,
                publish=bridge.publish_best_effort,
                execution_backend="sandbox" if self._sandbox else "native",
                change_execution_backend=dispatcher.set_execution_backend,
                model=model,
                model_factory=self._make_model,
                remember_model=lambda selected: self._remember_model(root, selected),
                waiting=bridge.set_wait_reason,
                sandbox_roots=[
                    (rule.path, rule.access == "read_write") for rule in sandbox_config.allow
                ],
            )
            agent._execution_control = controls
            dispatcher.on_result = bridge.observe_result
            commands = CodingSlashCommandRegistry(agent)
            value = _ACPSession(
                handle,
                agent,
                dispatcher,
                bridge,
                commands,
                store_lock=self._store_lock(handle.path.parent),
                mcp=mcp,
                controls=controls,
                startup_warnings=(memory.message,)
                if memory.state in {"blocked", "unavailable"}
                else (),
                trust_notice=workspace_trust.restricted_notice(root),
                unsubscribe_activity=record_activity(agent.event_manager, handle),
            )
            commands.set_on_change(
                lambda available: bridge.publish(_available_commands_update(available)),
            )
            try:
                runtime = await self._sessions.add(
                    handle.id,
                    value,
                    available=available,
                    before_close=lambda session: session.prepare_close(),
                )
                if defer_model:
                    value.model_startup_task = asyncio.create_task(
                        self._finish_model_startup(value), name="aster-acp-model-startup"
                    )
                return runtime
            except ValueError:
                raise RequestError.invalid_request(
                    {"sessionId": handle.id, "reason": "Session is already loaded"}
                ) from None
        except BaseException as exc:
            if value is not None:
                await value.close()
            elif agent is not None and hasattr(agent, "skills"):
                if mcp is not None:
                    await mcp.close()
                if bridge is not None:
                    await bridge.close()
                if commands is not None:
                    commands.close()
                await agent.close()
            else:
                await llm.aclose()
            if isinstance(exc, SkillPackageConflictError):
                raise RequestError.invalid_request({"reason": str(exc)}) from exc
            raise

    async def _get_runtime(self, session_id: str) -> SessionRuntime[_ACPSession]:
        try:
            return await self._sessions.get(session_id)
        except KeyError:
            raise RequestError.resource_not_found(session_id) from None

    def _defer_bootstrap_updates(self, session: _ACPSession) -> None:
        """Publish initial state after the client has registered the new session."""

        async def _publish() -> None:
            try:
                await asyncio.sleep(0)
                session.bridge.publish_best_effort(
                    _available_commands_update(session.commands.commands())
                )
                if session.controls is not None:
                    session.controls.publish()
                session.bridge.refresh_tasks()
                session.bridge.refresh_usage()
                self._start_mcp_startup(session)
                session.bootstrap_ready.set()
                if session.trust_notice:
                    session.bridge.publish_best_effort(_startup_diagnostic(session.trust_notice))
                if session.handle.actions.pending():
                    session.bridge.publish_best_effort(
                        _startup_diagnostic(
                            "Actions from an interrupted session need review before execution "
                            "can continue. Use /recovery to inspect them."
                        )
                    )
                if session.startup_warnings:
                    session.bridge.publish_best_effort(
                        _startup_diagnostic("\n".join(session.startup_warnings))
                    )
                await session.bridge.flush()
            finally:
                session.bootstrap_ready.set()

        task = asyncio.create_task(_publish(), name="aster-acp-bootstrap")
        session.notification_tasks.add(task)

        def _finished(done: asyncio.Task[None]) -> None:
            session.notification_tasks.discard(done)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(_finished)

    async def _replay_session(self, handle: SessionHandle) -> None:
        if self._client is None:
            return
        updates = await asyncio.to_thread(lambda: transcript_updates(handle.transcript()))
        if title := handle.info.title:
            await self._client.session_update(
                handle.id, SessionInfoUpdate(session_update="session_info_update", title=title)
            )
        for update in updates:
            await self._client.session_update(handle.id, update)

    def _store_lock(self, directory: Path) -> asyncio.Lock:
        return self._store_locks.setdefault(directory, asyncio.Lock())

    @staticmethod
    def _validate_workspace(cwd: str, additional_directories: list[str] | None) -> Path:
        if additional_directories:
            raise RequestError.invalid_params(
                {"reason": "Additional directories are not supported"}
            )
        root = Path(cwd).expanduser()
        if not root.is_absolute() or not root.is_dir():
            raise RequestError.invalid_params(
                {"cwd": cwd, "reason": "cwd must be an existing absolute directory"}
            )
        return root.resolve()

    @staticmethod
    def _store(root: Path) -> SessionStore:
        if workspace_trust.is_trusted(root):
            return SessionStore(root / ".aster" / "sessions")
        # Loading a session evaluates its saved context expressions, so session
        # files shipped in an untrusted folder are never opened. Conversations
        # held there are kept in the user directory instead.
        folder = hashlib.sha256(os.path.normcase(str(root)).encode()).hexdigest()[:16]
        return SessionStore(get_user_dir("untrusted-sessions", folder))

    @staticmethod
    def _prompt_text(prompt: list[Any]) -> str:
        parts: list[str] = []
        for block in prompt:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                parts.append(block.text)
            elif block_type == "resource_link":
                parts.append(f"Resource {block.name}: {block.uri}")
            else:
                raise RequestError.invalid_params(
                    {"reason": f"Unsupported prompt content type: {block_type!r}"}
                )
        text = "\n\n".join(parts)
        if not text.strip():
            raise RequestError.invalid_params({"reason": "Prompt text must not be empty"})
        return text

    @staticmethod
    def _slash_invocation(
        commands: CodingSlashCommandRegistry,
        text: str,
    ) -> tuple[str, str] | None:
        match = re.fullmatch(r"/(\S+)(?:\s(.*))?", text.lstrip(), flags=re.DOTALL)
        if match is None:
            return None
        name = match.group(1).casefold()
        command = commands.get(name)
        if command is None:
            return None
        raw_args = match.group(2) or ""
        # Preserve the literal task supplied to a text skill. Keep existing
        # Python command parsing unchanged, including trailing-space trimming.
        return name, raw_args if command.skill_name is not None else raw_args.strip()

    async def close(self) -> None:
        try:
            await self._sessions.close()
        finally:
            for preparation in (self._model_preparation, self._tracing_startup):
                if preparation is not None:
                    preparation.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await preparation


async def serve(
    llm_factory: Callable[[], UnifiedLLM],
    *,
    model_factory: Callable[[str], UnifiedLLM] | None = None,
    model: str | None = None,
    sandbox: bool = False,
    save_model: bool = True,
    prepare_model: Callable[[], Awaitable[Callable[[], None] | None]] | None = None,
) -> None:
    reader, writer = await protocol_streams()
    with diagnostic_stdout():
        adapter = CodingACPAdapter(
            llm_factory,
            model_factory=model_factory,
            model=model,
            sandbox=sandbox,
            save_model=save_model,
            prepare_model=prepare_model,
        )
        try:
            # Bind protocol streams before redirecting ordinary Python output.
            # Provider initialization, model calls and cleanup can all print.
            # session/close is unstable in the router and must match the
            # capability advertised by initialize(). session/list is stable.
            await run_agent(
                cast(Agent, adapter),
                input_stream=writer,
                output_stream=reader,
                use_unstable_protocol=True,
            )
        finally:
            with suppress(Exception):
                await adapter.close()


def _startup_diagnostic(text: str):
    # Mark diagnostics separately from turn output while retaining standard ACP message rendering.
    update = update_agent_message(text_block(text))
    update.field_meta = {"aster": {"startupDiagnostic": True}}
    return update


def _available_commands_update(commands: tuple[CodingSlashCommand, ...]):
    available: list[AvailableCommand] = []
    for command in commands:
        metadata: dict[str, Any] = {}
        if command.completions:
            metadata["completions"] = list(command.completions)
        if command.skill_name is not None:
            metadata["kind"] = "skill"
            if command.aliases:
                metadata["aliases"] = list(command.aliases)
        input_spec = (
            AvailableCommandInput(
                UnstructuredCommandInput(hint=command.argument_hint),
            )
            if command.argument_hint
            else None
        )
        available.append(
            AvailableCommand(
                name=command.name,
                description=command.description,
                input=input_spec,
                field_meta={"aster": metadata} if metadata else None,
            )
        )
    return update_available_commands(available)
