# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the ACP server surface."""

import asyncio
import json
import os
import sqlite3
import sys
import threading
from contextlib import closing, suppress
from pathlib import Path
from typing import Literal
from unittest.mock import ANY, AsyncMock, Mock, call, patch

import pytest
from acp import PROTOCOL_VERSION, RequestError, resource_link_block, text_block
from acp.schema import (
    AcpMcpServer,
    AgentMessageChunk,
    AvailableCommandsUpdate,
    ContentToolCallContent,
    CurrentModeUpdate,
    EmbeddedResourceContentBlock,
    EnvVariable,
    HttpHeader,
    HttpMcpServer,
    ImageContentBlock,
    McpServerStdio,
    RequestPermissionResponse,
    SessionInfoUpdate,
    SseMcpServer,
    TextContentBlock,
    TextResourceContents,
    ToolCallProgress,
    UsageUpdate,
    UserMessageChunk,
)
from aster_acp.cli import command
from aster_acp.server import CodingACPAdapter
from aster_cli.commands import discover_commands
from aster_cli.sessions import SessionStore
from click.testing import CliRunner

from aster import Context
from aster.context_blocks.events import ToolCallEvent
from aster.errors import GenerationError
from aster.interactive import Done, Waiting
from aster.runtime.sandbox.errors import SandboxError, SandboxUnavailable, WorkerDiedError
from aster.skill import Skill, slash_command
from aster.slash_dispatch import SlashCommandResult
from aster.strategies.codeact import MAX_ITERATIONS_MESSAGE, OUTPUT_TOKENS_EXHAUSTED_MESSAGE
from aster.unifiedllm import (
    AdmissionControl,
    AdmissionControlConfig,
    AssistantText,
    FakeLLMClient,
    LLMResponse,
    ToolCall,
)


@pytest.fixture(autouse=True)
def isolated_user_config(tmp_path_factory, monkeypatch):
    """Keep every session out of the developer's real user configuration.

    CodingACPAdapter builds each session with load_coding_skills_dirs(root),
    which reads the user layer and conventional roots such as ~/.agents/skills.
    Without this, a developer who has any of those loads extra skills into these
    sessions, and assertions about advertised commands fail on a working machine
    while passing on a clean CI runner.
    """
    home = tmp_path_factory.mktemp("isolated-home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("ASTER_USER_DIR", str(home / "user-config"))
    monkeypatch.delenv("ASTER_SETTINGS", raising=False)
    (home / "user-config").mkdir(parents=True, exist_ok=True)
    return home


# JSON-RPC code for resource_not_found; asserting it distinguishes a typed
# protocol error from the generic -32603 internal_error.
_RESOURCE_NOT_FOUND = -32002


@pytest.fixture(autouse=True)
async def close_every_adapter(monkeypatch):
    """Guarantee teardown for every adapter a test builds.

    Each test closes its adapter as the last statement, so a failing assertion
    leaks the pump task, bootstrap task, agent, MCP tools and SQLite handle onto
    the shared event loop for the rest of the module — which has been observed
    turning one failure into unrelated intermittent failures later. Closing is
    idempotent, so tests keep their explicit close and this only covers the
    paths that do not reach it.
    """
    built: list[CodingACPAdapter] = []
    original = CodingACPAdapter.__init__

    def tracking_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(CodingACPAdapter, "__init__", tracking_init)
    yield built

    for adapter in built:
        with suppress(Exception):
            await adapter.close()


def _completed_llm() -> FakeLLMClient:
    return FakeLLMClient.with_tool_call(
        "return_result",
        {"result": {"message": "ACP response", "explanation": "request complete"}},
    )


@pytest.fixture
def image_input():
    return ImageContentBlock(
        type="image",
        data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l1QAAAAASUVORK5CYII=",
        mime_type="image/png",
    )


class _RecordingClient:
    def __init__(self) -> None:
        self.updates: list[object] = []

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        return RequestPermissionResponse.model_validate(
            {"outcome": {"outcome": "selected", "optionId": "allow_once"}}
        )

    async def session_update(self, session_id: str, update: object, **kwargs) -> None:
        self.updates.append(update)


class _RegistrationAwareClient:
    """Model clients that discard updates for sessions they do not know yet."""

    def __init__(self) -> None:
        self.registered: set[str] = set()
        self.accepted: list[tuple[str, object]] = []
        self.dropped: list[tuple[str, object]] = []

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        return RequestPermissionResponse.model_validate(
            {"outcome": {"outcome": "selected", "optionId": "allow_once"}}
        )

    async def session_update(self, session_id: str, update: object, **kwargs) -> None:
        target = self.accepted if session_id in self.registered else self.dropped
        target.append((session_id, update))


class _RejectFirstCommandsClient(_RecordingClient):
    def __init__(self) -> None:
        super().__init__()
        self.rejections = 0

    async def session_update(self, session_id: str, update: object, **kwargs) -> None:
        if isinstance(update, AvailableCommandsUpdate) and self.rejections == 0:
            self.rejections += 1
            raise RuntimeError("session is not registered yet")
        await super().session_update(session_id, update, **kwargs)


async def _session(adapter: CodingACPAdapter, session_id: str):
    return (await adapter._sessions.get(session_id)).value


async def test_context_inspection_reads_actual_content_while_a_foreground_turn_is_claimed(
    tmp_path: Path,
) -> None:
    llm = _completed_llm()
    client = _RecordingClient()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    initialized = await adapter.initialize(PROTOCOL_VERSION)
    assert initialized.field_meta is not None
    assert initialized.field_meta["aster"]["contextInspection"] is True
    created = await adapter.new_session(str(tmp_path))
    runtime = await adapter._sessions.get(created.session_id)
    runtime.value.agent.context["system_prompt"] = Context("VIEW_SYSTEM\n第二行", prefix=True)
    await adapter.prompt(created.session_id, [text_block("VIEW_QUESTION 中文")])
    updates = [update for update in client.updates if isinstance(update, UsageUpdate)]
    latest = updates[-1]
    assert latest.field_meta is not None
    metadata = latest.field_meta["aster"]["context"]
    params = {"sessionId": created.session_id, "requestId": metadata["requestId"]}
    calls = llm.call_count

    async with runtime.turn():
        system = await asyncio.wait_for(
            adapter.ext_method(
                "aster/session/context",
                {**params, "category": "system_prompt", "key": "system_prompt"},
            ),
            1,
        )
        assert system["sections"][0]["text"] == (
            "<system_prompt>\nVIEW_SYSTEM\n第二行\n</system_prompt>"
        )
        messages = await adapter.ext_method(
            "aster/session/context", {**params, "category": "messages"}
        )
        assert any("VIEW_QUESTION 中文" in section["text"] for section in messages["sections"])
        output = await adapter.ext_method("aster/session/context", {**params, "category": "output"})
        assert output["source"] == "model_response"
        assert any("ACP response" in section["text"] for section in output["sections"])
        with pytest.raises(RequestError) as stale:
            await adapter.ext_method(
                "aster/session/context",
                {**params, "category": "system_prompt", "requestId": "old-request"},
            )
        assert stale.value.code == -32602
        assert stale.value.data is not None
        assert "no longer available" in stale.value.data["reason"]

    assert llm.call_count == calls == 1
    assert "VIEW_SYSTEM" not in str(metadata)
    await adapter.close()


@pytest.mark.parametrize("sandbox", [False, True])
@pytest.mark.parametrize("params", [{}, {"sessionId": None}, {"sessionId": "not-created"}])
async def test_removed_performance_extension_does_not_access_sessions(monkeypatch, sandbox, params):
    llm_factory = Mock(side_effect=AssertionError("Unsupported methods must not create a model"))
    adapter = CodingACPAdapter(llm_factory, sandbox=sandbox)
    get_runtime = AsyncMock(
        side_effect=AssertionError("Unsupported methods must not access sessions")
    )
    monkeypatch.setattr(adapter, "_get_runtime", get_runtime)

    with pytest.raises(RequestError) as error:
        await adapter.ext_method("aster/performance", params)

    assert error.value.code == -32601
    assert await adapter._sessions.ids() == ()
    llm_factory.assert_not_called()
    get_runtime.assert_not_called()
    await adapter.close()


def test_acp_command_is_discovered_as_cli_plugin():
    assert dict(discover_commands())["acp"] is command


def test_acp_command_passes_the_nvidia_key_for_nvidia_models():
    runner = CliRunner()
    with (
        patch("aster.secrets.load_secrets_into_env"),
        patch("aster.unifiedllm.get_llm_client") as get_llm_client,
        patch("aster_acp.server.serve") as serve,
        patch("aster_acp.cli.asyncio.run"),
    ):
        result = runner.invoke(
            command,
            ["--model", "nvidia_nim/nvidia/nemotron-3-super-120b-a12b"],
            env={"NVIDIA_API_KEY": "nvapi-test"},
        )
        assert result.exit_code == 0
        llm_factory = serve.call_args.args[0]
        llm_factory()
        get_llm_client.assert_called_once_with(
            "nvidia_nim/nvidia/nemotron-3-super-120b-a12b",
            client_type=None,
            api_key="nvapi-test",
        )


def test_acp_command_leaves_the_key_alone_for_other_providers():
    runner = CliRunner()
    with (
        patch("aster.secrets.load_secrets_into_env"),
        patch("aster.unifiedllm.get_llm_client") as get_llm_client,
        patch("aster_acp.server.serve") as serve,
        patch("aster_acp.cli.asyncio.run"),
    ):
        result = runner.invoke(
            command,
            ["--model", "openai/gpt-4o-mini"],
            env={"NVIDIA_API_KEY": "nvapi-test"},
        )
        assert result.exit_code == 0
        serve.call_args.args[0]()
        get_llm_client.assert_called_once_with("openai/gpt-4o-mini", client_type=None)


class _MCPTools:
    __nosnapshot__ = True

    async def lookup(self, query: str) -> str:
        """Look up a value in the test MCP server."""
        return query


def _write_external_workflow_skill(workspace, skills_root) -> None:
    package = skills_root / "workflow_skill"
    package.mkdir(parents=True)
    (package / "pyproject.toml").write_text(
        '[project]\nname = "workflow-skill"\n\n'
        '[project.entry-points."aster.skills"]\n'
        '"nvzurich.workflow" = "workflow_skill:WorkflowSkill"\n'
    )
    (package / "__init__.py").write_text(
        "from aster.skill import Skill, slash_command\n\n"
        "class WorkflowSkill(Skill):\n"
        "    @slash_command('diagnose', argument_hint='<mode>')\n"
        "    def diagnose(self, args: str) -> str:\n"
        '        """Diagnose the workspace."""\n'
        "        return f'Diagnose using {args} mode.'\n\n"
        "    @slash_command('skill-status', output_to_agent=False)\n"
        "    def status(self, args: str) -> str:\n"
        '        """Show workflow status."""\n'
        "        return f'status:{args}'\n"
    )
    config_dir = workspace / ".aster"
    config_dir.mkdir()
    (config_dir / "settings.yaml").write_text(
        f"tui:\n  additional_skills_dirs:\n    - {skills_root}\n"
    )


def _write_workspace_text_skill(
    workspace: Path,
    instructions: str,
    *,
    name: str = "triage",
    skill_id: str | None = None,
    metadata: str = "",
) -> Path:
    directory = workspace / ".agents" / "skills" / (skill_id or name)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "SKILL.md"
    path.write_text(
        f"---\nname: {name}\ndescription: Triage the supplied task\n{metadata}---\n" + instructions,
        encoding="utf-8",
    )
    return path


def _write_standalone_command_skill(workspace, command: str, value: str) -> None:
    skills_root = workspace / "external-skills"
    skills_root.mkdir()
    (skills_root / f"{command}.py").write_text(
        "from aster.skill import Skill, slash_command\n\n"
        f"class {command.title()}Skill(Skill):\n"
        f"    @slash_command('{command}', output_to_agent=False)\n"
        "    def run(self, args: str) -> str:\n"
        f"        return '{value}:' + args\n"
    )
    config_dir = workspace / ".aster"
    config_dir.mkdir()
    (config_dir / "settings.yaml").write_text(
        f"coding:\n  additional_skills_dirs:\n    - {skills_root}\n"
    )


def _write_packaged_command_skill(workspace, value: str) -> None:
    skills_root = workspace / "external-skills"
    checkout = skills_root / "workflow-checkout"
    package = checkout / "src" / "shared_workflow"
    package.mkdir(parents=True)
    (checkout / "pyproject.toml").write_text(
        '[project]\nname = "workflow-distribution"\n\n'
        '[project.entry-points."aster.skills"]\n'
        '"test.workflow" = "shared_workflow:WorkflowSkill"\n'
    )
    (package / "helper.py").write_text(f"VALUE = {value!r}\n")
    (package / "__init__.py").write_text(
        "from aster.skill import Skill, slash_command\n\n"
        "class WorkflowSkill(Skill):\n"
        "    @slash_command('workflow', output_to_agent=False)\n"
        "    def run(self, args: str) -> str:\n"
        "        from shared_workflow.helper import VALUE\n"
        "        return VALUE + ':' + args\n"
    )
    config_dir = workspace / ".aster"
    config_dir.mkdir()
    (config_dir / "settings.yaml").write_text(
        f"coding:\n  additional_skills_dirs:\n    - {skills_root}\n"
    )


async def test_adapter_completes_one_session_prompt(tmp_path):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    initialized = await adapter.initialize(PROTOCOL_VERSION)
    session = await adapter.new_session(str(tmp_path))
    response = await adapter.prompt(session.session_id, [text_block("do the work")])

    assert initialized.protocol_version == PROTOCOL_VERSION
    assert initialized.agent_info is not None
    assert initialized.agent_info.name == "aster-acp"
    assert initialized.agent_capabilities is not None
    assert initialized.agent_capabilities.load_session is True
    capabilities = initialized.agent_capabilities.session_capabilities
    assert capabilities is not None
    assert capabilities.list is not None
    assert capabilities.close is not None
    assert response.stop_reason == "end_turn"
    assert any(
        isinstance(update, AgentMessageChunk) and update.content.text == "ACP response"
        for update in client.updates
    )
    await adapter.close()


@pytest.mark.parametrize("media_inputs", [(), ("audio",), ("image",)])
@pytest.mark.parametrize("with_text", [False, True])
@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "admission"])
async def test_adapter_sends_images_without_media_configuration(
    tmp_path, image_input, media_inputs, with_text, wrapped
):
    llm = _completed_llm()
    llm.media_inputs = media_inputs
    client = (
        AdmissionControl(llm, AdmissionControlConfig(max_in_flight=1, concurrency_group="images"))
        if wrapped
        else llm
    )
    adapter = CodingACPAdapter(lambda: client)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    session = await adapter.new_session(str(tmp_path))
    prompt = [image_input]
    if with_text:
        prompt.insert(0, text_block("Describe this image."))

    response = await adapter.prompt(session.session_id, prompt)

    assert response.stop_reason == "end_turn"
    assert len(llm.calls) == 1
    image_parts = [
        block
        for message in llm.calls[0].messages
        for block in message.get("content", [])
        if (isinstance(block, dict) or hasattr(block, "get")) and block.get("type") == "image_url"
    ]
    assert len(image_parts) == 1
    assert image_parts[0]["image_url"]["url"] == "data:image/png;base64," + image_input.data
    assert set(llm.media_inputs) == set(media_inputs) | {"image"}
    if with_text:
        assert any(
            "Describe this image." in str(message.get("content"))
            for message in llm.calls[0].messages
        )
    await adapter.close()


@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "admission"])
async def test_adapter_preserves_images_on_text_followup_after_model_change(
    tmp_path, image_input, restore, wrapped
):
    original = _completed_llm()
    original.media_inputs = ()
    models = []

    def make_model(name):
        llm = _completed_llm()
        llm.model = name
        llm.media_inputs = ()
        models.append(llm)
        return (
            AdmissionControl(
                llm, AdmissionControlConfig(max_in_flight=1, concurrency_group="images")
            )
            if wrapped
            else llm
        )

    client = (
        AdmissionControl(
            original, AdmissionControlConfig(max_in_flight=1, concurrency_group="images")
        )
        if wrapped
        else original
    )
    adapter = CodingACPAdapter(lambda: client, model_factory=make_model)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    await adapter.prompt(created.session_id, [image_input])
    session = await _session(adapter, created.session_id)
    assert session.controls is not None
    session.controls._model_names = lambda: ["beta"]
    await adapter.ext_method(
        "aster/session/configure", {"sessionId": created.session_id, "model": "beta"}
    )
    if restore:
        await adapter.close_session(created.session_id)
        await adapter.load_session(str(tmp_path), created.session_id)

    selected = models[-1]
    assert selected.media_inputs == ()
    response = await adapter.prompt(created.session_id, [text_block("What is in that image?")])

    assert response.stop_reason == "end_turn"
    assert len(selected.calls) == 1
    assert any(
        block.get("type") == "image_url"
        and block["image_url"]["url"] == "data:image/png;base64," + image_input.data
        for message in selected.calls[0].messages
        for block in message.get("content") or []
        if isinstance(block, dict) or hasattr(block, "get")
    )
    await adapter.close()


@pytest.mark.parametrize("close_method", ["session", "adapter"])
async def test_prepared_session_is_hidden_and_unused_storage_is_cleaned_up(tmp_path, close_method):
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path), aster={"prepare": True})
    session = await _session(adapter, created.session_id)
    path = session.handle.path
    assert path.exists()
    assert session.handle.info.provisional is True
    assert (await adapter.list_sessions(str(tmp_path))).sessions == []
    if close_method == "session":
        await adapter.close_session(created.session_id)
    else:
        await adapter.close()
    assert not path.exists()


@pytest.mark.parametrize("cancel_listing", [False, True])
async def test_prepared_session_close_waits_for_session_discovery(
    tmp_path, monkeypatch, cancel_listing
):
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path), aster={"prepare": True})
    session = await _session(adapter, created.session_id)
    await asyncio.wait_for(session.bootstrap_ready.wait(), 5)
    path = session.handle.path
    loop = asyncio.get_running_loop()
    scan_open = asyncio.Event()
    release_scan = threading.Event()
    dispatcher_closed = asyncio.Event()
    list_sessions = SessionStore.list
    close_dispatcher = session.dispatcher.close

    def list_with_open_reader(store, *, limit):
        with closing(sqlite3.connect(path)):
            loop.call_soon_threadsafe(scan_open.set)
            assert release_scan.wait(10)
            return list_sessions(store, limit=limit)

    async def close_and_signal():
        await close_dispatcher()
        dispatcher_closed.set()

    monkeypatch.setattr(SessionStore, "list", list_with_open_reader)
    monkeypatch.setattr(session.dispatcher, "close", close_and_signal)
    listing = asyncio.create_task(adapter.list_sessions(str(tmp_path)))
    closing_session = None
    try:
        await asyncio.wait_for(scan_open.wait(), 5)
        if cancel_listing:
            listing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(listing, 5)
        closing_session = asyncio.create_task(adapter.close_session(created.session_id))
        await asyncio.wait_for(dispatcher_closed.wait(), 5)
        assert path.exists()
    finally:
        release_scan.set()
        tasks = [listing, closing_session] if closing_session is not None else [listing]
        await asyncio.gather(*tasks, return_exceptions=True)

    closing_session.result()
    if not cancel_listing:
        assert listing.result().sessions == []
    assert not path.exists()


@pytest.mark.parametrize("failed", [False, True])
async def test_prepared_session_first_prompt_is_durable_even_when_generation_fails(
    tmp_path, failed
):
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path), aster={"prepare": True})
    session = await _session(adapter, created.session_id)
    if failed:
        with patch.object(session.dispatcher, "submit", side_effect=RuntimeError("model failed")):
            with pytest.raises(RuntimeError, match="model failed"):
                await adapter.prompt(created.session_id, [text_block("keep my request")])
    else:
        await adapter.prompt(created.session_id, [text_block("keep my request")])
    await adapter.close_session(created.session_id)
    listed = await adapter.list_sessions(str(tmp_path))
    assert [item.session_id for item in listed.sessions] == [created.session_id]
    assert session.handle.path.exists()


@pytest.mark.parametrize("metadata", [None, {}, {"prepare": False}, {"prepare": "true"}])
async def test_non_prepared_sessions_keep_existing_empty_history_behavior(tmp_path, metadata):
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path), aster=metadata)
    await adapter.close_session(created.session_id)
    listed = await adapter.list_sessions(str(tmp_path))
    assert [item.session_id for item in listed.sessions] == [created.session_id]


async def test_adapter_ends_user_wait_and_accepts_the_next_prompt(tmp_path):
    """Waiting for the person must release the ACP turn so they can reply."""
    client = _RecordingClient()
    adapter = CodingACPAdapter(lambda: FakeLLMClient(strict_exhaustion=True))
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await adapter._sessions.get(created.session_id)
    session = runtime.value
    first_prompt = "Pause after this step"
    next_prompt = "Continue"
    waiting_message = "Ready for the next step."
    final_message = "The next step is complete."
    observed: list[dict[str, list[object]]] = []

    async def handle(notification, *, _strategy):
        observed.append(notification)
        if len(observed) == 1:
            session.agent.message(waiting_message)
            return Waiting(
                message=waiting_message,
                explanation="waiting for the person's next message",
                on=["user_messages"],
            )
        return Done(message=final_message, explanation="continued")

    with patch.object(session.agent, "handle", side_effect=handle):
        first = await asyncio.wait_for(
            adapter.prompt(created.session_id, [text_block(first_prompt)]), timeout=5
        )

        assert first.stop_reason == "end_turn"
        assert runtime.busy is False
        assert session.dispatcher.active is False
        assert observed == [{"user_messages": [first_prompt]}]
        assert [
            update.content.text
            for update in client.updates
            if isinstance(update, AgentMessageChunk)
        ] == [waiting_message]

        second = await asyncio.wait_for(
            adapter.prompt(created.session_id, [text_block(next_prompt)]), timeout=5
        )

    assert second.stop_reason == "end_turn"
    assert runtime.busy is False
    assert session.dispatcher.active is False
    assert observed == [
        {"user_messages": [first_prompt]},
        {"user_messages": [next_prompt]},
    ]
    assert [
        update.content.text for update in client.updates if isinstance(update, AgentMessageChunk)
    ] == [waiting_message, final_message]

    await adapter.close_session(created.session_id)
    client.updates.clear()
    await adapter.load_session(str(tmp_path), created.session_id)

    assert [
        update.content.text for update in client.updates if isinstance(update, AgentMessageChunk)
    ] == [f"{waiting_message}\n", f"{final_message}\n"]
    assert [
        update.content.text for update in client.updates if isinstance(update, UserMessageChunk)
    ] == [f"{first_prompt}\n", f"{next_prompt}\n"]
    await adapter.close()


async def test_adapter_loads_workspace_skills_and_advertises_commands(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    skills_root = tmp_path / "aster-skills"
    user_config = tmp_path / "user-config"
    workspace.mkdir()
    user_config.mkdir()
    _write_external_workflow_skill(workspace, skills_root)
    monkeypatch.setenv("ASTER_USER_DIR", str(user_config))
    monkeypatch.delenv("ASTER_SETTINGS", raising=False)
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    session = await adapter.new_session(str(workspace))
    runtime = await _session(adapter, session.session_id)
    await asyncio.sleep(0)
    await runtime.bridge.flush()

    assert "nvzurich.workflow" in runtime.agent.skills.loaded()
    advertised = [
        update for update in client.updates if isinstance(update, AvailableCommandsUpdate)
    ]
    assert len(advertised) == 1
    assert [command.name for command in advertised[0].available_commands] == [
        "diagnose",
        "memory",
        "recovery",
        "skill-status",
    ]
    diagnose = advertised[0].available_commands[0]
    assert diagnose.description == "Diagnose the workspace."
    assert diagnose.input is not None
    assert diagnose.input.root.hint == "<mode>"
    await adapter.close()


async def test_rejected_bootstrap_commands_do_not_poison_first_prompt(tmp_path):
    client = _RejectFirstCommandsClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    created = await adapter.new_session(str(tmp_path))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    response = await adapter.prompt(created.session_id, [text_block("continue")])

    assert client.rejections == 1
    assert response.stop_reason == "end_turn"
    assert any(isinstance(update, AvailableCommandsUpdate) for update in client.updates)
    assert any(
        isinstance(update, AgentMessageChunk) and update.content.text == "ACP response"
        for update in client.updates
    )
    await adapter.close()


async def test_adapter_dispatches_agent_facing_skill_command(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    skills_root = tmp_path / "aster-skills"
    user_config = tmp_path / "user-config"
    workspace.mkdir()
    user_config.mkdir()
    _write_external_workflow_skill(workspace, skills_root)
    monkeypatch.setenv("ASTER_USER_DIR", str(user_config))
    monkeypatch.delenv("ASTER_SETTINGS", raising=False)
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(workspace))
    runtime = await _session(adapter, created.session_id)
    notifications: list[dict[str, list[object]]] = []

    async def handle(notification, *, _strategy):
        notifications.append(notification)
        return Done(explanation="done")

    with patch.object(runtime.agent, "handle", side_effect=handle):
        response = await adapter.prompt(
            created.session_id,
            [text_block("/diagnose deep")],
        )

    slash_result = notifications[0]["slash_commands"][0]
    assert isinstance(slash_result, SlashCommandResult)
    assert slash_result.command == "diagnose"
    assert slash_result.args == "deep"
    assert slash_result.text == "Diagnose using deep mode."
    assert response.stop_reason == "end_turn"
    assert runtime.handle.turns()[0].content == "/diagnose deep"
    await adapter.close()


async def test_adapter_sends_complete_text_skill_and_raw_arguments_to_model(tmp_path):
    instructions = (
        "TEXT_SKILL_BEGIN: Follow the selected skill.\n"
        + "Collect evidence before answering. " * 80
        + "\nTEXT_SKILL_MIDDLE: Preserve this instruction in the live result.\n"
        + "Check the requested result. " * 80
        + "\nTEXT_SKILL_END: Report the evidence."
    )
    skill_path = _write_workspace_text_skill(tmp_path, instructions)
    task_args = '  Inspect "quoted input"\n  keep {literal} and trailing spaces  '
    prompt = f"/cmd.triage {task_args}"
    llm = _completed_llm()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)

    with patch.object(runtime.agent, "handle", wraps=runtime.agent.handle) as handle:
        response = await adapter.prompt(created.session_id, [text_block(prompt)])

    notification = handle.call_args.args[0]
    result = notification["slash_commands"][0]
    assert isinstance(result, SlashCommandResult)
    assert result.command == "cmd.triage"
    assert result.args == task_args
    assert result.output_to_agent is True
    assert result.value["skill"] == "cmd.triage"
    assert result.value["arguments"] == task_args
    assert result.value["source_dir"] == str(skill_path.parent)
    assert instructions in result.value["instructions"]
    assert response.stop_reason == "end_turn"
    assert len(llm.calls) == 1
    model_input = str(llm.calls[0].messages)
    assert "TEXT_SKILL_BEGIN" in model_input
    assert "TEXT_SKILL_END" in model_input
    assert "quoted input" in model_input
    assert "keep {literal} and trailing spaces" in model_input
    assert runtime.handle.turns()[0].content == prompt
    await adapter.close()


@pytest.mark.parametrize(
    ("prompt", "detail"),
    [("/cmd.nonexistent", "nonexistent"), ("/cmd.nonexistent task", "nonexistent")],
)
async def test_missing_text_skill_is_reported_without_model_call(tmp_path, prompt, detail):
    llm = _completed_llm()
    client = _RecordingClient()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)

    response = await adapter.prompt(created.session_id, [text_block(prompt)])
    await runtime.bridge.flush()

    assert response.stop_reason == "end_turn"
    assert not llm.calls
    messages = "\n".join(
        update.content.text for update in client.updates if isinstance(update, AgentMessageChunk)
    )
    assert "/cmd.nonexistent" in messages
    assert detail in messages.lower()
    assert runtime.handle.turns()[0].content == prompt
    assert runtime.agent.queue_manager.get_channel("slash_commands").drain() == []
    await adapter.close()


@pytest.mark.parametrize("attachment_kind", ["text", "image"])
@pytest.mark.parametrize("invocation", ["slash", "mention"])
async def test_text_skill_uses_user_text_and_keeps_attachment_context(
    tmp_path, image_input, attachment_kind, invocation
):
    instructions = "TEXT_SKILL_ATTACHMENT: Inspect the supplied reference."
    _write_workspace_text_skill(tmp_path, instructions)
    attachment = (
        image_input
        if attachment_kind == "image"
        else EmbeddedResourceContentBlock(
            type="resource",
            resource=TextResourceContents(
                uri="file:///workspace/evidence.txt",
                mime_type="text/plain",
                text="TEXT_ATTACHMENT_EVIDENCE: the complete file snapshot.",
            ),
        )
    )
    task_args = "Review the attached evidence."
    prompt = f"/triage {task_args}" if invocation == "slash" else f"Use $triage. {task_args}"
    expected_args = task_args if invocation == "slash" else prompt
    llm = _completed_llm()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)

    with patch.object(runtime.agent, "handle", wraps=runtime.agent.handle) as handle:
        response = await adapter.prompt(created.session_id, [text_block(prompt), attachment])

    result = handle.call_args.args[0]["slash_commands"][0]
    assert isinstance(result, SlashCommandResult)
    assert result.args == expected_args
    assert result.value["arguments"] == expected_args
    assert response.stop_reason == "end_turn"
    assert len(llm.calls) == 1
    model_input = str(llm.calls[0].messages)
    assert instructions in model_input
    assert task_args in model_input
    if attachment_kind == "image":
        assert "data:image/png;base64," + image_input.data in model_input
        assert "[Image]" in runtime.handle.turns()[0].content
    else:
        assert "TEXT_ATTACHMENT_EVIDENCE" in model_input
        assert "[File] evidence.txt" in runtime.handle.turns()[0].content
    assert prompt in runtime.handle.turns()[0].content
    await adapter.close()


async def test_text_skill_attachment_route_keeps_python_commands_as_ordinary_prompts(
    tmp_path, image_input
):
    class PythonSkill(Skill):
        @slash_command("python-work")
        def run(self, args: str) -> str:
            raise AssertionError("An attachment must not invoke an ordinary Python slash command.")

    llm = _completed_llm()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)
    runtime.agent.skills.register("test.python", PythonSkill())

    with patch.object(runtime.agent, "handle", wraps=runtime.agent.handle) as handle:
        response = await adapter.prompt(
            created.session_id, [text_block("/python-work review image"), image_input]
        )

    notification = handle.call_args.args[0]
    assert set(notification) == {"user_messages"}
    assert "/python-work review image" in notification["user_messages"][0]
    assert response.stop_reason == "end_turn"
    assert len(llm.calls) == 1
    assert "data:image/png;base64," + image_input.data in str(llm.calls[0].messages)
    await adapter.close()


@pytest.mark.parametrize("slash", [False, True])
async def test_multiple_skill_mentions_share_one_model_turn(tmp_path, slash):
    _write_workspace_text_skill(tmp_path, "TRIAGE_BODY: Inspect evidence.")
    _write_workspace_text_skill(tmp_path, "REPORT_BODY: Summarize evidence.", name="report")
    task = "Use $triage and $report, then $cmd.triage. Keep C:\\Work\\a.py literal.  "
    prompt = f"/triage {task}" if slash else task
    llm = _completed_llm()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)

    with patch.object(runtime.agent, "handle", wraps=runtime.agent.handle) as handle:
        response = await adapter.prompt(created.session_id, [text_block(prompt)])

    handle.assert_awaited_once()
    notification = handle.call_args.args[0]
    assert [item.value["skill"] for item in notification["slash_commands"]] == [
        "cmd.triage",
        "cmd.report",
    ]
    assert all(item.value["arguments"] == task for item in notification["slash_commands"])
    if slash:
        assert "user_messages" not in notification
    else:
        assert notification["user_messages"] == [prompt]
    assert len(llm.calls) == 1
    assert response.stop_reason == "end_turn"
    assert runtime.handle.turns()[0].content == prompt
    await adapter.close()


async def test_invalid_later_mention_does_not_submit_a_partial_task(tmp_path):
    _write_workspace_text_skill(tmp_path, "VALID_SKILL_BODY_MARKER")
    _write_workspace_text_skill(
        tmp_path,
        "HIDDEN_SKILL_BODY_MARKER",
        name="internal",
        metadata="user-invocable: false\n",
    )
    llm = _completed_llm()
    client = _RecordingClient()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)

    response = await adapter.prompt(created.session_id, [text_block("Use $triage and $internal")])
    await runtime.bridge.flush()

    assert response.stop_reason == "end_turn"
    assert not llm.calls
    for channel in ("user_messages", "slash_commands"):
        assert runtime.agent.queue_manager.get_channel(channel).drain() == []
    assert any(
        isinstance(update, AgentMessageChunk) and "internal" in update.content.text
        for update in client.updates
    )
    with patch.object(runtime.agent, "handle", wraps=runtime.agent.handle) as handle:
        await adapter.prompt(created.session_id, [text_block("Hello")])
    assert set(handle.call_args.args[0]) == {"user_messages"}
    assert "VALID_SKILL_BODY_MARKER" not in str(llm.calls[0].messages)
    assert "HIDDEN_SKILL_BODY_MARKER" not in str(llm.calls[0].messages)
    await adapter.close()


async def test_implicit_skill_catalog_and_full_read_reach_the_model_progressively(tmp_path):
    body = "AUTOMATIC_SKILL_BODY_MARKER: Collect diagnostic evidence before fixing."
    _write_workspace_text_skill(tmp_path, body)
    _write_workspace_text_skill(
        tmp_path,
        "EXPLICIT_ONLY_BODY_MARKER",
        name="manual",
        metadata="disable-model-invocation: true\n",
    )
    llm = FakeLLMClient(
        [
            LLMResponse(
                raw_response=None,
                parts=(
                    AssistantText(text=""),
                    ToolCall(
                        id="read-skill",
                        name="execute_python",
                        arguments=json.dumps(
                            {
                                "code": "instructions = self.skills.read_text_skill('cmd.triage')\nprint(instructions)"
                            }
                        ),
                    ),
                ),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                raw_response=None,
                parts=(
                    AssistantText(text=""),
                    ToolCall(
                        id="done",
                        name="return_result",
                        arguments=json.dumps(
                            {
                                "result": {
                                    "message": "Evidence reviewed.",
                                    "explanation": "Review complete",
                                }
                            }
                        ),
                    ),
                ),
                finish_reason="tool_calls",
            ),
        ],
        strict_exhaustion=True,
    )
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)

    response = await adapter.prompt(
        created.session_id, [text_block("Investigate the reported failure.")]
    )

    assert response.stop_reason == "end_turn"
    assert len(llm.calls) == 2
    initial_context = str(llm.calls[0].messages)
    assert "Triage the supplied task" in initial_context
    assert "read_text_skill" in initial_context
    assert body not in initial_context
    assert body in str(llm.calls[1].messages)
    assert "EXPLICIT_ONLY_BODY_MARKER" not in str(llm.calls[1].messages)
    assert "cmd.triage" not in runtime.agent.skills.activated()
    await adapter.close()


async def test_cancelled_mentions_clear_both_task_and_skill_queues(tmp_path):
    _write_workspace_text_skill(tmp_path, "MENTION_CANCEL_BODY")
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)
    started = asyncio.Event()

    async def blocked(notification, *, _strategy):
        assert set(notification) == {"user_messages", "slash_commands"}
        started.set()
        await asyncio.Event().wait()

    with patch.object(runtime.agent, "handle", side_effect=blocked):
        pending = asyncio.create_task(
            adapter.prompt(created.session_id, [text_block("Use $triage now")])
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        await adapter.cancel(created.session_id)
        response = await asyncio.wait_for(pending, timeout=5)

    assert response.stop_reason == "cancelled"
    for channel in ("user_messages", "slash_commands"):
        assert runtime.agent.queue_manager.get_channel(channel).drain() == []
    with patch.object(runtime.agent, "handle", wraps=runtime.agent.handle) as handle:
        await adapter.prompt(created.session_id, [text_block("Hello again")])
    assert set(handle.call_args.args[0]) == {"user_messages"}
    await adapter.close()


async def test_cancelled_text_skill_does_not_leak_into_next_invocation(tmp_path):
    _write_workspace_text_skill(tmp_path, "TEXT_SKILL_CANCEL: Follow this task.")
    llm = _completed_llm()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)
    started = asyncio.Event()

    async def blocking_handle(notification, *, _strategy):
        result = notification["slash_commands"][0]
        assert result.value["arguments"] == "cancelled_task_marker"
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    with patch.object(runtime.agent, "handle", side_effect=blocking_handle):
        pending = asyncio.create_task(
            adapter.prompt(created.session_id, [text_block("/triage cancelled_task_marker")])
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        await adapter.cancel(created.session_id)
        cancelled = await asyncio.wait_for(pending, timeout=1)

    assert cancelled.stop_reason == "cancelled"
    assert runtime.agent.queue_manager.get_channel("slash_commands").drain() == []

    with patch.object(runtime.agent, "handle", wraps=runtime.agent.handle) as handle:
        response = await adapter.prompt(
            created.session_id, [text_block("/triage fresh_task_marker")]
        )

    notification = handle.call_args.args[0]
    assert set(notification) == {"slash_commands"}
    assert len(notification["slash_commands"]) == 1
    result = notification["slash_commands"][0]
    assert result.args == "fresh_task_marker"
    assert result.value["arguments"] == "fresh_task_marker"
    assert "cancelled_task_marker" not in str(result)
    assert response.stop_reason == "end_turn"
    assert len(llm.calls) == 1
    await adapter.close()


async def test_load_session_rebuilds_text_skill_commands_from_workspace(tmp_path):
    _write_workspace_text_skill(tmp_path, "TEXT_SKILL_BEFORE_CLOSE: Original instructions.")
    create_adapter = CodingACPAdapter(_completed_llm)
    create_adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await create_adapter.new_session(str(tmp_path))
    first = await create_adapter.prompt(
        created.session_id, [text_block("/cmd.triage before_close")]
    )
    assert first.stop_reason == "end_turn"
    await create_adapter.close()

    instructions = "TEXT_SKILL_AFTER_LOAD: Read the current workspace instructions."
    _write_workspace_text_skill(tmp_path, instructions)
    llm = _completed_llm()
    client = _RecordingClient()
    load_adapter = CodingACPAdapter(lambda: llm)
    load_adapter.on_connect(client)  # type: ignore[arg-type]
    await load_adapter.load_session(str(tmp_path), created.session_id)
    runtime = await _session(load_adapter, created.session_id)

    with patch.object(runtime.agent, "handle", wraps=runtime.agent.handle) as handle:
        response = await load_adapter.prompt(created.session_id, [text_block("/triage after_load")])
    await runtime.bridge.flush()

    result = handle.call_args.args[0]["slash_commands"][0]
    assert result.value["skill"] == "cmd.triage"
    assert result.value["arguments"] == "after_load"
    assert instructions in result.value["instructions"]
    assert "TEXT_SKILL_BEFORE_CLOSE" not in result.value["instructions"]
    assert response.stop_reason == "end_turn"
    assert len(llm.calls) == 1
    assert instructions in str(llm.calls[0].messages)
    assert any(
        command.name == "triage"
        for update in client.updates
        if isinstance(update, AvailableCommandsUpdate)
        for command in update.available_commands
    )
    await load_adapter.close()


async def test_adapter_renders_user_only_skill_command_without_llm_turn(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    skills_root = tmp_path / "aster-skills"
    user_config = tmp_path / "user-config"
    workspace.mkdir()
    user_config.mkdir()
    _write_external_workflow_skill(workspace, skills_root)
    monkeypatch.setenv("ASTER_USER_DIR", str(user_config))
    monkeypatch.delenv("ASTER_SETTINGS", raising=False)
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(workspace))
    runtime = await _session(adapter, created.session_id)

    with patch.object(runtime.agent, "handle", AsyncMock()) as handle:
        response = await adapter.prompt(
            created.session_id,
            [text_block("/skill-status ready")],
        )

    handle.assert_not_awaited()
    assert response.stop_reason == "end_turn"
    assert any(
        isinstance(update, AgentMessageChunk) and update.content.text == "status:ready"
        for update in client.updates
    )
    await adapter.close()


async def test_adapter_renders_typed_command_error_without_llm_turn(tmp_path):
    class TypedSkill(Skill):
        @slash_command("typed", argument_hint="<fast|deep>")
        def typed(self, mode: Literal["fast", "deep"]) -> str:
            """Run a typed workflow."""
            return mode

    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)
    runtime.agent.skills.register("test.typed", TypedSkill())

    with patch.object(runtime.agent, "handle", AsyncMock()) as handle:
        response = await adapter.prompt(
            created.session_id,
            [text_block("/typed invalid")],
        )

    handle.assert_not_awaited()
    assert response.stop_reason == "end_turn"
    message = next(
        update.content.text
        for update in client.updates
        if isinstance(update, AgentMessageChunk) and update.content.text.startswith("/typed:")
    )
    assert "cannot convert 'invalid'" in message
    assert "Usage: `/typed <fast|deep>`" in message
    await adapter.close()


async def test_unknown_slash_command_is_forwarded_as_an_ordinary_prompt(tmp_path):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)
    result = Done(explanation="done")

    with patch.object(
        runtime.dispatcher,
        "submit",
        AsyncMock(return_value=result),
    ) as submit:
        response = await adapter.prompt(
            created.session_id,
            [text_block("/not-advertised keep this")],
        )

    submit.assert_awaited_once_with("/not-advertised keep this")
    assert response.stop_reason == "end_turn"
    await adapter.close()


@pytest.mark.parametrize("prepared", [False, True])
async def test_initial_commands_are_deferred_until_new_session_returns(tmp_path, prepared):
    _write_workspace_text_skill(tmp_path, "Advertise this skill before the first request.")
    llm = _completed_llm()
    client = _RegistrationAwareClient()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    created = await adapter.new_session(str(tmp_path), aster={"prepare": prepared})
    client.registered.add(created.session_id)
    await asyncio.sleep(0)
    runtime = await _session(adapter, created.session_id)
    await runtime.bridge.flush()

    assert client.dropped == []
    assert len(client.accepted) == 3
    initial_commands = client.accepted[0][1]
    assert isinstance(initial_commands, AvailableCommandsUpdate)
    assert [command.name for command in initial_commands.available_commands] == [
        "memory",
        "recovery",
        "triage",
    ]
    triage = next(
        command for command in initial_commands.available_commands if command.name == "triage"
    )
    assert triage.field_meta == {"aster": {"kind": "skill", "aliases": ["cmd.triage"]}}
    assert not llm.calls
    assert isinstance(client.accepted[1][1], CurrentModeUpdate)
    initial_usage = client.accepted[2][1]
    assert isinstance(initial_usage, UsageUpdate)
    assert initial_usage.field_meta is not None
    assert initial_usage.field_meta["aster"]["hud"]["calls"] == 0
    assert initial_usage.field_meta["aster"]["usagePending"] is True
    await adapter.close()


async def test_first_prompt_resends_commands_if_initial_update_was_dropped(tmp_path):
    client = _RegistrationAwareClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    created = await adapter.new_session(str(tmp_path))
    await asyncio.sleep(0)
    runtime = await _session(adapter, created.session_id)
    await runtime.bridge.flush()
    assert len(client.dropped) == 3
    assert {type(update) for _, update in client.dropped} == {
        AvailableCommandsUpdate,
        CurrentModeUpdate,
        UsageUpdate,
    }

    client.registered.add(created.session_id)
    response = await adapter.prompt(created.session_id, [text_block("hello")])

    assert response.stop_reason == "end_turn"
    assert any(isinstance(update, AvailableCommandsUpdate) for _, update in client.accepted)
    await adapter.close()


async def test_load_session_advertises_commands_to_registered_session(tmp_path):
    _write_workspace_text_skill(tmp_path, "Advertise this skill immediately after loading.")
    create_client = _RecordingClient()
    create_adapter = CodingACPAdapter(_completed_llm)
    create_adapter.on_connect(create_client)  # type: ignore[arg-type]
    created = await create_adapter.new_session(str(tmp_path))
    await create_adapter.close()

    llm = _completed_llm()
    load_client = _RegistrationAwareClient()
    load_adapter = CodingACPAdapter(lambda: llm)
    load_adapter.on_connect(load_client)  # type: ignore[arg-type]
    await load_adapter.load_session(str(tmp_path), created.session_id)
    load_client.registered.add(created.session_id)
    await asyncio.sleep(0)
    runtime = await _session(load_adapter, created.session_id)
    await runtime.bridge.flush()

    assert load_client.dropped == []
    advertised = [
        update for _, update in load_client.accepted if isinstance(update, AvailableCommandsUpdate)
    ]
    assert len(advertised) == 1
    assert [command.name for command in advertised[0].available_commands] == [
        "memory",
        "recovery",
        "triage",
    ]
    triage = next(
        command for command in advertised[0].available_commands if command.name == "triage"
    )
    assert triage.field_meta == {"aster": {"kind": "skill", "aliases": ["cmd.triage"]}}
    assert not llm.calls
    await load_adapter.close()


async def test_cancel_interrupts_async_slash_command_and_session_remains_usable(tmp_path):
    class BlockingSkill(Skill):
        def __init__(self) -> None:
            self.started = threading.Event()
            self.cancelled = threading.Event()

        @slash_command("block", output_to_agent=False)
        async def block(self, args: str) -> str:
            """Block until the command is cancelled."""
            del args
            self.started.set()
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled.set()
            return "unreachable"

    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)
    skill = BlockingSkill()
    runtime.agent.skills.register("test.blocking", skill)

    prompt_task = asyncio.create_task(
        adapter.prompt(created.session_id, [text_block("/block now")])
    )
    assert await asyncio.to_thread(skill.started.wait, 1)
    await adapter.cancel(created.session_id)
    cancelled = await asyncio.wait_for(prompt_task, timeout=1)

    assert cancelled.stop_reason == "cancelled"
    assert await asyncio.to_thread(skill.cancelled.wait, 1)
    resumed = await asyncio.wait_for(
        adapter.prompt(created.session_id, [text_block("continue")]),
        timeout=2,
    )
    assert resumed.stop_reason == "end_turn"
    await adapter.close()


async def test_cancel_clears_agent_facing_slash_result_and_session_remains_usable(
    tmp_path,
):
    class AgentFacingSkill(Skill):
        @slash_command("agent-work")
        def run(self, args: str) -> str:
            """Send work to the agent."""
            return f"work:{args}"

    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)
    runtime.agent.skills.register("test.agent-facing", AgentFacingSkill())
    started = asyncio.Event()

    async def blocking_handle(notification, *, _strategy):
        slash = notification["slash_commands"][0]
        assert isinstance(slash, SlashCommandResult)
        assert slash.text == "work:first"
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    with patch.object(runtime.agent, "handle", side_effect=blocking_handle):
        prompt_task = asyncio.create_task(
            adapter.prompt(created.session_id, [text_block("/agent-work first")])
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        await adapter.cancel(created.session_id)
        cancelled = await asyncio.wait_for(prompt_task, timeout=1)

    assert cancelled.stop_reason == "cancelled"
    assert runtime.agent.queue_manager.get_channel("slash_commands").drain() == []

    observed: list[dict[str, list[object]]] = []

    async def resumed_handle(notification, *, _strategy):
        observed.append(notification)
        return Done(explanation="done")

    with patch.object(runtime.agent, "handle", side_effect=resumed_handle):
        resumed = await adapter.prompt(created.session_id, [text_block("continue")])

    assert resumed.stop_reason == "end_turn"
    assert observed == [{"user_messages": ["continue"]}]
    await adapter.close()


async def test_adapter_republishes_commands_after_skill_activation(tmp_path):
    class LaterSkill(Skill):
        @slash_command("later")
        def later(self) -> str:
            """Run the later workflow."""
            return "later"

    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, created.session_id)
    await runtime.bridge.flush()

    runtime.agent.skills.register("test.later", LaterSkill())
    runtime.agent.skills.activate(["test.later"])
    await runtime.bridge.flush()

    advertised = [
        update for update in client.updates if isinstance(update, AvailableCommandsUpdate)
    ]
    assert len(advertised) == 2
    assert [command.name for command in advertised[-1].available_commands] == [
        "later",
        "memory",
        "recovery",
    ]
    await adapter.close()


async def test_adapter_replaces_advertised_commands_after_skill_reload(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    skills_root = tmp_path / "aster-skills"
    user_config = tmp_path / "user-config"
    workspace.mkdir()
    user_config.mkdir()
    _write_external_workflow_skill(workspace, skills_root)
    monkeypatch.setenv("ASTER_USER_DIR", str(user_config))
    monkeypatch.delenv("ASTER_SETTINGS", raising=False)
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(workspace))
    runtime = await _session(adapter, created.session_id)
    await asyncio.sleep(0)
    await runtime.bridge.flush()
    client.updates.clear()

    module = skills_root / "workflow_skill" / "__init__.py"
    module.write_text(
        "from aster.skill import Skill, slash_command\n\n"
        "class WorkflowSkill(Skill):\n"
        "    @slash_command('repair', argument_hint='<mode>')\n"
        "    def repair(self, args: str) -> str:\n"
        '        """Repair the workspace."""\n'
        "        return f'Repair using {args} mode (reloaded).'\n"
    )
    stat = module.stat()
    os.utime(module, (stat.st_atime + 2, stat.st_mtime + 2))

    result = await runtime.agent.skills.reload("nvzurich.workflow")
    await runtime.bridge.flush()

    assert result == "Reloaded nvzurich.workflow (self.workflow)"
    advertised = [
        update for update in client.updates if isinstance(update, AvailableCommandsUpdate)
    ]
    assert len(advertised) == 1
    assert [command.name for command in advertised[0].available_commands] == [
        "memory",
        "recovery",
        "repair",
    ]
    invoked = await runtime.commands.invoke("repair", "deep")
    assert invoked.text == "Repair using deep mode (reloaded)."
    await adapter.close()


async def test_failed_skill_reload_keeps_previous_command_and_advertisement(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    skills_root = tmp_path / "aster-skills"
    user_config = tmp_path / "user-config"
    workspace.mkdir()
    user_config.mkdir()
    _write_external_workflow_skill(workspace, skills_root)
    monkeypatch.setenv("ASTER_USER_DIR", str(user_config))
    monkeypatch.delenv("ASTER_SETTINGS", raising=False)
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(workspace))
    runtime = await _session(adapter, created.session_id)
    await asyncio.sleep(0)
    await runtime.bridge.flush()
    client.updates.clear()

    module = skills_root / "workflow_skill" / "__init__.py"
    module.write_text("this is not valid Python !!!\n")
    stat = module.stat()
    os.utime(module, (stat.st_atime + 2, stat.st_mtime + 2))

    result = await runtime.agent.skills.reload("nvzurich.workflow")
    await runtime.bridge.flush()

    assert result.startswith("Reload failed for nvzurich.workflow:")
    assert not any(isinstance(update, AvailableCommandsUpdate) for update in client.updates)
    assert [command.name for command in runtime.commands.commands()] == [
        "diagnose",
        "memory",
        "recovery",
        "skill-status",
    ]
    invoked = await runtime.commands.invoke("diagnose", "deep")
    assert invoked.text == "Diagnose using deep mode."
    await adapter.close()


async def test_adapter_includes_resource_links_in_prompt(tmp_path):
    llm = _completed_llm()
    client = _RecordingClient()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    session = await adapter.new_session(str(tmp_path))
    await adapter.prompt(
        session.session_id,
        [resource_link_block("README", "file:///workspace/README.md")],
    )

    assert "Resource README: file:///workspace/README.md" in str(llm.last_messages)
    await adapter.close()


async def test_adapter_preserves_prompt_whitespace(tmp_path):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    session = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, session.session_id)
    result = Done(explanation="done")
    submit = AsyncMock(return_value=result)
    with patch.object(runtime.dispatcher, "submit", submit):
        await adapter.prompt(session.session_id, [text_block("  indented\n")])

    submit.assert_awaited_once_with("  indented\n")
    await adapter.close()


async def test_hud_bootstraps_before_mcp_discovery_and_first_prompt_waits(tmp_path):
    client = _RegistrationAwareClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    started = asyncio.Event()
    release = asyncio.Event()

    async def discover(*args, **kwargs):
        started.set()
        await release.wait()
        return _MCPTools()

    server = McpServerStdio(name="lookup", command="lookup-server", args=[], env=[])

    creation: asyncio.Task | None = None

    def register_session(done: asyncio.Task) -> None:
        if not done.cancelled() and done.exception() is None:
            client.registered.add(done.result().session_id)

    try:
        with patch("aster_acp._mcp.MCPManager.create_stdio_server", side_effect=discover):
            creation = asyncio.create_task(adapter.new_session(str(tmp_path), mcp_servers=[server]))
            creation.add_done_callback(register_session)
            created = await asyncio.wait_for(asyncio.shield(creation), timeout=5)
            client.registered.add(created.session_id)
            runtime = await _session(adapter, created.session_id)
            await asyncio.wait_for(started.wait(), timeout=1)
            await runtime.bootstrap_ready.wait()
            await runtime.bridge.flush()

            usage = next(
                (update for _, update in client.accepted if isinstance(update, UsageUpdate)),
                None,
            )
            assert usage is not None, f"accepted={client.accepted!r}, dropped={client.dropped!r}"
            assert usage.field_meta is not None
            initial_hud = usage.field_meta["aster"]["hud"]
            assert initial_hud["environment"]["mcpServers"] == []
            assert initial_hud["calls"] == 0
            assert usage.field_meta["aster"]["usagePending"] is True
            assert not release.is_set()

            prompt = asyncio.create_task(
                adapter.prompt(created.session_id, [text_block("do the work")])
            )
            await asyncio.sleep(0.05)
            assert not prompt.done()
            release.set()
            response = await asyncio.wait_for(prompt, timeout=30)
            assert response.stop_reason == "end_turn"
            usage_updates = [
                update for _, update in client.accepted if isinstance(update, UsageUpdate)
            ]
            assert all(update.field_meta is not None for update in usage_updates)
            startup_usage = next(
                update
                for update in usage_updates
                if update.field_meta is not None
                and update.field_meta["aster"]["hud"]["environment"]["mcpServers"] == ["lookup"]
                and update.field_meta["aster"]["hud"]["calls"] == 0
            )
            assert startup_usage.field_meta is not None
            startup_hud = startup_usage.field_meta["aster"]["hud"]
            assert startup_hud["streamId"] == initial_hud["streamId"]
            assert startup_hud["sequence"] > initial_hud["sequence"]
            assert startup_hud["costSubtotal"] == 0.0
            assert startup_hud["tokens"] == initial_hud["tokens"]
            assert startup_hud["days"] == {}
            assert startup_usage.cost is not None
            assert startup_usage.cost.amount == 0.0
    finally:
        release.set()
        if creation is not None and not creation.done():
            await creation
        await adapter.close()


async def test_bootstrap_keeps_memory_and_recovery_warnings_during_mcp_discovery(tmp_path):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    started = asyncio.Event()
    release = asyncio.Event()
    memory_warning = "Project memory is unavailable; configure an embedding model."
    trust_warning = "Project configuration is skipped until the workspace is trusted."

    def block_memory(memory):
        memory.state = "unavailable"
        memory.message = memory_warning

    async def discover(*args, **kwargs):
        started.set()
        await release.wait()
        raise RuntimeError("lookup is offline")

    server = McpServerStdio(name="lookup", command="lookup-server", args=[], env=[])
    try:
        with (
            patch("aster_acp.server.ProjectMemory.reload", autospec=True, side_effect=block_memory),
            patch("aster_acp._mcp.MCPManager.create_stdio_server", side_effect=discover),
            patch("aster_acp.server.workspace_trust.restricted_notice", return_value=trust_warning),
        ):
            created = await adapter.new_session(str(tmp_path), mcp_servers=[server])
            runtime = await _session(adapter, created.session_id)
            action_id = runtime.handle.actions.begin("shell", "interrupted command", str(tmp_path))
            runtime.handle.actions.finish(action_id, outcome="interrupted", requires_review=True)
            await asyncio.wait_for(started.wait(), timeout=1)
            await runtime.bootstrap_ready.wait()
            await runtime.bridge.flush()

            rendered = "\n".join(
                update.content.text
                for update in client.updates
                if isinstance(update, AgentMessageChunk)
                and isinstance(update.content, TextContentBlock)
            )
            assert memory_warning in rendered
            assert trust_warning in rendered
            assert "Use /recovery to inspect them" in rendered
            assert any(isinstance(update, UsageUpdate) for update in client.updates)
            assert runtime.startup_warnings == (memory_warning,)
            assert not release.is_set()

            release.set()
            assert runtime.mcp_startup_task is not None
            await runtime.mcp_startup_task
            await runtime.bridge.flush()
            assert memory_warning in runtime.startup_warnings
            assert any("lookup" in warning for warning in runtime.startup_warnings)
            messages = [
                update.content.text
                for update in client.updates
                if isinstance(update, AgentMessageChunk)
                and isinstance(update.content, TextContentBlock)
            ]
            assert sum(memory_warning in message for message in messages) == 1
            assert any("lookup" in message for message in messages)
            assert all(
                (update.field_meta or {}).get("aster", {}).get("startupDiagnostic") is True
                for update in client.updates
                if isinstance(update, AgentMessageChunk)
            )
    finally:
        release.set()
        await adapter.close()


async def test_cancel_and_close_while_prompt_waits_for_mcp_startup(tmp_path):
    client = _RegistrationAwareClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    started = asyncio.Event()
    cancelled = asyncio.Event()
    release = asyncio.Event()

    class BlockingMCP:
        def __init__(self, agent, root, mcp_servers):
            self.on_change = None
            self.is_closed = False

        async def start(self):
            started.set()
            try:
                await release.wait()
            finally:
                cancelled.set()

        def startup_warnings(self):
            return ()

        async def close(self):
            self.is_closed = True
            release.set()

    try:
        with patch("aster_acp.server.SessionMCP", BlockingMCP):
            created = await adapter.new_session(str(tmp_path), mcp_servers=[object()])
            client.registered.add(created.session_id)
            runtime = await _session(adapter, created.session_id)
            await runtime.bootstrap_ready.wait()
            assert runtime.mcp_startup_task is not None
            await asyncio.wait_for(started.wait(), timeout=1)
            submit = AsyncMock()
            runtime.dispatcher.submit = submit
            cancelled_prompt = asyncio.create_task(
                adapter.prompt(created.session_id, [text_block("do the work")])
            )
            await asyncio.sleep(0.05)
            assert not cancelled_prompt.done()
            await adapter.cancel(created.session_id)
            cancelled_response = await asyncio.wait_for(cancelled_prompt, timeout=1)
            assert cancelled_response.stop_reason == "cancelled"
            submit.assert_not_awaited()
            assert not cancelled.is_set()

            closing_prompt = asyncio.create_task(
                adapter.prompt(created.session_id, [text_block("do the work")])
            )
            await asyncio.sleep(0.05)
            await adapter.close()
            closing_response = await asyncio.wait_for(closing_prompt, timeout=1)
        assert cancelled.is_set()
        assert closing_response.stop_reason == "cancelled"
        submit.assert_not_awaited()
    finally:
        await adapter.close()


async def test_adapter_connects_baseline_stdio_mcp_servers(tmp_path):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    server = McpServerStdio(
        name="lookup",
        command="lookup-server",
        args=["--stdio"],
        env=[EnvVariable(name="TOKEN", value="test")],
    )

    with patch(
        "aster_acp._mcp.MCPManager.create_stdio_server",
        new=AsyncMock(return_value=_MCPTools()),
    ) as create:
        session = await adapter.new_session(str(tmp_path), mcp_servers=[server])
        runtime = await _session(adapter, session.session_id)
        await runtime.bootstrap_ready.wait()
        assert runtime.mcp_startup_task is not None
        await runtime.mcp_startup_task
        create.assert_awaited_once_with(
            "lookup",
            command="lookup-server",
            args=["--stdio"],
            env={"TOKEN": "test"},
            cwd=str(tmp_path.resolve()),
            call_observer=ANY,
            safe_errors=True,
        )
        assert "mcp.lookup" in runtime.agent.skills.loaded()
        assert "mcp.lookup" in runtime.agent.skills.activated()
    await adapter.close()


async def test_adapter_connects_forwarded_http_and_sse_mcp_servers(tmp_path):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    servers = [
        HttpMcpServer(
            name="remote-http",
            url="https://mcp.example.test/mcp",
            headers=[HttpHeader(name="Authorization", value="Bearer test")],
            type="http",
        ),
        SseMcpServer(
            name="remote-sse",
            url="https://mcp.example.test/sse",
            headers=[],
            type="sse",
        ),
    ]

    with patch(
        "aster_acp._mcp.MCPManager.create_url_server",
        new=AsyncMock(side_effect=[_MCPTools(), _MCPTools()]),
    ) as create:
        session = await adapter.new_session(str(tmp_path), mcp_servers=servers)
        runtime = await _session(adapter, session.session_id)
        await runtime.bootstrap_ready.wait()
        assert runtime.mcp_startup_task is not None
        await runtime.mcp_startup_task
        assert create.await_args_list == [
            call(
                "remote-http",
                "https://mcp.example.test/mcp",
                headers={"Authorization": "Bearer test"},
                transport="streamable-http",
                call_observer=ANY,
                allow_oauth_refresh=False,
                safe_errors=True,
            ),
            call(
                "remote-sse",
                "https://mcp.example.test/sse",
                headers={},
                transport="sse",
                call_observer=ANY,
                allow_oauth_refresh=False,
                safe_errors=True,
            ),
        ]
        assert {"mcp.remote-http", "mcp.remote-sse"}.issubset(runtime.agent.skills.loaded())
        assert {"mcp.remote-http", "mcp.remote-sse"}.issubset(runtime.agent.skills.activated())
    await adapter.close()


async def test_adapter_skips_forwarded_acp_transport_mcp_server(tmp_path):
    client = _RegistrationAwareClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    server = AcpMcpServer(name="proxied", id="server-1", type="acp")

    with (
        patch(
            "aster_acp._mcp.MCPManager.create_stdio_server",
            new=AsyncMock(),
        ) as create_stdio,
        patch(
            "aster_acp._mcp.MCPManager.create_url_server",
            new=AsyncMock(),
        ) as create_url,
    ):
        created = await adapter.new_session(str(tmp_path), mcp_servers=[server])

    create_stdio.assert_not_awaited()
    create_url.assert_not_awaited()
    client.registered.add(created.session_id)
    await asyncio.sleep(0)
    runtime = await _session(adapter, created.session_id)
    await runtime.bootstrap_ready.wait()
    assert runtime.mcp_startup_task is not None
    await runtime.mcp_startup_task
    await runtime.bridge.flush()
    warning = next(
        update.content.text
        for _, update in client.accepted
        if isinstance(update, AgentMessageChunk)
    )
    assert "session is still usable" in warning
    assert "unsupported ACP server type AcpMcpServer" in warning
    await adapter.close()


async def test_adapter_loads_healthy_mcp_when_another_server_fails(tmp_path):
    client = _RegistrationAwareClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    servers = [
        HttpMcpServer(
            name="offline",
            url="https://offline.example.test/mcp",
            headers=[],
            type="http",
        ),
        HttpMcpServer(
            name="healthy",
            url="https://healthy.example.test/mcp",
            headers=[],
            type="http",
        ),
    ]

    with patch(
        "aster_acp._mcp.MCPManager.create_url_server",
        new=AsyncMock(
            side_effect=[
                RuntimeError("Could not connect: ConnectionRefusedError: refused"),
                _MCPTools(),
            ]
        ),
    ):
        created = await adapter.new_session(str(tmp_path), mcp_servers=servers)
        client.registered.add(created.session_id)
        runtime = await _session(adapter, created.session_id)
        await runtime.bootstrap_ready.wait()
        assert runtime.mcp_startup_task is not None
        await runtime.mcp_startup_task
        await runtime.bridge.flush()
        assert "mcp.offline" not in runtime.agent.skills.loaded()
        assert "mcp.healthy" in runtime.agent.skills.loaded()
        warning = next(
            update.content.text
            for _, update in client.accepted
            if isinstance(update, AgentMessageChunk)
        )
        assert "MCP server 'offline' was not loaded" in warning
        assert "ConnectionRefusedError: refused" not in warning
    await adapter.close()


async def test_adapter_allows_independent_session_creation(tmp_path):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    server = McpServerStdio(name="lookup", command="lookup-server", args=[], env=[])
    started = asyncio.Event()
    release = asyncio.Event()

    async def create_mcp(*args, **kwargs):
        started.set()
        await release.wait()
        return _MCPTools()

    with patch("aster_acp._mcp.MCPManager.create_stdio_server", side_effect=create_mcp):
        first_session = asyncio.create_task(
            adapter.new_session(str(tmp_path), mcp_servers=[server])
        )
        await asyncio.wait_for(started.wait(), 1)
        second = await asyncio.wait_for(adapter.new_session(str(tmp_path)), 1)
        release.set()
        first = await first_session

    assert first.session_id != second.session_id
    await adapter.close()


async def test_adapter_routes_distinct_workspace_commands_to_their_sessions(tmp_path, monkeypatch):
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    user_config = tmp_path / "user-config"
    alpha.mkdir()
    beta.mkdir()
    user_config.mkdir()
    _write_standalone_command_skill(alpha, "alpha", "from-alpha")
    _write_standalone_command_skill(beta, "beta", "from-beta")
    monkeypatch.setenv("ASTER_USER_DIR", str(user_config))
    monkeypatch.delenv("ASTER_SETTINGS", raising=False)
    client = _RegistrationAwareClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    alpha_session = await adapter.new_session(str(alpha))
    client.registered.add(alpha_session.session_id)
    beta_session = await adapter.new_session(str(beta))
    client.registered.add(beta_session.session_id)
    await asyncio.sleep(0)
    for session_id in (alpha_session.session_id, beta_session.session_id):
        runtime = await _session(adapter, session_id)
        await runtime.bridge.flush()

    alpha_response = await adapter.prompt(
        alpha_session.session_id,
        [text_block("/alpha one")],
    )
    beta_response = await adapter.prompt(
        beta_session.session_id,
        [text_block("/beta two")],
    )

    assert alpha_response.stop_reason == "end_turn"
    assert beta_response.stop_reason == "end_turn"
    commands_by_session = {
        session_id: [command.name for command in update.available_commands]
        for session_id, update in client.accepted
        if isinstance(update, AvailableCommandsUpdate)
    }
    assert commands_by_session[alpha_session.session_id] == ["alpha", "memory", "recovery"]
    assert commands_by_session[beta_session.session_id] == ["beta", "memory", "recovery"]
    messages = {
        session_id: update.content.text
        for session_id, update in client.accepted
        if isinstance(update, AgentMessageChunk)
    }
    assert messages[alpha_session.session_id] == "from-alpha:one"
    assert messages[beta_session.session_id] == "from-beta:two"
    await adapter.close()


async def test_adapter_rejects_conflicting_packaged_skills_without_contamination(
    tmp_path, monkeypatch
):
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    user_config = tmp_path / "user-config"
    alpha.mkdir()
    beta.mkdir()
    user_config.mkdir()
    _write_packaged_command_skill(alpha, "from-alpha")
    _write_packaged_command_skill(beta, "from-beta")
    monkeypatch.setenv("ASTER_USER_DIR", str(user_config))
    monkeypatch.delenv("ASTER_SETTINGS", raising=False)
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    alpha_session = await adapter.new_session(str(alpha))
    with pytest.raises(RequestError) as error:
        await adapter.new_session(str(beta))
    assert error.value.code == -32600
    assert error.value.data is not None
    assert "Launch a separate ACP server" in error.value.data["reason"]

    alpha_response = await adapter.prompt(
        alpha_session.session_id,
        [text_block("/workflow one")],
    )
    assert alpha_response.stop_reason == "end_turn"
    assert any(
        isinstance(update, AgentMessageChunk) and update.content.text == "from-alpha:one"
        for update in client.updates
    )

    await adapter.close_session(alpha_session.session_id)
    beta_session = await adapter.new_session(str(beta))
    beta_response = await adapter.prompt(
        beta_session.session_id,
        [text_block("/workflow two")],
    )
    assert beta_response.stop_reason == "end_turn"
    assert any(
        isinstance(update, AgentMessageChunk) and update.content.text == "from-beta:two"
        for update in client.updates
    )
    await adapter.close()


async def test_failed_session_releases_packages_loaded_before_conflict(tmp_path, monkeypatch):
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    _write_packaged_command_skill(alpha, "from-alpha")
    _write_packaged_command_skill(beta, "from-beta")
    checkout = beta / "external-skills" / "aaa-extra"
    package = checkout / "src" / "acp_partial_skill"
    package.mkdir(parents=True)
    (checkout / "pyproject.toml").write_text(
        '[project.entry-points."aster.skills"]\n"test.extra" = "acp_partial_skill:ExtraSkill"\n'
    )
    (package / "__init__.py").write_text(
        "from aster.skill import Skill\nclass ExtraSkill(Skill):\n    pass\n"
    )
    monkeypatch.delenv("ASTER_SETTINGS", raising=False)
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]

    alpha_session = await adapter.new_session(str(alpha))
    with pytest.raises(RequestError):
        await adapter.new_session(str(beta))
    assert "acp_partial_skill" not in sys.modules

    await adapter.close_session(alpha_session.session_id)
    beta_session = await adapter.new_session(str(beta))
    await adapter.close_session(beta_session.session_id)
    assert "acp_partial_skill" not in sys.modules
    await adapter.close()


async def test_early_agent_construction_failure_closes_llm(tmp_path):
    llm = _completed_llm()
    adapter = CodingACPAdapter(lambda: llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    with (
        patch.object(llm, "aclose", new_callable=AsyncMock) as close_llm,
        patch("aster_acp.server.CodingAgent.__init__", side_effect=RuntimeError("init failed")),
        pytest.raises(RuntimeError, match="init failed"),
    ):
        await adapter.new_session(str(tmp_path))
    close_llm.assert_awaited_once()
    await adapter.close()


@pytest.mark.parametrize("first_to_close", [0, 1])
async def test_same_checkout_stays_live_until_last_acp_session_closes(
    tmp_path, monkeypatch, first_to_close
):
    workspace = tmp_path / "workspace"
    user_config = tmp_path / "user-config"
    workspace.mkdir()
    user_config.mkdir()
    _write_packaged_command_skill(workspace, "shared")
    monkeypatch.setenv("ASTER_USER_DIR", str(user_config))
    monkeypatch.delenv("ASTER_SETTINGS", raising=False)
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    sessions = [
        await adapter.new_session(str(workspace)),
        await adapter.new_session(str(workspace)),
    ]
    remaining = 1 - first_to_close
    await adapter.close_session(sessions[first_to_close].session_id)

    response = await adapter.prompt(
        sessions[remaining].session_id,
        [text_block("/workflow still-live")],
    )
    assert response.stop_reason == "end_turn"
    assert "shared_workflow" in sys.modules
    assert any(
        isinstance(update, AgentMessageChunk) and update.content.text == "shared:still-live"
        for update in client.updates
    )

    await adapter.close_session(sessions[remaining].session_id)
    assert "shared_workflow" not in sys.modules
    await adapter.close()


async def test_adapter_rejects_two_prompts_for_same_session(tmp_path):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    session = await _session(adapter, created.session_id)
    started = asyncio.Event()
    release = asyncio.Event()

    async def submit(_text: str):
        started.set()
        await release.wait()
        return Done(explanation="done")

    with patch.object(session.dispatcher, "submit", side_effect=submit):
        first = asyncio.create_task(adapter.prompt(created.session_id, [text_block("first")]))
        await asyncio.wait_for(started.wait(), 1)
        with pytest.raises(RequestError):
            await adapter.prompt(created.session_id, [text_block("second")])
        release.set()
        assert (await first).stop_reason == "end_turn"

    await adapter.close()


@pytest.mark.parametrize("renamed_title", [None, "Renamed conversation"])
async def test_adapter_lists_closes_loads_and_replays_durable_session(tmp_path, renamed_title):
    first_client = _RecordingClient()
    first_adapter = CodingACPAdapter(_completed_llm)
    first_adapter.on_connect(first_client)  # type: ignore[arg-type]
    created = await first_adapter.new_session(str(tmp_path))
    await first_adapter.prompt(created.session_id, [text_block("remember this")])
    if renamed_title is not None:
        session = await _session(first_adapter, created.session_id)
        session.handle.set_title(renamed_title, user_set=True)

    listed = await first_adapter.list_sessions(str(tmp_path))
    assert [session.session_id for session in listed.sessions] == [created.session_id]
    assert listed.sessions[0].cwd == str(tmp_path)
    assert listed.sessions[0].title == (renamed_title or "remember this")
    await first_adapter.close_session(created.session_id)
    with pytest.raises(RequestError):
        await first_adapter.prompt(created.session_id, [text_block("closed")])
    await first_adapter.close()

    replay_client = _RecordingClient()
    replay_adapter = CodingACPAdapter(_completed_llm)
    replay_adapter.on_connect(replay_client)  # type: ignore[arg-type]
    await replay_adapter.load_session(str(tmp_path), created.session_id)

    assert replay_client.updates[0] == SessionInfoUpdate(
        session_update="session_info_update", title=renamed_title or "remember this"
    )

    replayed_text = [
        update.content.text
        for update in replay_client.updates
        if isinstance(update, AgentMessageChunk)
    ]
    # Replay terminates each turn so consecutive turns from one speaker keep
    # their own boundary; see test_replay_separates_consecutive_turns_from_one_speaker.
    assert replayed_text == ["ACP response\n"]
    replayed_user_text = [
        update.content.text
        for update in replay_client.updates
        if isinstance(update, UserMessageChunk)
    ]
    assert replayed_user_text == ["remember this\n"]
    await asyncio.sleep(0)
    runtime = await _session(replay_adapter, created.session_id)
    await runtime.bridge.flush()
    restored_usage = [
        update for update in replay_client.updates if isinstance(update, UsageUpdate)
    ][-1]
    assert restored_usage.field_meta is not None
    metrics = restored_usage.field_meta["aster"]["hud"]
    assert metrics["calls"] == metrics["restoredCalls"] == 1
    assert metrics["days"] == {}
    assert metrics["latest"] == {}
    await replay_adapter.close()


async def test_loading_session_is_not_available_until_replay_finishes(tmp_path):
    create_adapter = CodingACPAdapter(_completed_llm)
    create_adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await create_adapter.new_session(str(tmp_path))
    await create_adapter.close()

    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    replay_started = asyncio.Event()
    release_replay = asyncio.Event()

    async def blocked_replay(_handle):
        replay_started.set()
        await release_replay.wait()

    with patch.object(adapter, "_replay_session", side_effect=blocked_replay):
        loading = asyncio.create_task(adapter.load_session(str(tmp_path), created.session_id))
        await asyncio.wait_for(replay_started.wait(), timeout=1)
        with pytest.raises(RequestError) as exc_info:
            await adapter.prompt(created.session_id, [text_block("too soon")])
        assert exc_info.value.code == _RESOURCE_NOT_FOUND
        with pytest.raises(RequestError) as exc_info:
            await adapter.close_session(created.session_id)
        assert exc_info.value.code == _RESOURCE_NOT_FOUND
        release_replay.set()
        await loading

    response = await adapter.prompt(created.session_id, [text_block("now ready")])
    assert response.stop_reason == "end_turn"
    await adapter.close()


async def test_adapter_loads_durable_session_when_forwarded_mcp_is_unavailable(tmp_path):
    create_adapter = CodingACPAdapter(_completed_llm)
    create_adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await create_adapter.new_session(str(tmp_path))
    await create_adapter.close()

    load_client = _RecordingClient()
    load_adapter = CodingACPAdapter(_completed_llm)
    load_adapter.on_connect(load_client)  # type: ignore[arg-type]
    server = HttpMcpServer(
        name="offline",
        url="https://offline.example.test/mcp",
        headers=[],
        type="http",
    )
    with patch(
        "aster_acp._mcp.MCPManager.create_url_server",
        new=AsyncMock(
            side_effect=RuntimeError(
                "Could not connect to MCP server 'offline': ConnectionRefusedError: refused"
            )
        ),
    ):
        await load_adapter.load_session(str(tmp_path), created.session_id, mcp_servers=[server])
        await asyncio.sleep(0)
        runtime = await _session(load_adapter, created.session_id)
        await runtime.bootstrap_ready.wait()
        assert runtime.mcp_startup_task is not None
        await runtime.mcp_startup_task
        await runtime.bridge.flush()
        assert "mcp.offline" not in runtime.agent.skills.loaded()
        warning = next(
            update.content.text
            for update in load_client.updates
            if isinstance(update, AgentMessageChunk)
        )
        assert "session is still usable" in warning
        assert "ConnectionRefusedError: refused" not in warning
    await load_adapter.close()


@pytest.mark.parametrize("session_id", ["D:outside", "name:stream", ":leading", "trailing:"])
async def test_adapter_rejects_colon_session_ids_before_read_or_model(tmp_path, session_id):
    adapter = CodingACPAdapter(_completed_llm)
    store = SessionStore(tmp_path / "sessions")
    with (
        patch.object(adapter, "_store", return_value=store),
        patch.object(store, "_read_info") as read_info,
        patch.object(adapter, "_llm_factory") as llm_factory,
    ):
        with pytest.raises(RequestError) as error:
            await adapter.load_session(str(tmp_path), session_id)
        assert error.value.code == _RESOURCE_NOT_FOUND
        read_info.assert_not_called()
        llm_factory.assert_not_called()
    assert not store.root.exists()
    await adapter.close()


async def test_adapter_reports_unknown_session_on_load(tmp_path):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    with pytest.raises(RequestError):
        await adapter.load_session(str(tmp_path), "missing")

    await adapter.close()


async def test_adapter_skips_duplicate_mcp_names_without_failing_startup(tmp_path):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    servers = [
        McpServerStdio(name="lookup", command="first", args=[], env=[]),
        HttpMcpServer(
            name="lookup",
            url="https://mcp.example.test/mcp",
            headers=[],
            type="http",
        ),
    ]

    with (
        patch(
            "aster_acp._mcp.MCPManager.create_stdio_server",
            new=AsyncMock(return_value=_MCPTools()),
        ) as create_stdio,
        patch(
            "aster_acp._mcp.MCPManager.create_url_server",
            new=AsyncMock(return_value=_MCPTools()),
        ) as create_url,
    ):
        created = await adapter.new_session(str(tmp_path), mcp_servers=servers)
        runtime = await _session(adapter, created.session_id)
        await runtime.bootstrap_ready.wait()
        assert runtime.mcp_startup_task is not None
        await runtime.mcp_startup_task
        create_stdio.assert_awaited_once()
        create_url.assert_not_awaited()
        await runtime.bridge.flush()
        assert "mcp.lookup" in runtime.agent.skills.loaded()
        warning = next(
            update.content.text
            for update in client.updates
            if isinstance(update, AgentMessageChunk)
        )
        assert "another server has the same name" in warning
    await adapter.close()


@pytest.mark.parametrize(
    ("message", "stop_reason"),
    [
        (OUTPUT_TOKENS_EXHAUSTED_MESSAGE, "max_tokens"),
        (
            MAX_ITERATIONS_MESSAGE.format(iterations=10, max_iterations=10, method="work"),
            "max_turn_requests",
        ),
        (
            "Generation failed after 3 errors (max_retries=3). "
            "Unable to generate valid code for `work`.",
            "max_turn_requests",
        ),
    ],
)
async def test_adapter_maps_generation_limits_to_stop_reasons(
    tmp_path, message: str, stop_reason: str
):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    session = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, session.session_id)

    with patch.object(runtime.dispatcher, "submit", side_effect=GenerationError(message)):
        response = await adapter.prompt(session.session_id, [text_block("do the work")])

    assert response.stop_reason == stop_reason
    await adapter.close()


@pytest.mark.parametrize("with_image", [False, True])
async def test_adapter_propagates_generation_error_message_to_acp_client(
    tmp_path, image_input, with_image
):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    session = await adapter.new_session(str(tmp_path))
    runtime = await _session(adapter, session.session_id)
    message = (
        "LLM API error after retries: This model does not support images"
        if with_image
        else "LLM API error after retries: Missing credentials"
    )
    prompt = [image_input] if with_image else [text_block("do the work")]

    with (
        patch.object(
            runtime.dispatcher,
            "submit",
            side_effect=GenerationError(message),
        ) as submit,
        pytest.raises(RequestError) as raised,
    ):
        await adapter.prompt(session.session_id, prompt)

    submit.assert_awaited_once()
    assert raised.value.code == -32603
    assert str(raised.value) == message
    assert raised.value.data == {"details": message}
    await adapter.close()


@pytest.mark.parametrize(
    ("error_type", "message"),
    [
        pytest.param(
            SandboxUnavailable,
            "microsandbox initialization failed: execution stdin closed",
            id="startup",
        ),
        pytest.param(WorkerDiedError, "sandbox executor is closed", id="closed-worker"),
    ],
)
@pytest.mark.parametrize("slash", [False, True], ids=["prompt", "slash"])
async def test_adapter_reports_sandbox_failures_and_closes_tool_cards(
    tmp_path, error_type: type[SandboxError], message: str, slash: bool
):
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    session = await _session(adapter, created.session_id)

    async def open_a_card_then_fail(*args):
        session.agent.event_manager.add(
            ToolCallEvent(
                tool_call_id="sandbox-failure", name="execute_python", arguments={"code": "1"}
            )
        )
        raise error_type(message)

    with (
        patch.object(adapter, "_slash_invocation", return_value=("run", "") if slash else None),
        patch.object(
            session.dispatcher,
            "invoke_slash" if slash else "submit",
            side_effect=open_a_card_then_fail,
        ),
        pytest.raises(RequestError) as raised,
    ):
        await adapter.prompt(created.session_id, [text_block("/run" if slash else "run Python")])

    assert raised.value.to_error_obj() == {
        "code": -32603,
        "message": message,
        "data": {"details": message},
    }
    await session.bridge.flush()
    finished = [
        update
        for update in client.updates
        if isinstance(update, ToolCallProgress)
        and update.tool_call_id == "sandbox-failure"
        and update.status in {"failed", "completed"}
    ]
    assert len(finished) == 1
    assert finished[0].status == "failed"
    assert any(
        isinstance(item, ContentToolCallContent)
        and isinstance(item.content, TextContentBlock)
        and message in item.content.text
        for item in finished[0].content or []
    )
    assert not session.bridge._open_tools
    await adapter.close()


async def test_prompt_on_a_closing_session_is_a_clean_protocol_error(tmp_path):
    """A prompt racing a close must not surface as a raw internal error.

    turn() raises SessionRuntimeClosedError as well as SessionBusyError; only
    the latter was translated, so the client got -32603 with no actionable
    reason instead of a typed protocol error.
    """
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    await adapter.initialize(PROTOCOL_VERSION)
    session = await adapter.new_session(str(tmp_path))
    runtime = await adapter._sessions.get(session.session_id)
    await runtime.close()

    # The code, not merely "some RequestError": a bare raises() accepts the
    # -32603 internal_error this test exists to rule out.
    with pytest.raises(RequestError) as raised:
        await adapter.prompt(session.session_id, [text_block("do the work")])
    assert raised.value.code == _RESOURCE_NOT_FOUND, raised.value.code
    await adapter.close()


async def test_sessions_on_different_workspaces_get_separate_library_dirs(tmp_path):
    """One ACP process serves many workspaces, so libs cannot be process-global.

    SkillWriting puts the directory on sys.path and activates local.*, so a
    shared one exposes code the agent wrote for one repo to a session working
    on another.
    """
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    first_root = tmp_path / "repo-a"
    second_root = tmp_path / "repo-b"
    first_root.mkdir()
    second_root.mkdir()

    first = await adapter.new_session(str(first_root))
    second = await adapter.new_session(str(second_root))

    first_agent = await _session(adapter, first.session_id)
    second_agent = await _session(adapter, second.session_id)
    assert first_agent.agent.libs._path == first_root / ".aster" / "libs"
    assert second_agent.agent.libs._path == second_root / ".aster" / "libs"
    await adapter.close()


async def test_mcp_server_named_like_a_core_tool_cannot_replace_it(tmp_path):
    """A client-supplied server name must not remove the agent's own tools.

    `mcp.shell` resolved to the `shell` attribute and silently replaced
    ActivityShellTools, which also broke close() because the replacement has no
    close(). The session must survive with its real shell and a warning.
    """
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    server = McpServerStdio(name="shell", command="lookup-server", args=[], env=[])

    with patch(
        "aster_acp._mcp.MCPManager.create_stdio_server",
        new=AsyncMock(return_value=_MCPTools()),
    ):
        created = await adapter.new_session(str(tmp_path), mcp_servers=[server])

    session = await _session(adapter, created.session_id)
    await session.bootstrap_ready.wait()
    assert session.mcp_startup_task is not None
    await session.mcp_startup_task
    assert type(session.agent.shell).__name__ == "ActivityShellTools"
    assert any("shell" in warning for warning in session.startup_warnings)
    await adapter.close()


async def test_mcp_server_with_a_reserved_name_does_not_kill_the_session(tmp_path):
    """A reserved attr name raised a bare ValueError out of session/new."""
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    server = McpServerStdio(name="runtime", command="lookup-server", args=[], env=[])

    with patch(
        "aster_acp._mcp.MCPManager.create_stdio_server",
        new=AsyncMock(return_value=_MCPTools()),
    ):
        created = await adapter.new_session(str(tmp_path), mcp_servers=[server])

    session = await _session(adapter, created.session_id)
    await session.bootstrap_ready.wait()
    assert session.mcp_startup_task is not None
    await session.mcp_startup_task
    assert any("runtime" in warning for warning in session.startup_warnings)
    await adapter.close()


async def test_a_skipped_mcp_server_is_reported_to_the_client(tmp_path):
    """The startup warning must reach the user, not just session state.

    A server whose name collides is skipped so the session stays usable, but
    silently skipping it means the user configured a server and gets no tools
    and no explanation.
    """
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    server = McpServerStdio(name="shell", command="lookup-server", args=[], env=[])

    with patch(
        "aster_acp._mcp.MCPManager.create_stdio_server",
        new=AsyncMock(return_value=_MCPTools()),
    ):
        created = await adapter.new_session(str(tmp_path), mcp_servers=[server])

    runtime = await _session(adapter, created.session_id)
    await runtime.bootstrap_ready.wait()
    assert runtime.mcp_startup_task is not None
    await runtime.mcp_startup_task
    await runtime.bridge.flush()
    rendered = "".join(str(update) for update in client.updates)
    assert "shell" in rendered, rendered[:400]
    await adapter.close()


async def test_replay_separates_consecutive_turns_from_one_speaker(tmp_path):
    """Consecutive same-role turns must not run together on reload.

    update_user_message emits a *chunk*, and ACP has no end-of-message marker:
    a boundary is implied by a different update type arriving. Cancelled turns
    recorded the prompt and produced nothing else, so several in a row replayed
    into one bubble — "run sleep(60)run sleep(60)One more time...".
    """
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]

    created = await adapter.new_session(str(tmp_path))
    session = await _session(adapter, created.session_id)
    session.handle.record_user_message("first")
    session.handle.record_user_message("second")
    await adapter.close_session(created.session_id)

    client.updates.clear()
    await adapter.load_session(str(tmp_path), created.session_id)

    replayed = [
        update.content.text for update in client.updates if isinstance(update, UserMessageChunk)
    ]
    assert len(replayed) == 2, replayed
    assert "firstsecond" not in "".join(replayed)
    await adapter.close()


async def test_initialize_advertises_the_mcp_transports_it_supports():
    """Advertise HTTP and SSE, because the adapter connects them.

    McpCapabilities defaults to all-false. A client that honours the handshake
    filters its HTTP/SSE servers out of session/new, so the agent sees no MCP
    servers at all however they are configured — observed against Zed, which
    had authenticated servers and forwarded none.
    """
    adapter = CodingACPAdapter(_completed_llm)
    initialized = await adapter.initialize(PROTOCOL_VERSION)

    assert initialized.agent_capabilities is not None
    mcp = initialized.agent_capabilities.mcp_capabilities
    assert mcp is not None, "no MCP capabilities advertised at all"
    assert mcp.http is True
    assert mcp.sse is True


class _YieldingClient:
    """A client whose session_update yields, as a real transport does."""

    def __init__(self) -> None:
        self.updates: list[object] = []

    async def session_update(self, session_id: str, update: object, **kwargs) -> None:
        await asyncio.sleep(0)
        self.updates.append(update)


async def test_slash_command_still_reports_generation_limits(tmp_path):
    """GenerationError must keep its stop reason on the slash path.

    The catch-all that stops a raising command from killing the RPC also
    catches GenerationError, which subclasses Exception — so a command hitting
    the token ceiling was reported as an ordinary command failure with a normal
    end of turn, losing max_tokens.
    """
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    session = await _session(adapter, created.session_id)

    boom = GenerationError(OUTPUT_TOKENS_EXHAUSTED_MESSAGE)
    with (
        # The session has no workspace commands, so force the slash branch.
        patch.object(CodingACPAdapter, "_slash_invocation", return_value=("anything", "now")),
        patch.object(session.dispatcher, "invoke_slash", side_effect=boom),
    ):
        response = await adapter.prompt(created.session_id, [text_block("/anything now")])

    assert response.stop_reason == "max_tokens"
    await adapter.close()


async def test_a_turn_that_ends_early_closes_its_open_tool_cards(tmp_path):
    """An open card must not survive the turn that opened it.

    fail_open_tools was reachable only from cancel and session close, so a turn
    ending on a generation limit left its card in_progress for the session — and
    a later cancel then retitled that stale card "Cancelled".
    """
    client = _RecordingClient()
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(client)  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    session = await _session(adapter, created.session_id)

    async def open_a_card_then_fail(_text):
        session.agent.event_manager.add(
            ToolCallEvent(tool_call_id="stale", name="execute_python", arguments={"code": "x"})
        )
        raise GenerationError(OUTPUT_TOKENS_EXHAUSTED_MESSAGE)

    with patch.object(session.dispatcher, "submit", side_effect=open_a_card_then_fail):
        await adapter.prompt(created.session_id, [text_block("do the work")])

    assert session.bridge._open_tools == set(), session.bridge._open_tools
    await adapter.close()


async def test_bootstrap_updates_do_not_interleave_into_a_replay(tmp_path):
    """Restored history must arrive as one contiguous run.

    Replay writes straight to the client while the bridge pump drains bootstrap
    updates, so every await in the replay loop let a commands update or an MCP
    warning land in the middle of the restored conversation.
    """
    adapter = CodingACPAdapter(_completed_llm)
    adapter.on_connect(_RecordingClient())  # type: ignore[arg-type]
    created = await adapter.new_session(str(tmp_path))
    session = await _session(adapter, created.session_id)
    for index in range(6):
        session.handle.record_user_message(f"turn-{index}")
    await adapter.close_session(created.session_id)

    client = _YieldingClient()
    adapter.on_connect(client)  # type: ignore[arg-type]
    await adapter.load_session(str(tmp_path), created.session_id)
    await asyncio.sleep(0.1)

    kinds = [type(u).__name__ for u in client.updates]
    replayed = [i for i, k in enumerate(kinds) if k == "UserMessageChunk"]
    assert replayed, kinds
    # The replayed turns must be contiguous — nothing wedged between them.
    assert replayed == list(range(replayed[0], replayed[0] + len(replayed))), kinds
    await adapter.close()
