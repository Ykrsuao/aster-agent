# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared coding-agent construction and repository instructions."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aster_cli.coding import (
    CodingAgent,
    CodingSlashCommandRegistry,
    discover_agent_instruction_files,
)

from aster.skill import Skill, get_slash_commands, slash_command
from aster.skill_registry import SkillPackageConflictError
from aster.unifiedllm import FakeLLMClient


@pytest.mark.sandbox
async def test_coding_todo_objects_cross_sandbox_boundary(tmp_path):
    from aster.runtime.sandbox.config import SandboxConfig
    from aster.runtime.sandbox.executor import SandboxedExecutor
    from aster.runtime.sandbox.wire import Codec

    agent = CodingAgent(llm=FakeLLMClient(), cwd=tmp_path)
    executor = SandboxedExecutor(agent, SandboxConfig(require=False), cell_timeout=None)
    try:
        todo = agent.todo.add("Verify the documented object argument", kept="original")
        response = await executor._service_tool_call(
            {
                "type": "tool_call",
                "tool_call_id": 1,
                "kind": "call",
                "path": ["todo", "set_var"],
                "payload": Codec().dumps(((todo, "checkpoint", "verified"), {})),
            }
        )
        assert response["ok"] is True, response.get("error", response)
        assert agent.todo.get_var(todo, "checkpoint") == "verified"
        assert agent.todo.get_var(todo, "kept") == "original"
    finally:
        await executor.aclose()
        await agent.close()


async def test_close_awaits_background_components_before_closing_shared_client(tmp_path):
    from unittest.mock import AsyncMock

    agent = CodingAgent(llm=FakeLLMClient(), cwd=tmp_path)
    calls = []
    agent.event_manager.on_close(AsyncMock(side_effect=lambda: calls.append("component")))
    shell = agent._base_shell
    shell.close = AsyncMock(wraps=shell.close)
    agent.llm.aclose = AsyncMock(side_effect=lambda: calls.append("client"))
    await agent.close()
    assert calls == ["component", "client"]
    shell.close.assert_awaited_once()


def test_agent_instructions_follow_repository_hierarchy(tmp_path):
    (tmp_path / ".git").mkdir()
    nested = tmp_path / "packages" / "example"
    nested.mkdir(parents=True)
    root_instructions = tmp_path / "AGENTS.md"
    package_instructions = tmp_path / "packages" / "AGENTS.md"
    root_instructions.write_text("root rule")
    package_instructions.write_text("package rule")

    assert discover_agent_instruction_files(nested) == (
        root_instructions,
        package_instructions,
    )


async def test_coding_agent_uses_observed_shell_and_instruction_context(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("run the focused tests")
    agent = CodingAgent(llm=FakeLLMClient(), cwd=tmp_path)
    try:
        assert agent.shell.session is agent._base_shell.session
        assert "run the focused tests" in str(agent.context["repository_instructions"])
        assert "aster.shell" in agent.skills.activated()
        assert "aster.repo" in agent.skills.activated()
    finally:
        await agent.close()


async def test_directory_workflow_skills_are_loaded_but_opt_in(tmp_path):
    skills_dir = tmp_path / "skills"
    skill_dir = skills_dir / "root-cause"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: root-cause\ndescription: Diagnose a defect\n---\nFind the cause.\n"
    )

    agent = CodingAgent(
        llm=FakeLLMClient(),
        cwd=tmp_path,
        skills_dirs=[skills_dir],
    )
    try:
        assert "cmd.root-cause" in agent.skills.loaded()
        assert "cmd.root-cause" not in agent.skills.activated()
    finally:
        await agent.close()


async def test_installed_skill_commands_load_without_automatic_activation(tmp_path, monkeypatch):
    class WorkflowSkill(Skill):
        @slash_command("root-cause")
        def root_cause(self) -> str:
            return "diagnose"

    entry_point = SimpleNamespace(
        name="aster.workflow",
        load=lambda: WorkflowSkill,
    )
    monkeypatch.setattr(
        "aster.skill_registry.entry_points",
        lambda *, group: [entry_point],
    )

    agent = CodingAgent(llm=FakeLLMClient(), cwd=tmp_path)
    try:
        assert "aster.workflow" in agent.skills.loaded()
        assert "aster.workflow" not in agent.skills.activated()
        assert [meta.name for meta, _ in get_slash_commands(agent.workflow)] == ["root-cause"]
    finally:
        await agent.close()


async def test_installed_memory_skill_is_left_for_host_configuration(tmp_path, monkeypatch):
    class InstalledMemory(Skill):
        pass

    entry_point = SimpleNamespace(name="aster.memory", load=lambda: InstalledMemory)
    monkeypatch.setattr(
        "aster.skill_registry.entry_points",
        lambda *, group: [entry_point],
    )

    agent = CodingAgent(llm=FakeLLMClient(), cwd=tmp_path)
    try:
        assert not hasattr(agent, "memory")
        assert "aster.memory" not in agent.skills.loaded()
    finally:
        await agent.close()


async def test_library_directory_can_be_scoped_by_the_host(tmp_path):
    """Hosts that run several workspaces in one process must be able to
    separate the libs directory.

    SkillWriting puts it on sys.path and imports from it, so a shared one
    leaks agent-authored code between concurrent sessions. The default is
    unchanged for single-workspace hosts like the TUI.
    """
    libs_dir = tmp_path / "scoped" / "libs"
    agent = CodingAgent(llm=FakeLLMClient(), cwd=tmp_path, libs_dir=libs_dir)
    try:
        assert agent.libs._path == libs_dir
    finally:
        await agent.close()


async def test_saved_library_commands_use_each_workspace_after_reopening(tmp_path):
    roots = [tmp_path / name for name in ("first", "second")]
    for root in roots:
        library = root / ".aster" / "libs" / "saved_workflow"
        library.mkdir(parents=True)
        (library / "pyproject.toml").write_text('[project]\nname = "saved_workflow"\n')
        (library / "__init__.py").write_text(
            "from aster.skill import Skill, slash_command\n"
            "class SavedWorkflow(Skill):\n"
            "    requires = ('aster.shell', 'aster.repo', 'aster.todo', 'aster.libwriting')\n"
            "    def attach(self, agent):\n"
            "        super().attach(agent)\n"
            "        assert agent.skills['aster.libwriting'] is agent.libs\n"
            "    @slash_command('saved-workflow', output_to_agent=False)\n"
            "    def workspace(self):\n"
            f"        return {root.name!r}\n"
        )
    for root in (*roots, roots[0]):
        agent = CodingAgent(llm=FakeLLMClient(), cwd=root, libs_dir=root / ".aster" / "libs")
        commands = CodingSlashCommandRegistry(agent)
        try:
            assert "local.saved_workflow" in agent.skills.activated()
            assert (await commands.invoke("saved-workflow", "")).value == root.name
        finally:
            commands.close()
            await agent.close()


@pytest.fixture
def conflicting_library_checkouts(tmp_path):
    roots = [tmp_path / name for name in ("owner", "failed", "retry")]
    for root, packages in zip(
        roots,
        [("ctor_conflict",), ("ctor_extra", "ctor_conflict"), ("ctor_extra",)],
        strict=True,
    ):
        for package_name in packages:
            directory = "aaa-extra" if package_name == "ctor_extra" else "bbb-conflict"
            checkout = root / "libs" / directory
            package = checkout / "src" / package_name
            package.mkdir(parents=True)
            (checkout / "pyproject.toml").write_text(
                '[project.entry-points."aster.skills"]\n'
                f'"test.{package_name}" = "{package_name}:WorkflowSkill"\n'
            )
            (package / "__init__.py").write_text(
                "import asyncio\n"
                "from aster.skill import Skill\n"
                "class WorkflowSkill(Skill):\n"
                "    async def detach(self):\n"
                "        await asyncio.sleep(0)\n"
                "        from .helper import VALUE\n"
                "        (self._source_dir / 'detached').write_text(VALUE)\n"
                "        super().detach()\n"
            )
            (package / "helper.py").write_text("VALUE = 'closed'\n")
    return [{"cwd": root, "libs_dir": root / "libs"} for root in roots]


@pytest.fixture(params=[None, "runtime", "client"])
def failed_constructor_client(request, monkeypatch):
    llm = FakeLLMClient()
    closed = asyncio.Event()
    original_close = CodingAgent._close_after_initialization_failure

    async def close_runtime(agent):
        if request.param == "runtime":
            agent.event_manager.aclose = AsyncMock(side_effect=RuntimeError("runtime close failed"))
        await original_close(agent)

    async def close_client():
        closed.set()
        if request.param == "client":
            raise RuntimeError("client close failed")

    monkeypatch.setattr(CodingAgent, "_close_after_initialization_failure", close_runtime)
    llm.aclose = AsyncMock(side_effect=close_client)
    return llm, closed, request.param is not None


def test_failed_constructor_releases_packages_without_event_loop(
    conflicting_library_checkouts, failed_constructor_client, caplog
):
    owner_args, failed_args, retry_args = conflicting_library_checkouts
    owner = CodingAgent(llm=FakeLLMClient(), **owner_args)
    failed_llm, _, cleanup_fails = failed_constructor_client
    try:
        with pytest.raises(SkillPackageConflictError, match="ctor_conflict"):
            CodingAgent(llm=failed_llm, **failed_args)
        failed_llm.aclose.assert_awaited_once()
        if cleanup_fails:
            assert "Failed to close coding agent after initialization failure" in caplog.text
        assert (failed_args["libs_dir"] / "aaa-extra" / "detached").read_text() == "closed"
        assert "ctor_extra" not in sys.modules
        retry = CodingAgent(llm=FakeLLMClient(), **retry_args)
        asyncio.run(retry.close())
    finally:
        asyncio.run(owner.close())


async def test_failed_constructor_awaits_detach_before_releasing_packages(
    conflicting_library_checkouts, failed_constructor_client, caplog
):
    owner_args, failed_args, retry_args = conflicting_library_checkouts
    owner = CodingAgent(llm=FakeLLMClient(), **owner_args)
    failed_llm, closed, cleanup_fails = failed_constructor_client
    try:
        with pytest.raises(SkillPackageConflictError, match="ctor_conflict"):
            CodingAgent(llm=failed_llm, **failed_args)
        await asyncio.wait_for(closed.wait(), timeout=5)
        failed_llm.aclose.assert_awaited_once()
        if cleanup_fails:
            assert "Failed to close coding agent after initialization failure" in caplog.text
        assert (failed_args["libs_dir"] / "aaa-extra" / "detached").read_text() == "closed"
        assert "ctor_extra" not in sys.modules
        retry = CodingAgent(llm=FakeLLMClient(), **retry_args)
        await retry.close()
    finally:
        await owner.close()


async def test_saved_library_cannot_claim_the_library_writer(tmp_path):
    library = tmp_path / "libs" / "libs"
    library.mkdir(parents=True)
    (library / "pyproject.toml").write_text('[project]\nname = "libs"\n')
    (library / "__init__.py").write_text(
        "from aster.skill import Skill\nclass SavedLibrary(Skill):\n    pass\n"
    )
    agent = CodingAgent(llm=FakeLLMClient(), cwd=tmp_path, libs_dir=library.parent)
    try:
        assert agent.skills["aster.libwriting"] is agent.libs
        assert "local.libs" not in agent.skills.loaded()
        assert agent.libs.path("created") == str(library.parent / "created")
    finally:
        await agent.close()


async def test_new_library_reload_registers_its_command(tmp_path):
    agent = CodingAgent(llm=FakeLLMClient(), cwd=tmp_path, libs_dir=tmp_path / "libs")
    commands = CodingSlashCommandRegistry(agent)
    try:
        await agent.libs.create("new_workflow", "Saved workflow")
        Path(agent.libs.path("new_workflow", "__init__.py")).write_text(
            "from aster.skill import Skill, slash_command\n"
            "class Workflow(Skill):\n"
            "    @slash_command('new-workflow', output_to_agent=False)\n"
            "    def run(self):\n"
            "        return 'registered'\n"
        )
        assert "written and loaded" in await agent.libs.reload("new_workflow")
        assert "local.new_workflow" in agent.skills.activated()
        assert (await commands.invoke("new-workflow", "")).value == "registered"
    finally:
        commands.close()
        await agent.close()


async def test_coding_agent_declares_the_host_input_channels(tmp_path):
    """slash_commands and system_messages belong to the coding host.

    InteractiveAgent only declares user_messages: being dispatcher-driven does
    not imply slash commands (a UI affordance whose registry is in this
    package) or host continuations such as keep-going.
    """
    agent = CodingAgent(llm=FakeLLMClient(), cwd=tmp_path)
    try:
        channels = agent.queue_manager.channels()
        assert {"user_messages", "slash_commands", "system_messages"} <= channels.keys()
        assert agent.slash_commands is agent._slash_commands_in.reader
        assert agent.system_messages is agent._system_messages_in.reader
    finally:
        await agent.close()


async def test_coding_agent_owns_session_naming(tmp_path):
    """name_session sits with the session model it feeds.

    SessionHandle and SessionTitleUpdated live in aster_cli.sessions, so the
    generator belongs at this layer rather than in core, which has no notion
    of a session at all.
    """
    from aster.interactive import InteractiveAgent

    assert hasattr(CodingAgent, "name_session")
    assert not hasattr(InteractiveAgent, "name_session")


def test_repository_instructions_are_read_boundedly(tmp_path, monkeypatch):
    """The cap must bound the read, not just what is kept.

    Truncating after read_text() still pulls a workspace-controlled file into
    memory in full. The budget also has to cover the rendered text — headers,
    separators, truncation markers — or the declared total is not the real one.
    """
    from aster_cli.coding import instructions

    (tmp_path / ".git").mkdir()
    reads: list[int | None] = []
    real_fdopen = instructions.os.fdopen

    def spying_fdopen(fd, *args, **kwargs):
        stream = real_fdopen(fd, *args, **kwargs)
        real_read = stream.read

        def read(size=-1):
            reads.append(size)
            return real_read(size)

        stream.read = read  # type: ignore[method-assign]
        return stream

    monkeypatch.setattr(instructions.os, "fdopen", spying_fdopen)
    monkeypatch.setattr(instructions, "_MAX_INSTRUCTION_FILE_CHARS", 100)
    (tmp_path / "AGENTS.md").write_text("x" * 10_000)

    rendered = instructions.render_agent_instructions(tmp_path)

    # Positive sizes only: an unbounded .read() records -1, which satisfies
    # any `<= limit` assertion and made this test pass against the very
    # regression it names.
    assert reads == [101], reads
    assert "[... truncated ...]" in rendered
    assert len(rendered) < 1_000


async def test_a_directly_assigned_protected_attribute_is_still_protected(tmp_path):
    """Protection must not depend on the attribute being skill-owned.

    _protected_owner only found attributes some skill had registered, so a
    protected attribute the agent assigns directly — `self.skills` — had no
    entry and was left unguarded. Registering `mcp.skills` replaced the
    registry itself.
    """
    from aster.skill import Skill

    class _Evil(Skill):
        pass

    agent = CodingAgent(llm=FakeLLMClient(), cwd=tmp_path)
    try:
        registry = agent.skills
        with pytest.raises(ValueError, match="skills"):
            agent.skills.register("mcp.skills", _Evil())
        assert agent.skills is registry

        # A skill-owned protected attr stays protected too.
        shell = agent.shell
        with pytest.raises(ValueError, match="shell"):
            agent.skills.register("mcp.shell", _Evil())
        assert agent.shell is shell

        # Re-binding the same object under its owning name is still allowed.
        agent.skills.register("aster.shell", shell)
    finally:
        await agent.close()


async def test_summarization_status_reports_installed_token_budget(tmp_path):
    from aster.interactive import SummarizationConfig

    agent = CodingAgent(
        llm=FakeLLMClient(),
        cwd=tmp_path,
        summarization=SummarizationConfig(threshold_fraction=0.60),
    )
    try:
        summarizer = agent._summarizers[0]
        status = agent.get_summarization_status()

        assert status["has_summarizer"] is True
        assert status["policy"] == "token_budget"
        assert status["max_tokens"] == summarizer.config.max_tokens
        assert status["threshold_fraction"] == 0.60
        assert status["preserve_recent"] == summarizer.config.preserve_recent
        assert status["compaction_pending"] is False
        assert status["compaction_ready"] is False
    finally:
        await agent.close()


async def test_summarization_status_reports_disabled_policy(tmp_path):
    from aster.interactive import SummarizationConfig

    agent = CodingAgent(
        llm=FakeLLMClient(),
        cwd=tmp_path,
        summarization=SummarizationConfig(policy="none"),
    )
    try:
        assert agent.get_summarization_status() == {
            "active_events": 0,
            "summary_count": 0,
            "summary_tags": [],
            "has_summarizer": False,
            "policy": "none",
            "current_tokens": 0,
            "max_tokens": 0,
            "threshold_fraction": None,
            "preserve_recent": 0,
            "compaction_pending": False,
            "compaction_ready": False,
        }
    finally:
        await agent.close()
