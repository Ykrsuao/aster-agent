# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for SkillRegistry — file-based discovery, deps, libs, reload."""

import sys
import textwrap
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from aster.skill import Skill, TextSkill
from aster.skill_registry import SkillPackageConflictError, SkillRegistry


class FakeSkill(Skill):
    """A test skill."""

    requires: tuple[str, ...] = ()


class DepSkill(Skill):
    """Skill that declares a dependency."""

    requires = ("aster.base",)


class _FakeAgent:
    pass


@pytest.fixture
def agent():
    return _FakeAgent()


@pytest.fixture
def registry(agent):
    with patch("aster.skill_registry.entry_points", return_value=[]):
        value = SkillRegistry(agent)
        yield value
        value.close()


# ---------------------------------------------------------------------------
# Tests: discover_skills_dirs
# ---------------------------------------------------------------------------


class TestDiscoverSkillsDirs:
    def test_packaged_and_text_skills_are_discovered_in_one_call(self, registry, tmp_path):
        lib_dir = tmp_path / "workflow_lib"
        lib_dir.mkdir()
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "workflow-lib"\n\n'
            '[project.entry-points."aster.skills"]\n'
            '"nvzurich.workflow" = "workflow_lib:WorkflowSkill"\n'
        )
        (lib_dir / "__init__.py").write_text(
            "from aster.skill import Skill\n\nclass WorkflowSkill(Skill):\n    pass\n"
        )
        text_dir = tmp_path / "root-cause"
        text_dir.mkdir()
        (text_dir / "SKILL.md").write_text(
            "---\nname: root-cause\ndescription: Diagnose a defect\n---\nFind the cause.\n"
        )

        registry.discover_skills_dirs([tmp_path])

        assert "nvzurich.workflow" in registry.loaded()
        assert "cmd.root-cause" in registry.loaded()

    def test_python_skill_file_discovered(self, registry, agent, tmp_path):
        """A .py file with a Skill subclass is discovered as ext.<name>."""
        skill_file = tmp_path / "my_tool.py"
        skill_file.write_text(
            textwrap.dedent("""
            from aster.skill import Skill

            class MyTool(Skill):
                \"\"\"A custom tool.\"\"\"
                pass
        """)
        )
        registry.discover_skills_dirs([tmp_path])
        assert "ext.my_tool" in registry.loaded()
        assert hasattr(agent, "my_tool")

    @pytest.mark.asyncio
    async def test_standalone_python_skill_detaches_and_releases_module(self, tmp_path):
        marker = tmp_path / "detached"
        skill_file = tmp_path / "resource.py"
        skill_file.write_text(
            "from pathlib import Path\n"
            "from aster.skill import Skill\n\n"
            "class ResourceSkill(Skill):\n"
            "    def detach(self):\n"
            f"        Path({str(marker)!r}).write_text('yes')\n"
            "        super().detach()\n"
        )
        value = SkillRegistry(_FakeAgent())
        value.discover_skills_dirs([tmp_path])
        module_name = type(value["ext.resource"]).__module__

        assert module_name in sys.modules
        await value.aclose()

        assert marker.read_text() == "yes"
        assert module_name not in sys.modules

    @pytest.mark.asyncio
    @pytest.mark.parametrize("first_to_close", [0, 1])
    async def test_standalone_python_modules_are_isolated_per_live_registry(
        self, tmp_path, first_to_close
    ):
        skill_file = tmp_path / "isolated.py"
        skill_file.write_text(
            "from aster.skill import Skill\n\nclass IsolatedSkill(Skill):\n    value = 'live'\n"
        )
        registries = [SkillRegistry(_FakeAgent()), SkillRegistry(_FakeAgent())]
        for value in registries:
            value.discover_skills_dirs([tmp_path])
        modules = [type(value["ext.isolated"]).__module__ for value in registries]

        assert modules[0] != modules[1]
        await registries[first_to_close].aclose()
        remaining = 1 - first_to_close
        assert modules[first_to_close] not in sys.modules
        assert modules[remaining] in sys.modules
        assert registries[remaining]["ext.isolated"].value == "live"

        await registries[remaining].aclose()
        assert modules[remaining] not in sys.modules

    def test_underscore_files_skipped(self, registry, tmp_path):
        """Files starting with _ are not loaded."""
        skill_file = tmp_path / "_private.py"
        skill_file.write_text(
            textwrap.dedent("""
            from aster.skill import Skill
            class Priv(Skill): pass
        """)
        )
        registry.discover_skills_dirs([tmp_path])
        assert "ext._private" not in registry.loaded()

    def test_text_skill_discovered(self, registry, agent, tmp_path):
        """A directory with SKILL.md is discovered as cmd.<id>."""
        skill_dir = tmp_path / "my-cmd"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: my-cmd\ndescription: A test command\n---\nDo the thing.\n"
        )
        registry.discover_skills_dirs([tmp_path])
        assert "cmd.my-cmd" in registry.loaded()

    @pytest.mark.parametrize("entry_names", [("a_b", "a-b"), ("a-b", "a_b")])
    def test_normalized_text_skill_collision_is_stable_across_directory_order(
        self, registry, tmp_path, monkeypatch, caplog, entry_names
    ):
        for name in entry_names:
            skill_dir = tmp_path / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: Test {name}.\n---\nUse {name}.\n",
                encoding="utf-8",
            )
        original_iterdir = Path.iterdir

        def ordered_entries(path):
            if path == tmp_path:
                return iter(tmp_path / name for name in entry_names)
            return original_iterdir(path)

        with monkeypatch.context() as patcher:
            patcher.setattr(Path, "iterdir", ordered_entries)
            with caplog.at_level("WARNING", logger="aster.skill_registry"):
                registry.discover_skills_dirs([tmp_path])

        selected = registry["cmd.a-b"]
        assert isinstance(selected, TextSkill)
        assert selected.source_dir == (tmp_path / "a-b").resolve()
        assert "Use a-b." in type(selected).__doc__
        assert registry.loaded() == ["cmd.a-b"]
        assert len(caplog.records) == 1
        message = caplog.records[0].getMessage()
        assert "cmd.a-b" in message
        assert str((tmp_path / "a-b").resolve()) in message
        assert str((tmp_path / "a_b").resolve()) in message

    @pytest.mark.parametrize("root_names", [("z-user", "a-project"), ("a-project", "z-user")])
    def test_duplicate_text_skill_roots_keep_declared_priority_and_warn(
        self, registry, tmp_path, caplog, root_names
    ):
        roots = [tmp_path / name for name in root_names]
        for root in roots:
            skill_dir = root / "triage"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: triage\ndescription: From {root.name}.\n---\nUse {root.name}.\n",
                encoding="utf-8",
            )

        with caplog.at_level("WARNING", logger="aster.skill_registry"):
            registry.discover_skills_dirs(roots)

        selected = registry["cmd.triage"]
        assert isinstance(selected, TextSkill)
        assert selected.source_dir == (roots[0] / "triage").resolve()
        assert f"Use {roots[0].name}." in type(selected).__doc__
        assert len(caplog.records) == 1
        message = caplog.records[0].getMessage()
        assert "cmd.triage" in message
        assert str((roots[0] / "triage").resolve()) in message
        assert str((roots[1] / "triage").resolve()) in message

        caplog.clear()
        registry.discover_skills_dirs([roots[0]])
        assert not caplog.records

    def test_nonexistent_dir_skipped(self, registry):
        """Non-existent directories are silently skipped."""
        registry.discover_skills_dirs([Path("/nonexistent/path")])
        # Should not raise

    def test_broken_python_file_skipped(self, registry, tmp_path):
        """A .py file that fails to import is skipped with warning."""
        skill_file = tmp_path / "broken.py"
        skill_file.write_text("raise RuntimeError('boom')")
        registry.discover_skills_dirs([tmp_path])
        assert "ext.broken" not in registry.loaded()


# ---------------------------------------------------------------------------
# Tests: discover_libs
# ---------------------------------------------------------------------------


class TestDiscoverLibs:
    @pytest.mark.asyncio
    async def test_cancelled_shutdown_releases_package_modules(self, tmp_path, monkeypatch):
        import asyncio

        for root in (tmp_path / "first", tmp_path / "second"):
            package = root / "cancelled_close_workflow"
            package.mkdir(parents=True)
            (package / "pyproject.toml").write_text('[project]\nname = "cancelled-close"\n')
            (package / "__init__.py").write_text(
                "from aster.skill import Skill\nclass WorkflowSkill(Skill):\n    pass\n"
            )
        first = SkillRegistry(_FakeAgent())
        replacement = SkillRegistry(_FakeAgent())
        first.discover_libs(tmp_path / "first")
        started = asyncio.Event()

        async def detach():
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(first["local.cancelled_close_workflow"], "detach", detach)
        task = asyncio.create_task(first.aclose())
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert "cancelled_close_workflow" not in sys.modules
            replacement.discover_libs(tmp_path / "second")
            assert replacement.loaded() == ["local.cancelled_close_workflow"]
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await first.aclose()
            await replacement.aclose()

    @pytest.mark.parametrize("failure", ["reserved-attr", "attach"])
    @pytest.mark.parametrize("existing_owner", [False, True])
    def test_failed_registration_restores_modules_and_package_ownership(
        self, tmp_path, monkeypatch, failure, existing_owner
    ):
        def write_library(root: Path) -> Path:
            lib_dir = root / "workflow-lib"
            package = lib_dir / "src" / "failed_register_workflow"
            package.mkdir(parents=True)
            (lib_dir / "pyproject.toml").write_text(
                '[project.entry-points."aster.skills"]\n'
                '"test.workflow" = "failed_register_workflow:WorkflowSkill"\n'
            )
            (package / "__init__.py").write_text(
                "from aster.skill import Skill\n"
                "from .helper import VALUE\n"
                "class WorkflowSkill(Skill):\n"
                "    value = VALUE\n"
                "    def attach(self, agent):\n"
                "        if getattr(agent, 'reject_attach', False):\n"
                "            raise RuntimeError('attach failed')\n"
                "        super().attach(agent)\n"
            )
            (package / "helper.py").write_text(f"VALUE = {root.name!r}\n")
            return lib_dir

        first_root = tmp_path / "first"
        second_root = tmp_path / "second"
        lib_dir = write_library(first_root)
        write_library(second_root)
        for name in ("failed_register_workflow", "failed_register_workflow.helper"):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        owner = SkillRegistry(_FakeAgent())
        rejected_agent = _FakeAgent()
        rejected_agent.reject_attach = failure == "attach"
        rejected = SkillRegistry(rejected_agent)
        replacement = SkillRegistry(_FakeAgent())
        try:
            if existing_owner:
                owner.discover_libs(first_root)
            previous = {
                name: sys.modules[name]
                for name in ("failed_register_workflow", "failed_register_workflow.helper")
            }
            if failure == "reserved-attr":
                (lib_dir / "pyproject.toml").write_text(
                    '[project.entry-points."aster.skills"]\n'
                    '"test.runtime" = "failed_register_workflow:WorkflowSkill"\n'
                )

            rejected.discover_libs(first_root)

            assert rejected.loaded() == []
            assert all(sys.modules[name] is module for name, module in previous.items())
            if existing_owner:
                assert owner["test.workflow"].value == "first"
                with pytest.raises(SkillPackageConflictError):
                    replacement.discover_libs(second_root)
                owner.close()
            replacement.discover_libs(second_root)
            assert replacement["test.workflow"].value == "second"
        finally:
            owner.close()
            rejected.close()
            replacement.close()

    def test_conflicting_package_names_from_different_library_dirs_are_rejected(self, tmp_path):
        def write_library(root: Path, value: str) -> Path:
            lib_dir = root / "workflow-lib"
            package = lib_dir / "src" / "shared_workflow"
            package.mkdir(parents=True)
            (lib_dir / "pyproject.toml").write_text(
                '[project]\nname = "workflow-distribution"\n\n'
                '[project.entry-points."aster.skills"]\n'
                '"test.workflow" = "shared_workflow:WorkflowSkill"\n'
            )
            (package / "__init__.py").write_text(
                "from aster.skill import Skill\n\n"
                "class WorkflowSkill(Skill):\n"
                f"    value = {value!r}\n"
            )
            return root

        first_root = write_library(tmp_path / "first", "first")
        second_root = write_library(tmp_path / "second", "second")
        first = SkillRegistry(_FakeAgent())
        second = SkillRegistry(_FakeAgent())
        try:
            first.discover_libs(first_root)
            with pytest.raises(SkillPackageConflictError, match="shared_workflow"):
                second.discover_libs(second_root)

            assert first["test.workflow"].value == "first"
            assert second.loaded() == []
        finally:
            first.close()
            second.close()

    @pytest.mark.parametrize("export", ["WorkflowSkill", "skill"])
    @pytest.mark.parametrize("helper", ["helper", "helpers.helper"])
    def test_same_library_dir_creates_distinct_agent_local_objects(self, tmp_path, export, helper):
        lib_dir = tmp_path / "workflow-lib"
        package = lib_dir / "src" / "reference_workflow"
        package.mkdir(parents=True)
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "workflow"\n\n'
            '[project.entry-points."aster.skills"]\n'
            f'"test.workflow" = "reference_workflow:{export}"\n'
        )
        (package / "__init__.py").write_text(
            "from aster.skill import Skill\n\n"
            "class WorkflowSkill(Skill):\n"
            "    value = 'shared'\n"
            "    def lazy_value(self):\n"
            f"        from .{helper} import VALUE\n"
            "        return VALUE\n"
            "skill = WorkflowSkill()\n"
        )
        helper_path = package.joinpath(*helper.split(".")).with_suffix(".py")
        helper_path.parent.mkdir(exist_ok=True)
        helper_path.write_text("VALUE = 'helper'\n")
        first = SkillRegistry(_FakeAgent())
        second = SkillRegistry(_FakeAgent())
        try:
            first.discover_libs(tmp_path)
            second.discover_libs(tmp_path)

            assert first["test.workflow"] is not second["test.workflow"]
            assert "reference_workflow" in sys.modules
            assert second["test.workflow"].lazy_value() == "helper"
            first.close()
            assert "reference_workflow" in sys.modules
            assert second["test.workflow"].value == "shared"
            assert second["test.workflow"].lazy_value() == "helper"
        finally:
            first.close()
            second.close()
        assert not any(
            name == "reference_workflow" or name.startswith("reference_workflow.")
            for name in sys.modules
        )

    def test_last_close_restores_previous_modules_and_preserves_replacements(
        self, registry, tmp_path, monkeypatch
    ):
        package = tmp_path / "restore_workflow"
        package.mkdir()
        (package / "__init__.py").write_text(
            "from aster.skill import Skill\n"
            "from . import replaced\n"
            "class WorkflowSkill(Skill):\n    pass\n"
        )
        (package / "replaced.py").write_text("VALUE = 'loaded'\n")
        previous = ModuleType("restore_workflow")
        previous_helper = ModuleType("restore_workflow.previous_helper")
        replacement = ModuleType("restore_workflow.replaced")
        monkeypatch.setitem(sys.modules, "restore_workflow", previous)
        monkeypatch.setitem(sys.modules, "restore_workflow.previous_helper", previous_helper)
        monkeypatch.setitem(
            sys.modules, "restore_workflow.replaced", ModuleType(replacement.__name__)
        )

        registry._import_lib(package, "restore_workflow")
        sys.modules["restore_workflow.replaced"] = replacement
        registry.close()

        assert sys.modules["restore_workflow"] is previous
        assert sys.modules["restore_workflow.previous_helper"] is previous_helper
        assert sys.modules["restore_workflow.replaced"] is replacement

    @pytest.mark.asyncio
    async def test_each_agent_reloads_its_own_package_object(self, tmp_path):
        lib_dir = tmp_path / "shared-lib"
        package = lib_dir / "src" / "shared_reload_workflow"
        package.mkdir(parents=True)
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "shared-reload"\n\n'
            '[project.entry-points."aster.skills"]\n'
            '"test.shared" = "shared_reload_workflow:SharedSkill"\n'
        )
        (package / "__init__.py").write_text(
            "from aster.skill import Skill\nclass SharedSkill(Skill):\n    value = 'old'\n"
        )
        first = SkillRegistry(_FakeAgent())
        second = SkillRegistry(_FakeAgent())
        first.discover_libs(tmp_path)
        second.discover_libs(tmp_path)
        try:
            assert first["test.shared"].value == "old"
            assert second["test.shared"].value == "old"

            module = package / "__init__.py"
            module.write_text(
                "from aster.skill import Skill\n"
                "class SharedSkill(Skill):\n    value = 'new-version'\n"
            )
            stat = module.stat()
            import os

            os.utime(module, (stat.st_atime + 2, stat.st_mtime + 2))

            assert await first.reload("test.shared") == "Reloaded test.shared (self.shared)"
            assert first["test.shared"].value == "new-version"
            assert second["test.shared"].value == "old"

            assert await second.reload("test.shared") == "Reloaded test.shared (self.shared)"
            assert first["test.shared"].value == "new-version"
            assert second["test.shared"].value == "new-version"
            assert first["test.shared"] is not second["test.shared"]
        finally:
            await first.aclose()
            await second.aclose()

    def test_direct_module_entry_point_layout_is_importable(self, registry, tmp_path):
        lib_dir = tmp_path / "workflow-lib"
        lib_dir.mkdir()
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "direct-workflow"\n\n'
            '[project.entry-points."aster.skills"]\n'
            '"test.direct" = "direct_workflow:DirectSkill"\n'
        )
        (lib_dir / "direct_workflow.py").write_text(
            "from aster.skill import Skill\nclass DirectSkill(Skill):\n    value = 'direct'\n"
        )

        registry.discover_libs(tmp_path)

        assert registry["test.direct"].value == "direct"

    def test_package_with_same_named_module_preserves_package_precedence(self, registry, tmp_path):
        lib_dir = tmp_path / "worktrees"
        lib_dir.mkdir()
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "worktrees"\n\n'
            '[project.entry-points."aster.skills"]\n'
            '"test.worktrees" = "worktrees.worktrees:Worktrees"\n'
        )
        (lib_dir / "__init__.py").write_text("")
        (lib_dir / "worktrees.py").write_text(
            "from aster.skill import Skill\nclass Worktrees(Skill):\n    value = 'package'\n"
        )

        registry.discover_libs(tmp_path)

        assert registry["test.worktrees"].value == "package"
        assert type(registry["test.worktrees"]).__module__ == "worktrees.worktrees"

    def test_entry_point_target_controls_import_package_and_class(self, registry, agent, tmp_path):
        """Checkout, distribution, module, and Skill class names may all differ."""
        lib_dir = tmp_path / "workflow-lib"
        package = lib_dir / "src" / "actual_workflow" / "commands"
        package.mkdir(parents=True)
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "workflow-distribution"\n\n'
            '[project.entry-points."aster.skills"]\n'
            '"nvzurich.workflow" = "actual_workflow.commands:WorkflowSkill"\n'
        )
        (package.parent / "__init__.py").write_text("")
        (package / "__init__.py").write_text(
            "from aster.skill import Skill\n\nclass WorkflowSkill(Skill):\n    pass\n"
        )

        registry.discover_libs(tmp_path)

        assert "nvzurich.workflow" in registry.loaded()
        assert type(registry["nvzurich.workflow"]).__module__ == "actual_workflow.commands"
        assert agent.workflow is registry["nvzurich.workflow"]

    def test_lib_with_pyproject_discovered(self, registry, agent, tmp_path):
        """A library with pyproject.toml and Skill subclass is registered."""
        lib_dir = tmp_path / "my_lib"
        lib_dir.mkdir()
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "my-lib"\n\n'
            '[project.entry-points."aster.skills"]\n'
            '"local.my_lib" = "my_lib:MyLibSkill"\n'
        )
        (lib_dir / "__init__.py").write_text(
            'from aster.skill import Skill\n\nclass MyLibSkill(Skill):\n    """A library skill."""\n'
        )
        registry.discover_libs(tmp_path)
        assert "local.my_lib" in registry.loaded()

    def test_dir_without_pyproject_skipped(self, registry, tmp_path):
        """Directories without pyproject.toml are skipped."""
        lib_dir = tmp_path / "no_pyproject"
        lib_dir.mkdir()
        (lib_dir / "__init__.py").write_text("x = 1")
        registry.discover_libs(tmp_path)
        assert registry.loaded() == []

    def test_nonexistent_libs_path(self, registry):
        """Non-existent libs_path is silently handled."""
        registry.discover_libs(Path("/nonexistent"))
        # Should not raise

    def test_already_loaded_lib_skipped(self, registry, agent, tmp_path):
        """A library already loaded is not re-imported."""
        lib_dir = tmp_path / "dup_lib"
        lib_dir.mkdir()
        (lib_dir / "pyproject.toml").write_text(
            textwrap.dedent("""
            [project]
            name = "dup-lib"
        """)
        )
        (lib_dir / "__init__.py").write_text(
            textwrap.dedent("""
            from aster.skill import Skill
            class DupSkill(Skill): pass
        """)
        )
        # Pre-register to simulate already loaded
        registry.register("local.dup_lib", FakeSkill())
        registry.discover_libs(tmp_path)
        # Should not have re-loaded (still the FakeSkill instance)
        assert isinstance(agent.dup_lib, FakeSkill)


# ---------------------------------------------------------------------------
# Tests: _resolve_deps
# ---------------------------------------------------------------------------


class TestResolveDeps:
    def test_resolves_single_dependency(self, agent):
        """A skill with requires=('aster.base',) triggers loading of its dep."""
        ep_base = MagicMock()
        ep_base.name = "aster.base"
        ep_base.load.return_value = FakeSkill

        with patch("aster.skill_registry.entry_points", return_value=[ep_base]):
            reg = SkillRegistry(agent)

        dep_skill = DepSkill()
        reg.register("aster.dep", dep_skill)
        reg._resolve_deps("aster.dep")
        assert "aster.base" in reg.loaded()

    def test_cycle_detection(self, registry, agent):
        """Circular dependencies don't infinite-loop."""

        class CycleA(Skill):
            requires = ("aster.cycle_b",)

        class CycleB(Skill):
            requires = ("aster.cycle_a",)

        registry.register("aster.cycle_a", CycleA())
        registry.register("aster.cycle_b", CycleB())
        # Should not raise or loop forever
        registry._resolve_deps("aster.cycle_a")

    def test_missing_dep_warns(self, registry, agent):
        """Missing dependency logs a warning but doesn't crash."""
        skill = DepSkill()  # requires ('aster.base',)
        registry.register("aster.needy", skill)
        # aster.base is not discovered — should warn, not crash
        registry._resolve_deps("aster.needy")
        assert "aster.base" not in registry.loaded()


class TestDeterministicLoadOrder:
    def test_load_sorts_unrelated_matches(self):
        loaded: list[str] = []

        class RecordingEntryPoint:
            def __init__(self, name: str):
                self.name = name

            def load(self):
                loaded.append(self.name)
                return FakeSkill

        entries = [
            RecordingEntryPoint("test.zulu"),
            RecordingEntryPoint("test.alpha"),
        ]
        with patch("aster.skill_registry.entry_points", return_value=entries):
            value = SkillRegistry(_FakeAgent())
        try:
            value.load(["test.*"])
            assert loaded == ["test.alpha", "test.zulu"]
        finally:
            value.close()


# ---------------------------------------------------------------------------
# Tests: reload
# ---------------------------------------------------------------------------


class TestReload:
    @pytest.mark.asyncio
    async def test_cancelled_reload_cannot_reclaim_package_after_close(self, tmp_path, monkeypatch):
        import asyncio
        import threading

        for root in (tmp_path / "first", tmp_path / "second"):
            lib_dir = root / "workflow-lib"
            package = lib_dir / "src" / "cancelled_reload_workflow"
            package.mkdir(parents=True)
            (lib_dir / "pyproject.toml").write_text(
                '[project.entry-points."aster.skills"]\n'
                '"test.workflow" = "cancelled_reload_workflow:WorkflowSkill"\n'
            )
            (package / "__init__.py").write_text(
                "from aster.skill import Skill\nclass WorkflowSkill(Skill):\n"
                f"    value = {root.name!r}\n"
            )
        first = SkillRegistry(_FakeAgent())
        replacement = SkillRegistry(_FakeAgent())
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        original_import = first._import_lib

        def delayed_import(*args, **kwargs):
            started.set()
            try:
                assert release.wait(10)
                return original_import(*args, **kwargs)
            finally:
                finished.set()

        first.discover_libs(tmp_path / "first")
        monkeypatch.setattr(first, "_import_lib", delayed_import)
        task = asyncio.create_task(first.reload("test.workflow"))
        try:
            assert await asyncio.to_thread(started.wait, 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await first.aclose()
            release.set()
            assert await asyncio.to_thread(finished.wait, 10)

            assert "cancelled_reload_workflow" not in sys.modules
            replacement.discover_libs(tmp_path / "second")
            assert replacement["test.workflow"].value == "second"
        finally:
            release.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if started.is_set():
                assert await asyncio.to_thread(finished.wait, 10)
            await first.aclose()
            await replacement.aclose()

    @pytest.mark.asyncio
    async def test_each_agent_reloads_its_own_text_skill(self, tmp_path):
        skill_dir = tmp_path / "demo"
        skill_dir.mkdir()
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("---\nname: demo\ndescription: old description\n---\nold body\n")
        first = SkillRegistry(_FakeAgent())
        second = SkillRegistry(_FakeAgent())
        first.discover_skills_dirs([tmp_path])
        second.discover_skills_dirs([tmp_path])
        try:
            skill_md.write_text("---\nname: demo\ndescription: new description\n---\nnew body\n")

            assert await first.reload("cmd.demo") == "Reloaded cmd.demo (self.demo)"
            assert first["cmd.demo"].description == "new description"
            assert second["cmd.demo"].description == "old description"

            assert await second.reload("cmd.demo") == "Reloaded cmd.demo (self.demo)"
            assert second["cmd.demo"].description == "new description"
            assert first["cmd.demo"] is not second["cmd.demo"]
        finally:
            await first.aclose()
            await second.aclose()

    @pytest.mark.asyncio
    async def test_each_agent_reloads_its_own_standalone_python_skill(self, tmp_path):
        import os

        skill_file = tmp_path / "demo.py"
        skill_file.write_text(
            "from aster.skill import Skill\nclass Demo(Skill):\n    value = 'old'\n"
        )
        first = SkillRegistry(_FakeAgent())
        second = SkillRegistry(_FakeAgent())
        first.discover_skills_dirs([tmp_path])
        second.discover_skills_dirs([tmp_path])
        first_module = type(first["ext.demo"]).__module__
        second_module = type(second["ext.demo"]).__module__
        try:
            skill_file.write_text(
                "from aster.skill import Skill\nclass Demo(Skill):\n    value = 'new'\n"
            )
            stat = skill_file.stat()
            os.utime(skill_file, (stat.st_atime + 2, stat.st_mtime + 2))

            assert await first.reload("ext.demo") == "Reloaded ext.demo (self.demo)"
            assert first["ext.demo"].value == "new"
            assert second["ext.demo"].value == "old"
            assert first_module not in sys.modules
            assert second_module in sys.modules

            assert await second.reload("ext.demo") == "Reloaded ext.demo (self.demo)"
            assert second["ext.demo"].value == "new"
            assert second_module not in sys.modules
            assert first["ext.demo"] is not second["ext.demo"]
        finally:
            await first.aclose()
            await second.aclose()

    @pytest.mark.asyncio
    async def test_nested_entry_point_module_reloads_its_declared_skill(self, registry, tmp_path):
        lib_dir = tmp_path / "nested-lib"
        package = lib_dir / "src" / "nested_reload_workflow"
        package.mkdir(parents=True)
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "nested-reload"\n\n'
            '[project.entry-points."aster.skills"]\n'
            '"test.nested" = "nested_reload_workflow.commands:NestedSkill"\n'
        )
        (package / "__init__.py").write_text("")
        commands = package / "commands.py"
        commands.write_text(
            "from aster.skill import Skill\nclass NestedSkill(Skill):\n    value = 'old'\n"
        )
        registry.discover_libs(tmp_path)
        assert registry["test.nested"].value == "old"
        commands.write_text(
            "from aster.skill import Skill\nclass NestedSkill(Skill):\n    value = 'new-version'\n"
        )
        stat = commands.stat()
        commands.touch()
        import os

        os.utime(commands, (stat.st_atime + 2, stat.st_mtime + 2))

        result = await registry.reload("test.nested")

        assert result == "Reloaded test.nested (self.nested)"
        assert registry["test.nested"].value == "new-version"

    @pytest.mark.asyncio
    async def test_shutdown_detaches_later_skills_before_their_dependencies(self):
        seen: list[str] = []

        class Dependency(Skill):
            def detach(self):
                seen.append("dependency")
                super().detach()

        class Dependent(Skill):
            def detach(self):
                assert hasattr(self._agent, "dependency")
                seen.append("dependent")
                super().detach()

        agent = _FakeAgent()
        value = SkillRegistry(agent)
        value.register("test.dependency", Dependency())
        value.register("test.dependent", Dependent())

        await value.aclose()

        assert seen == ["dependent", "dependency"]

    @pytest.mark.asyncio
    async def test_shutdown_detaches_auto_loaded_dependent_before_requirement(self):
        seen: list[str] = []

        class Requirement(Skill):
            def detach(self):
                seen.append("requirement")
                super().detach()

        class Dependent(Skill):
            requires = ("test.requirement",)

            def detach(self):
                assert hasattr(self._agent, "requirement")
                seen.append("dependent")
                super().detach()

        requirement_ep = MagicMock()
        requirement_ep.name = "test.requirement"
        requirement_ep.load.return_value = Requirement
        agent = _FakeAgent()
        with patch("aster.skill_registry.entry_points", return_value=[requirement_ep]):
            value = SkillRegistry(agent)
        value.register("test.dependent", Dependent())
        value.activate(["test.dependent"])
        assert value._load_order == ["test.dependent", "test.requirement"]

        await value.aclose()

        assert seen == ["dependent", "requirement"]

    @pytest.mark.asyncio
    async def test_failed_package_reload_restores_lazy_submodule_imports(self, registry, tmp_path):
        lib_dir = tmp_path / "lazy-lib"
        package = lib_dir / "src" / "lazy_reload_workflow"
        package.mkdir(parents=True)
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "lazy-reload"\n\n'
            '[project.entry-points."aster.skills"]\n'
            '"test.lazy" = "lazy_reload_workflow:LazySkill"\n'
        )
        init = package / "__init__.py"
        init.write_text(
            "from aster.skill import Skill\n\n"
            "class LazySkill(Skill):\n"
            "    def value(self):\n"
            "        from lazy_reload_workflow.helper import VALUE\n"
            "        return VALUE\n"
        )
        (package / "helper.py").write_text("VALUE = 'still-works'\n")
        registry.discover_libs(tmp_path)
        old_skill = registry["test.lazy"]
        init.write_text("this is invalid Python !!!\n")

        result = await registry.reload("test.lazy")

        assert result.startswith("Reload failed for test.lazy:")
        assert registry["test.lazy"] is old_skill
        assert old_skill.value() == "still-works"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("constructor", ["runtime-error", "requires-argument"])
    async def test_failed_skill_swap_restores_previous_package_tree(
        self, registry, tmp_path, constructor
    ):
        lib_dir = tmp_path / "swap-lib"
        package = lib_dir / "src" / "swap_reload_workflow"
        package.mkdir(parents=True)
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "swap-reload"\n\n'
            '[project.entry-points."aster.skills"]\n'
            '"test.swap" = "swap_reload_workflow:SwapSkill"\n'
        )
        init = package / "__init__.py"
        init.write_text(
            "from aster.skill import Skill\n\n"
            "class SwapSkill(Skill):\n"
            "    def value(self):\n"
            "        from swap_reload_workflow.helper import VALUE\n"
            "        return VALUE\n"
        )
        helper = package / "helper.py"
        helper.write_text("VALUE = 'old-code'\n")
        registry.discover_libs(tmp_path)
        old_skill = registry["test.swap"]
        assert old_skill.value() == "old-code"
        old_package = sys.modules["swap_reload_workflow"]
        old_helper = sys.modules["swap_reload_workflow.helper"]
        helper.write_text("VALUE = 'replacement-code'\n")
        if constructor == "runtime-error":
            failed_constructor = (
                "    def __init__(self):\n        raise RuntimeError('new constructor failed')\n"
            )
        else:
            failed_constructor = (
                "    def __init__(self, required):\n        self.required = required\n"
            )
        init.write_text(
            "from aster.skill import Skill\n\nclass SwapSkill(Skill):\n" + failed_constructor
        )

        result = await registry.reload("test.swap")

        assert result.startswith("Reload failed for test.swap:")
        assert registry["test.swap"] is old_skill
        assert sys.modules["swap_reload_workflow"] is old_package
        assert sys.modules["swap_reload_workflow.helper"] is old_helper
        assert old_skill.value() == "old-code"

        init.write_text(
            "from aster.skill import Skill\n\n"
            "class SwapSkill(Skill):\n"
            "    def value(self):\n"
            "        return 'recovered'\n"
        )
        stat = init.stat()
        import os

        os.utime(init, (stat.st_atime + 2, stat.st_mtime + 2))
        assert await registry.reload("test.swap") == "Reloaded test.swap (self.swap)"
        assert registry["test.swap"].value() == "recovered"

    @pytest.mark.asyncio
    async def test_failed_source_package_attach_restores_previous_package_tree(
        self, registry, tmp_path
    ):
        lib_dir = tmp_path / "attach-lib"
        package = lib_dir / "src" / "attach_reload_workflow"
        package.mkdir(parents=True)
        (lib_dir / "pyproject.toml").write_text(
            '[project]\nname = "attach-reload"\n\n'
            '[project.entry-points."aster.skills"]\n'
            '"test.attach" = "attach_reload_workflow:AttachSkill"\n'
        )
        init = package / "__init__.py"
        init.write_text(
            "from aster.skill import Skill\nclass AttachSkill(Skill):\n    value = 'old'\n"
        )
        registry.discover_libs(tmp_path)
        old_skill = registry["test.attach"]
        old_package = sys.modules["attach_reload_workflow"]
        init.write_text(
            "from aster.skill import Skill\n"
            "class AttachSkill(Skill):\n"
            "    value = 'new'\n"
            "    def attach(self, agent):\n"
            "        raise RuntimeError('attach failed')\n"
        )

        result = await registry.reload("test.attach")

        assert result == "Reload failed for test.attach: attach failed"
        assert registry["test.attach"] is old_skill
        assert sys.modules["attach_reload_workflow"] is old_package
        assert old_skill.value == "old"

    @pytest.mark.asyncio
    async def test_reload_not_loaded_raises(self, registry):
        """Reloading an unknown skill raises loudly instead of silently no-op'ing (issue 250)."""
        with pytest.raises(KeyError):
            await registry.reload("aster.nonexistent")

    @pytest.mark.asyncio
    async def test_reload_all_loaded(self, registry, agent):
        """reload() without args reloads all loaded skills."""
        registry.register("aster.a", FakeSkill())
        registry.register("aster.b", FakeSkill())
        result = await registry.reload()
        # Should attempt to reload both — result is a string summary
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_reload_bare_leaf_resolves_to_fq_name(self, registry):
        """A bare leaf name resolves to its fully-qualified skill (issue 250)."""
        registry.register("nvzurich.agent_mesh", FakeSkill())
        called = {}

        async def fake(name):
            called["name"] = name
            return "ok"

        registry._reload_one = fake
        result = await registry.reload("agent_mesh")
        assert called["name"] == "nvzurich.agent_mesh"
        assert result == "ok"

    @pytest.mark.asyncio
    async def test_reload_glob_resolves_single_match(self, registry):
        """An fnmatch glob that hits exactly one loaded skill is accepted."""
        registry.register("nvzurich.agent_mesh", FakeSkill())
        called = {}

        async def fake(name):
            called["name"] = name
            return "ok"

        registry._reload_one = fake
        await registry.reload("nvzurich.*")
        assert called["name"] == "nvzurich.agent_mesh"

    @pytest.mark.asyncio
    async def test_reload_ambiguous_leaf_raises(self, registry):
        """A leaf that matches more than one loaded skill fails loudly."""
        registry.register("nvzurich.shell", FakeSkill())
        registry.register("aster.shell", FakeSkill())
        with pytest.raises(ValueError):
            await registry.reload("shell")

    @pytest.mark.asyncio
    async def test_reload_ambiguous_glob_raises(self, registry):
        """A glob that matches more than one loaded skill fails loudly."""
        registry.register("nvzurich.shell", FakeSkill())
        registry.register("nvzurich.agent_mesh", FakeSkill())
        with pytest.raises(ValueError):
            await registry.reload("nvzurich.*")

    @pytest.mark.asyncio
    async def test_reload_hyphenated_leaf_resolves(self, registry):
        """A hyphenated leaf query resolves a skill keyed with an underscore leaf (issue 250)."""
        registry.register("nvzurich.agent_mesh", FakeSkill())
        called = {}

        async def fake(name):
            called["name"] = name
            return "ok"

        registry._reload_one = fake
        await registry.reload("agent-mesh")
        assert called["name"] == "nvzurich.agent_mesh"

    @pytest.mark.asyncio
    async def test_reload_exact_fq_name_takes_precedence(self, registry):
        """An exact FQ name reloads that skill even when a leaf would be ambiguous."""
        registry.register("nvzurich.shell", FakeSkill())
        registry.register("aster.shell", FakeSkill())
        called = {}

        async def fake(name):
            called["name"] = name
            return "ok"

        registry._reload_one = fake
        await registry.reload("aster.shell")
        assert called["name"] == "aster.shell"
