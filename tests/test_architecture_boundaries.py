# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AST-based architecture boundary checks for the Aster workspace.

Enforces unidirectional layering between:
- L0 foundations (``aster._redaction``, ``aster.errors``, ``aster.agentdoc``, ``aster.mcp``)
- L1 core framework (``src/aster``)
- L2/L3 sibling packages (``packages/aster-{acp,cli,memory,bench}``, ``util/eval_pipeline``)
  and peripheral subpackages (``viewer``, ``trace_explorer``, ``atif``, ``nemo_relay_middleware``)

Legacy cycles and cross-package private imports are tracked in explicit ratchet
sets: new violations fail immediately, and stale entries fail once fixed so
debt only moves downward.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ASTER_SRC = REPO_ROOT / "src" / "aster"

L3_PERIPHERAL_SUBPACKAGES = frozenset(
    {
        "atif",
        "nemo_relay_middleware",
        "trace_explorer",
        "viewer",
    }
)

SIBLING_WORKSPACE_PACKAGES = frozenset(
    {
        "aster_acp",
        "aster_bench",
        "aster_cli",
        "aster_memory",
        "eval_pipeline",
    }
)

# Only the L3 trace viewer may inspect aster_memory directly.
_ALLOWED_SIBLING_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("viewer/memory_routes.py", "aster_memory"),
    }
)

# Allowed intra-aster import targets (subpackages or top-level modules) for L0 foundations.
_L0_ALLOWED_ASTER_DEPS: dict[str, frozenset[str]] = {
    "agentdoc": frozenset({"_forward_refs", "_version"}),
    "errors": frozenset({"agentdoc", "config"}),
    "mcp": frozenset({"paths", "secrets"}),
}

# Workspace sibling source roots audited by the private-import ratchet.
_WORKSPACE_SRC_ROOTS: tuple[tuple[str, Path], ...] = (
    ("aster-acp", REPO_ROOT / "packages" / "aster-acp" / "src"),
    ("aster-bench", REPO_ROOT / "packages" / "aster-bench" / "src"),
    ("aster-cli", REPO_ROOT / "packages" / "aster-cli" / "src"),
    ("aster-memory", REPO_ROOT / "packages" / "aster-memory" / "src"),
    ("eval_pipeline", REPO_ROOT / "util" / "eval_pipeline" / "src"),
)

# Existing bidirectional subpackage cycles in src/aster/ (ratchet: shrink only).
_LEGACY_SUBPACKAGE_CYCLES: frozenset[tuple[str, str]] = frozenset(
    {
        ("agents", "unifiedllm"),
        ("config", "runtime"),
        ("config", "strategies"),
        ("config", "unifiedllm"),
        ("context_blocks", "runtime"),
        ("decisions", "runtime"),
        ("decisions", "unifiedllm"),
        ("runtime", "storage"),
        ("runtime", "strategies"),
        ("runtime", "tools"),
        ("runtime", "tracing"),
        ("runtime", "unifiedllm"),
        ("strategies", "unifiedllm"),
        ("trace_explorer", "viewer"),
    }
)

# Existing private aster imports from workspace packages (ratchet: shrink only).
# Tuple format: (workspace_pkg_name, imported_module, imported_symbol)
_LEGACY_WORKSPACE_PRIVATE_IMPORTS: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("aster-acp", "aster.runtime.actor", "_stderr_buffer_var"),
        ("aster-acp", "aster.tools._atomic_file", "atomic_write_text"),
        ("aster-acp", "aster.tools._bounded_io", "FileTooLargeError"),
        ("aster-acp", "aster.tools._bounded_io", "read_line_range"),
        ("aster-acp", "aster.tools._bounded_io", "read_whole_file_checked"),
        ("aster-bench", "aster._platform", "is_native_windows"),
        ("aster-bench", "aster.agentdoc._visibility", "is_hidden_field"),
        ("aster-cli", "aster._platform", "PosixOnlyFeatureError"),
        ("aster-cli", "aster._platform", "is_native_windows"),
        ("aster-cli", "aster._version", "__version__"),
        ("aster-cli", "aster.agentdoc._truncating_stream", "TruncatingStringIO"),
        ("aster-cli", "aster.tools._atomic_file", "_windows_open"),
        ("aster-cli", "aster.tools._bash_session", "BashSession"),
        ("aster-cli", "aster.tools._results", "StreamDone"),
        ("aster-cli", "aster.tools._results", "StreamEvent"),
        ("aster-cli", "aster.tracing._viewer_auth", "apply_viewer_auth"),
        ("aster-cli", "aster.unifiedllm.connect._diagnostics", "installation_context"),
        ("aster-cli", "aster.unifiedllm.connect._diagnostics", "scrub_report"),
        ("aster-cli", "aster.unifiedllm.connect._reasoning", "native_levels"),
        ("aster-cli", "aster.unifiedllm.connect._records", "TYPED_TEXT_BASELINE"),
        ("aster-cli", "aster.unifiedllm.connect._records", "check_status"),
        ("aster-cli", "aster.unifiedllm.connect._records", "public_record"),
        ("aster-cli", "aster.unifiedllm.connect._records", "text_baseline_passed"),
        ("aster-cli", "aster.unifiedllm.connect._server_details", "listing_facts"),
        ("aster-cli", "aster.unifiedllm.connect._server_details", "openrouter_facts"),
        ("aster-cli", "aster.unifiedllm.connect._server_details", "positive_integer"),
        ("aster-cli", "aster.unifiedllm.connect._verification", "save_verification"),
        ("aster-memory", "aster.runtime.middleware", "_AGENT_RESULT_NOT_SET"),
        ("eval_pipeline", "aster.tracing._hooks_impl", "_get_active_spans"),
        ("eval_pipeline", "aster.tracing._viewer_auth", "apply_viewer_auth"),
        ("eval_pipeline", "aster.unifiedllm.registry", "_registry_lock"),
        ("eval_pipeline", "aster.viewer", "_ingest"),
    }
)


def _iter_prod_py_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "tests" not in p.relative_to(root).parts)


def _imported_modules(file_path: Path, package_root: Path | None = None) -> set[str]:
    """Return every module name imported by ``file_path`` (resolving relative imports)."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    modules: set[str] = set()
    pkg_prefix = f"{package_root.name}." if package_root is not None else ""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                modules.add(node.module)
                # Also record `from aster import tracing` as `aster.tracing`.
                for alias in node.names:
                    if alias.name != "*":
                        modules.add(f"{node.module}.{alias.name}")
            elif node.level > 0 and package_root is not None:
                rel = file_path.relative_to(package_root)
                pkg_parts = list(rel.parts[:-1])
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                if node.module:
                    modules.add(pkg_prefix + ".".join([*base, *node.module.split(".")]))
                else:
                    for alias in node.names:
                        modules.add(pkg_prefix + ".".join([*base, alias.name]))
    return modules


def _aster_subpackage_edges() -> tuple[set[str], dict[str, set[str]]]:
    """Map each ``src/aster/<subpkg>`` to the other ``src/aster/<subpkg>`` it imports."""
    subpackages = {
        p.relative_to(ASTER_SRC).parts[0]
        for p in _iter_prod_py_files(ASTER_SRC)
        if len(p.relative_to(ASTER_SRC).parts) > 1
    }
    edges: dict[str, set[str]] = defaultdict(set)
    for file_path in _iter_prod_py_files(ASTER_SRC):
        rel = file_path.relative_to(ASTER_SRC)
        if len(rel.parts) < 2:
            continue
        src_pkg = rel.parts[0]
        for mod in _imported_modules(file_path, package_root=ASTER_SRC):
            if not mod.startswith("aster."):
                continue
            target = mod.split(".")[1]
            if target in subpackages and target != src_pkg:
                edges[src_pkg].add(target)
    return subpackages, edges


def _aster_targets_for_subpackage(subpkg: str) -> set[str]:
    """Return every ``aster`` target (bare ``aster``, subpackage, or top-level module)
    imported by ``src/aster/<subpkg>`` outside itself."""
    targets: set[str] = set()
    for file_path in _iter_prod_py_files(ASTER_SRC / subpkg):
        for mod in _imported_modules(file_path, package_root=ASTER_SRC):
            if mod == "aster":
                targets.add("aster")
            elif mod.startswith("aster."):
                target = mod.split(".")[1]
                if target != subpkg:
                    targets.add(target)
    return targets


def test_redaction_module_has_no_aster_imports() -> None:
    """``aster._redaction`` stays stdlib-only so low-level layers can share it."""
    imports = _imported_modules(ASTER_SRC / "_redaction.py", package_root=ASTER_SRC)
    aster_imports = sorted(m for m in imports if m == "aster" or m.startswith("aster."))
    assert aster_imports == [], f"aster._redaction must not import aster modules: {aster_imports}"


def test_foundation_subpackages_do_not_import_upper_layers() -> None:
    """Cleaned L0/L1 boundaries must not regress with upward imports."""
    for subpkg, allowed in _L0_ALLOWED_ASTER_DEPS.items():
        unexpected = sorted(_aster_targets_for_subpackage(subpkg) - allowed)
        assert unexpected == [], (
            f"aster.{subpkg} imported disallowed aster targets: {unexpected} "
            f"(allowed: {sorted(allowed)})"
        )

    _, edges = _aster_subpackage_edges()
    assert "tracing" not in edges["unifiedllm"], (
        "aster.unifiedllm must not import aster.tracing; share redaction via aster._redaction"
    )


def test_core_does_not_import_peripheral_l3_modules() -> None:
    """Core ``src/aster`` must not depend on L3 peripheral modules."""
    violations: list[str] = []
    for file_path in _iter_prod_py_files(ASTER_SRC):
        rel = file_path.relative_to(ASTER_SRC)
        src_bucket = rel.parts[0] if len(rel.parts) > 1 else rel.stem
        if src_bucket in L3_PERIPHERAL_SUBPACKAGES:
            continue
        for mod in _imported_modules(file_path, package_root=ASTER_SRC):
            if not mod.startswith("aster."):
                continue
            target = mod.split(".")[1]
            if target in L3_PERIPHERAL_SUBPACKAGES:
                violations.append(f"{rel.as_posix()} -> {mod}")
    assert violations == [], "Core aster modules must not import L3 modules:\n" + "\n".join(
        violations
    )


def test_core_does_not_import_workspace_sibling_packages() -> None:
    """Core ``src/aster`` must not depend on product/ecosystem workspace packages."""
    violations: list[str] = []
    for file_path in _iter_prod_py_files(ASTER_SRC):
        rel_posix = file_path.relative_to(ASTER_SRC).as_posix()
        for mod in _imported_modules(file_path, package_root=ASTER_SRC):
            top = mod.split(".")[0]
            if (
                top in SIBLING_WORKSPACE_PACKAGES
                and (rel_posix, top) not in _ALLOWED_SIBLING_IMPORTS
            ):
                violations.append(f"{rel_posix} -> {mod}")
    assert violations == [], (
        "Core aster modules must not import sibling workspace packages:\n" + "\n".join(violations)
    )


def test_no_new_subpackage_import_cycles() -> None:
    """Subpackage bidirectional cycles inside ``src/aster`` may only decrease."""
    subpackages, edges = _aster_subpackage_edges()
    actual_cycles = {
        (a, b)
        for a in subpackages
        for b in subpackages
        if a < b and b in edges[a] and a in edges[b]
    }
    new_cycles = sorted(actual_cycles - _LEGACY_SUBPACKAGE_CYCLES)
    resolved_cycles = sorted(_LEGACY_SUBPACKAGE_CYCLES - actual_cycles)
    assert not new_cycles, f"New subpackage import cycles introduced: {new_cycles}"
    assert not resolved_cycles, (
        "Legacy cycles were resolved — remove them from _LEGACY_SUBPACKAGE_CYCLES: "
        f"{resolved_cycles}"
    )


def test_no_new_private_aster_imports_in_workspace_packages() -> None:
    """Workspace packages must not add new imports of private ``aster`` internals."""
    actual: set[tuple[str, str, str]] = set()
    for pkg_name, src_root in _WORKSPACE_SRC_ROOTS:
        if not src_root.exists():
            continue
        for file_path in _iter_prod_py_files(src_root):
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    if node.module == "aster" or node.module.startswith("aster."):
                        parts = node.module.split(".")
                        private_mod = any(seg.startswith("_") for seg in parts[1:])
                        for alias in node.names:
                            is_dunder = alias.name.startswith("__") and alias.name.endswith("__")
                            if private_mod or (alias.name.startswith("_") and not is_dunder):
                                actual.add((pkg_name, node.module, alias.name))
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "aster" or alias.name.startswith("aster."):
                            parts = alias.name.split(".")
                            if any(seg.startswith("_") for seg in parts[1:]):
                                actual.add((pkg_name, alias.name, "*"))

    new_imports = sorted(actual - _LEGACY_WORKSPACE_PRIVATE_IMPORTS)
    resolved_imports = sorted(_LEGACY_WORKSPACE_PRIVATE_IMPORTS - actual)
    assert not new_imports, (
        "Workspace packages added new private aster imports (expose a public API instead):\n"
        + "\n".join(f"  {pkg}: from {mod} import {sym}" for pkg, mod, sym in new_imports)
    )
    assert not resolved_imports, (
        "Private aster imports were cleaned up — remove them from "
        "_LEGACY_WORKSPACE_PRIVATE_IMPORTS:\n"
        + "\n".join(f"  {pkg}: from {mod} import {sym}" for pkg, mod, sym in resolved_imports)
    )
