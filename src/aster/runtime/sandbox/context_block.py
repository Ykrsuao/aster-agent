# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the active sandbox constraints into an agent-facing context block.

Only guardrails that are actually in force are listed, so the agent adapts to
exactly what it faces (short cells under a tight timeout, no writes outside the
workspace, no network, picklable returns).
"""

from __future__ import annotations

from aster.runtime.sandbox.config import SandboxConfig


def render_sandbox_block(config: SandboxConfig, *, cell_timeout: float | None, degraded=()) -> str:
    """Render the active sandbox constraints (block body only).

    The context formatter wraps this in a ``<sandbox>...</sandbox>`` envelope, so
    this returns just the inner text.
    """
    isolation_label = "microVM" if config.backend == "microsandbox" else "OS sandbox"
    lines: list[str] = [
        f"Your code runs in a persistent Python interpreter inside an isolated {isolation_label}.",
    ]

    if cell_timeout:
        lines.append(
            f"- Wall-clock: each cell is hard-killed {cell_timeout:.0f}s after it starts "
            "(a killed cell loses its output). Keep cells short and return partial results."
        )
    if config.max_cpu_seconds:
        lines.append(
            f"- CPU: {config.max_cpu_seconds}s of CPU time per worker; a runaway "
            "compute loop is terminated."
        )
    if config.max_memory_mb:
        lines.append(
            f"- Memory: {config.max_memory_mb} MiB of allocation headroom above initialization; allocating past it raises MemoryError."
        )
    if config.filesystem and "filesystem" not in degraded:
        from aster._platform import is_native_windows

        remap_windows = config.backend == "microsandbox" and is_native_windows()
        writable = (
            ("/workspace" if remap_windows else config.workspace) if config.workspace else "(none)"
        )
        rw = [
            (f"/allowed/{i}" if remap_windows else r.path)
            for i, r in enumerate(config.allow)
            if r.access == "read_write"
        ]
        ro = [
            (f"/allowed/{i}" if remap_windows else r.path)
            for i, r in enumerate(config.allow)
            if r.access == "read"
        ]
        lines.append(
            f"- Filesystem: writable path(s): {writable}"
            + (f", {', '.join(rw)}" if rw else "")
            + ". Other files are read-only or inaccessible"
            + (f" (extra readable: {', '.join(ro)})" if ro else "")
            + "."
        )
    if not config.network:
        lines.append(
            "- Network: disabled. Opening a socket to the internet raises PermissionError; "
            "do not attempt downloads or API calls from a cell."
        )
    if degraded:
        lines.append(
            "- Unavailable optional limits: "
            + ", ".join(degraded)
            + f". The {isolation_label} isolation remains active."
        )
    lines.append(
        "- Values returned from a cell must be picklable (numbers, str, list, dict, ndarray). "
        "Keep live objects in the namespace and return a summary instead."
    )
    lines.append(
        "- Host state APIs (self.vars, self.v, and Skill attributes such as self.context "
        "or self.todo) proxy reads and writes to the live agent. Other attribute data "
        "is copied: persist changes by calling a host method (self.record(x)) or "
        "reassigning the attribute (self.items = self.items + [x])."
    )
    lines.append(
        "- Data returned by host methods or item reads is copied into the sandbox. "
        "After editing nested data from self.vars[key], assign the complete value back "
        "to self.vars[key]. A Todo returned by self.todo.add/get is a copy; save its "
        "state with self.todo.set_var(todo.id, key, value). Changes to that copy's "
        "todo.v do not persist."
    )
    lines.append(
        "- return_result(value) must "
        "pass the value itself, not a variable name. The Out[n] history and any "
        "caller-seeded variables are not available here; recompute what you need."
    )

    return "\n".join(lines)
