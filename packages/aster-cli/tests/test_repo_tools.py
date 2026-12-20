# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for RepoTools (dot-prefixed roots, Windows paths, and non-rg fallback)."""

from __future__ import annotations

from pathlib import Path

import pytest
from aster_cli.tools.repo_tools import RepoTools, _anchor_from_match_line


def test_anchor_from_match_line_handles_windows_drive_path(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    target.write_text("x = 1\ny = 2\n", encoding="utf-8")
    match_line = f"{target}:2:y = 2"
    anchor = _anchor_from_match_line(match_line, tmp_path)
    assert anchor is not None
    assert anchor.start == 2
    assert "y = 2" in anchor.text


@pytest.mark.asyncio
async def test_repo_tools_works_under_dot_prefixed_root_without_rg(tmp_path: Path) -> None:
    dot_root = tmp_path / ".worktrees" / "repo"
    src_dir = dot_root / "pkg"
    src_dir.mkdir(parents=True)
    (src_dir / "mod.py").write_text(
        "def compute_total(x):\n    return x + 1\n\nval = compute_total(41)\n",
        encoding="utf-8",
    )
    # Hidden directory *inside* the repo should still be skipped
    hidden_dir = dot_root / ".hidden"
    hidden_dir.mkdir()
    (hidden_dir / "ignored.py").write_text("val = compute_total(0)\n", encoding="utf-8")

    tools = RepoTools(root=dot_root, session=None)
    files = list(tools._iter_source_files(dot_root))
    assert files == [src_dir / "mod.py"]

    refs = await tools.refs("compute_total")
    assert refs.total_matches == 1
    assert any("mod.py:4:" in line for line in refs.lines)
    assert len(refs.matches) == 1
