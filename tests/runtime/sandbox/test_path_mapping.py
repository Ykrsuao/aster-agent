# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve host file targets through PathMap and the MXC sandbox path interface."""

from __future__ import annotations

from pathlib import PureWindowsPath

import pytest

from aster.runtime.sandbox.config import SandboxConfig
from aster.runtime.sandbox.executor import SandboxedExecutor
from aster.runtime.sandbox.paths import PathMap


@pytest.fixture
def windows_paths(tmp_path):
    return PathMap(
        [
            (str(tmp_path / "work"), "/workspace"),
            (str(tmp_path / "reference"), "/allowed/0"),
            (str(tmp_path / "scratch"), "/allowed/1"),
        ],
        windows=True,
    )


@pytest.mark.parametrize(
    "guest, host_directory",
    [
        ("/workspace/src/main.py", "work/src/main.py"),
        ("/allowed/0/docs/readme.md", "reference/docs/readme.md"),
        ("/allowed/1/docs/readme.md", "scratch/docs/readme.md"),
    ],
)
def test_explicit_guest_mounts_resolve_to_their_host_directories(
    windows_paths, tmp_path, guest, host_directory
):
    assert PureWindowsPath(windows_paths.to_host(guest)) == (
        PureWindowsPath(str(tmp_path)) / host_directory
    )


@pytest.mark.parametrize(
    "path",
    [
        "docs/readme.md",
        "./docs/readme.md",
        "../readme.md",
        r"C:\project\readme.md",
        "D:/project/readme.md",
        r"\\server\share\readme.md",
    ],
)
def test_relative_and_host_absolute_paths_remain_unchanged(windows_paths, path):
    assert windows_paths.to_host(path) == path


@pytest.mark.parametrize(
    "path",
    [
        "/workspace-other/readme.md",
        "/workspaces/readme.md",
        "/allowed/0-other/readme.md",
        "/allowed/01/readme.md",
        "/allowed/10/readme.md",
        "/unmapped/readme.md",
    ],
)
def test_similar_guest_prefixes_do_not_match_a_mount(windows_paths, path):
    assert windows_paths.to_host(path) == path


def test_mxc_backend_keeps_host_paths_unmapped(tmp_path):
    executor = SandboxedExecutor(
        object(),
        SandboxConfig(backend="mxc", workspace=str(tmp_path)),
        cell_timeout=5,
    )
    target = str(tmp_path / "src" / "main.py")
    assert executor.host_path(target) == target
    assert executor.host_path("/workspace/src/main.py") == "/workspace/src/main.py"
