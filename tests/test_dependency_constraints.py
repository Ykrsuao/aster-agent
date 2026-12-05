# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Required SDK behavior sets a version floor without capping future fixes."""

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("1.109.1", False),
        ("1.112.1", False),
        ("1.112.2rc1", False),
        ("1.112.2", True),
        ("1.112.3", True),
        ("1.113.0", True),
        ("2.0.0", True),
    ],
)
def test_litellm_requires_current_sdk_behavior_and_allows_future_fixes(version, allowed):
    """External installs need the same SDK behavior as the locked workspace."""
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)
    requirements = [Requirement(value) for value in project["project"]["dependencies"]]
    requirement = next(value for value in requirements if value.name == "litellm")
    assert requirement.specifier.contains(version, prereleases=True) is allowed
