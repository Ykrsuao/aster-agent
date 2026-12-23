# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared coding-agent components used by terminal and protocol hosts."""

lazy from aster_cli.coding.activity import (
    ActivityShellTools,
    FileEdit,
    TerminalCommandFinished,
    TerminalCommandOutput,
    TerminalCommandStarted,
)
lazy from aster_cli.coding.agent import CodingAgent
lazy from aster_cli.coding.instructions import (
    discover_agent_instruction_files,
    render_agent_instructions,
)
lazy from aster_cli.coding.settings import load_coding_skills_dirs
lazy from aster_cli.coding.slash_commands import (
    CodingSlashCommand,
    CodingSlashCommandRegistry,
)

__all__ = [
    "ActivityShellTools",
    "CodingAgent",
    "CodingSlashCommand",
    "CodingSlashCommandRegistry",
    "FileEdit",
    "TerminalCommandFinished",
    "TerminalCommandOutput",
    "TerminalCommandStarted",
    "discover_agent_instruction_files",
    "load_coding_skills_dirs",
    "render_agent_instructions",
]
