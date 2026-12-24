# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pyp early completion must release the persistent shell for its next command."""

import asyncio
import shlex
import sys
from typing import Any, cast

from aster_cli.tools.pyp.sources import arun

from aster.tools.shell_tools import ShellTools


def _python(code: str) -> str:
    arguments = [sys.executable, "-u", "-c", code]
    if sys.platform == "win32":
        return "& " + " ".join("'" + argument.replace("'", "''") + "'" for argument in arguments)
    return shlex.join(arguments)


async def test_zero_head_after_transform_releases_started_shell(tmp_path):
    shell = ShellTools(cwd=str(tmp_path))
    source = arun(shell, _python("import time; print('ready'); time.sleep(60)"), timeout=60)
    iterator = aiter(source)
    try:
        assert (await asyncio.wait_for(anext(iterator), timeout=10)).strip() == "ready"
        assert await asyncio.wait_for(source.map(str.upper).head(0).collect(), timeout=10) == []
        recovered = await asyncio.wait_for(
            arun(shell, _python("print('recovered')")).collect(), timeout=10
        )
        assert [line.strip() for line in recovered] == ["recovered"]
    finally:
        await asyncio.wait_for(cast(Any, iterator).aclose(), timeout=10)
        await asyncio.wait_for(shell.close(), timeout=10)
