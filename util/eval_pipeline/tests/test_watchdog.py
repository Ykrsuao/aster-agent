# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A hang diagnostic must dump stacks without terminating the evaluation."""

import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("quiet", [False, True])
def test_watchdog_dumps_stacks_and_preserves_the_process(tmp_path, quiet):
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            "-c",
            textwrap.dedent(
                """
                import sys
                import time
                from eval_pipeline.cli import HangWatchdog

                watchdog = HangWatchdog(timeout=0.01, quiet=sys.argv[1] == "True")
                watchdog.start()
                try:
                    time.sleep(1.5)
                    print("evaluation survived", flush=True)
                finally:
                    watchdog.stop()
                """
            ),
            str(quiet),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "evaluation survived"
    assert "<string>" in result.stderr
    assert "debug dump" in result.stderr.lower()
    assert ("[watchdog]" in result.stderr) is (not quiet)
