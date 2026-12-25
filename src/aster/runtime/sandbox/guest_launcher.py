# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run as a guest script so kernel kills retain their final resource usage.

The SDK reports signal exits as -1. This small parent stays outside the worker's
limits and samples the kernel CPU clock before reaping it. It runs only
inside the MXC OS sandbox and imports no framework code before starting the worker.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import time
from typing import Any

import msgpack


def main() -> None:
    posix_os: Any = os
    posix_time: Any = time
    with subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            "import os; fd=os.dup(1); os.dup2(2,1); "
            "from aster.runtime.sandbox.guest import main; main(protocol_fd=fd)",
        ]
    ) as worker:
        cpu_seconds = None
        if getattr(sys, "platform", None) == "darwin":
            _, status, rusage = posix_os.wait4(worker.pid, 0)
            worker.returncode = posix_os.waitstatus_to_exitcode(status)
            cpu_seconds = rusage.ru_utime + rusage.ru_stime
        else:
            posix_os.waitid(posix_os.P_PID, worker.pid, posix_os.WEXITED | posix_os.WNOWAIT)
            try:
                # Linux CPUCLOCK_PROF matches RLIMIT_CPU; wait4 reports adjusted CPU time.
                cpu_seconds = posix_time.clock_gettime_ns((~worker.pid) << 3) / 1_000_000_000
            except OSError:
                # Unknown usage must not turn an unrelated signal into a CPU timeout.
                pass
            finally:
                _, status, _ = posix_os.wait4(worker.pid, 0)
                worker.returncode = posix_os.waitstatus_to_exitcode(status)
        if posix_os.WIFSIGNALED(status):
            payload = msgpack.packb(
                {
                    "type": "worker_exit",
                    "signal": posix_os.WTERMSIG(status),
                    "cpu_seconds": cpu_seconds,
                }
            )
            assert isinstance(payload, bytes)
            # A fixed, tiny message in the same length-prefixed wire format.
            sys.stdout.buffer.write(struct.pack("!I", len(payload)) + payload)
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
