# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The trusted launcher samples the kernel CPU clock before reaping its worker."""

from __future__ import annotations

import io
import struct
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgpack
import pytest

from aster.runtime.sandbox import guest_launcher


@pytest.mark.parametrize("cpu_ns", [0, 1_000_000_000])
@pytest.mark.parametrize("sample_fails", [False, True])
@pytest.mark.parametrize("signaled", [False, True])
def test_launcher_samples_before_reaping(monkeypatch, cpu_ns, sample_fails, signaled):
    worker = SimpleNamespace(pid=123, returncode=None)
    popen = MagicMock()
    popen.return_value.__enter__.return_value = worker
    monkeypatch.setattr(guest_launcher.subprocess, "Popen", popen)
    output = io.BytesIO()
    monkeypatch.setattr(
        guest_launcher,
        "sys",
        SimpleNamespace(executable="python", stdout=SimpleNamespace(buffer=output)),
    )
    order = []

    def waitid(kind, pid, flags):
        assert (kind, pid, flags) == (1, worker.pid, 6)
        order.append("waitid")

    def sample(clock_id):
        assert clock_id == (~worker.pid) << 3
        order.append("sample")
        if sample_fails:
            raise OSError("kernel CPU clock unavailable")
        return cpu_ns

    def wait4(pid, options):
        assert (pid, options) == (worker.pid, 0)
        order.append("reap")
        return pid, 9 if signaled else 0, SimpleNamespace(ru_utime=0.997, ru_stime=0.0)

    monkeypatch.setattr(
        guest_launcher,
        "os",
        SimpleNamespace(
            P_PID=1,
            WEXITED=2,
            WNOWAIT=4,
            waitid=waitid,
            wait4=wait4,
            waitstatus_to_exitcode=lambda status: -status,
            WIFSIGNALED=lambda status: signaled,
            WTERMSIG=lambda status: 9,
        ),
    )
    monkeypatch.setattr(
        guest_launcher, "time", SimpleNamespace(clock_gettime_ns=sample), raising=False
    )
    guest_launcher.main()
    if signaled:
        data = output.getvalue()
        assert struct.unpack("!I", data[:4])[0] == len(data[4:])
        assert msgpack.unpackb(data[4:]) == {
            "type": "worker_exit",
            "signal": 9,
            "cpu_seconds": None if sample_fails else cpu_ns / 1_000_000_000,
        }
    else:
        assert output.getvalue() == b""
    assert worker.returncode == (-9 if signaled else 0)
    assert order == ["waitid", "sample", "reap"]


def test_launcher_uses_wait4_rusage_on_macos(monkeypatch):
    worker = SimpleNamespace(pid=456, returncode=None)
    popen = MagicMock()
    popen.return_value.__enter__.return_value = worker
    monkeypatch.setattr(guest_launcher.subprocess, "Popen", popen)
    output = io.BytesIO()
    monkeypatch.setattr(
        guest_launcher,
        "sys",
        SimpleNamespace(
            platform="darwin", executable="python", stdout=SimpleNamespace(buffer=output)
        ),
    )
    monkeypatch.setattr(
        guest_launcher,
        "os",
        SimpleNamespace(
            wait4=lambda pid, options: (pid, 24, SimpleNamespace(ru_utime=1.25, ru_stime=0.5)),
            waitstatus_to_exitcode=lambda status: -status,
            WIFSIGNALED=lambda status: True,
            WTERMSIG=lambda status: 24,
        ),
    )
    guest_launcher.main()
    data = output.getvalue()
    assert msgpack.unpackb(data[4:]) == {
        "type": "worker_exit",
        "signal": 24,
        "cpu_seconds": 1.75,
    }
