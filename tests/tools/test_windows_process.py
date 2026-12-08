# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Windows Job cleanup also covers constructors that fail before owning a handle."""

import ctypes
import gc
import sys
from unittest.mock import Mock

import pytest

from aster.tools._windows_process import WindowsJob


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows Job lifecycle")
def test_kernel_load_failure_preserves_error_without_cleanup_exception(monkeypatch):
    original = OSError("kernel load failed")
    failures = []
    monkeypatch.setattr(ctypes, "WinDLL", Mock(side_effect=original))
    monkeypatch.setattr(sys, "unraisablehook", failures.append)
    with pytest.raises(OSError) as raised:
        WindowsJob(12345)
    assert raised.value is original
    del raised
    original.__traceback__ = None
    gc.collect()
    assert failures == []


@pytest.mark.skipif(sys.platform == "win32", reason="non-Windows platform boundary")
def test_windows_job_rejects_other_hosts_without_cleanup_exception(monkeypatch):
    failures = []
    monkeypatch.setattr(sys, "unraisablehook", failures.append)
    with pytest.raises(NotImplementedError, match="Windows"):
        WindowsJob(12345)
    gc.collect()
    assert failures == []
