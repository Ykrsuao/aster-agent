# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Names hosts import from public modules instead of private ones."""

import io

import pytest

import aster.platform
import aster.runtime
import aster.runtime.channels as channels
import aster.tools
import aster.tracing
import aster.unifiedllm.connect as connect
from aster._platform import (
    PosixOnlyFeatureError as PrivatePosixOnlyFeatureError,
)
from aster._platform import (
    is_native_windows as private_is_native_windows,
)
from aster.runtime.actor import _stderr_buffer_var
from aster.runtime.stream_wrappers import ContextVarStream
from aster.tools._atomic_file import (
    _windows_open as private_windows_open,
)
from aster.tools._atomic_file import (
    atomic_write_text as private_atomic_write_text,
)
from aster.tools._bash_session import BashSession as PrivateBashSession
from aster.tools._bounded_io import (
    FileTooLargeError as PrivateFileTooLargeError,
)
from aster.tools._bounded_io import (
    read_line_range as private_read_line_range,
)
from aster.tools._bounded_io import (
    read_whole_file_checked as private_read_whole_file_checked,
)
from aster.tools._results import StreamDone as PrivateStreamDone
from aster.tools._results import StreamEvent as PrivateStreamEvent
from aster.tracing._viewer_auth import apply_viewer_auth as private_apply_viewer_auth
from aster.unifiedllm.connect._diagnostics import (
    installation_context as private_installation_context,
)
from aster.unifiedllm.connect._diagnostics import (
    scrub_report as private_scrub_report,
)
from aster.unifiedllm.connect._reasoning import native_levels as private_native_levels
from aster.unifiedllm.connect._server_details import (
    listing_facts as private_listing_facts,
)
from aster.unifiedllm.connect._server_details import (
    positive_integer as private_positive_integer,
)
from aster.unifiedllm.connect._verification import (
    save_verification as private_save_verification,
)


def test_tools_exports_bash_session_and_stream_types():
    from aster.tools import BashSession, StreamDone, StreamEvent

    assert BashSession is PrivateBashSession
    assert StreamEvent is PrivateStreamEvent
    assert StreamDone is PrivateStreamDone
    for name in ("BashSession", "StreamEvent", "StreamDone"):
        assert name in aster.tools.__all__


def test_tools_exports_file_io_primitives():
    from aster.tools import (
        FileTooLargeError,
        atomic_write_text,
        open_pinned_windows,
        read_line_range,
        read_whole_file_checked,
    )

    assert atomic_write_text is private_atomic_write_text
    assert FileTooLargeError is PrivateFileTooLargeError
    assert read_line_range is private_read_line_range
    assert read_whole_file_checked is private_read_whole_file_checked
    assert open_pinned_windows is private_windows_open
    assert open_pinned_windows.__name__ == "open_pinned_windows"
    for name in (
        "atomic_write_text",
        "FileTooLargeError",
        "open_pinned_windows",
        "read_line_range",
        "read_whole_file_checked",
    ):
        assert name in aster.tools.__all__


def test_platform_exports_and_shim_identity():
    from aster.platform import PosixOnlyFeatureError, is_native_windows

    assert PosixOnlyFeatureError is PrivatePosixOnlyFeatureError
    assert is_native_windows is private_is_native_windows
    for name in ("PosixOnlyFeatureError", "is_native_windows"):
        assert name in aster.platform.__all__


def test_tracing_exports_apply_viewer_auth():
    from aster.tracing import apply_viewer_auth

    assert apply_viewer_auth is private_apply_viewer_auth
    assert "apply_viewer_auth" in aster.tracing.__all__


def test_connect_exports_cli_facade_helpers():
    assert connect.installation_context is private_installation_context
    assert connect.scrub_report is private_scrub_report
    assert connect.native_levels is private_native_levels
    assert connect.listing_facts is private_listing_facts
    assert connect.positive_integer is private_positive_integer
    assert connect.save_verification is private_save_verification


def test_channels_exports_channel_reader():
    from aster.runtime.channels import ChannelReader

    ch = channels.Channel("q", "queue")
    assert isinstance(ch.reader, ChannelReader)
    assert ChannelReader.__name__ == "ChannelReader"


def test_bypass_stderr_capture_routes_to_host_and_restores_on_exit():
    from aster.runtime import bypass_stderr_capture

    assert "bypass_stderr_capture" in aster.runtime.__all__

    # No active capture buffer: passthrough keeps ContextVar as None.
    assert _stderr_buffer_var.get() is None
    with bypass_stderr_capture():
        assert _stderr_buffer_var.get() is None
    assert _stderr_buffer_var.get() is None

    host = io.StringIO()
    captured = io.StringIO()
    stream = ContextVarStream(host, _stderr_buffer_var, "stderr")

    token = _stderr_buffer_var.set(captured)
    try:
        stream.write("cell-1\n")
        with bypass_stderr_capture():
            stream.write("host-1\n")
            with bypass_stderr_capture():
                stream.write("host-nested\n")
            assert _stderr_buffer_var.get() is None
            stream.write("host-after-nested\n")
        assert _stderr_buffer_var.get() is captured
        stream.write("cell-2\n")

        with pytest.raises(RuntimeError, match="boom"):
            with bypass_stderr_capture():
                stream.write("host-err\n")
                raise RuntimeError("boom")
        assert _stderr_buffer_var.get() is captured
        stream.write("cell-3\n")
    finally:
        _stderr_buffer_var.reset(token)

    assert host.getvalue() == "host-1\nhost-nested\nhost-after-nested\nhost-err\n"
    assert captured.getvalue() == "cell-1\ncell-2\ncell-3\n"
