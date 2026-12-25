# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep Python diagnostics separate from the ACP protocol's stdout pipe."""

from __future__ import annotations

import asyncio
import os
import stat
import sys
import threading
from contextlib import AbstractContextManager, redirect_stdout, suppress
from typing import Any, BinaryIO, cast


class _DiagnosticOutput:
    """Forward to stderr without pretending to be its task-local capture wrapper."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def diagnostic_stdout() -> AbstractContextManager[_DiagnosticOutput]:
    # The runtime installs separate ContextVarStream wrappers for stdout and
    # stderr. Reusing stderr's wrapper as stdout would mix captured cell output.
    return redirect_stdout(_DiagnosticOutput(sys.stderr))


class _BoundStdoutWriter(asyncio.StreamWriter):
    """Pin Windows protocol writes before sys.stdout becomes a diagnostic stream."""

    def __init__(self, writer: asyncio.StreamWriter, output: BinaryIO) -> None:
        self._writer = writer
        self._output = output

    def write(self, data: bytes | bytearray | memoryview) -> None:
        # The SDK's Windows transport also writes synchronously, but looks up
        # sys.stdout for every message. That lookup is unsafe after redirection.
        self._output.write(data)
        self._output.flush()

    async def drain(self) -> None:
        await self._writer.drain()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._writer, name)


def _detach_windows_stdin_pipe() -> BinaryIO | None:
    """Move a piped Windows protocol stdin off fd 0 / STD_INPUT_HANDLE.

    On Windows, a blocking ``ReadFile`` on the anonymous stdin pipe holds the
    kernel file-object lock. If a native extension loaded later (e.g. NumPy /
    OpenBLAS CRT ``DllMain``) queries ``STD_INPUT_HANDLE`` via ``GetFileType``,
    it deadlocks forever waiting for the pipe read to finish. Duplicating fd 0
    for the protocol reader and pointing fd 0 + ``STD_INPUT_HANDLE`` to ``NUL``
    keeps both sides independent.
    """
    if sys.platform != "win32" or os.name != "nt":
        return None
    try:
        stdin_fd = sys.stdin.fileno()
    except AttributeError, OSError, ValueError:
        return None
    if stdin_fd != 0:
        return None
    try:
        if not stat.S_ISFIFO(os.fstat(0).st_mode):
            return None
    except OSError:
        return None

    protocol_fd = os.dup(0)
    try:
        devnull_fd = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull_fd, 0)
        finally:
            os.close(devnull_fd)

        import ctypes
        import msvcrt
        from ctypes import wintypes

        set_std_handle = ctypes.WinDLL("kernel32", use_last_error=True).SetStdHandle
        set_std_handle.argtypes = [wintypes.DWORD, wintypes.HANDLE]
        set_std_handle.restype = wintypes.BOOL
        # STD_INPUT_HANDLE = (DWORD)-10
        set_std_handle(wintypes.DWORD(0xFFFFFFF6), msvcrt.get_osfhandle(0))
        return os.fdopen(protocol_fd, "rb")
    except BaseException:
        os.close(protocol_fd)
        raise


def _start_pinned_stdin_feeder(
    loop: asyncio.AbstractEventLoop,
    reader: asyncio.StreamReader,
    stream: BinaryIO,
) -> None:
    def blocking_read() -> None:
        try:
            while True:
                data = stream.readline()
                if not data or loop.is_closed():
                    break
                loop.call_soon_threadsafe(reader.feed_data, data)
        except OSError, RuntimeError, ValueError:
            pass
        finally:
            with suppress(RuntimeError):
                if not loop.is_closed():
                    loop.call_soon_threadsafe(reader.feed_eof)
            with suppress(OSError):
                stream.close()

    threading.Thread(target=blocking_read, name="acp-stdin-feeder", daemon=True).start()


async def protocol_streams() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    import acp.stdio
    from acp.core import DEFAULT_STDIO_BUFFER_LIMIT_BYTES

    output = sys.stdout.buffer
    pinned_stdin = _detach_windows_stdin_pipe()
    if pinned_stdin is not None:
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader(limit=DEFAULT_STDIO_BUFFER_LIMIT_BYTES)
        _ = asyncio.StreamReaderProtocol(reader)
        _start_pinned_stdin_feeder(loop, reader, pinned_stdin)
        sdk_writer = asyncio.StreamWriter(
            cast(Any, acp.stdio._StdoutTransport()),
            acp.stdio._WritePipeProtocol(),
            None,
            loop,
        )
        return reader, _BoundStdoutWriter(sdk_writer, output)

    reader, writer = await acp.stdio.stdio_streams(limit=DEFAULT_STDIO_BUFFER_LIMIT_BYTES)
    if sys.platform == "win32":
        writer = _BoundStdoutWriter(writer, output)
    # POSIX's SDK writer already owns its pipe and preserves async backpressure.
    return reader, writer
