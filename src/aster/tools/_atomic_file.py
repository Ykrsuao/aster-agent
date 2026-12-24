# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage UTF-8 file edits before publishing them through a stable parent directory."""

from __future__ import annotations

import io
import logging
import os
import shutil
import stat
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)


def _remove_temporary(path: Path | str, **options: int) -> None:
    try:
        os.unlink(path, **options)
    except FileNotFoundError:
        pass
    except OSError:
        # Cleanup cannot turn an already committed edit into a reported failure.
        logger.warning("Could not remove file-edit temporary %s", path, exc_info=True)


def _copy_posix_permissions(source: Path, original: os.stat_result, fd: int) -> None:
    import errno

    if os.name == "nt":
        raise NotImplementedError("POSIX permission copying is unavailable on Windows.")
    staged = os.fstat(fd)
    if (staged.st_uid, staged.st_gid) != (original.st_uid, original.st_gid):
        os.fchown(fd, original.st_uid, original.st_gid)
    # Ordinary writes clear setuid/setgid; do not restore privileged file metadata.
    os.fchmod(fd, stat.S_IMODE(original.st_mode) & ~0o6000)
    if not hasattr(os, "getxattr"):
        return
    attribute = "system.posix_acl_access"
    absent = {errno.ENODATA, errno.ENOTSUP, errno.EOPNOTSUPP}
    try:
        acl = os.getxattr(source, attribute, follow_symlinks=False)
    except OSError as error:
        if error.errno not in absent:
            raise
        try:
            os.removexattr(fd, attribute)
        except OSError as error:
            if error.errno not in absent:
                raise
    else:
        os.setxattr(fd, attribute, acl)


def open_pinned_windows(path: Path, *, share: int = 3) -> int:
    """Open a Windows file or directory handle pinned against deletion/replacement.

    Returns a raw C runtime file descriptor (``int``) that the caller owns and
    must release with ``os.close(fd)``.

    Args:
        path: Target file or directory path.
        share: Win32 ``dwShareMode`` bitmask (default ``3`` =
            ``FILE_SHARE_READ | FILE_SHARE_WRITE``, denying ``FILE_SHARE_DELETE``).

    Notes:
        - Opens reparse points themselves (``FILE_FLAG_OPEN_REPARSE_POINT |
          FILE_FLAG_BACKUP_SEMANTICS``) without rejecting junctions or symlinks;
          callers must inspect ``os.fstat(fd).st_file_attributes & 0x400`` and
          verify the opened path themselves.
        - Raises ``NotImplementedError`` on non-Windows hosts (``os.name != "nt"``).
    """
    if os.name != "nt":
        raise NotImplementedError("Windows file handles require native Windows.")

    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    # Deny DELETE sharing; open reparse points themselves so callers can inspect them.
    handle = create(str(path), 0x80000000, share, None, 3, 0x02200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        close(handle)
        raise


_windows_open = open_pinned_windows


@contextmanager
def _directory_fd(path: Path) -> Iterator[int]:
    with ExitStack() as stack:
        fd: int | None = None
        if os.name == "nt":
            # Pin every ancestor: pinning only the immediate parent still allows
            # an ancestor to be replaced with a junction before publication.
            for ancestor in reversed((path, *path.parents)):
                fd = _windows_open(ancestor)
                stack.callback(os.close, fd)
                info = os.fstat(fd)
                if not stat.S_ISDIR(info.st_mode) or info.st_file_attributes & 0x400:
                    raise PermissionError("The file's parent became a link or non-directory.")
        else:
            parent = None
            for component in path.parts:
                fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                stack.callback(os.close, fd)
                parent = fd
        if fd is None:
            raise ValueError("The parent directory must have an absolute path.")
        named, opened = path.stat(follow_symlinks=False), os.fstat(fd)
        if (named.st_dev, named.st_ino) != (opened.st_dev, opened.st_ino):
            raise PermissionError("The file's parent changed before writing.")
        yield fd


def _windows_security(path: Path) -> bytes:
    if os.name != "nt":
        raise NotImplementedError("Windows security descriptors require native Windows.")

    import ctypes
    from ctypes import wintypes

    get = ctypes.WinDLL("advapi32", use_last_error=True).GetFileSecurityW
    get.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    get.restype = wintypes.BOOL
    needed = wintypes.DWORD()
    get(str(path), 7, None, 0, ctypes.byref(needed))  # Owner, group and DACL.
    if not needed.value:
        raise ctypes.WinError(ctypes.get_last_error())
    descriptor = ctypes.create_string_buffer(needed.value)
    if not get(str(path), 7, descriptor, needed.value, ctypes.byref(needed)):
        raise ctypes.WinError(ctypes.get_last_error())
    return descriptor.raw


def _windows_copy_security(descriptor: bytes, destination: Path) -> None:
    """Give temporary bytes the existing file's access rules before writing them."""
    if os.name != "nt":
        raise NotImplementedError("Windows security descriptors require native Windows.")

    import ctypes
    from ctypes import wintypes

    security = ctypes.WinDLL("advapi32", use_last_error=True)
    get_control = security.GetSecurityDescriptorControl
    get_control.argtypes = [
        wintypes.LPVOID,
        ctypes.POINTER(wintypes.WORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    get_control.restype = wintypes.BOOL
    control, revision = wintypes.WORD(), wintypes.DWORD()
    buffer = ctypes.create_string_buffer(descriptor)
    if not get_control(buffer, ctypes.byref(control), ctypes.byref(revision)):
        raise ctypes.WinError(ctypes.get_last_error())
    # Preserve whether parent ACEs may be inherited, as well as the ACE list.
    information = 4 | (0x80000000 if control.value & 0x1000 else 0x20000000)
    current = ctypes.create_string_buffer(_windows_security(destination))
    equal_sid = security.EqualSid
    equal_sid.argtypes = [wintypes.LPVOID, wintypes.LPVOID]
    equal_sid.restype = wintypes.BOOL
    for flag, getter in (
        (1, security.GetSecurityDescriptorOwner),
        (2, security.GetSecurityDescriptorGroup),
    ):
        getter.argtypes = [
            wintypes.LPVOID,
            ctypes.POINTER(wintypes.LPVOID),
            ctypes.POINTER(wintypes.BOOL),
        ]
        getter.restype = wintypes.BOOL
        source_sid, current_sid = wintypes.LPVOID(), wintypes.LPVOID()
        defaulted = wintypes.BOOL()
        if not getter(buffer, ctypes.byref(source_sid), ctypes.byref(defaulted)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not getter(current, ctypes.byref(current_sid), ctypes.byref(defaulted)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not source_sid or not current_sid:
            raise PermissionError("The file's owner or group could not be read.")
        if not equal_sid(source_sid, current_sid):
            information |= flag
    set_security = security.SetFileSecurityW
    set_security.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID]
    set_security.restype = wintypes.BOOL
    if not set_security(str(destination), information, buffer):
        raise PermissionError(
            "The file's owner, group or access rules could not be preserved."
        ) from ctypes.WinError(ctypes.get_last_error())


def _windows_streams(path: Path) -> dict[str, int]:
    """Enumerate named data streams; an incomplete enumeration must abort the edit."""
    if os.name != "nt":
        raise NotImplementedError("Windows named data streams require native Windows.")

    import ctypes
    from ctypes import wintypes

    class StreamData(ctypes.Structure):
        _fields_ = [("size", ctypes.c_longlong), ("name", wintypes.WCHAR * 296)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    first, following, close = kernel.FindFirstStreamW, kernel.FindNextStreamW, kernel.FindClose
    first.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(StreamData), wintypes.DWORD]
    first.restype = wintypes.HANDLE
    following.argtypes = [wintypes.HANDLE, ctypes.POINTER(StreamData)]
    following.restype = wintypes.BOOL
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    data = StreamData()
    handle = first(str(path), 0, ctypes.byref(data), 0)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error in (38, 87):  # No streams, or a filesystem without stream support.
            return {}
        raise ctypes.WinError(error)
    streams = {}
    try:
        while True:
            if data.name != "::$DATA":
                streams[data.name] = data.size
            if not following(handle, ctypes.byref(data)):
                error = ctypes.get_last_error()
                if error != 38:  # ERROR_HANDLE_EOF
                    raise ctypes.WinError(error)
                return streams
    finally:
        close(handle)


def _version(info: os.stat_result | None) -> tuple[int, ...] | None:
    if info is None:
        return None
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_mode,
        info.st_nlink,
        info.st_uid,
        info.st_gid,
    )


def atomic_write_text(
    path: Path, content: str, *, before_commit: Callable[[], None] | None = None
) -> None:
    """Keep the original intact on failed writes; reject changes during staging.

    Guarded callers revalidate their approval and release any Windows target
    handle in before_commit, while the parent directory remains pinned.
    """
    content.encode("utf-8")
    path = path.absolute()
    with _directory_fd(path.parent) as parent_fd, ExitStack() as source_handles:
        options = {} if os.name == "nt" else {"dir_fd": parent_fd}
        target = path if os.name == "nt" else path.name
        try:
            original = os.stat(target, follow_symlinks=False, **options)
        except FileNotFoundError:
            original = None
        if original is not None and (
            not stat.S_ISREG(original.st_mode) or not os.access(path, os.W_OK)
        ):
            raise PermissionError("The target is not a writable regular file.")
        if original is not None and original.st_nlink > 1:
            raise PermissionError(
                "The target has multiple hard links; use an explicit shell command "
                "to choose how to update its aliases."
            )
        streams = {}
        if original is not None and os.name == "nt":
            # os.access does not enforce Windows DACLs; open without truncating.
            source_fd = os.open(path, os.O_WRONLY | os.O_BINARY)
            source_handles.callback(os.close, source_fd)
            opened = os.fstat(source_fd)
            if (opened.st_dev, opened.st_ino) != (original.st_dev, original.st_ino):
                raise PermissionError("The target changed before writing.")
            streams = _windows_streams(path)
        original_security = (
            _windows_security(path) if original is not None and os.name == "nt" else None
        )
        name = f".aster-write-{uuid4().hex}.tmp"
        temporary = path.parent / name if os.name == "nt" else name
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
            0o600 if original else 0o666,
            **options,
        )
        try:
            with os.fdopen(fd, "wb") as raw:
                if original is not None:
                    if original_security is not None:
                        _windows_copy_security(original_security, Path(temporary))
                        for stream, size in streams.items():
                            reader = source_handles.enter_context(
                                os.fdopen(_windows_open(Path(f"{path}{stream}"), share=1), "rb")
                            )
                            with open(f"{temporary}{stream}", "xb") as stream_writer:
                                shutil.copyfileobj(reader, stream_writer, length=1024 * 1024)
                                stream_writer.flush()
                                os.fsync(stream_writer.fileno())
                                if stream_writer.tell() != size:
                                    raise PermissionError("A named stream changed during the edit.")
                    else:
                        _copy_posix_permissions(path, original, raw.fileno())
                with io.TextIOWrapper(raw, encoding="utf-8") as writer:
                    writer.write(content)
                    writer.flush()
                    os.fsync(writer.fileno())
                    staged = os.fstat(writer.fileno())
            try:
                current = os.stat(target, follow_symlinks=False, **options)
            except FileNotFoundError:
                current = None
            if _version(original) != _version(current):
                raise PermissionError("The target changed while the edit was being written.")
            if original_security is not None and _windows_security(path) != original_security:
                raise PermissionError(
                    "The target permissions changed while the edit was being written."
                )
            if original_security is not None and _windows_streams(path) != streams:
                raise PermissionError("The target's named streams changed during the edit.")
            if before_commit is not None:
                before_commit()
            current_stage = os.stat(temporary, follow_symlinks=False, **options)
            # Windows fstat/stat disagree on ctime, so compare the stable identity,
            # size, mode and link count captured while the write handle was open.
            if any(
                getattr(current_stage, field) != getattr(staged, field)
                for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_mode", "st_nlink")
            ):
                raise PermissionError("The staged file changed before publication.")
            if original_security is not None and _windows_streams(Path(temporary)) != streams:
                raise PermissionError("The staged named streams changed before publication.")
            source_handles.close()
            # shortcut: rename has no expected-inode compare-and-swap. External
            # writers must coordinate saves after this final validation.
            if os.name == "nt":
                if original is None:
                    os.rename(temporary, path)
                else:
                    # MoveFileEx does not merge the target's DACL into a replacement
                    # that another process might have substituted after validation.
                    os.replace(temporary, path)
            elif original is None:
                # Unlike replace, link refuses to overwrite a newly arrived file.
                os.link(temporary, target, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            else:
                os.replace(temporary, target, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        finally:
            _remove_temporary(temporary, **options)
