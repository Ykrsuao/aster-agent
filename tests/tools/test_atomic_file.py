# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failed file edits preserve user bytes and permissions on the real filesystem."""

import errno
import io
import os
import stat
import struct

import pytest

from aster.tools import _atomic_file
from aster.tools.shell_tools import ShellTools


@pytest.mark.skipif(os.name == "nt", reason="non-Windows platform boundary")
@pytest.mark.parametrize(
    "name", ["_windows_open", "_windows_security", "_windows_copy_security", "_windows_streams"]
)
def test_windows_file_helpers_reject_other_hosts_before_loading_native_libraries(tmp_path, name):
    operation = getattr(_atomic_file, name)
    args = (
        (b"", tmp_path / "target") if name == "_windows_copy_security" else (tmp_path / "target",)
    )
    with pytest.raises(NotImplementedError, match="Windows"):
        operation(*args)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("operation", ["write_file", "path", "match"])
async def test_shell_partial_write_failure_preserves_original(tmp_path, monkeypatch, operation):
    path = tmp_path / "note.txt"
    original = b"original\r\nsecond line\n"
    path.write_bytes(original)
    shell = ShellTools(cwd=str(tmp_path))
    anchor = await shell.read("note.txt", (1, 1))
    wrapper = io.TextIOWrapper

    class PartialFailure(wrapper):
        def write(self, value):
            super().write(value[:4])
            self.flush()
            raise OSError(errno.ENOSPC, "disk full after partial write")

    monkeypatch.setattr(io, "TextIOWrapper", PartialFailure)
    try:
        with pytest.raises(OSError, match="disk full"):
            if operation == "write_file":
                await shell.write_file("note.txt", "new content")
            elif operation == "path":
                await shell.replace("note.txt", "original", "new")
            else:
                await shell.replace(anchor, "new")
        assert path.read_bytes() == original
        assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]
    finally:
        await shell.close()


@pytest.mark.parametrize("failure", ["flush", "publish"])
def test_failed_flush_or_publication_preserves_original(tmp_path, monkeypatch, failure):
    target = tmp_path / "note.txt"
    target.write_bytes(b"original")

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, f"{failure} failed")

    if failure == "flush":
        monkeypatch.setattr(os, "fsync", fail)
    else:
        monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match=failure):
        _atomic_file.atomic_write_text(target, "changed")
    assert target.read_bytes() == b"original"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]


def test_edit_during_staging_is_not_overwritten(tmp_path, monkeypatch):
    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    fsync = os.fsync

    def concurrent_edit(fd):
        fsync(fd)
        target.write_bytes(b"another editor's contents")

    monkeypatch.setattr(os, "fsync", concurrent_edit)
    with pytest.raises(PermissionError, match="target changed"):
        _atomic_file.atomic_write_text(target, "agent contents")
    assert target.read_bytes() == b"another editor's contents"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission changes without changing content")
def test_permission_change_during_staging_is_not_overwritten(tmp_path, monkeypatch):
    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    target.chmod(0o644)
    fsync = os.fsync

    def concurrent_restriction(fd):
        fsync(fd)
        target.chmod(0o600)

    monkeypatch.setattr(os, "fsync", concurrent_restriction)
    with pytest.raises(PermissionError, match="target changed"):
        _atomic_file.atomic_write_text(target, "agent contents")
    assert target.read_bytes() == b"original"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]


@pytest.mark.parametrize("operation", ["write_file", "path", "match"])
async def test_shell_rejects_hardlinks_without_splitting_aliases(tmp_path, operation):
    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    alias = tmp_path / "alias.txt"
    try:
        alias.hardlink_to(target)
    except OSError:
        pytest.skip("Filesystem does not support hardlinks")
    shell = ShellTools(cwd=str(tmp_path))
    try:
        anchor = await shell.read("note.txt", (1, 1))
        with pytest.raises(PermissionError, match="hard links.*explicit shell command"):
            if operation == "write_file":
                await shell.write_file("note.txt", "changed")
            elif operation == "path":
                await shell.replace("note.txt", "original", "changed")
            else:
                await shell.replace(anchor, "changed")
        assert target.read_bytes() == alias.read_bytes() == b"original"
        assert target.samefile(alias)
        assert sorted(item.name for item in tmp_path.iterdir()) == ["alias.txt", "note.txt"]
    finally:
        await shell.close()


def test_substituted_stage_is_rejected_before_publication(tmp_path):
    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    external = tmp_path / "protected.txt"
    external.write_bytes(b"external")

    def substitute_stage():
        temporary = next(tmp_path.glob(".aster-write-*.tmp"))
        temporary.unlink()
        temporary.hardlink_to(external)

    with pytest.raises(PermissionError, match="staged file changed"):
        _atomic_file.atomic_write_text(target, "agent contents", before_commit=substitute_stage)
    assert target.read_bytes() == b"original"
    assert external.read_bytes() == b"external"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt", "protected.txt"]


def test_cleanup_failure_does_not_report_a_committed_edit_as_failed(tmp_path, monkeypatch, caplog):
    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    unlink = os.unlink

    def cannot_clean(path, **kwargs):
        if str(path).endswith((".tmp", ".backup")):
            raise PermissionError("cleanup denied")
        return unlink(path, **kwargs)

    monkeypatch.setattr(os, "unlink", cannot_clean)
    _atomic_file.atomic_write_text(target, "saved")
    assert target.read_bytes() == b"saved"
    assert "Could not remove file-edit temporary" in caplog.text


@pytest.mark.skipif(os.name != "nt", reason="Windows DACL preservation")
def test_windows_dacl_survives_file_edit(tmp_path, monkeypatch):
    import subprocess

    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    account = subprocess.check_output(["whoami"], text=True).strip()
    subprocess.run(
        ["icacls", str(target), "/inheritance:r", "/grant:r", f"{account}:(F)"],
        check=True,
        capture_output=True,
    )

    def access_rules(path):
        descriptor = _atomic_file._windows_security(path)
        control = struct.unpack_from("<H", descriptor, 2)[0]
        dacl_offset = struct.unpack_from("<I", descriptor, 16)[0]
        acl_size = struct.unpack_from("<H", descriptor, dacl_offset + 2)[0]
        return control & 0x1000, descriptor[dacl_offset : dacl_offset + acl_size]

    before = access_rules(target)
    assert before[0]  # SE_DACL_PROTECTED: parent permissions cannot be inherited.
    wrapper = io.TextIOWrapper

    class CheckStagedPermissions(wrapper):
        def write(self, value):
            temporary = next(tmp_path.glob(".aster-write-*.tmp"))
            assert access_rules(temporary) == before
            return super().write(value)

    monkeypatch.setattr(io, "TextIOWrapper", CheckStagedPermissions)
    _atomic_file.atomic_write_text(target, "saved")
    assert target.read_bytes() == b"saved"
    assert access_rules(target) == before


@pytest.mark.skipif(os.name != "nt", reason="Windows DACL write checks")
@pytest.mark.parametrize("operation", ["write_file", "path", "match"])
async def test_windows_denied_write_preserves_original(tmp_path, operation):
    import subprocess

    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    account = subprocess.check_output(["whoami"], text=True).strip()
    subprocess.run(
        ["icacls", str(target), "/deny", f"{account}:(WD)"],
        check=True,
        capture_output=True,
    )
    before = _atomic_file._windows_security(target)
    shell = ShellTools(cwd=str(tmp_path))
    try:
        anchor = await shell.read("note.txt", (1, 1))
        with pytest.raises(PermissionError):
            if operation == "write_file":
                await shell.write_file("note.txt", "changed")
            elif operation == "path":
                await shell.replace("note.txt", "original", "changed")
            else:
                await shell.replace(anchor, "changed")
        assert target.read_bytes() == b"original"
        assert _atomic_file._windows_security(target) == before
        assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]
    finally:
        await shell.close()


@pytest.mark.skipif(os.name != "nt", reason="NTFS named data streams")
def test_windows_named_stream_copy_failure_preserves_original(tmp_path, monkeypatch):
    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    stream = target.with_name("note.txt:user_note")
    stream.write_bytes(b"attached data")

    def partial_copy(reader, writer, **kwargs):
        writer.write(reader.read(4))
        writer.flush()
        raise OSError(errno.ENOSPC, "named stream copy failed")

    monkeypatch.setattr(_atomic_file.shutil, "copyfileobj", partial_copy)
    with pytest.raises(OSError, match="named stream copy failed"):
        _atomic_file.atomic_write_text(target, "changed")
    assert target.read_bytes() == b"original"
    assert stream.read_bytes() == b"attached data"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]


@pytest.mark.skipif(os.name != "nt", reason="NTFS named data streams")
@pytest.mark.parametrize("change", ["add", "remove"])
def test_windows_concurrent_stream_change_preserves_original(tmp_path, monkeypatch, change):
    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    stream = target.with_name("note.txt:user_note")
    stream.write_bytes(b"attached data")
    added = target.with_name("note.txt:new_note")
    wrapper = io.TextIOWrapper

    class ConcurrentStreamChange(wrapper):
        def write(self, value):
            if change == "add":
                added.write_bytes(b"another editor's data")
            else:
                stream.unlink()
            return super().write(value)

    monkeypatch.setattr(io, "TextIOWrapper", ConcurrentStreamChange)
    with pytest.raises(PermissionError):
        _atomic_file.atomic_write_text(target, "changed")
    assert target.read_bytes() == b"original"
    assert stream.read_bytes() == b"attached data"
    if change == "add":
        assert added.read_bytes() == b"another editor's data"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]


@pytest.mark.skipif(os.name != "nt", reason="NTFS named data streams")
def test_windows_filesystem_without_named_streams_remains_writable(tmp_path, monkeypatch):
    import ctypes

    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    load = ctypes.WinDLL

    def no_stream_support(path, level, data, flags):
        ctypes.set_last_error(87)  # ERROR_INVALID_PARAMETER on FAT/exFAT.
        return ctypes.c_void_p(-1).value

    class NoStreamSupport:
        def __init__(self, library):
            self.library = library
            self.FindFirstStreamW = no_stream_support

        def __getattr__(self, name):
            return getattr(self.library, name)

    def load_library(name, *args, **kwargs):
        library = load(name, *args, **kwargs)
        return NoStreamSupport(library) if name == "kernel32" else library

    monkeypatch.setattr(ctypes, "WinDLL", load_library)
    _atomic_file.atomic_write_text(target, "changed")
    assert target.read_bytes() == b"changed"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]


@pytest.mark.skipif(os.name != "nt", reason="NTFS named data streams")
def test_windows_incomplete_stream_enumeration_preserves_original(tmp_path, monkeypatch):
    import ctypes

    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    stream = target.with_name("note.txt:user_note")
    stream.write_bytes(b"attached data")
    load = ctypes.WinDLL

    def fail_next(handle, data):
        ctypes.set_last_error(5)
        return 0

    class FailedEnumeration:
        def __init__(self, library):
            self.library = library
            self.FindNextStreamW = fail_next

        def __getattr__(self, name):
            return getattr(self.library, name)

    def load_library(name, *args, **kwargs):
        library = load(name, *args, **kwargs)
        return FailedEnumeration(library) if name == "kernel32" else library

    monkeypatch.setattr(ctypes, "WinDLL", load_library)
    with pytest.raises(PermissionError):
        _atomic_file.atomic_write_text(target, "changed")
    assert target.read_bytes() == b"original"
    assert stream.read_bytes() == b"attached data"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]


@pytest.mark.skipif(os.name != "nt", reason="NTFS named data streams")
def test_windows_busy_named_stream_preserves_original(tmp_path):
    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    stream = target.with_name("note.txt:user_note")
    stream.write_bytes(b"attached data")

    with stream.open("r+b"):
        with pytest.raises(PermissionError):
            _atomic_file.atomic_write_text(target, "changed")
    assert target.read_bytes() == b"original"
    assert stream.read_bytes() == b"attached data"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]


@pytest.mark.skipif(os.name != "nt", reason="Windows owner/group preservation")
def test_windows_owner_copy_failure_does_not_publish(tmp_path, monkeypatch):
    import ctypes

    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    before = _atomic_file._windows_security(target)
    load = ctypes.WinDLL
    attempted = []

    def different_owner(left, right):
        return 0

    def deny_owner_copy(path, information, descriptor):
        attempted.append(information)
        ctypes.set_last_error(5)  # ERROR_ACCESS_DENIED
        return 0

    class SecurityWithDifferentOwner:
        def __init__(self, library):
            self.library = library
            self.EqualSid = different_owner
            self.SetFileSecurityW = deny_owner_copy

        def __getattr__(self, name):
            return getattr(self.library, name)

    def denied_security(name, *args, **kwargs):
        library = load(name, *args, **kwargs)
        return SecurityWithDifferentOwner(library) if name == "advapi32" else library

    monkeypatch.setattr(ctypes, "WinDLL", denied_security)
    with pytest.raises(PermissionError, match="owner, group or access rules"):
        _atomic_file.atomic_write_text(target, "agent contents")
    assert attempted and attempted[0] & 3 == 3
    assert target.read_bytes() == b"original"
    assert _atomic_file._windows_security(target) == before
    assert sorted(item.name for item in tmp_path.iterdir()) == ["note.txt"]


@pytest.mark.skipif(os.name != "nt", reason="Windows DACL changes do not change creation time")
def test_windows_dacl_change_during_staging_is_not_overwritten(tmp_path, monkeypatch):
    import subprocess

    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    fsync = os.fsync
    before = _atomic_file._windows_security(target)
    restricted = None

    def concurrent_restriction(fd):
        nonlocal restricted
        fsync(fd)
        subprocess.run(
            ["icacls", str(target), "/deny", "*S-1-5-32-546:(R)"],
            check=True,
            capture_output=True,
        )
        restricted = _atomic_file._windows_security(target)
        assert restricted != before

    monkeypatch.setattr(os, "fsync", concurrent_restriction)
    with pytest.raises(PermissionError, match="target.*changed"):
        _atomic_file.atomic_write_text(target, "agent contents")
    assert target.read_bytes() == b"original"
    assert _atomic_file._windows_security(target) == restricted


@pytest.mark.skipif(os.name != "nt", reason="Windows publication must not merge DACLs")
def test_last_moment_stage_hardlink_does_not_change_external_dacl(tmp_path, monkeypatch):
    import subprocess

    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    external = tmp_path / "protected.txt"
    external.write_bytes(b"external secret")
    subprocess.run(
        ["icacls", str(external), "/deny", "*S-1-5-32-546:(R)"],
        check=True,
        capture_output=True,
    )
    before = _atomic_file._windows_security(external)
    assert before != _atomic_file._windows_security(target)
    replace = os.replace

    def substitute_stage(source, destination, **kwargs):
        os.unlink(source)
        os.link(external, source)
        return replace(source, destination, **kwargs)

    monkeypatch.setattr(os, "replace", substitute_stage)
    _atomic_file.atomic_write_text(target, "agent contents")
    assert external.read_bytes() == b"external secret"
    assert _atomic_file._windows_security(external) == before


@pytest.mark.skipif(not hasattr(os, "setxattr"), reason="requires Linux POSIX access ACL xattrs")
def test_posix_acl_and_owner_survive_without_restoring_privileged_mode(tmp_path, monkeypatch):
    target = tmp_path / "note.txt"
    target.write_bytes(b"original")
    # A named-user ACL with a zero mask must never inherit a wider parent ACL.
    acl = struct.pack("<I", 2) + b"".join(
        struct.pack("<HHI", tag, permission, identifier)
        for tag, permission, identifier in (
            (1, 6, 0xFFFFFFFF),
            (2, 4, os.getuid() + 1),
            (4, 0, 0xFFFFFFFF),
            (16, 0, 0xFFFFFFFF),
            (32, 0, 0xFFFFFFFF),
        )
    )
    try:
        os.setxattr(target, "system.posix_acl_access", acl)
    except OSError as error:
        if error.errno in {errno.ENOTSUP, errno.EOPNOTSUPP}:
            pytest.skip("Filesystem has no POSIX ACL support")
        raise
    target.chmod(target.stat().st_mode | stat.S_ISUID | stat.S_ISGID)
    before = target.stat()
    wrapper = io.TextIOWrapper

    class CheckStagedPermissions(wrapper):
        def write(self, value):
            staged = os.fstat(self.fileno())
            assert (staged.st_uid, staged.st_gid) == (before.st_uid, before.st_gid)
            assert os.getxattr(self.fileno(), "system.posix_acl_access") == acl
            assert not staged.st_mode & (stat.S_ISUID | stat.S_ISGID)
            return super().write(value)

    monkeypatch.setattr(io, "TextIOWrapper", CheckStagedPermissions)
    _atomic_file.atomic_write_text(target, "saved")
    after = target.stat()
    assert target.read_bytes() == b"saved"
    assert os.getxattr(target, "system.posix_acl_access") == acl
    assert (after.st_uid, after.st_gid) == (before.st_uid, before.st_gid)
    assert not after.st_mode & (stat.S_ISUID | stat.S_ISGID)
