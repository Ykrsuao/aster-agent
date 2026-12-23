# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atomic locked writing of model entries into the YAML registry."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _connect_pkg() -> Any:
    return sys.modules[__package__ or "aster.unifiedllm.connect"]


ALIAS_MISSING = sentinel("ALIAS_MISSING")
ALIAS_UNCONDITIONAL = sentinel("ALIAS_UNCONDITIONAL")


def alias_target(models: dict, alias: str):
    """Return a copy of ``models[alias]`` as the value the user agreed to replace.

    Pass it to ``write(expected_alias=...)`` so the save fails if the file
    changed since. Returns ``ALIAS_MISSING`` if the alias does not exist,
    which is different from an alias set to null. Do not serialize or hash
    the value: older entries may contain secrets.
    """

    return deepcopy(models[alias]) if alias in models else ALIAS_MISSING


@contextmanager
def registry_write_lock(path: Path):
    """Hold the exclusive write lock of the registry file ``path``; yield the resolved path.

    The lock is a separate ``.<name>.lock`` file next to the registry file.
    When a save changes both the secrets file and the model file, take the
    secrets lock first, then this one. Do not call ``write()`` while holding
    this lock: it takes the lock itself through its own file descriptor.
    Recovery code holds it while checking which aliases use a credential and
    while restoring the secrets file.
    """
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    if getattr(_connect_pkg(), "sys", sys).platform == "win32":
        # Windows has no fcntl; filelock uses LockFileEx there and manages the
        # lock file itself.
        from filelock import FileLock

        with FileLock(lock_path):
            yield path
        return
    import fcntl

    # Never delete the lock file: a new file would let a writer skip processes
    # still waiting on the old one.
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)  # pyright: ignore[reportAttributeAccessIssue]
        yield path


def write(entry: dict, path: Path, *, alias: str, expected_alias=ALIAS_UNCONDITIONAL) -> None:
    """Save ``entry`` as ``alias`` in the registry file ``path``, under its write lock.

    ``expected_alias`` is the value from ``alias_target`` that the user saw
    when agreeing to the change; the save fails if the file's current value
    differs (``ALIAS_MISSING`` means the alias must not exist yet). Every
    frontend must pass it. Library callers may leave it out for an
    unconditional update (kept for backward compatibility). After a
    conflict, reload and ask the user again; never retry automatically. The
    error does not reveal the file's current value.

    Only the YAML text of this alias is replaced, so other entries and
    comments are kept as they are, and the file is replaced atomically.
    Raises ValueError if the entry is invalid or if normalising it for the
    save would change the settings that were tested.
    """
    candidate = _connect_pkg().configure_entry(entry)
    from ._verification import effective_config_snapshot
    from ._verification import routing_allows_save as current_baseline

    if current_baseline(entry, entry) and effective_config_snapshot(
        entry
    ) != effective_config_snapshot(candidate):
        raise ValueError(
            "Save normalization changed active settings; review and retest the candidate"
        )
    entry = candidate
    # Save the settings only. Test results, request bodies, catalogue data and
    # warnings belong to the Connect session (shown by
    # ``aster connect check --json``); saving them would write the whole history
    # of the Connect run into the registry.
    entry.pop("provenance", None)
    with _connect_pkg().registry_write_lock(path) as path:
        _connect_pkg()._write_entry(entry, path, alias=alias, expected_alias=expected_alias)


def _write_entry(
    entry: dict, path: Path, *, alias: str, expected_alias=ALIAS_UNCONDITIONAL
) -> None:
    """Replace ``alias`` in the registry file; the caller must hold the write lock.

    Reads the file, checks ``expected_alias`` (see ``write``), edits only the
    alias's YAML text, verifies that the result parses to the expected data
    and that the alias loads back exactly as ``entry``, then atomically
    replaces the file, keeping its permissions and line endings. Raises
    ValueError if the file is not a valid registry, uses YAML anchors, or
    was changed by someone else meanwhile.
    """
    original = path.read_bytes() if path.exists() else None
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    newline = "\r\n" if original and b"\r\n" in original else "\n"
    source = (original or b"").decode("utf-8").replace("\r\n", "\n")
    data = yaml.safe_load(source)
    if data is None:
        data = {}
    if isinstance(data, dict) and data.get("models") is None:
        data["models"] = {}
    if not isinstance(data, dict) or not isinstance(data.get("models", {}), dict):
        raise ValueError("Registry must be a mapping with a models mapping")
    current = data.get("models", {})
    if expected_alias is not ALIAS_UNCONDITIONAL:
        matches = (
            alias not in current
            if expected_alias is ALIAS_MISSING
            else alias in current and current[alias] == expected_alias
        )
        if not matches:
            raise ValueError("Alias changed since review; reload and confirm replacement again")
    document = yaml.compose(source)
    if any(isinstance(token, (yaml.AnchorToken, yaml.AliasToken)) for token in yaml.scan(source)):
        raise ValueError(
            "Registry uses YAML anchors or merge keys; expand them before updating with Connect"
        )
    models_node = (
        next((value for key, value in document.value if key.value == "models"), None)
        if document
        else None
    )
    alias_indent = models_node.start_mark.column if models_node and models_node.value else 2
    dumped = yaml.safe_dump({alias: entry}, sort_keys=False, allow_unicode=True).rstrip()
    indented = "\n".join(" " * alias_indent + line for line in dumped.splitlines()) + "\n"

    def content_end(node):
        # A block mapping's end position includes the comments after it.
        # Use the end of its last value instead, so comments placed before
        # the next entry stay with that entry.
        if isinstance(node, yaml.MappingNode) and node.value and not node.flow_style:
            return content_end(node.value[-1][1])
        if isinstance(node, yaml.SequenceNode) and node.value and not node.flow_style:
            return content_end(node.value[-1])
        return node.end_mark

    if models_node is not None and isinstance(models_node, yaml.ScalarNode):
        # "models:" with no value is null in YAML; treat it as empty.
        text = (
            source[: models_node.start_mark.index]
            + "\n"
            + indented
            + source[models_node.end_mark.index :]
        )
    elif models_node is None:
        separator = "" if not source or source.endswith("\n") else "\n"
        text = source + separator + "models:\n" + indented
    elif models_node.flow_style:
        models = {**data["models"], alias: entry}
        # An inline ({...}) mapping cannot be edited line by line; replace it whole.
        replacement = yaml.safe_dump(models, default_flow_style=True, sort_keys=False).strip()
        text = (
            source[: models_node.start_mark.index]
            + replacement
            + source[models_node.end_mark.index :]
        )
    elif alias in data["models"]:
        key, value = next((key, value) for key, value in models_node.value if key.value == alias)
        lines = source.splitlines(keepends=True)
        end = content_end(value)
        end_line = end.line + bool(end.column)
        text = "".join(lines[: key.start_mark.line]) + indented + "".join(lines[end_line:])
    else:
        end = content_end(models_node)
        insertion = sum(
            len(line) for line in source.splitlines(keepends=True)[: end.line + bool(end.column)]
        )
        prefix = "" if insertion == 0 or source[insertion - 1] == "\n" else "\n"
        text = source[:insertion] + prefix + indented + source[insertion:]
    expected = {**data, "models": {**data.get("models", {}), alias: entry}}
    if yaml.safe_load(text) != expected:
        raise ValueError("Could not construct the registry update without changing other entries")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            # Line endings are converted above; Windows text mode would turn
            # each \r\n into \r\r\n.
            newline="",
            dir=path.parent,
            prefix=path.name + ".",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text.replace("\n", newline))
            os.chmod(temporary.name, mode)
            temporary.flush()
            os.fsync(temporary.fileno())
        from aster.unifiedllm.registry import load_model_entries

        loaded = load_model_entries(temporary_path).get(alias)
        if loaded != entry:
            raise ValueError(
                "Saved alias did not resolve to the reviewed candidate; no changes made"
            )
        if (path.read_bytes() if path.exists() else None) != original:
            raise ValueError("Registry changed during write; reload before retrying")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
