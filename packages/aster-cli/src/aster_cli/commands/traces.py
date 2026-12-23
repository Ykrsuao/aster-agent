# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Manage trace and evaluation files.

Usage:
    aster traces delete                          # Delete, with confirmation
    aster traces delete -n                       # Dry run
    aster traces delete --older-than 7           # Only files >7 days old
    aster traces list                            # List trace directories
    aster traces stats                           # Show trace file statistics
"""

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import click

from aster_cli._common import find_project_root, format_size
from aster_cli.commands._otlp_helpers import get_journal_record

# Recognize historical results without treating them as execution traces.
EVAL_SUFFIXES = (".aster-eval.jsonl", ".noo-eval.jsonl", ".006eval.json")
NON_TRACE_SUFFIXES = (".annotations.jsonl", ".006summary.json", *EVAL_SUFFIXES)

# Directories to skip when scanning for trace files
EXCLUDE_DIRS = {
    ".venv",
    "venv",
    "node_modules",
    ".git",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "target",
}


# ---------------------------------------------------------------------------
# File discovery helpers
# ---------------------------------------------------------------------------


def _discover_trace_dirs(root: Path | None = None) -> list[Path]:
    """Discover configured file-backed trace directories without a recursive scan.

    The live trace viewer stores spans in SQLite via OTLP/Journal ingestion; JSONL
    trace files are an explicit fallback/export path.  Keep this helper bounded to
    locations Aster itself can write: the project trace dir used by TUI
    ``--trace``, the legacy ``./traces`` convention at the project root, and an
    explicit ``TRACE_DIR`` override when present.
    """
    project_root = root.resolve() if root is not None else find_project_root().resolve()
    candidates = [
        _project_trace_dir(project_root),
        project_root / "traces",
    ]

    env_trace_dir = os.getenv("TRACE_DIR")
    if env_trace_dir:
        env_path = Path(env_trace_dir).expanduser()
        candidates.append(env_path if env_path.is_absolute() else Path.cwd() / env_path)

    return sorted({path.resolve() for path in candidates if path.is_dir()})


def _project_trace_dir(root: Path | None = None) -> Path:
    """Return the project-local JSONL trace directory used by TUI ``--trace``."""
    project_root = root.resolve() if root is not None else find_project_root().resolve()
    return project_root / ".aster" / "traces"


class _TraceInfo(NamedTuple):
    has_session: bool
    stat: os.stat_result


def _is_trace_record(record: dict) -> bool:
    def objects(items: object) -> bool:
        return isinstance(items, list) and all(isinstance(item, dict) for item in items)

    if "resourceSpans" in record:
        resources = record["resourceSpans"]
        if not objects(resources):
            return False
        for resource in resources:
            if not isinstance(resource.get("resource", {}), dict):
                return False
            scopes = resource.get("scopeSpans", [])
            if not objects(scopes) or any(not objects(scope.get("spans", [])) for scope in scopes):
                return False
            if "resource" not in resource and "scopeSpans" not in resource:
                return False
        return True
    if journal := get_journal_record(record):
        match journal.get("type"):
            case "manifest":
                return True
            case "call":
                return isinstance(journal.get("call"), dict)
            case "blocks":
                return objects(journal.get("blocks"))
            case _:
                return False
    span_id = record.get("span_id") or record.get("spanId")
    name = record.get("name")
    return isinstance(span_id, str) and bool(span_id) and isinstance(name, str) and bool(name)


def _inspect_trace_file(path: Path) -> _TraceInfo | None:
    """Identify the exact file inspected, skipping unrecognized or incomplete files."""
    if path.name.endswith(NON_TRACE_SUFFIXES):
        return None
    has_session = False
    has_trace = False

    def check_session(fields: dict) -> dict:
        nonlocal has_session
        # Flat attributes, journal envelopes and OTLP key/value pairs.
        if fields.get("session.id") or fields.get("session_id"):
            has_session = True
        if fields.get("key") == "session.id" and fields.get("value"):
            has_session = True
        return fields

    try:
        with path.open(encoding="utf-8-sig") as stream:
            stat = os.fstat(stream.fileno())
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line, object_hook=check_session)
                if not isinstance(record, dict):
                    return None
                if (
                    has_trace
                    and set(record) == {"annotations"}
                    and isinstance(record["annotations"], list)
                ):
                    continue
                if not _is_trace_record(record):
                    return None
                has_trace = True
    except OSError, ValueError, RecursionError:
        return None
    return _TraceInfo(has_session, stat) if has_trace else None


def _trace_candidates(root: Path) -> list[Path]:
    files: list[Path] = []
    _collect_files(root, "*.jsonl", files)
    return files


def _scan_traces(roots: list[Path]) -> dict[Path, _TraceInfo]:
    return {
        path: info
        for path in _collect_unique(roots, _trace_candidates)
        if (info := _inspect_trace_file(path)) is not None
    }


def _find_trace_files(root: Path) -> list[Path]:
    return list(_scan_traces([root]))


def _find_eval_files(root: Path) -> list[Path]:
    """Find current and historical evaluation files."""
    eval_files: list[Path] = []
    for suffix in EVAL_SUFFIXES:
        _collect_files(root, f"*{suffix}", eval_files)
    return sorted(eval_files)


def _collect_files(root: Path, pattern: str, out: list[Path]):
    """Walk directory tree collecting files matching pattern, skipping excluded dirs."""
    try:
        for f in root.glob(pattern):
            if f.is_file() and not f.is_symlink():
                out.append(f)
        for entry in root.iterdir():
            if (
                entry.is_dir()
                and not entry.is_symlink()
                and not entry.is_junction()
                and entry.name not in EXCLUDE_DIRS
            ):
                _collect_files(entry, pattern, out)
    except PermissionError:
        pass


def _resolve_scan_roots(directory: str | None) -> list[Path]:
    """Return target directories to scan: explicit DIRECTORY or discovered trace dirs."""
    if directory is not None:
        return [Path(directory).resolve()]
    return _discover_trace_dirs()


def _collect_unique(roots: list[Path], finder) -> list[Path]:
    """Run *finder* across *roots* and return sorted unique resolved paths."""
    seen: set[Path] = set()
    files: list[Path] = []
    for r in roots:
        for f in finder(r):
            resolved = f.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(f)
    return sorted(files)


# ---------------------------------------------------------------------------
# CLI group + subcommands
# ---------------------------------------------------------------------------


@click.group()
def command():
    """Manage trace and evaluation files."""


@command.command()
@click.argument("directory", type=click.Path(exists=True), required=False, default=None)
@click.option("--dry-run", "-n", is_flag=True, help="Show what would be deleted without deleting.")
@click.option("--older-than", type=int, metavar="DAYS", help="Only files older than N days.")
@click.option("--all", "delete_all", is_flag=True, help="Delete ALL traces (ignore session.id).")
@click.option("--evals", is_flag=True, help="Also delete eval files (.aster-eval.jsonl).")
@click.option("--evals-only", is_flag=True, help="Only delete eval files (skip traces).")
@click.option("-y", "--yes", is_flag=True, help="Skip confirmation prompt.")
def delete(
    directory: str | None,
    dry_run: bool,
    older_than: int | None,
    delete_all: bool,
    evals: bool,
    evals_only: bool,
    yes: bool,
):
    """Delete trace and evaluation files.

    DIRECTORY is the root directory to scan (default: discovered trace
    directories from ``aster traces list``).

    \b
    By default, traces with a session.id are preserved (they belong to a
    tracked session). Use --all to override this.

    \b
    Examples:
        aster traces delete                          # Delete, with confirmation
        aster traces delete -n                       # Dry run (show what would go)
        aster traces delete --older-than 7           # Only files >7 days old
        aster traces delete --all -y                 # Delete everything, no prompt
        aster traces delete --evals                  # Include eval files
    """
    roots = _resolve_scan_roots(directory)
    if not roots:
        click.echo("No trace directories found.")
        return

    click.echo(f"Scanning: {', '.join(str(r) for r in roots)}")

    all_files: list[tuple[str, Path]] = []
    trace_files: dict[Path, _TraceInfo] = {}

    if not evals_only:
        trace_files = _scan_traces(roots)
        click.echo(f"Found {len(trace_files)} trace files")
        all_files.extend(("trace", f) for f in trace_files)

    if evals or evals_only:
        eval_files = _collect_unique(roots, _find_eval_files)
        click.echo(f"Found {len(eval_files)} eval files")
        all_files.extend(("eval", f) for f in eval_files)

    if not all_files:
        click.echo("\nNo files found.")
        return

    if older_than:
        cutoff = datetime.now() - timedelta(days=older_than)
        cutoff_ts = cutoff.timestamp()
        all_files = [(t, f) for t, f in all_files if f.stat().st_mtime < cutoff_ts]
        click.echo(f"Filtered to {len(all_files)} files older than {older_than} days")

    to_delete = []
    for file_type, f in all_files:
        if file_type == "eval" or delete_all or not trace_files[f].has_session:
            to_delete.append((file_type, f))

    if not to_delete:
        click.echo("\nNo files to delete.")
        return

    total_size = sum(f.stat().st_size for _, f in to_delete)
    trace_count = sum(1 for t, _ in to_delete if t == "trace")
    eval_count = sum(1 for t, _ in to_delete if t == "eval")

    click.echo(f"\nFiles to delete: {len(to_delete)} ({format_size(total_size)})")
    if trace_count:
        click.echo(f"  - {trace_count} trace files")
    if eval_count:
        click.echo(f"  - {eval_count} eval files")

    if dry_run:
        click.secho("\n[DRY RUN] Files that would be deleted:", fg="yellow")
        for file_type, f in to_delete[:20]:
            click.echo(f"  [{file_type}] {f}")
        if len(to_delete) > 20:
            click.echo(f"  ... and {len(to_delete) - 20} more")
        return

    if not yes:
        click.confirm(
            f"\nDelete {len(to_delete)} files ({format_size(total_size)})?",
            abort=True,
        )

    click.echo("\nDeleting files...")
    deleted = 0
    freed = 0
    for file_type, f in to_delete:
        try:
            current = f.lstat()
            if file_type == "trace":
                scanned = trace_files[f].stat
                if (
                    not os.path.samestat(current, scanned)
                    or current.st_size != scanned.st_size
                    or current.st_mtime_ns != scanned.st_mtime_ns
                ):
                    click.secho(f"  Skipped [changed since scan]: {f}", fg="yellow")
                    continue
            f.unlink()
            deleted += 1
            freed += current.st_size
            if not sys.stdout.isatty() or deleted <= 20 or deleted == len(to_delete):
                click.echo(f"  Deleted [{file_type}]: {f}")
        except OSError as e:
            click.secho(f"  Error deleting {f}: {e}", fg="red")

    click.secho(f"\nDeleted {deleted} files ({format_size(freed)} freed).", fg="green")


@command.command("list")
@click.option(
    "--root",
    type=click.Path(exists=True),
    default=None,
    help="Project root to scan (auto-detected by default).",
)
def list_dirs(root: str | None):
    """List discovered trace directories.

    \b
    Examples:
        aster traces list
        aster traces list --root /path/to/project
    """
    project_root = (Path(root) if root else find_project_root()).resolve()
    dirs = _discover_trace_dirs(project_root)

    if not dirs:
        click.echo("No trace directories found.")
        return

    click.echo(f"Trace directories (from {project_root}):\n")
    for d in dirs:
        matched = _find_trace_files(d)
        trace_count = len(matched)
        total_size = sum(f.stat().st_size for f in matched)
        rel = d.relative_to(project_root) if d.is_relative_to(project_root) else d

        count_str = f"{trace_count} traces" if trace_count else "empty"
        size_str = f", {format_size(total_size)}" if total_size else ""

        click.echo(f"  {rel}/  ({count_str}{size_str})")


@command.command()
@click.argument("directory", type=click.Path(exists=True), required=False, default=None)
def stats(directory: str | None):
    """Show statistics about trace files.

    \b
    Examples:
        aster traces stats
        aster traces stats ./traces
    """
    roots = _resolve_scan_roots(directory)
    if not roots:
        click.echo("No trace directories found.")
        return

    trace_files = _scan_traces(roots)
    eval_files = _collect_unique(roots, _find_eval_files)
    label = ", ".join(str(r) for r in roots)

    if not trace_files and not eval_files:
        click.echo(f"No trace or eval files found in {label}")
        return

    click.echo(f"Trace statistics for: {label}\n")

    if trace_files:
        total_size = sum(info.stat.st_size for info in trace_files.values())
        with_session = sum(info.has_session for info in trace_files.values())
        without_session = len(trace_files) - with_session

        now = datetime.now().timestamp()
        ages = [(now - info.stat.st_mtime) / 86400 for info in trace_files.values()]

        click.echo(f"  Trace files:     {len(trace_files)}")
        click.echo(f"  Total size:      {format_size(total_size)}")
        click.echo(f"  With session.id: {with_session}")
        click.echo(f"  Without session: {without_session}")
        if ages:
            click.echo(f"  Oldest:          {max(ages):.0f} days")
            click.echo(f"  Newest:          {min(ages):.1f} days")

    if eval_files:
        total_size = sum(f.stat().st_size for f in eval_files)
        click.echo(f"\n  Eval files:      {len(eval_files)}")
        click.echo(f"  Eval size:       {format_size(total_size)}")
