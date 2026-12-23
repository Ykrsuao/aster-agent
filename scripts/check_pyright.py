# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ratchet type-checking gate backed by ``pyright --outputjson``.

- Every file not listed in ``scripts/pyright_baseline.json`` must have 0 errors.
- Files listed in the baseline may have fewer errors than recorded, never more.
- Run ``uv run python scripts/check_pyright.py --update-baseline`` after fixing
  pre-existing typing debt to tighten the baseline.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = Path(__file__).resolve().with_name("pyright_baseline.json")


def _rel_posix(raw_path: str) -> str:
    p = Path(raw_path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _run_pyright() -> dict[str, int]:
    proc = subprocess.run(
        ["pyright", "--outputjson"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode not in (0, 1):
        sys.stderr.write(
            proc.stderr or proc.stdout or f"pyright failed with exit code {proc.returncode}\n"
        )
        raise SystemExit(proc.returncode or 2)
    if not proc.stdout.strip():
        sys.stderr.write(proc.stderr or "pyright produced no JSON output\n")
        raise SystemExit(proc.returncode or 2)
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"pyright produced invalid JSON ({exc}): {proc.stderr or proc.stdout}\n")
        raise SystemExit(2) from exc
    counts: dict[str, int] = {}
    for diag in payload.get("generalDiagnostics", ()):
        if diag.get("severity") != "error":
            continue
        rel = _rel_posix(diag["file"])
        counts[rel] = counts.get(rel, 0) + 1
    return dict(sorted(counts.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Rewrite scripts/pyright_baseline.json from current pyright errors.",
    )
    args = parser.parse_args(argv)

    current = _run_pyright()
    if args.update_baseline:
        BASELINE_PATH.write_text(
            json.dumps(current, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            f"Updated {BASELINE_PATH.relative_to(REPO_ROOT).as_posix()}: "
            f"{len(current)} files, {sum(current.values())} errors."
        )
        return 0

    if not BASELINE_PATH.exists():
        sys.stderr.write(
            f"Missing baseline file {BASELINE_PATH}; run with --update-baseline first.\n"
        )
        return 2

    baseline: dict[str, int] = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    regressions: list[tuple[str, int, int]] = []
    for path, count in current.items():
        allowed = baseline.get(path, 0)
        if count > allowed:
            regressions.append((path, allowed, count))

    if regressions:
        sys.stderr.write("Pyright error regressions detected:\n")
        for path, allowed, count in regressions:
            sys.stderr.write(f"  {path}: {count} errors (baseline allows {allowed})\n")
        return 1

    improved = sum(max(0, baseline[p] - current.get(p, 0)) for p in baseline)
    print(
        f"OK: pyright ratchet passed ({sum(current.values())} errors across "
        f"{len(current)} files; baseline allows {sum(baseline.values())})."
    )
    if improved:
        print(
            f"Tip: {improved} baseline error(s) fixed — run "
            "`uv run python scripts/check_pyright.py --update-baseline` to tighten."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
