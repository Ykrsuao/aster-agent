# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build aster-mxc release distributions aligned to the repository Git version.

Maturin reads ``[project].version`` from ``pyproject.toml`` when it is static
(overriding ``Cargo.toml`` without modifying ``Cargo.lock``). This script
stages a temporary copy of ``packages/aster-mxc``, injects the repository's
PEP 440 version (matching ``uv-dynamic-versioning``), and invokes ``maturin``
with ``--locked`` so the repo working tree stays untouched and clean.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "packages/aster-mxc"
FALLBACK_VERSION = "0.0.6"
DYNAMIC_VERSION_LINE = 'dynamic = ["version"]'


def derive_git_version(root: Path = ROOT) -> str:
    """Derive the PEP 440 version matching ``[tool.uv-dynamic-versioning]``."""
    try:
        described = subprocess.check_output(
            ["git", "describe", "--tags", "--long", "--match", "v[0-9]*"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        # Match dunamai/uv-dynamic-versioning when a fork has no vX.Y.Z tags yet:
        # 0.0.0 bumped to 0.0.1.dev<commit-count>.
        try:
            count = int(
                subprocess.check_output(
                    ["git", "rev-list", "--count", "HEAD"],
                    cwd=root,
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            )
            return f"0.0.1.dev{count}" if count > 0 else FALLBACK_VERSION
        except (OSError, ValueError, subprocess.CalledProcessError):
            return FALLBACK_VERSION
    match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)-(\d+)-g[0-9a-f]+", described)
    if not match:
        return FALLBACK_VERSION
    major, minor, patch, distance = (int(part) for part in match.groups())
    if distance == 0:
        return f"{major}.{minor}.{patch}"
    return f"{major}.{minor}.{patch + 1}.dev{distance}"


def stage_package(source: Path, staging: Path, version: str) -> Path:
    """Copy ``packages/aster-mxc`` into *staging* with a concrete PEP 440 version."""
    shutil.copytree(
        source, staging, ignore=shutil.ignore_patterns("target", "__pycache__", "*.pyc")
    )
    pyproject = staging / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    if DYNAMIC_VERSION_LINE not in text:
        raise ValueError(f"{pyproject}: expected {DYNAMIC_VERSION_LINE!r}")
    pyproject.write_text(
        text.replace(DYNAMIC_VERSION_LINE, f'version = "{version}"', 1),
        encoding="utf-8",
    )
    return staging


def build_distributions(
    *,
    out_dir: Path,
    version: str | None = None,
    wheel: bool = True,
    sdist: bool = False,
    compatibility: str | None = None,
    auditwheel: str | None = None,
    target: str | None = None,
    maturin_cmd: list[str] | None = None,
) -> list[Path]:
    """Build ``aster-mxc`` wheel and/or sdist into *out_dir*."""
    resolved_version = version or derive_git_version()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = maturin_cmd or [sys.executable, "-m", "maturin"]
    before = {path.name for path in out_dir.iterdir()}

    with tempfile.TemporaryDirectory(prefix="aster-mxc-build-") as tmp:
        staged = stage_package(PACKAGE_DIR, Path(tmp) / "aster-mxc", resolved_version)
        manifest = str(staged / "Cargo.toml")
        env = {**os.environ, "CARGO_TARGET_DIR": str(PACKAGE_DIR / "target")}
        if sdist:
            subprocess.run(
                [*runner, "sdist", "--manifest-path", manifest, "--out", str(out_dir)],
                cwd=staged,
                env=env,
                check=True,
            )
        if wheel:
            cmd = [
                *runner,
                "build",
                "--release",
                "--locked",
                "--manifest-path",
                manifest,
                "--out",
                str(out_dir),
            ]
            if compatibility:
                cmd += ["--compatibility", compatibility]
            if auditwheel:
                cmd += ["--auditwheel", auditwheel]
            if target:
                cmd += ["--target", target]
            subprocess.run(cmd, cwd=staged, env=env, check=True)

    return sorted(path for path in out_dir.iterdir() if path.name not in before)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--version", help="Explicit PEP 440 version (default: derive from git tag)")
    parser.add_argument("--sdist", action="store_true", help="Also build the source distribution")
    parser.add_argument(
        "--sdist-only", action="store_true", help="Build only the source distribution"
    )
    parser.add_argument(
        "--compatibility",
        help="Maturin --compatibility tag (e.g. manylinux_2_28, manylinux2014, off)",
    )
    parser.add_argument(
        "--auditwheel",
        choices=("repair", "check", "warn", "skip"),
        help="Maturin --auditwheel mode on Linux",
    )
    parser.add_argument("--target", help="Optional Rust target triple passed to maturin")
    args = parser.parse_args(argv)

    maturin = shutil.which("maturin")
    runner = [maturin] if maturin else ["uv", "tool", "run", "maturin"]
    built = build_distributions(
        out_dir=args.out_dir,
        version=args.version,
        wheel=not args.sdist_only,
        sdist=args.sdist or args.sdist_only,
        compatibility=args.compatibility,
        auditwheel=args.auditwheel,
        target=args.target,
        maturin_cmd=runner,
    )
    for path in built:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
