#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run inside WSL 2 by .github/workflows/wsl.yml, from the Windows checkout.
# Host coverage only; real microVM tests run in ci.yml's Linux sandbox job.
# As root it installs system packages, copies the checkout to a normal user's
# home and re-runs itself as that user; the tests never run as root (root
# bypasses file-permission checks).
# This covers host behavior; real microVM tests run in ci.yml's Linux sandbox job.
# Usage: bash scripts/wsl_ci.sh quick|full
set -euo pipefail
mode="${1:?usage: wsl_ci.sh quick|full}"
case "$mode" in quick | full) ;; *)
  echo "unknown mode: $mode" >&2
  exit 2
  ;;
esac

if [ "$(id -u)" = 0 ]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  # Pyright's static-contract tests need Node. Install it explicitly rather
  # than relying on pyright's runtime nodeenv download during the test suite.
  apt-get install -y -qq curl ca-certificates git rsync ripgrep nodejs >/dev/null
  id ci >/dev/null 2>&1 || useradd --create-home --shell /bin/bash ci
  # Work on the Linux filesystem: /mnt/c is slow and ignores chmod.
  rsync -a --delete --exclude .venv ./ /home/ci/repo/
  chown -R ci:ci /home/ci/repo
  exec runuser -u ci -- env HOME=/home/ci USER=ci bash /home/ci/repo/scripts/wsl_ci.sh "$mode"
fi

# Pinned uv release, verified against its published SHA256 before use (no curl | sh).
UV_VERSION=0.14.0
UV_SHA256=5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9
uv_dir="$(mktemp -d)"
curl -LsSf -o "$uv_dir/uv.tar.gz" "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
echo "${UV_SHA256}  $uv_dir/uv.tar.gz" | sha256sum -c -
tar -xzf "$uv_dir/uv.tar.gz" -C "$uv_dir"
mkdir -p "$HOME/.local/bin"
install -m 0755 "$uv_dir/uv-x86_64-unknown-linux-gnu/uv" "$uv_dir/uv-x86_64-unknown-linux-gnu/uvx" "$HOME/.local/bin/"
export PATH="$HOME/.local/bin:$PATH"

cd "$HOME/repo"
uname -a
id
uv --version

uv sync --frozen --all-extras --no-extra sandbox --no-extra microsandbox
uv run --frozen --no-sync python scripts/windows_smoke.py
if [ "$mode" = quick ]; then
  uv run --frozen --no-sync pytest -q tests/test_native_windows.py tests/tools/test_bash_session.py \
    tests/storage tests/runtime/test_producers.py
else
  uv run --frozen --no-sync pytest -q -m "not integration and not stress and not sandbox"
fi
