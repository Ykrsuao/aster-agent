# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicitly invoked, bounded model benchmark in a temporary coding workspace."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import shlex
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from aster_cli.coding.agent import CodingAgent

import aster.agent as agent_module
from aster.interactive import Done, SummarizationConfig
from aster.secrets import load_secrets_into_env
from aster.storage.sqlite import SQLiteStorageManager
from aster.task_budget import TaskBudgetError, TaskBudgetExceeded, TaskBudgetLimits
from aster.unifiedllm import RetryConfig, registry
from aster.unifiedllm.cache_diagnostics import CacheDiagnostics

if __package__:
    from ._environment import temporary_environment
else:
    from _environment import temporary_environment

LIMITS = TaskBudgetLimits(calls=8, tokens=120_000, time_seconds=300)
REPLY_TOKENS = 2048


def _prepare_workspace(workspace: Path) -> Path:
    config = workspace / ".aster"
    config.mkdir()
    args = (Path(sys.executable).as_posix(), "-m", "unittest", "-q")
    command = (
        "& " + " ".join("'" + arg.replace("'", "''") + "'" for arg in args)
        if sys.platform == "win32"
        else shlex.join(args)
    )
    (config / "settings.yaml").write_text(
        json.dumps(
            {
                "coding": {
                    "task_budget": LIMITS.model_dump(),
                    "required_checks": {
                        "unit": {
                            "command": command,
                            "files": ["arithmetic.py", "test_arithmetic.py"],
                            "timeout": 20,
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    (workspace / "AGENTS.md").write_text(
        "Only edit arithmetic.py. Do not edit tests or settings. Use the existing unit check.\n",
        encoding="utf-8",
    )
    (workspace / "arithmetic.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (workspace / "test_arithmetic.py").write_text(
        "import unittest\nfrom arithmetic import add\n\n"
        "class ArithmeticTests(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        for a, b in ((2, 3), (-2, 3), (0, 4)):\n"
        "            self.assertEqual(add(a, b), a + b)\n",
        encoding="utf-8",
    )
    return config


async def run_workflow(model: str, output: Path) -> dict:
    """Resolve an existing alias, then run at most eight provider attempts."""
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8"):
        pass
    load_secrets_into_env()
    registry.ensure_loaded()
    if model not in registry.MODELS:
        return {"status": "unknown_alias", "calls": 0}
    clients = []
    owner = None
    phase = "setup"
    completed = []
    outcome = {"status": "completed"}
    diagnostics = CacheDiagnostics(output)
    try:
        # Resolve routes and credentials before isolating the benchmark's config.
        with temporary_environment({"LITELLM_LOCAL_MODEL_COST_MAP": "True"}):
            for _ in range(2):
                clients.append(
                    registry.get_llm_client(
                        model,
                        max_tokens=REPLY_TOKENS,
                        num_retries=0,
                        max_retries=0,
                        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
                    )
                )
        with tempfile.TemporaryDirectory(prefix="aster-live-cache-") as temporary:
            workspace = Path(temporary)
            config = _prepare_workspace(workspace)
            protected_files = {
                path: path.read_bytes()
                for path in (workspace / "test_arithmetic.py", config / "settings.yaml")
            }
            environment = {
                "ASTER_USER_DIR": str(workspace / "user-config"),
                "ASTER_PROJECT_DIR": str(config),
                "ASTER_SETTINGS": str(config / "settings.yaml"),
                "ASTER_TRUST_ALL_WORKSPACES": "1",
                "ASTER_CACHE_DIAGNOSTICS": "",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            }
            with (
                temporary_environment(environment),
                patch.object(agent_module, "_auto_tracing_attempted", True),
            ):
                for resumed, client in enumerate(clients):
                    storage = SQLiteStorageManager(workspace / "session.db")
                    agent = None
                    try:
                        agent = CodingAgent(
                            llm=client,
                            cwd=workspace,
                            storage=storage,
                            skills_dirs=[],
                            libs_dir=config / "libs",
                            summarization=SummarizationConfig(policy="none"),
                        )
                        owner = agent._task_budget
                        agent.event_manager.intercept("llm_call", diagnostics.middleware)
                        if resumed:
                            if not storage.restore_current_snapshot(agent):
                                raise RuntimeError("snapshot unavailable")
                            agent.refresh_host_context()
                            prompts = [
                                (
                                    "resume",
                                    "The session was reopened. Run await self.verify('unit') again and report the result briefly. Do not edit files.",
                                )
                            ]
                        else:
                            prompts = [
                                (
                                    "edit",
                                    "Read arithmetic.py and test_arithmetic.py, fix add(), and run await self.verify('unit'). Only edit arithmetic.py. Return Done after verification.",
                                ),
                                (
                                    "followup",
                                    "Read arithmetic.py again and briefly explain the fix. Do not edit files.",
                                ),
                            ]
                        for phase, prompt in prompts:
                            result = await agent.handle({"user_messages": [prompt]})
                            if not isinstance(result, Done):
                                outcome = {
                                    "status": "incomplete",
                                    "phase": phase,
                                    "result_type": type(result).__name__,
                                }
                                return _summary(outcome, owner, completed)
                            if any(
                                path.read_bytes() != before
                                for path, before in protected_files.items()
                            ):
                                return _summary(
                                    {"status": "fixture_changed", "phase": phase}, owner, completed
                                )
                            if agent.verification_status()["checks"].get("unit") != "passed":
                                return _summary(
                                    {"status": "unverified", "phase": phase}, owner, completed
                                )
                            completed.append(phase)
                        if not resumed:
                            storage.save_current_snapshot(agent)
                    finally:
                        if agent is not None:
                            await agent.close()
                        storage.close()
                # Host verification already controls completion; check the durable result too.
                if agent.verification_status()["state"] != "verified":
                    outcome = {"status": "unverified", "phase": phase}
    except TaskBudgetExceeded as exc:
        outcome = {"status": "budget_exhausted", "phase": phase, "reason": exc.reason}
    except TaskBudgetError as exc:
        outcome = {"status": "budget_error", "phase": phase, "error_type": type(exc).__name__}
    except Exception as exc:
        outcome = {"status": "failed", "phase": phase, "error_type": type(exc).__name__}
    finally:
        for client in clients:
            await client.aclose()
    return _summary(outcome, owner, completed)


def _summary(outcome: dict, owner, completed: list[str]) -> dict:
    state = owner.snapshot() if owner is not None else {}
    return {
        **outcome,
        "completed_stages": list(completed),
        "limits": LIMITS.model_dump(),
        "max_output_tokens_per_request": REPLY_TOKENS,
        **{
            key: state.get(key)
            for key in (
                "calls",
                "input_tokens",
                "output_tokens",
                "unknown_usage",
                "active_seconds",
                "known_cost_usd",
                "cost_known",
            )
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Existing approved Aster registry alias")
    parser.add_argument("--output", required=True, type=Path, help="New JSONL diagnostic file")
    args = parser.parse_args()
    # Provider errors can contain credentials or request text; print only the typed outcome.
    previous_logging = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w", encoding="utf-8") as quiet:
            with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
                try:
                    result = asyncio.run(run_workflow(args.model, args.output))
                except Exception as exc:
                    result = {"status": "setup_failed", "error_type": type(exc).__name__}
    finally:
        logging.disable(previous_logging)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
