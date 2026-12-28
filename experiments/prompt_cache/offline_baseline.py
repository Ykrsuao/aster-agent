# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure real CodingAgent prompt composition with scripted model responses."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import shlex
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

import httpx
from aster_acp._context import ContextObserver
from aster_cli.coding.agent import CodingAgent

import aster.agent as agent_module
from aster.context_blocks.models import CONTEXT_MANAGEMENT_GUIDANCE, BlockPart
from aster.interactive import SummarizationConfig
from aster.llm_types import CacheBoundary, LLMUsage
from aster.runtime import context_builder
from aster.runtime.hooks import get_hooks, set_hooks
from aster.storage.sqlite import SQLiteStorageManager
from aster.unifiedllm import AssistantText, FakeLLMClient, LLMResponse, ToolCall

if __package__:
    from ._environment import temporary_environment
else:
    from _environment import temporary_environment


def _response(name: str, arguments: dict) -> LLMResponse:
    return LLMResponse(
        finish_reason="tool_calls",
        parts=(
            AssistantText(text=""),
            ToolCall(id="step", name=name, arguments=json.dumps(arguments)),
        ),
    )


def _execute(code: str) -> LLMResponse:
    return _response("execute_python", {"code": code})


def _done() -> LLMResponse:
    return _response("return_result", {"result": {"message": "Done", "explanation": "Checked"}})


class _Capture(ContextObserver):
    def __init__(self, agent, *, measure_guidance=False):
        super().__init__(agent)
        self.tokenizer = None
        if measure_guidance:
            from tokenizers import Tokenizer

            # Load the bundled file directly so an SDK fallback cannot change the comparison.
            path = distribution("litellm").locate_file(
                "litellm/litellm_core_utils/tokenizers/deepseek_tokenizer.json"
            )
            self.tokenizer = Tokenizer.from_file(str(path))
        self.phase = "edit"
        self.rows: list[dict] = []
        self.previous_prefix = None
        self.previous_request = None

    def on_messages_built(self, *args, **kwargs):
        super().on_messages_built(*args, **kwargs)
        if kwargs["agent"] is not self.agent or kwargs["method_name"] != "handle":
            return
        messages = kwargs["messages"]
        boundary = next(
            (i for i, item in enumerate(messages) if isinstance(item, CacheBoundary)),
            len(messages),
        )
        prefix = copy.deepcopy([dict(item) for item in messages[:boundary]])
        request = copy.deepcopy(
            [dict(item) for item in messages if not isinstance(item, CacheBoundary)]
        )
        blocks = {}
        section = "prefix"
        for message in kwargs.get("rendered_messages", ()):
            if isinstance(message.replay_message, CacheBoundary):
                section = "tail"
            for part in message.parts or ():
                if isinstance(part, BlockPart):
                    blocks[part.key] = (section, message.role.value, part.content)
        row = {
            "call": len(self.rows) + 1,
            "phase": self.phase,
            "messages": len(messages) - int(boundary < len(messages)),
            "prefix_messages": boundary,
            "prior_prefix_unchanged": self.previous_prefix is None
            or prefix[: len(self.previous_prefix)] == self.previous_prefix,
            "prior_request_unchanged": self.previous_request is None
            or request[: len(self.previous_request)] == self.previous_request,
            "request_chars": len(json.dumps(request, ensure_ascii=False)),
            "emitted_dynamic_keys": [key for key, value in blocks.items() if value[0] == "tail"],
            "block_chars": {key: len(value[2]) for key, value in blocks.items()},
            "dynamic_chars": sum(len(value[2]) for value in blocks.values() if value[0] == "tail"),
            "stable_system_chars": sum(
                len(value[2]) for value in blocks.values() if value[:2] == ("prefix", "system")
            ),
        }
        if self.tokenizer is not None:
            tail = [
                message["content"] for message in request[boundary:] if message["role"] == "user"
            ]
            row["new_suffix_chars"] = sum(map(len, tail))
            row["new_suffix_deepseek_tokens"] = sum(
                len(self.tokenizer.encode(text, add_special_tokens=False).ids) for text in tail
            )
            row["new_suffix_guidance_copies"] = sum(
                text.count(CONTEXT_MANAGEMENT_GUIDANCE) for text in tail
            )
            row["guidance_in_system"] = any(
                CONTEXT_MANAGEMENT_GUIDANCE in message["content"]
                for message in prefix
                if message["role"] == "system"
            )
        self.rows.append(row)
        self.previous_prefix = prefix
        self.previous_request = request


def _command() -> str:
    args = (
        Path(sys.executable).as_posix(),
        "-c",
        "from pathlib import Path; assert Path('code.txt').read_text() == 'fixed'",
    )
    if sys.platform == "win32":
        return "& " + " ".join("'" + arg.replace("'", "''") + "'" for arg in args)
    return shlex.join(args)


async def run_baseline(*, input_tokens: list[int] | None = None, long_output: bool = False) -> dict:
    """Run synthetic edits, real verification, follow-up and SQLite session resume."""

    def no_network(*args, **kwargs):
        raise AssertionError("offline baseline attempted a network request")

    with tempfile.TemporaryDirectory(prefix="aster-cache-baseline-") as temporary:
        workspace = Path(temporary)
        config = workspace / ".aster"
        config.mkdir()
        (config / "settings.yaml").write_text(
            json.dumps(
                {
                    "coding": {
                        "required_checks": {"unit": {"command": _command(), "files": ["code.txt"]}}
                    }
                }
            ),
            encoding="utf-8",
        )
        (workspace / "AGENTS.md").write_text(
            "Keep changes small and verify them.\n", encoding="utf-8"
        )
        (workspace / "code.txt").write_text("broken", encoding="utf-8")
        read_code = "print(await self.shell.read('code.txt'))"
        evidence = ""
        if long_output:
            evidence = "".join(
                f"diagnostic {i:04d} records a synthetic event\n" for i in range(300)
            )
            (workspace / "diagnostics.txt").write_text(evidence, encoding="utf-8")
            read_code += "\nprint((await self.shell.read('diagnostics.txt')).text, end='')"
        environment = {
            "ASTER_USER_DIR": str(workspace / "user-config"),
            "ASTER_PROJECT_DIR": str(config),
            "ASTER_TRUST_ALL_WORKSPACES": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
        with (
            temporary_environment(environment),
            patch.object(agent_module, "_auto_tracing_attempted", True),
            patch.object(httpx.Client, "send", no_network),
            patch.object(httpx.AsyncClient, "send", no_network),
        ):
            storage = SQLiteStorageManager(workspace / "session.db")
            responses = [
                _execute(read_code),
                _execute("await self.shell.replace('code.txt', 'broken', 'fixed')"),
                _execute("await self.verify('unit')"),
                _done(),
                _execute("print(await self.shell.read('code.txt'))"),
                _done(),
                _execute("print(await self.shell.read('code.txt'))"),
                _done(),
            ]
            if input_tokens is not None:
                for response, count in zip(responses, input_tokens, strict=True):
                    response.usage = LLMUsage(input_tokens=count)
            llm = FakeLLMClient(responses[:6], strict_exhaustion=True)
            agent = CodingAgent(
                llm=llm,
                cwd=workspace,
                libs_dir=config / "libs",
                skills_dirs=[],
                storage=storage,
                summarization=SummarizationConfig(policy="none"),
            )
            observer = _Capture(agent, measure_guidance=input_tokens is not None)
            prior_hooks = get_hooks()
            set_hooks(observer)
            try:
                assert (
                    await agent.handle({"user_messages": ["Read code.txt, fix it, and verify."]})
                ).message == "Done"
                assert (workspace / "code.txt").read_text() == "fixed"
                assert agent.verification_status()["checks"] == {"unit": "passed"}
                if long_output:
                    assert any(
                        evidence in (message.get("content") or "")
                        for message in llm.calls[1].messages
                        if message["role"] == "user"
                    ), "Original tool output missing from the next request"
                observer.phase = "followup"
                assert (
                    await agent.handle({"user_messages": ["Check the resulting file again."]})
                ).message == "Done"
                storage.save_current_snapshot(agent)
            finally:
                await agent.close()
                storage.close()
                set_hooks(prior_hooks)
            storage = SQLiteStorageManager(workspace / "session.db")
            llm = FakeLLMClient(responses[6:], strict_exhaustion=True)
            agent = CodingAgent(
                llm=llm,
                cwd=workspace,
                libs_dir=config / "libs",
                skills_dirs=[],
                storage=storage,
                summarization=SummarizationConfig(policy="none"),
            )
            observer.agent = agent
            observer.phase = "resume"
            set_hooks(observer)
            try:
                assert storage.restore_current_snapshot(agent)
                agent.refresh_host_context()
                assert agent.verification_status()["checks"] == {"unit": "passed"}
                assert (
                    await agent.handle({"user_messages": ["Continue checking the saved file."]})
                ).message == "Done"
                if long_output:
                    assert any(
                        evidence in (message.get("content") or "")
                        for message in llm.calls[0].messages
                        if message["role"] == "user"
                    ), "Original tool output missing after SQLite resume"
            finally:
                await agent.close()
                storage.close()
                set_hooks(prior_hooks)
            assert len(observer.rows) == 8
            return {
                "measurement": "characters, not provider tokens; FakeLLM supplies responses only",
                "workflow": "read -> edit -> verify -> followup -> SQLite close/reopen -> followup",
                "verified_tool_output_chars": len(evidence),
                "total_request_chars": sum(row["request_chars"] for row in observer.rows),
                "calls": observer.rows,
            }


async def compare_guidance() -> dict:
    """Replay the same input counts to isolate guidance placement and usage detail."""
    trace = Path(__file__).with_name("deepseek-flash-coding-20261202.jsonl")
    records = (json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines())
    counts = [record["input_tokens"] for record in records if record["success"]]
    apply_strategy = context_builder._phase_strategy_overrides

    async def old_strategy_blocks(*args, **kwargs):
        blocks = await apply_strategy(*args, **kwargs)
        for i, block in enumerate(blocks):
            if block.key == "strategy_prompt":
                text = block.content.replace(CONTEXT_MANAGEMENT_GUIDANCE + "\n\n", "")
                blocks[i] = block.model_copy(update={"content": text})
        return blocks

    with (
        patch(
            "aster_cli.coding.agent._CONTEXT_USAGE_EXPR",
            "self.context_stats.format() if self.context_stats else ''",
        ),
        patch.object(context_builder, "_phase_strategy_overrides", old_strategy_blocks),
    ):
        before = await run_baseline(input_tokens=counts)
    with patch(
        "aster_cli.coding.agent._CONTEXT_USAGE_EXPR",
        "self.context_stats.format_usage() if self.context_stats else ''",
    ):
        detailed = await run_baseline(input_tokens=counts)
    after = await run_baseline(input_tokens=counts)
    report = {
        "input_tokens_by_call": counts,
        "measurement": "rendered characters and local DeepSeek token estimates for new suffixes",
    }
    for label, result in (("before", before), ("detailed_usage", detailed), ("after", after)):
        calls = result["calls"]
        suffixes = [call["new_suffix_chars"] for call in calls]
        assert all(
            call["prior_request_unchanged"] and call["prior_prefix_unchanged"] for call in calls[1:]
        )
        report[label] = {
            "total_request_chars": result["total_request_chars"],
            "final_request_chars": calls[-1]["request_chars"],
            "new_suffix_chars_by_call": suffixes,
            "total_new_suffix_chars": sum(suffixes),
            "total_new_suffix_deepseek_tokens": sum(
                call["new_suffix_deepseek_tokens"] for call in calls
            ),
            "new_suffix_guidance_copies": sum(call["new_suffix_guidance_copies"] for call in calls),
            "calls_with_guidance_in_system": sum(call["guidance_in_system"] for call in calls),
            "unchanged_request_transitions": len(calls) - 1,
        }
    assert report["before"]["new_suffix_guidance_copies"] == 6
    assert report["before"]["calls_with_guidance_in_system"] == 0
    for label in ("detailed_usage", "after"):
        assert report[label]["new_suffix_guidance_copies"] == 0
        assert report[label]["calls_with_guidance_in_system"] == len(counts)
    for metric in ("total_new_suffix_chars", "total_new_suffix_deepseek_tokens"):
        assert report["after"][metric] < report["detailed_usage"][metric]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-guidance", action="store_true", help=compare_guidance.__doc__)
    modes.add_argument(
        "--long-output", action="store_true", help="Check long tool output and resume"
    )
    args = parser.parse_args()
    if args.compare_guidance:
        print(json.dumps(asyncio.run(compare_guidance()), indent=2))
    else:
        report = asyncio.run(run_baseline(long_output=args.long_output))
        assert all(row["prior_prefix_unchanged"] for row in report["calls"]), (
            "Stable prompt prefix changed"
        )
        assert all(row["prior_request_unchanged"] for row in report["calls"]), (
            "Full prior request, including its dynamic context, changed"
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
