# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The opt-in live cache experiment is bounded and exercises real request plumbing."""

import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import httpx
import pytest

from aster.task_budget import TaskBudgetLimits
from aster.unifiedllm.unifiedllm import _ClientHttp
from experiments.prompt_cache import live_workflow, offline_baseline
from experiments.prompt_cache._environment import temporary_environment


@pytest.mark.parametrize("name", ["live_workflow.py", "offline_baseline.py"])
def test_experiment_scripts_can_start_directly(tmp_path, name):
    script = Path(live_workflow.__file__).with_name(name)
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


@pytest.mark.parametrize("fail", [False, True])
def test_temporary_environment_restores_overrides_after_success_and_error(monkeypatch, fail):
    monkeypatch.setenv("ASTER_CACHE_EXISTING", "original")
    monkeypatch.delenv("ASTER_CACHE_NEW", raising=False)
    monkeypatch.delenv("ASTER_CACHE_UNRELATED", raising=False)
    with pytest.raises(RuntimeError, match="experiment stopped") if fail else nullcontext():
        with temporary_environment({"ASTER_CACHE_EXISTING": "changed", "ASTER_CACHE_NEW": "new"}):
            assert os.environ["ASTER_CACHE_EXISTING"] == "changed"
            assert os.environ["ASTER_CACHE_NEW"] == "new"
            monkeypatch.setenv("ASTER_CACHE_UNRELATED", "preserved")
            if fail:
                raise RuntimeError("experiment stopped")
    assert os.environ["ASTER_CACHE_EXISTING"] == "original"
    assert "ASTER_CACHE_NEW" not in os.environ
    assert os.environ["ASTER_CACHE_UNRELATED"] == "preserved"


@pytest.mark.asyncio
@pytest.mark.parametrize("call_limit", [1, 8])
async def test_live_workflow_with_mock_http(tmp_path, monkeypatch, call_limit):
    monkeypatch.setenv("ASTER_CACHE_UNRELATED", "preserved")
    unsetenv = os.unsetenv
    removed = []

    def record_unset(name):
        removed.append(os.fsdecode(name))
        unsetenv(name)

    monkeypatch.setattr(os, "unsetenv", record_unset)
    monkeypatch.setattr(
        live_workflow,
        "LIMITS",
        TaskBudgetLimits(calls=call_limit, tokens=120_000, time_seconds=300),
    )
    monkeypatch.setattr(live_workflow, "load_secrets_into_env", lambda: None)
    monkeypatch.setattr(live_workflow.registry, "ensure_loaded", lambda: None)
    monkeypatch.setattr(
        live_workflow.registry,
        "MODELS",
        {
            "cache-probe": {
                "model_name": "openai/cache-probe/gpt-6.1-sol",
                "api_base": "https://models.example/v1",
                "api_key_env": "OPENAI_API_KEY",
                "client_type": "completion",
                "max_tokens": 4096,
            }
        },
    )
    steps = [
        (
            "execute_python",
            {
                "code": "print(await self.shell.read('arithmetic.py')); print(await self.shell.read('test_arithmetic.py'))"
            },
        ),
        (
            "execute_python",
            {"code": "await self.shell.replace('arithmetic.py', 'return a - b', 'return a + b')"},
        ),
        ("execute_python", {"code": "await self.verify('unit')"}),
        ("return_result", {"result": {"message": "Fixed", "explanation": "Verified"}}),
        ("execute_python", {"code": "print(await self.shell.read('arithmetic.py'))"}),
        ("return_result", {"result": {"message": "Explained", "explanation": "Reviewed"}}),
        ("execute_python", {"code": "await self.verify('unit')"}),
        ("return_result", {"result": {"message": "Resumed", "explanation": "Verified"}}),
    ]
    requests = []

    def no_network(*args, **kwargs):
        raise AssertionError("offline experiment test escaped MockTransport")

    def respond(request):
        assert request.url.host == "models.example"
        assert request.url.path == "/v1/chat/completions"
        index = len(requests)
        assert index < call_limit
        body = json.loads(request.content)
        requests.append(body)
        assert body.get("max_tokens", body.get("max_completion_tokens")) == 2048
        name, arguments = steps[index]
        return httpx.Response(
            200,
            json={
                "id": f"chat-{index}",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"tool-{index}",
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": json.dumps(arguments),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 10_000,
                    "completion_tokens": 40,
                    "total_tokens": 10_040,
                    "prompt_tokens_details": {"cached_tokens": 5000 if index else 0},
                },
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", no_network)
    monkeypatch.setattr(
        _ClientHttp,
        "_httpx_hardening",
        staticmethod(lambda: {"transport": httpx.MockTransport(respond)}),
    )
    output = tmp_path / "diagnostics.jsonl"
    report = await live_workflow.run_workflow("cache-probe", output)
    assert os.environ["ASTER_CACHE_UNRELATED"] == "preserved"
    assert "ASTER_CACHE_UNRELATED" not in removed
    assert report["status"] == ("completed" if call_limit == 8 else "budget_exhausted"), report
    assert report["calls"] == len(requests) == call_limit
    assert report["completed_stages"] == (["edit", "followup", "resume"] if call_limit == 8 else [])
    assert report["input_tokens"] == 10_000 * call_limit
    assert report["output_tokens"] == 40 * call_limit
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    successful = [row for row in rows if row["success"]]
    assert len(successful) == call_limit
    assert all(row["wire_observed"] for row in successful)
    assert all(row["marker_count"] > 0 for row in successful)
    assert successful[0]["comparison"] == "initial"
    assert all(row["comparison"] == "stable" for row in successful[1:]), json.dumps(
        [
            {
                key: row[key]
                for key in (
                    "call",
                    "comparison",
                    "first_difference_section",
                    "first_difference_message",
                    "first_difference_char",
                )
            }
            for row in successful
        ]
    ) + json.dumps(
        {
            "same_key_after_resume": len(requests) < 7
            or requests[5].get("prompt_cache_key") == requests[6].get("prompt_cache_key")
        }
    )
    encoded = output.read_text(encoding="utf-8")
    assert "return a" not in encoded and "offline-test-only" not in encoded


async def test_offline_workflow_preserves_long_tool_output_through_resume():
    report = await offline_baseline.run_baseline(long_output=True)
    calls = report["calls"]
    assert report["verified_tool_output_chars"] == 12_600
    assert [row["phase"] for row in calls] == ["edit"] * 4 + ["followup"] * 2 + ["resume"] * 2
    assert all(row["prior_prefix_unchanged"] and row["prior_request_unchanged"] for row in calls)


async def test_offline_workflow_rejects_missing_middle_of_tool_output(monkeypatch):
    execute = offline_baseline._execute

    def omit_line(code):
        return execute(
            code.replace(
                "read('diagnostics.txt')).text",
                "read('diagnostics.txt')).text.replace('diagnostic 0150 records a synthetic event\\n', '')",
            )
        )

    monkeypatch.setattr(offline_baseline, "_execute", omit_line)
    with pytest.raises(AssertionError, match="Original tool output missing from the next request"):
        await offline_baseline.run_baseline(long_output=True)
