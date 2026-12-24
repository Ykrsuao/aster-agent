# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Terminal cache diagnostics are opt-in and remain outside saved agent state."""

import json

from aster_cli.coding.agent import CodingAgent

from aster.interactive import SummarizationConfig
from aster.storage.snapshot import AgentSnapshot
from aster.unifiedllm import AssistantText, FakeLLMClient, LLMResponse, ToolCall


async def test_coding_cache_diagnostics_can_observe_without_a_wire_transport(tmp_path, monkeypatch):
    output = tmp_path / "cache.jsonl"
    monkeypatch.setenv("ASTER_CACHE_DIAGNOSTICS", str(output))
    llm = FakeLLMClient(
        [
            LLMResponse(
                finish_reason="tool_calls",
                parts=(
                    AssistantText(text=""),
                    ToolCall(
                        id="reply",
                        name="return_result",
                        arguments=json.dumps(
                            {"result": {"message": "Hello", "explanation": "Replied"}}
                        ),
                    ),
                ),
            )
        ],
        strict_exhaustion=True,
    )
    agent = CodingAgent(
        llm=llm,
        cwd=tmp_path,
        libs_dir=tmp_path / "libs",
        skills_dirs=[],
        summarization=SummarizationConfig(policy="none"),
    )
    try:
        assert (await agent.handle({"user_messages": ["hi"]})).message == "Hello"
        records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        assert len(records) == 1
        assert records[0]["wire_observed"] is False
        snapshot = AgentSnapshot.from_agent(agent, strict=True).model_dump_json()
        assert "CacheDiagnostics" not in snapshot
        assert str(output) not in snapshot
    finally:
        await agent.close()


async def test_coding_cache_diagnostics_is_disabled_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("ASTER_CACHE_DIAGNOSTICS", raising=False)
    agent = CodingAgent(
        llm=FakeLLMClient(), cwd=tmp_path, libs_dir=tmp_path / "libs", skills_dirs=[]
    )
    try:
        assert not any(
            getattr(callback, "__module__", "") == "aster.unifiedllm.cache_diagnostics"
            for callback in agent.event_manager._middleware["llm_call"]
        )
    finally:
        await agent.close()
