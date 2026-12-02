# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full prior requests, including live context, survive multi-provider replay."""

import json

import httpx
import pytest

from tests.integration import test_agent_cache_live as harness


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        *harness.CASES,
        harness.CacheCase("gpt-chat", "openai/gpt-6.1-sol", "https://models.example/v1"),
        harness.CacheCase("deepseek", "deepseek/deepseek-chat", "https://models.example/v1"),
    ],
    ids=lambda case: case.name,
)
async def test_complete_requests_remain_prefixes_after_tools_and_sqlite(
    case, tmp_path, monkeypatch
):
    import aster.agent as agent_module

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(agent_module, "_auto_tracing_attempted", True)
    bodies = []

    async def respond(self, request, **kwargs):
        index = len(bodies)
        assert index < 4, "unexpected provider attempt"
        bodies.append(harness._strip_cache_metadata(json.loads(request.content)))
        return httpx.Response(200, request=request, json=harness._mock_reply(case, index))

    monkeypatch.setattr(httpx.AsyncClient, "send", respond)
    async with harness._make_client(case, "offline-dummy-key") as client:
        await harness._run_agent(case, client, tmp_path / "turns.db")

    assert len(bodies) == 4
    key = "input" if case.responses else "messages"
    for previous, later in zip(bodies, bodies[1:], strict=False):
        for field in ("model", "system", "instructions", "tools", "prompt_cache_key"):
            assert previous.get(field) == later.get(field), field
        assert previous[key] == later[key][: len(previous[key])]
