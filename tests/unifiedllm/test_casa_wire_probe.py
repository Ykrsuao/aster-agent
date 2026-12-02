# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the live probe's CLI with real SDK requests and a local HTTP transport."""

import json
import logging
import re
import runpy
import sys
from pathlib import Path

import httpx
import pytest
from openai._base_client import AsyncAPIClient

import aster.secrets
from aster.unifiedllm import registry

SCRIPT = Path(__file__).resolve().parents[2] / "experiments/prompt_cache/casa_wire_probe.py"
ASTRA = "casa/gpt-6-astra"
SOL = "casa/gpt-6.1-sol"
ORIGIN_MODEL = "gpt-6.1-sol"
CASA_BASE = "https://casa.example/v1"
ORIGIN_BASE = "https://origin.example/v1"
CACHED = [0, 3968, 0, 0]


def run_probe(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--live", *flags])
    previous = logging.root.manager.disable
    try:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    finally:
        logging.disable(previous)


@pytest.fixture
def offline_wire(monkeypatch):
    def route(model, base, key_env):
        return {"model_name": f"openai/{model}", "api_base": base, "api_key_env": key_env}

    monkeypatch.setattr(aster.secrets, "load_secrets_into_env", lambda: None)
    monkeypatch.setattr(registry, "ensure_loaded", lambda: None)
    monkeypatch.setattr(
        registry,
        "MODELS",
        {
            ASTRA: route(ASTRA, CASA_BASE, "CASA_PROBE_TEST_KEY"),
            SOL: route(SOL, CASA_BASE, "CASA_PROBE_TEST_KEY"),
            ORIGIN_MODEL: route(ORIGIN_MODEL, ORIGIN_BASE, "ORIGIN_PROBE_TEST_KEY"),
            "legacy-origin-name": route(ORIGIN_MODEL, ORIGIN_BASE, "ORIGIN_PROBE_TEST_KEY"),
        },
    )
    monkeypatch.setenv("CASA_PROBE_TEST_KEY", "synthetic-casa-key")
    monkeypatch.setenv("ORIGIN_PROBE_TEST_KEY", "synthetic-origin-key")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-default-key")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    sdk_requests = []
    sends = []
    private_values = {"synthetic-casa-key", "synthetic-origin-key", "synthetic-default-key"}
    real_send = AsyncAPIClient._send_request

    def wire(request):
        return request.method, request.url, tuple(request.headers.raw), request.content

    async def record(self, request, **kwargs):
        sdk_requests.append(wire(request))
        return await real_send(self, request, **kwargs)

    def respond(request):
        index = len(sends)
        assert wire(request) == sdk_requests[index]
        assert request.method == "POST" and request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        content = body["messages"][0]["content"]
        text = content if isinstance(content, str) else "".join(block["text"] for block in content)
        code = re.search(r"The calibration code is ([A-F0-9]{12})\.$", text)[1]
        private_values.update((code, body["prompt_cache_key"], " amber", "The calibration code is"))
        sends.append(
            (body["model"], request.url.host, request.headers["authorization"], len(sdk_requests))
        )
        return httpx.Response(
            200,
            headers={"x-request-id": f"request-{index}"},
            json={
                "id": f"chat-{index}",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": code},
                    }
                ],
                "usage": {
                    "prompt_tokens": 4160,
                    "prompt_tokens_details": {"cached_tokens": CACHED[index % 4]},
                    "completion_tokens": 1,
                    "total_tokens": 4161,
                },
            },
        )

    def reject_network(*args, **kwargs):
        pytest.fail("HTTP request escaped the mock transport")

    monkeypatch.setattr(AsyncAPIClient, "_send_request", record)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reject_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", reject_network)
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", lambda self, url: transport)
    return sdk_requests, sends, private_values


@pytest.mark.parametrize(
    ("flags", "models"),
    [
        ([], [ASTRA] * 4 + [SOL] * 4),
        (["--shared-sol"], [SOL] * 4),
        (["--wire-replay"], [SOL] * 4),
        (["--wire-replay", "--model", ORIGIN_MODEL, "--endpoint", ORIGIN_BASE], [ORIGIN_MODEL] * 4),
        (
            [
                "--wire-replay",
                "--model",
                ORIGIN_MODEL,
                "--endpoint",
                f"{ORIGIN_BASE}/chat/completions",
            ],
            [ORIGIN_MODEL] * 4,
        ),
    ],
)
def test_wire_probe_cli(offline_wire, monkeypatch, capsys, flags, models):
    sdk_requests, sends, private_values = offline_wire
    run_probe(monkeypatch, *flags)
    captured = capsys.readouterr()
    assert all(value not in captured.out + captured.err for value in private_values)
    rows = [json.loads(line) for line in captured.out.splitlines()]
    assert len(rows) == len(sdk_requests) == len(sends) == len(models)
    replay = "--wire-replay" in flags
    for i, (row, sent, model) in enumerate(zip(rows, sends, models, strict=True)):
        host, key = (
            ("origin.example", "synthetic-origin-key")
            if model == ORIGIN_MODEL
            else ("casa.example", "synthetic-casa-key")
        )
        assert sent == (model, host, f"Bearer {key}", 4 if replay else i + 1)
        assert row["http"] == 200 and row["model"] == model
        assert row["request_id"] == f"request-{i}" and row["attempt"] == i % 4 + 1
        assert row["code_seen"] is True
        assert row["raw"]["prompt_tokens"] == 4160
        assert row["raw"]["prompt_tokens_details"]["cached_tokens"] == CACHED[i % 4]
        if replay:
            assert "aster_cached" not in row and "aster_input" not in row
        else:
            assert row["aster_cached"] == CACHED[i % 4] and row["aster_input"] == 4160
            assert row["shared_client"] == ("--shared-sol" in flags)


@pytest.mark.parametrize(
    ("flags", "missing_key", "error"),
    [
        (["--wire-replay"], "CASA_PROBE_TEST_KEY", "credential"),
        (
            ["--wire-replay", "--model", ORIGIN_MODEL, "--endpoint", ORIGIN_BASE],
            "ORIGIN_PROBE_TEST_KEY",
            "credential",
        ),
        (
            ["--wire-replay", "--model", ORIGIN_MODEL, "--endpoint", "https://wrong.example/v1"],
            None,
            "endpoint",
        ),
        (["--wire-replay", "--shared-sol"], None, 2),
    ],
)
def test_rejects_invalid_route_before_send(offline_wire, monkeypatch, flags, missing_key, error):
    sdk_requests, sends, _ = offline_wire
    if missing_key:
        monkeypatch.delenv(missing_key)
    with pytest.raises(SystemExit) as caught:
        run_probe(monkeypatch, *flags)
    if isinstance(error, str):
        assert error in str(caught.value)
    else:
        assert caught.value.code == error
    assert not sdk_requests and not sends


def test_old_alias_cannot_replace_missing_original_id(offline_wire, monkeypatch):
    sdk_requests, sends, _ = offline_wire
    monkeypatch.delitem(registry.MODELS, ORIGIN_MODEL)
    with pytest.raises(SystemExit):
        run_probe(monkeypatch, "--wire-replay", "--model", ORIGIN_MODEL, "--endpoint", ORIGIN_BASE)
    assert not sdk_requests and not sends


def test_official_deepseek_cache_probe(offline_wire, monkeypatch, capsys):
    model = "deepseek-flash"
    base = "https://api.deepseek.com"
    monkeypatch.setitem(
        registry.MODELS,
        model,
        {
            "model_name": f"deepseek/{model}",
            "client_type": "responses",
            "api_base": base,
            "api_key_env": "DEEPSEEK_PROBE_TEST_KEY",
        },
    )
    monkeypatch.setenv("DEEPSEEK_PROBE_TEST_KEY", "synthetic-deepseek-key")
    hits = [0, 3904, 0, 4032]
    bodies = []

    def respond(request):
        assert request.method == "POST" and request.url == httpx.URL(f"{base}/chat/completions")
        assert request.headers["authorization"] == "Bearer synthetic-deepseek-key"
        body = json.loads(request.content)
        assert body["model"] == model
        assert request.headers["x-session-affinity"] == body["prompt_cache_key"]
        assert body["prompt_cache_key"] and "prompt_cache_options" not in body
        system, suffix = body["messages"]
        assert system["role"] == "system" and suffix["role"] == "user"
        reference = system["content"]
        assert isinstance(reference, str) and reference.count(" amber") == 4096
        code = re.search(r"The calibration code is ([A-F0-9]{12})\.$", reference)[1]
        assert isinstance(suffix["content"], str) and code not in suffix["content"]
        hit = hits[len(bodies)]
        bodies.append(body)
        choice = {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": code},
        }
        return httpx.Response(
            200,
            json={
                "id": f"chat-{len(bodies)}",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [choice],
                "usage": {
                    "prompt_tokens": 4160,
                    "completion_tokens": 3,
                    "total_tokens": 4163,
                    "prompt_cache_hit_tokens": hit,
                    "prompt_cache_miss_tokens": 4160 - hit,
                },
            },
        )

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", lambda self, url: transport)
    run_probe(monkeypatch, "--model", model, "--endpoint", base)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(bodies) == len(rows) == 4
    for i, (body, row, hit) in enumerate(zip(bodies, rows, hits, strict=True), 1):
        assert {**body, "messages": body["messages"][:-1]} == {
            **bodies[0],
            "messages": bodies[0]["messages"][:-1],
        }
        suffix = body["messages"][-1]["content"]
        assert suffix == bodies[0]["messages"][-1]["content"].removesuffix("1.") + f"{i}."
        assert row["model"] == model and row["attempt"] == i and row["http"] == 200
        assert row["code_seen"] and row["shared_client"]
        assert row["raw"]["prompt_cache_hit_tokens"] == row["aster_cached"] == hit
        assert row["raw"]["prompt_cache_miss_tokens"] == 4160 - hit
        assert row["raw"]["prompt_tokens"] == row["aster_input"] == 4160
