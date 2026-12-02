# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Missing billing metadata must remain distinct from an explicitly free call."""

import json
from types import SimpleNamespace

import httpx
import pytest

from aster.llm_types import LLMUsage
from aster.unifiedllm import CompletionClient, RetryConfig
from aster.unifiedllm.unifiedllm import _ClientHttp, _extract_usage


@pytest.mark.parametrize("cost", [0, 0.0, 0.25, "0", "0.25"])
@pytest.mark.parametrize("key", ["cost_usd", "cost"])
def test_provider_explicit_cost_is_known_including_zero(key, cost):
    usage = LLMUsage.from_provider({"input_tokens": 40, key: cost})

    assert usage is not None
    assert usage.input_tokens == 40
    assert usage.cost_usd == float(cost)
    assert usage.cost_known is True


@pytest.mark.parametrize(
    "value",
    [None, True, False, "unknown", "NaN", "inf", "-1", float("nan"), float("inf"), -1.0, [], {}],
)
def test_provider_missing_or_invalid_cost_preserves_tokens_without_claiming_free(value):
    usage = LLMUsage.from_provider({"input_tokens": 40, "cost_usd": value})

    assert usage is not None
    assert usage.input_tokens == 40
    assert usage.cost_usd == 0.0
    assert usage.cost_known is False


@pytest.mark.parametrize("cost", [0.0, 0.25])
def test_explicit_normalized_cost_is_known(cost):
    usage = LLMUsage(input_tokens=40, cost_usd=cost)

    assert usage.cost_known is True
    assert LLMUsage.model_validate_json(usage.model_dump_json()) == usage


def test_unpriced_usage_stays_unknown_through_serialization_and_provider_normalization():
    usage = LLMUsage(input_tokens=40)

    assert usage.cost_usd == 0.0
    assert usage.cost_known is False
    assert LLMUsage.model_validate_json(usage.model_dump_json()).cost_known is False
    normalized = LLMUsage.from_provider(usage.model_dump())
    assert normalized is not None
    assert normalized.cost_known is False


def test_explicit_unknown_cost_flag_is_preserved():
    usage = LLMUsage.from_provider({"input_tokens": 40, "cost_usd": 0.25, "cost_known": False})

    assert usage is not None
    assert usage.cost_usd == 0.25
    assert usage.cost_known is False


@pytest.mark.parametrize("cost", [0, 0.0, 0.25])
def test_litellm_response_cost_supplies_missing_provider_price(cost):
    raw = SimpleNamespace(
        usage={"input_tokens": 40, "output_tokens": 10},
        _hidden_params={"response_cost": cost},
    )
    usage = _extract_usage(raw)

    assert usage is not None
    assert usage.cost_usd == cost
    assert usage.cost_known is True


@pytest.mark.parametrize("cost", [True, "unknown", float("nan"), float("inf"), -1.0])
def test_invalid_litellm_cost_does_not_turn_missing_price_into_known_zero(cost):
    raw = SimpleNamespace(
        usage={"input_tokens": 40, "output_tokens": 10},
        _hidden_params={"response_cost": cost},
    )
    usage = _extract_usage(raw)

    assert usage is not None
    assert usage.input_tokens == 40
    assert usage.cost_usd == 0.0
    assert usage.cost_known is False


def test_missing_provider_usage_is_not_replaced_by_cost_metadata():
    raw = SimpleNamespace(usage=None, _hidden_params={"response_cost": 0.25})

    assert _extract_usage(raw) is None


@pytest.mark.parametrize("cost", [0.0, 0.25])
@pytest.mark.parametrize("key", ["cost", "cost_usd"])
def test_provider_price_takes_precedence_over_litellm_bill(key, cost):
    raw = SimpleNamespace(
        usage={"input_tokens": 40, key: cost},
        _hidden_params={"response_cost": 1.5},
    )

    usage = _extract_usage(raw)

    assert usage is not None
    assert usage.cost_usd == cost
    assert usage.cost_known is True


@pytest.mark.parametrize("upstream_cost", [None, 0.0, 0.25])
@pytest.mark.parametrize("unavailable", [False, True])
def test_litellm_stamped_cost_retains_upstream_provenance(upstream_cost, unavailable):
    raw = SimpleNamespace(
        usage={"input_tokens": 40, "cost": 1.5},
        _hidden_params={
            "response_cost": 1.5,
            "upstream_usage_cost": upstream_cost,
            "aster_cost_unavailable": unavailable,
        },
    )

    usage = _extract_usage(raw)

    assert usage is not None
    assert usage.input_tokens == 40
    expected = upstream_cost if upstream_cost is not None else (None if unavailable else 1.5)
    assert usage.cost_known is (expected is not None)
    assert usage.cost_usd == (expected or 0.0)
    assert raw.usage["cost"] == 1.5


def test_litellm_stamp_does_not_hide_explicit_cost_usd():
    raw = SimpleNamespace(
        usage={"input_tokens": 40, "cost": 1.5, "cost_usd": 0.25},
        _hidden_params={"response_cost": 1.5, "upstream_usage_cost": None},
    )

    usage = _extract_usage(raw)

    assert usage is not None
    assert usage.cost_usd == 0.25
    assert usage.cost_known is True


@pytest.mark.parametrize(
    ("provider_usage", "reported"),
    [({}, False), ({"output_tokens": 10}, False), ({"input_tokens": 0}, True)],
)
def test_provider_input_presence_survives_normalization_and_serialization(provider_usage, reported):
    usage = LLMUsage.from_provider(provider_usage)

    assert usage is not None
    assert usage.input_tokens_reported is reported
    assert LLMUsage.model_validate_json(usage.model_dump_json()).input_tokens_reported is reported


@pytest.mark.parametrize(
    "field",
    ["output_tokens", "cached_input_tokens", "cache_write_input_tokens", "reasoning_tokens"],
)
def test_hud_counter_presence_and_explicit_zero_survive_round_trips(field):
    absent = LLMUsage.from_provider({"input_tokens": 100})
    zero = LLMUsage.from_provider({"input_tokens": 100, field: 0})
    assert getattr(absent, f"{field}_reported") is False
    assert getattr(zero, f"{field}_reported") is True
    assert getattr(LLMUsage.from_provider(absent.model_dump()), f"{field}_reported") is False
    assert (
        getattr(LLMUsage.model_validate_json(zero.model_dump_json()), f"{field}_reported") is True
    )


def test_explicit_cache_zero_is_not_replaced_by_another_alias_or_nested_estimate():
    usage = LLMUsage.from_provider(
        {
            "input_tokens": 10,
            "cached_input_tokens": 0,
            "cache_write_input_tokens": 0,
            "reasoning_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 8, "cache_write_tokens": 2},
            "completion_tokens_details": {"reasoning_tokens": 4},
        }
    )
    assert usage.cached_input_tokens == 0
    assert usage.cache_write_input_tokens == 0
    assert usage.reasoning_tokens == 0


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "usage_fields",
    [
        {},
        {"usage": None},
        {"usage": {}},
        {"usage": {"cost": 0}},
        {"usage": {"cost": 0.25}},
        {"usage": {"cost_usd": 0.25}},
        {
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0},
            }
        },
    ],
    ids=["omitted", "null", "empty", "free", "priced", "priced-usd", "reported-zero"],
)
async def test_nonstreaming_http_usage_preserves_missing_vs_reported_zero(
    monkeypatch, asynchronous, usage_fields
):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "usage-provenance-test",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
                **usage_fields,
            },
        )

    monkeypatch.setattr(
        _ClientHttp,
        "_httpx_hardening",
        staticmethod(lambda: {"transport": httpx.MockTransport(respond)}),
    )
    log_events = []
    async with CompletionClient(
        "openai/gpt-4o-mini",
        api_key="synthetic",
        api_base="https://usage.example/v1",
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
        logger_fn=lambda details: log_events.append(details.get("log_event_type")),
    ) as client:
        messages = [{"role": "user", "content": "Reply OK"}]
        response = await client.acall(messages) if asynchronous else client.call(messages)

    assert len(requests) == 1
    assert "post_api_call" in log_events
    assert response.usage is not None
    expected = LLMUsage.from_provider(usage_fields.get("usage") or {})
    for counter in (
        "input_tokens",
        "output_tokens",
        "cached_input_tokens",
        "cache_write_input_tokens",
        "reasoning_tokens",
    ):
        assert getattr(response.usage, counter) == 0
        flag = f"{counter}_reported"
        assert getattr(response.usage, flag) is getattr(expected, flag)
    assert response.usage.cost_known is (
        expected.cost_known or (expected.input_tokens_reported and expected.output_tokens_reported)
    )
    if expected.cost_known:
        assert response.usage.cost_usd == expected.cost_usd
