# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Predict preserves the method's nullable and explicit model contracts."""

import json
from typing import Annotated

import pytest
from pydantic import BaseModel, Field, RootModel

from aster import Agent, hidden, strategy
from aster.strategies import CodeActStrategy, PredictStrategy
from aster.unifiedllm import FakeLLMClient, LLMResponse


class Counts(RootModel[dict[str, int]]):
    pass


class AliasedMatch(BaseModel):
    item_count: int = Field(alias="itemCount")
    secret: Annotated[str, hidden] = "private-default"


@pytest.mark.parametrize("optional", [False, True])
async def test_predict_rebuilds_public_fields_with_aliases(optional):
    response = {"itemCount": 2}
    data = {"value": response} if optional else response
    llm = FakeLLMClient([LLMResponse(content=json.dumps(data))])

    class Extractor(Agent, llm=llm):
        @strategy(PredictStrategy())
        async def extract(self) -> AliasedMatch | None if optional else AliasedMatch:
            """Count matching items."""
            ...

    assert await Extractor().extract() == AliasedMatch(itemCount=2)


class Match(BaseModel):
    name: str
    secret: Annotated[str, hidden] = "private-default"


@pytest.mark.parametrize("value", [None, "found"])
async def test_predict_nullable_result(value):
    llm = FakeLLMClient([LLMResponse(content=json.dumps({"value": value}))])

    class Extractor(Agent, llm=llm):
        @strategy(PredictStrategy())
        async def extract(self) -> str | None:
            """Return the match, or None if no match exists."""
            ...

    assert await Extractor().extract() == value


async def test_predict_preserves_explicit_root_model():
    llm = FakeLLMClient([LLMResponse(content='{"apples": 2}')])

    class Counter(Agent, llm=llm):
        @strategy(PredictStrategy())
        async def count(self) -> Counts:
            """Count items."""
            ...

    result = await Counter().count()
    assert isinstance(result, Counts)
    assert result.root == {"apples": 2}


@pytest.mark.parametrize("value", [None, {"name": "found"}])
async def test_nullable_model_keeps_hidden_fields_out_of_schema(value):
    llm = FakeLLMClient([LLMResponse(content=json.dumps({"value": value}))])

    class Extractor(Agent, llm=llm):
        @strategy(PredictStrategy())
        async def extract(self) -> Match | None:
            """Return the match, or None."""
            ...

    result = await Extractor().extract()
    if value is None:
        assert result is None
    else:
        assert isinstance(result, Match)
        assert result.name == value["name"]
        assert result.secret == "private-default"
    assert "secret" not in json.dumps(llm.calls[0].output_model.model_json_schema())


async def test_call_strategy_override_selects_matching_prompt():
    llm = FakeLLMClient([LLMResponse(content='{"value": "ok"}')])

    class Extractor(Agent, llm=llm):
        @strategy(CodeActStrategy())
        async def extract(self) -> str:
            """Return one word."""
            ...

    assert await Extractor().extract(_strategy=PredictStrategy()) == "ok"
    prompt = str(llm.last_messages)
    assert "Output only the JSON value matching the schema" in prompt
    assert "execute_python" not in prompt
    assert not llm.last_tools
