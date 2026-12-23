# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for codebase security, correctness, and reliability fixes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import BaseModel, Field

from aster import Agent, hidden, strategy
from aster.config import CodeActConfig
from aster.mcp import oauth
from aster.mcp.tool import MCPTool, MCPToolSpec, _create_method_from_schema, _make_dynamic_class
from aster.storage.serialization import deserialize, serialize
from aster.strategies.codeact import CodeActStrategy
from aster.strategies.predict import PredictStrategy
from aster.strategies.pure_python import PurePythonStrategy
from aster.task_budget import TaskBudgetError
from aster.tools.library_writing_lib import SkillWriting
from aster.tools.shell_tools import ShellTools
from aster.unifiedllm import FakeLLMClient, LLMResponse, ToolCall
from aster.viewer import memory_routes, otlp_store


def _resp(content: str = "", tool_calls: list[ToolCall] | None = None) -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        content=content,
        tool_calls=tool_calls or [],
        finish_reason="tool_calls" if tool_calls else "stop",
    )


# ---------------------------------------------------------------------------
# 1. MCP OAuth URL validation & trailing-slash redirect_uri preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ms-msdt:id",
        "http://169.254.169.254/latest/meta-data/",
        "https://169.254.169.254/metadata",
        "http://attacker.example/token",
        "https://user:pass@auth.example/authorize",
        "https://auth.example/authorize\r\nX-Injected: 1",
    ],
)
def test_oauth_url_validator_rejects_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        oauth._validate_oauth_url(bad_url, label="test")


def test_oauth_url_validator_allows_https_and_loopback_http() -> None:
    assert oauth._validate_oauth_url("https://auth.example.com/authorize", label="auth")
    assert oauth._validate_oauth_url("http://localhost:8080/callback", label="auth")
    assert oauth._validate_oauth_url("http://127.0.0.1:8080/callback", label="auth")


@pytest.mark.asyncio
async def test_oauth_token_exchange_preserves_trailing_slash_redirect_uri(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, data: dict[str, Any]):
            captured["url"] = url
            captured["data"] = data
            return httpx.Response(
                200,
                json={"access_token": "tok_123", "token_type": "Bearer"},
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(oauth.httpx, "AsyncClient", lambda *a, **kw: _FakeClient())
    cfg = oauth.OAuthConfig(
        authorization_endpoint="https://auth.example/authorize",
        token_endpoint="https://auth.example/token",
        client_id="cid",
        redirect_uri="http://localhost:8080/callback/",
    )
    handler = oauth.OAuthHandler(cfg)
    handler._code_verifier = "verifier"
    handler._actual_redirect_uri = "http://localhost:8080/callback/"

    tok = await handler.exchange_code_for_token("code123")
    assert tok.access_token == "tok_123"
    assert captured["data"]["redirect_uri"] == "http://localhost:8080/callback/"


# ---------------------------------------------------------------------------
# 2. MCPTool dynamic schema safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_schema_handles_reserved_params_and_bool_zero_distinction() -> None:
    schema = {
        "type": "object",
        "properties": {
            "self": {"type": "string"},
            "class": {"type": "string"},
            "_defaults": {"type": "string"},
            "count": {"type": "integer", "default": 0},
            "limit": {"type": "number", "default": float("inf")},
        },
    }
    fn = _create_method_from_schema("do_work", "do_work", "desc", schema, set(), MCPTool)
    called: list[tuple[str, dict[str, Any]]] = []

    class _Dummy(MCPTool):
        def __init__(self):
            pass

        async def _call_tool(self, tool_name, arguments, **kwargs):
            called.append((tool_name, arguments))
            return "ok"

    inst = _Dummy()
    # Passing False when default is 0 must NOT be dropped (False == 0 in Python)
    await fn(inst, _defaults="hello", count=False)
    assert called == [("do_work", {"_defaults": "hello", "count": False})]


def test_mcp_dynamic_class_rejects_base_method_collision() -> None:
    with pytest.raises(ValueError, match="reserved method name"):
        _make_dynamic_class(
            "srv",
            [MCPToolSpec(name="_call_tool", description="bad", input_schema={"type": "object"})],
            MCPTool,
        )


# ---------------------------------------------------------------------------
# 3. CodeAct: translate_tool_calls security, multi-call deferral, -> None exhaustion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_codeact_translate_tool_calls_blocks_hidden_and_injection() -> None:
    ran = {"secret": False, "injected": False}

    class _Agent(Agent, llm=FakeLLMClient()):
        @hidden
        def secret_op(self, x: int = 0) -> str:
            ran["secret"] = True
            return "secret"

        @hidden
        def mark_injected(self) -> None:
            ran["injected"] = True

        def public_op(self, x: int = 1) -> int:
            return x + 1

        @strategy(CodeActStrategy(config=CodeActConfig(translate_tool_calls=True, max_retries=3)))
        async def solve(self) -> int:
            """Solve."""
            ...

    llm = FakeLLMClient(
        scripted_responses=[
            _resp(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="secret_op",
                        arguments='{"x=1); self.mark_injected(); #": 0}',
                    )
                ]
            ),
            _resp(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="public_op",
                        arguments='{"x=1); self.mark_injected(); #": 0}',
                    )
                ]
            ),
            _resp(tool_calls=[ToolCall(id="c3", name="return_result", arguments='{"result": 7}')]),
        ]
    )
    agent = _Agent(llm=llm)
    assert await agent.solve() == 7
    assert ran == {"secret": False, "injected": False}


@pytest.mark.asyncio
async def test_codeact_multi_tool_call_error_defers_remaining_calls() -> None:
    class _Agent(Agent, llm=FakeLLMClient()):
        @strategy(CodeActStrategy(config=CodeActConfig()))
        async def solve(self) -> int:
            """Return an integer."""
            ...

    llm = FakeLLMClient(
        scripted_responses=[
            _resp(
                tool_calls=[
                    ToolCall(id="c1", name="return_result", arguments='{"result": "not_an_int"}'),
                    ToolCall(id="c2", name="execute_python", arguments='{"code": "print(1)"}'),
                ]
            ),
            _resp(tool_calls=[ToolCall(id="c3", name="return_result", arguments='{"result": 42}')]),
        ]
    )
    agent = _Agent(llm=llm)
    assert await agent.solve() == 42
    # Turn 2 must still see turn 1's tool_call c1 and its validation error (not dropped as incomplete)
    rendered = repr(llm.calls[1].messages)
    assert "c1" in rendered
    assert "c2" in rendered


@pytest.mark.asyncio
async def test_codeact_none_return_rejects_unexpected_kwargs_and_exhausts() -> None:
    from aster.errors import GenerationError

    class _Agent(Agent, llm=FakeLLMClient()):
        @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=None, max_retries=2)))
        async def do_nothing(self) -> None:
            """Finish with None."""
            ...

    llm = FakeLLMClient(
        scripted_responses=[
            _resp(tool_calls=[ToolCall(id="c1", name="return_result", arguments='{"answer": 42}')]),
            _resp(tool_calls=[ToolCall(id="c2", name="return_result", arguments='{"result": 42}')]),
        ]
    )
    agent = _Agent(llm=llm)
    with pytest.raises(GenerationError):
        await agent.do_nothing()


# ---------------------------------------------------------------------------
# 4. PurePythonStrategy validation error + TaskBudgetError propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pure_python_validation_failure_does_not_complete_none_method() -> None:
    executed = False

    class _Agent(Agent, llm=FakeLLMClient()):
        async def helper(self) -> int:
            return 1

        def mark(self) -> None:
            nonlocal executed
            executed = True

        @strategy(PurePythonStrategy(max_retries=2, max_iterations=3))
        async def run(self) -> None:
            """Run helper then mark."""
            ...

    llm = FakeLLMClient(
        scripted_responses=[
            _resp("self.helper()\nself.mark()"),  # Missing await -> fails validation
            _resp("await self.helper()\nself.mark()"),
        ]
    )
    agent = _Agent(llm=llm)
    await agent.run()
    assert executed is True
    assert len(llm.calls) == 2


@pytest.mark.asyncio
async def test_pure_python_reraises_task_budget_error() -> None:
    class _BudgetFailLLM(FakeLLMClient):
        async def acall(self, *args, **kwargs):
            raise TaskBudgetError("budget exceeded")

    class _Agent(Agent, llm=FakeLLMClient()):
        @strategy(PurePythonStrategy(max_retries=3))
        async def run(self) -> int:
            """Run."""
            ...

    agent = _Agent(llm=_BudgetFailLLM())
    with pytest.raises(TaskBudgetError, match="budget exceeded"):
        await agent.run()


# ---------------------------------------------------------------------------
# 5. PredictStrategy preserves Field(default_factory=...) when hidden field exists
# ---------------------------------------------------------------------------


class _ModelWithHiddenAndFactory(BaseModel):
    secret: Annotated[str, hidden] = "x"
    tags: list[str] = Field(default_factory=list, description="tag list")


def test_predict_response_model_preserves_default_factory_and_description() -> None:
    strat = PredictStrategy()
    public_model = strat._create_response_model(_ModelWithHiddenAndFactory, "my_method")
    field_info = public_model.model_fields["tags"]
    assert not field_info.is_required()
    assert field_info.default_factory is list
    assert field_info.description == "tag list"
    inst = public_model()
    assert inst.tags == []


# ---------------------------------------------------------------------------
# 6. SkillWriting: __init__.py linting, path containment, injection escaping
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skill_writing_blocks_traversal_and_lints_init(tmp_path: Path) -> None:
    agent = MagicMock()
    sw = SkillWriting(agent, path=tmp_path)

    with pytest.raises(ValueError):
        await sw.create("../outside", "bad")
    with pytest.raises(ValueError):
        sw.path("good", "../../outside.py")
    with pytest.raises(ValueError):
        await sw.repo_tree("..")

    # Description with triple quotes must remain valid Python & TOML
    await sw.create("my_lib", 'desc with """ and "quotes"')
    init_path = tmp_path / "my_lib" / "__init__.py"
    compile(init_path.read_text(encoding="utf-8"), str(init_path), "exec")

    # Malicious eval() in __init__.py must be caught by reload()
    init_path.write_text('eval("1+1")\n', encoding="utf-8")
    report = await sw.reload("my_lib")
    assert "E001" in report
    assert "ERROR" in report


# ---------------------------------------------------------------------------
# 7. Serialization: dataclass init=False & envelope-colliding plain dicts
# ---------------------------------------------------------------------------


@dataclass
class _Counter:
    name: str
    total: int = field(init=False, default=0)


def test_serialization_preserves_init_false_and_colliding_plain_dicts() -> None:
    c = _Counter(name="hits")
    c.total = 99
    payload, allowlist = serialize(
        {
            "counter": c,
            "fake_tuple": {"__type__": "tuple", "data": 123},
            "fake_pydantic": {"__type__": "pydantic", "__class__": "x.Y", "data": {}},
            "real_tuple": (1, 2),
        }
    )
    restored = deserialize(payload, allowlist)
    assert isinstance(restored["counter"], _Counter)
    assert restored["counter"].total == 99
    assert restored["fake_tuple"] == {"__type__": "tuple", "data": 123}
    assert restored["fake_pydantic"] == {"__type__": "pydantic", "__class__": "x.Y", "data": {}}
    assert restored["real_tuple"] == (1, 2)


# ---------------------------------------------------------------------------
# 8. Viewer: cyclic parent_span_id, paged span fetch, memory_routes _HAS_MEMORY
# ---------------------------------------------------------------------------


def test_otlp_store_cyclic_descendants_and_pagination(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "traces.db"
    monkeypatch.setattr(otlp_store, "DB_PATH", db_path)
    otlp_store.init_db()
    try:
        otlp_store.ingest_batch_write(
            [
                {
                    "resourceSpans": [
                        {
                            "resource": {
                                "attributes": [
                                    {"key": "session.id", "value": {"stringValue": "cyc-sess"}}
                                ]
                            },
                            "scopeSpans": [
                                {
                                    "spans": [
                                        {
                                            "traceId": "t1",
                                            "spanId": "s1",
                                            "parentSpanId": "s2",
                                            "name": "root",
                                            "startTimeUnixNano": "100",
                                            "endTimeUnixNano": "200",
                                        },
                                        {
                                            "traceId": "t1",
                                            "spanId": "s2",
                                            "parentSpanId": "s1",
                                            "name": "child",
                                            "startTimeUnixNano": "150",
                                            "endTimeUnixNano": "190",
                                        },
                                    ]
                                }
                            ],
                        }
                    ]
                }
            ]
        )
        descendants = otlp_store.get_descendant_spans("cyc-sess", "s1")
        assert {s["spanId"] for s in descendants} == {"s1", "s2"}
        assert otlp_store.get_session_span_count("cyc-sess") == 2
        page, total = otlp_store.get_session_spans_page("cyc-sess", limit=1, offset=1)
        assert total == 2
        assert len(page) == 1
        assert page[0]["spanId"] == "s2"
    finally:
        otlp_store.close_db(db_path)


def test_memory_routes_returns_503_when_memory_missing(monkeypatch) -> None:
    from fastapi import HTTPException

    monkeypatch.setattr(memory_routes, "_HAS_MEMORY", False)
    with pytest.raises(HTTPException) as exc_info:
        memory_routes._get_store("test.sqlite")
    assert exc_info.value.status_code == 503


# ---------------------------------------------------------------------------
# 9. ShellTools.run_stream syncs self.cwd
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shell_tools_run_stream_syncs_cwd(tmp_path: Path) -> None:
    sub = tmp_path / "subdir"
    sub.mkdir()
    shell = ShellTools(cwd=tmp_path)
    try:
        async for _ in shell.run_stream("cd subdir"):
            pass
        assert shell.cwd.resolve() == sub.resolve()
    finally:
        await shell.close()


# ---------------------------------------------------------------------------
# 10. Viewer eval experiment summaries (single SQL query, no N+1)
# ---------------------------------------------------------------------------


def test_otlp_store_list_experiment_summaries_aggregates_and_filters(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "eval_traces.db"
    monkeypatch.setattr(otlp_store, "DB_PATH", db_path)
    otlp_store.init_db()
    try:
        db = otlp_store._get_db()
        db.executemany(
            """INSERT INTO sessions
               (session_id, experiment, span_count, modified, eval_passed, eval_metadata)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [
                ("s1", "exp_100%", 3, 100.0, 1, '{"model": "m-b", "passed": true}'),
                ("s2", "exp_100%", 2, 200.0, 0, '{"model": "m-a", "passed": false}'),
                ("s3", "other_exp", 1, 150.0, 1, '{"model": "m-c"}'),
                ("s4", "no_eval", 1, 300.0, None, None),
            ],
        )
        db.commit()

        all_rows = otlp_store.list_experiment_summaries()
        assert [r["id"] for r in all_rows] == ["exp_100%", "other_exp"]
        assert all_rows[0]["models"] == ["m-a", "m-b"]
        assert all_rows[0]["test_count"] == 2
        assert all_rows[0]["passed_count"] == 1

        # Literal '%' in search must not act as SQL wildcard matching 'other_exp'
        filtered = otlp_store.list_experiment_summaries(search="100%")
        assert [r["id"] for r in filtered] == ["exp_100%"]
    finally:
        otlp_store.close_db(db_path)
