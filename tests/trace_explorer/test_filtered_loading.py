# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for filtered/paginated span loading."""

from unittest.mock import patch

import pytest

from aster.viewer import otlp_store


@pytest.fixture
def temp_db(tmp_path):
    """Create a temporary SQLite DB with a multi-session trace."""
    db_path = tmp_path / "test_traces.db"
    with patch.object(otlp_store, "DB_PATH", db_path):
        otlp_store.init_db()
        otlp_store.ingest(_make_multi_session_trace())
        try:
            yield db_path
        finally:
            otlp_store.close_db(db_path)


def _make_multi_session_trace():
    """Create a trace with a parent AGENT and two child AGENT spans plus LLM spans."""
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "journal-regression"}}
                    ]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "aaaa",
                                "spanId": "root_span_01",
                                "name": "RootAgent.handle",
                                "kind": 1,
                                "startTimeUnixNano": "1000000000",
                                "endTimeUnixNano": "9000000000",
                                "attributes": [
                                    {
                                        "key": "openinference.span.kind",
                                        "value": {"stringValue": "AGENT"},
                                    },
                                    {"key": "agent.name", "value": {"stringValue": "RootAgent"}},
                                    {"key": "agent.method", "value": {"stringValue": "handle"}},
                                    {"key": "session.id", "value": {"stringValue": "multi-sess"}},
                                ],
                                "status": {"code": 1},
                            },
                            {
                                "traceId": "aaaa",
                                "spanId": "child_span_1",
                                "parentSpanId": "root_span_01",
                                "name": "ChildA.run",
                                "kind": 1,
                                "startTimeUnixNano": "2000000000",
                                "endTimeUnixNano": "4000000000",
                                "attributes": [
                                    {
                                        "key": "openinference.span.kind",
                                        "value": {"stringValue": "AGENT"},
                                    },
                                    {"key": "agent.name", "value": {"stringValue": "ChildA"}},
                                    {"key": "session.id", "value": {"stringValue": "multi-sess"}},
                                ],
                                "status": {"code": 1},
                            },
                            {
                                "traceId": "aaaa",
                                "spanId": "llm_span_001",
                                "parentSpanId": "child_span_1",
                                "name": "acompletion",
                                "kind": 3,
                                "startTimeUnixNano": "2500000000",
                                "endTimeUnixNano": "3500000000",
                                "attributes": [
                                    {
                                        "key": "openinference.span.kind",
                                        "value": {"stringValue": "LLM"},
                                    },
                                    {"key": "session.id", "value": {"stringValue": "multi-sess"}},
                                ],
                                "status": {"code": 1},
                            },
                            {
                                "traceId": "aaaa",
                                "spanId": "child_span_2",
                                "parentSpanId": "root_span_01",
                                "name": "ChildB.run",
                                "kind": 1,
                                "startTimeUnixNano": "5000000000",
                                "endTimeUnixNano": "8000000000",
                                "attributes": [
                                    {
                                        "key": "openinference.span.kind",
                                        "value": {"stringValue": "AGENT"},
                                    },
                                    {"key": "agent.name", "value": {"stringValue": "ChildB"}},
                                    {"key": "session.id", "value": {"stringValue": "multi-sess"}},
                                ],
                                "status": {"code": 1},
                            },
                            {
                                "traceId": "aaaa",
                                "spanId": "llm_span_002",
                                "parentSpanId": "child_span_2",
                                "name": "acompletion",
                                "kind": 3,
                                "startTimeUnixNano": "5500000000",
                                "endTimeUnixNano": "7500000000",
                                "attributes": [
                                    {
                                        "key": "openinference.span.kind",
                                        "value": {"stringValue": "LLM"},
                                    },
                                    {"key": "session.id", "value": {"stringValue": "multi-sess"}},
                                ],
                                "status": {"code": 1},
                            },
                        ],
                    }
                ],
            }
        ],
    }


class TestFilteredSpanLoading:
    """Test loading only spans for a specific sub-tree."""

    def test_get_descendant_spans_returns_subtree(self, temp_db):
        """Should return only spans that are descendants of a given span_id."""
        with patch.object(otlp_store, "DB_PATH", temp_db):
            spans = otlp_store.get_descendant_spans("multi-sess", "child_span_1")
        # Should include child_span_1 itself and its LLM child
        span_ids = [s.get("spanId") for s in spans]
        assert "child_span_1" in span_ids
        assert "llm_span_001" in span_ids
        # Should NOT include spans from the other subtree
        assert "child_span_2" not in span_ids
        assert "llm_span_002" not in span_ids

    def test_get_descendant_spans_root_returns_all(self, temp_db):
        """Getting descendants of root should return all spans."""
        with patch.object(otlp_store, "DB_PATH", temp_db):
            spans = otlp_store.get_descendant_spans("multi-sess", "root_span_01")
        assert len(spans) == 5  # root + 2 children + 2 LLM

    def test_get_descendant_spans_leaf_returns_just_itself(self, temp_db):
        """A leaf span has no children, returns only itself."""
        with patch.object(otlp_store, "DB_PATH", temp_db):
            spans = otlp_store.get_descendant_spans("multi-sess", "llm_span_001")
        assert len(spans) == 1
        assert spans[0].get("spanId") == "llm_span_001"

    def test_get_descendant_spans_unknown_span_returns_empty(self, temp_db):
        """Unknown span_id returns empty list."""
        with patch.object(otlp_store, "DB_PATH", temp_db):
            spans = otlp_store.get_descendant_spans("multi-sess", "nonexistent")
        assert spans == []


@pytest.fixture
def journal_db(temp_db):
    blocks = {
        "input-block": "JOURNAL_INPUT",
        "output-block": "JOURNAL_OUTPUT",
        "reasoning-block": "JOURNAL_REASONING",
        "arguments-block": '{"query":"JOURNAL_TOOL_QUERY"}',
        "image-block": "https://example.test/image.png",
        "image-object-block": '{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}',
        "other-block": "UNRELATED_BRANCH",
    }
    otlp_store.ingest_journal_blocks(
        "multi-sess", [{"hash": key, "content": value} for key, value in blocks.items()]
    )
    for call_id, output in [("superseded-call", "OBSOLETE"), ("selected-call", None)]:
        otlp_store.ingest_journal_call(
            {
                "call_id": call_id,
                "session_id": "multi-sess",
                "span_id": "llm_span_001",
                "ts_start": 1.0,
                "input_skeleton": [
                    {
                        "role": "user",
                        "parts": [{"text": "Question: "}, {"block_hash": "input-block"}],
                        "image_hashes": ["image-block", "image-object-block"],
                    }
                ],
                "output_messages": [
                    {"role": "assistant", "content": output}
                    if output
                    else {
                        "role": "assistant",
                        "parts": [{"block_hash": "output-block"}],
                        "reasoning_content_hash": "reasoning-block",
                        "tool_calls": [
                            {
                                "id": "tool-1",
                                "function": {
                                    "name": "search",
                                    "arguments_hash": "arguments-block",
                                },
                            }
                        ],
                    }
                ],
            }
        )
    otlp_store.ingest_journal_call(
        {
            "call_id": "other-call",
            "session_id": "multi-sess",
            "span_id": "llm_span_002",
            "input_skeleton": [{"role": "user", "parts": [{"block_hash": "other-block"}]}],
        }
    )
    return temp_db


def test_descendant_spans_restore_the_same_journal_content_and_resource(journal_db):
    full = {span["spanId"]: span for span in otlp_store.get_session_spans("multi-sess")}
    subtree = otlp_store.get_descendant_spans("multi-sess", "child_span_1")
    assert [span["spanId"] for span in subtree] == ["child_span_1", "llm_span_001"]
    for span in subtree:
        assert span["attributes"] == full[span["spanId"]]["attributes"]
        assert span["_resource"] == full[span["spanId"]]["_resource"]
    attrs = otlp_store.otlp_attrs_to_dict(subtree[1]["attributes"])
    assert attrs["llm.input_messages.0.message.content"] == "Question: JOURNAL_INPUT"
    assert attrs["llm.output_messages.0.message.content"] == "JOURNAL_OUTPUT"
    assert attrs["llm.output_messages.0.message.reasoning_content"] == "JOURNAL_REASONING"
    assert attrs["llm.input_messages.0.message.contents.0.message_content.text"] == (
        "Question: JOURNAL_INPUT"
    )
    for index, url in enumerate(
        ["https://example.test/image.png", "data:image/png;base64,AAAA"], start=1
    ):
        prefix = f"llm.input_messages.0.message.contents.{index}.message_content"
        assert attrs[f"{prefix}.type"] == "image"
        assert attrs[f"{prefix}.image.image.url"] == url
    assert attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"] == (
        '{"query":"JOURNAL_TOOL_QUERY"}'
    )
    raw = next(
        span
        for span in otlp_store.get_session_spans("multi-sess", augment=False)
        if span["spanId"] == "llm_span_001"
    )
    assert not any(attr["key"].startswith("llm.input_messages.") for attr in raw["attributes"])
    assert raw["_resource"] == full["llm_span_001"]["_resource"]
    assert otlp_store.get_descendant_spans("multi-sess", "unknown") == []
    assert otlp_store.get_descendant_spans("unknown-session", "child_span_1") == []


@pytest.mark.parametrize("subtree", [False, True])
def test_journal_recovery_preserves_fields_without_replacements(temp_db, subtree):
    trace = _make_multi_session_trace()
    span = trace["resourceSpans"][0]["scopeSpans"][0]["spans"][2]
    span["spanId"] = "partial_llm_span"
    trace["resourceSpans"][0]["scopeSpans"][0]["spans"] = [span]
    original = {
        "llm.input_messages.0.message.role": "user",
        "llm.input_messages.0.message.content": "truncated question",
        "llm.input_messages.0.message.contents.1.message_content.type": "image",
        "llm.input_messages.0.message.contents.1.message_content.image.image.url": (
            "https://example.test/original.png"
        ),
        "llm.output_messages.0.message.role": "assistant",
        "llm.output_messages.0.message.content": "truncated answer",
        "llm.output_messages.0.message.reasoning_content": "original reasoning",
        "llm.output_messages.0.message.name": "original speaker",
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "original-call-id",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "search",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": "{}",
    }
    span["attributes"].extend(
        {"key": key, "value": {"stringValue": value}} for key, value in original.items()
    )
    otlp_store.ingest(trace)
    otlp_store.ingest_journal_call(
        {
            "call_id": "partial-call",
            "session_id": "multi-sess",
            "span_id": "partial_llm_span",
            "input_skeleton": [{"content": "full question"}],
            "output_messages": [
                {
                    "content": "full answer",
                    "tool_calls": [{"function": {"arguments": '{"query":"full query"}'}}],
                }
            ],
        }
    )

    spans = (
        otlp_store.get_descendant_spans("multi-sess", "child_span_1")
        if subtree
        else otlp_store.get_session_spans("multi-sess")
    )
    restored = next(span for span in spans if span["spanId"] == "partial_llm_span")
    attrs = otlp_store.otlp_attrs_to_dict(restored["attributes"])
    expected = original | {
        "llm.input_messages.0.message.content": "full question",
        "llm.output_messages.0.message.content": "full answer",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": (
            '{"query":"full query"}'
        ),
    }
    assert {key: attrs.get(key) for key in expected} == expected
    keys = [attr["key"] for attr in restored["attributes"]]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("count", [0, 1])
def test_journal_recovery_removes_stale_list_entries(count):
    prefix = "llm.input_messages.0.message"
    original = {
        f"{prefix}.content": "question",
        f"{prefix}.reasoning_content": "keep reasoning",
        f"{prefix}.contents.0.message_content.type": "text",
        f"{prefix}.contents.0.message_content.text": "question",
    }
    for index in range(2):
        original[f"{prefix}.tool_calls.{index}.tool_call.id"] = f"tool-{index}"
        original[f"{prefix}.tool_calls.{index}.tool_call.function.name"] = "old tool"
        image_prefix = f"{prefix}.contents.{index + 1}.message_content"
        original[f"{image_prefix}.type"] = "image"
        original[f"{image_prefix}.image.image.url"] = f"https://example.test/old-{index}.png"
    existing = [{"key": key, "value": {"stringValue": value}} for key, value in original.items()]
    restored = otlp_store._augment_span_attrs(
        existing,
        {
            "input_skeleton": [
                {
                    "content": "question",
                    "tool_calls": [{"function": {"name": "new tool"}}] * count,
                    "images": ["https://example.test/new.png"] * count,
                }
            ]
        },
    )
    attrs = otlp_store.otlp_attrs_to_dict(restored)
    assert attrs[f"{prefix}.reasoning_content"] == "keep reasoning"
    assert attrs[f"{prefix}.contents.0.message_content.text"] == "question"
    assert not any(key.startswith(f"{prefix}.tool_calls.{count}.") for key in attrs)
    assert not any(key.startswith(f"{prefix}.contents.{count + 1}.") for key in attrs)
    if count:
        assert attrs[f"{prefix}.tool_calls.0.tool_call.id"] == "tool-0"
        assert attrs[f"{prefix}.tool_calls.0.tool_call.function.name"] == "new tool"
        assert attrs[f"{prefix}.contents.1.message_content.image.image.url"] == (
            "https://example.test/new.png"
        )


@pytest.mark.parametrize("content", [None, "question"])
def test_journal_recovery_round_trips_provider_images(content):
    from openinference.instrumentation.litellm import _get_attributes_from_message_param

    from aster.context_blocks.formatter import OpenAIProviderFormatter
    from aster.context_blocks.models import RenderedMessage, Role
    from aster.tracing._journal_builder import build_journal_payload

    image_url = "https://example.test/image.png"
    message = RenderedMessage(
        role=Role.USER,
        content=content,
        images=[{"type": "image_url", "image_url": {"url": image_url}}],
    )
    wire_message = OpenAIProviderFormatter().format([message])[0]
    prefix = "llm.input_messages.0"
    original = {
        f"{prefix}.{key}": value for key, value in _get_attributes_from_message_param(wire_message)
    }
    existing = [{"key": key, "value": {"stringValue": value}} for key, value in original.items()]
    payload = build_journal_payload([message])
    restored = otlp_store._augment_span_attrs(
        existing, {"input_skeleton": payload.skeleton}, payload.blocks
    )
    attrs = otlp_store.otlp_attrs_to_dict(restored)
    assert {key: attrs.get(key) for key in original} == original
    assert [value for key, value in attrs.items() if key.endswith(".image.image.url")] == [
        image_url
    ]


def test_descendant_recovery_keeps_placeholders_without_blocks_table(journal_db):
    db = otlp_store._get_db()
    db.execute("DROP TABLE msg_blocks")
    db.commit()
    subtree = otlp_store.get_descendant_spans("multi-sess", "llm_span_001")
    attrs = otlp_store.otlp_attrs_to_dict(subtree[0]["attributes"])
    assert attrs["llm.output_messages.0.message.content"] == "<missing block: output-block>"
    full = otlp_store.get_session_spans("multi-sess")
    assert subtree[0] == next(span for span in full if span["spanId"] == "llm_span_001")


def test_descendant_recovery_does_not_read_other_branch_journals_or_blocks(journal_db):
    db = otlp_store._get_db()
    db.execute("UPDATE llm_calls SET input_skeleton = '{' WHERE call_id = 'other-call'")
    db.commit()
    statements = []
    db.set_trace_callback(statements.append)
    try:
        spans = otlp_store.get_descendant_spans("multi-sess", "child_span_1")
    finally:
        db.set_trace_callback(None)
    assert "JOURNAL_OUTPUT" in str(spans)
    for table, key, allowed in [
        ("llm_calls", "span_id", {"llm_span_001"}),
        (
            "msg_blocks",
            "hash",
            {
                "input-block",
                "output-block",
                "reasoning-block",
                "arguments-block",
                "image-block",
                "image-object-block",
            },
        ),
    ]:
        reads = [
            sql for sql in statements if sql.lstrip().upper().startswith("SELECT") and table in sql
        ]
        assert reads, f"Expected a real SQLite read of {table}"
        loaded = set()
        for sql in reads:
            loaded.update(row[key] for row in db.execute(sql))
        assert loaded == allowed


def test_descendant_recovery_batches_many_spans_and_blocks(temp_db):
    import sqlite3

    payload = _make_multi_session_trace()
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    template = spans[2]
    spans[:] = [{**template, "spanId": f"batch-span-{index}"} for index in range(1001)]
    otlp_store.ingest(payload)
    otlp_store.ingest_journal_blocks(
        "multi-sess",
        [{"hash": f"batch-block-{index}", "content": f"message-{index}"} for index in range(1001)],
    )
    for index in range(1001):
        otlp_store.ingest_journal_call(
            {
                "call_id": f"batch-call-{index}",
                "session_id": "multi-sess",
                "span_id": f"batch-span-{index}",
                "input_skeleton": [
                    {"role": "user", "parts": [{"block_hash": f"batch-block-{index}"}]}
                ],
            }
        )
    db = otlp_store._get_db()
    previous_limit = db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    try:
        subtree = {
            span["spanId"]: span
            for span in otlp_store.get_descendant_spans("multi-sess", "child_span_1")
        }
    finally:
        db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, previous_limit)
    assert len(subtree) == 1003
    for index in range(1001):
        attrs = otlp_store.otlp_attrs_to_dict(subtree[f"batch-span-{index}"]["attributes"])
        assert attrs["llm.input_messages.0.message.content"] == f"message-{index}"
