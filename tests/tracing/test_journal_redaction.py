# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rendered input must be scrubbed before any journal sink receives it."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import litellm
import pytest

from aster.context_blocks.models import BlockPart, RenderedMessage, Role, TextPart, ToolCallInfo
from aster.tracing import journal_llm_call, set_session
from aster.tracing._context_sideband import set_journal_payload
from aster.tracing._journal_builder import build_journal_payload
from aster.tracing._journal_file_exporter import JournalFileWriter
from aster.tracing._litellm_journal import FileMessageJournalCallback, MessageJournalCallback
from aster.viewer.otlp_store import _resolve_message


@pytest.mark.parametrize("sink", ["http", "file", "api"])
def test_rendered_secrets_are_scrubbed_in_all_journal_sinks(sink, monkeypatch, tmp_path):
    secret = "ghp_" + "A" * 36
    call_id = "call__thought__opaque-signature"
    messages = [
        RenderedMessage(role=Role.USER, content=f"plain {secret}"),
        RenderedMessage(
            role=Role.ASSISTANT,
            reasoning=f"reasoning {secret}",
            parts=[
                TextPart(text=f"inline {secret}\n"),
                BlockPart(key=secret, content='{"password":"short-credential"}'),
            ],
            tool_calls=(
                ToolCallInfo(id=call_id, name="run", arguments={"api_key": "tool-credential"}),
                ToolCallInfo(id="other", name="run", arguments='{"signature":"opaque-state"}'),
            ),
            images=[
                {"type": "image_url", "image_url": {"url": f"https://example.invalid/{secret}"}}
            ],
        ),
        RenderedMessage(role=Role.TOOL, content="safe result", tool_call_id=call_id),
    ]
    original = deepcopy(messages)
    payload = build_journal_payload(messages)
    blocks = {}
    calls = []

    def capture(url, body, **kwargs):
        if url.endswith("/blocks"):
            blocks.update({item["hash"]: item["content"] for item in body})
        else:
            calls.append(body)

    writer = JournalFileWriter(tmp_path)
    if sink == "http":
        callback = MessageJournalCallback("http://example.invalid")
        monkeypatch.setattr("aster.tracing._litellm_journal._post_json", capture)
    else:
        callback = FileMessageJournalCallback(writer)
    set_session("redaction")
    set_journal_payload(payload)
    try:
        if sink == "api":
            monkeypatch.setattr(litellm, "callbacks", [callback])
            journal_llm_call(model="fake", messages=[], response=None, call_id="c")
        else:
            kwargs = {"litellm_call_id": "c", "model": "fake"}
            callback.log_pre_api_call("fake", [], kwargs)
            callback.log_failure_event(kwargs, RuntimeError("provider failed"), 0.0, 1.0)
    finally:
        set_journal_payload(None)
        set_session(None)

    if sink != "http":
        records = [
            json.loads(line)["asterJournal"]
            for line in writer.path_for_session("redaction")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        for record in records:
            if record["type"] == "blocks":
                blocks.update({item["hash"]: item["content"] for item in record["blocks"]})
            elif record["type"] == "call":
                calls.append(record["call"])

    wire = json.dumps([blocks, calls])
    for sensitive in (
        secret,
        "short-credential",
        "tool-credential",
        "opaque-state",
        "opaque-signature",
    ):
        assert sensitive not in wire
    assert len(calls) == 1
    for digest, content in blocks.items():
        assert digest == "sha256:" + hashlib.sha256(content.encode()).hexdigest()
    resolved = [_resolve_message(entry, blocks) for entry in calls[0]["input_skeleton"]]
    assert "<missing block:" not in json.dumps(resolved)
    assert resolved[0]["content"] == "plain [REDACTED]"
    assert resolved[1]["reasoning_content"] == "reasoning [REDACTED]"
    assert json.loads(resolved[1]["tool_calls"][0]["function"]["arguments"]) == {
        "api_key": "[REDACTED]"
    }
    assert resolved[1]["tool_calls"][0]["id"] == resolved[2]["tool_call_id"]
    assert resolved[2]["content"] == "safe result"
    assert messages == original
