# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""User replies arrive during the provider request, with no internal text leakage."""

import asyncio
import json
from time import perf_counter
from types import SimpleNamespace
from typing import Any, cast

import pytest
from acp.schema import AgentMessageChunk, AgentThoughtChunk, UsageUpdate
from aster_acp._streaming_reply import ReplyStream
from aster_acp.dispatcher import InteractiveSessionDispatcher
from aster_acp.event_bridge import ACPEventBridge
from aster_cli.coding import CodingAgent

from aster.interactive import AgentMessage, Done, SummarizationConfig, install_summarizer
from aster.unifiedllm import CompletionClient, FakeLLMClient, ResponsesClient, RetryConfig
from aster.unifiedllm.streaming import emit_stream, observe_stream


def chat(arguments, *, name="", index=0):
    return {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "reasoning_content": "PRIVATE_REASONING",
                    "content": "PRIVATE_CODEACT_PROSE",
                    "tool_calls": [
                        {"index": index, "function": {"name": name, "arguments": arguments}}
                    ],
                },
            }
        ]
    }


@pytest.mark.parametrize("step", [1, 2, 7, 30])
def test_only_explicit_reply_is_decoded_across_json_escape_and_unicode_boundaries(step):
    seen = []
    stream = ReplyStream(lambda *item: seen.append(item))
    text = '中文\nemoji 😀 and "quoted" \\ end'
    args = json.dumps({"result": {"message": text, "explanation": "PRIVATE_STATUS"}})
    stream.observe(
        "chat", chat('{"code":"self.message("PRIVATE_CODE")"}', name="execute_python", index=0)
    )
    stream.observe("chat", chat("", name="return_", index=1))
    assert not seen
    stream.observe("chat", chat("", name="result", index=1))
    for start in range(0, len(args), step):
        stream.observe("chat", chat(args[start : start + step], index=1))
    assert "".join(item[1] for item in seen) == text
    assert len({item[0] for item in seen}) == 1
    stream.finish(
        SimpleNamespace(
            finish_reason="tool_calls",
            tool_calls=[SimpleNamespace(name="return_result", arguments=args)],
        )
    )
    assert stream.accept(text) == seen[0][0]
    stream.interrupt()
    assert all(item[2] == "delta" for item in seen)


@pytest.mark.parametrize("finish", ["length", "error", "stop"])
def test_incomplete_provider_result_never_commits_preview(finish):
    seen = []
    stream = ReplyStream(lambda *item: seen.append(item))
    stream.observe("chat", chat('{"result":{"message":"partial', name="return_result"))
    stream.finish(SimpleNamespace(finish_reason=finish, tool_calls=[]))
    assert seen[-1][2] == "interrupted"
    assert stream.accept("partial") is None


def test_retry_resets_message_identity_and_invalid_json_cannot_commit():
    seen = []
    stream = ReplyStream(lambda *item: seen.append(item))
    stream.observe("chat", chat('{"result":{"message":"first', name="return_result"))
    first_id = seen[-1][0]
    stream.observe("reset", None)
    assert seen[-1][2] == "interrupted"
    stream.observe("chat", chat('{"result":{"message":"second', name="return_result"))
    assert seen[-1][0] != first_id
    stream.finish(SimpleNamespace(finish_reason="tool_calls", tool_calls=[]))
    assert seen[-1][2] == "interrupted"
    assert stream.accept("second") is None


@pytest.mark.parametrize(
    ("name", "arguments", "index"),
    [
        (7, "", 0),
        ("return_result", {"message": "bad"}, 0),
        ("return_result", "", []),
        ("return_result", "", 32),
    ],
)
def test_malformed_tool_fragments_do_not_break_observation(name, arguments, index):
    seen = []
    stream = ReplyStream(lambda *item: seen.append(item))
    stream.observe("chat", chat(arguments, name=name, index=index))
    assert not seen


def test_duplicate_message_key_interrupts_preview_without_committing_rewritten_text():
    seen = []
    stream = ReplyStream(lambda *item: seen.append(item))
    first = '{"result":{"message":"first"'
    rest = ',"message":"second","explanation":"done"}}'
    stream.observe("chat", chat(first, name="return_result"))
    stream.observe("chat", chat(rest))
    stream.finish(
        SimpleNamespace(
            finish_reason="tool_calls",
            tool_calls=[SimpleNamespace(name="return_result", arguments=first + rest)],
        )
    )
    assert [item[2] for item in seen] == ["delta", "interrupted"]
    assert stream.accept("second") is None


async def test_cancelled_scope_disables_inherited_provider_callbacks():
    seen = []
    release = asyncio.Event()

    async def late():
        await release.wait()
        emit_stream("chat", "late private value")

    with observe_stream(lambda *item: seen.append(item)):
        task = asyncio.create_task(late())
        emit_stream("reset")
    release.set()
    await task
    assert seen == [("reset", None)]


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_tool_preview_waits_for_an_explicit_complete_first_line(api):
    stream = ReplyStream(lambda *_: pytest.fail("Tool preview became an answer"))
    for code, expected in [
        ("# Progress: 检查文件编码\nprint('private')", "检查文件编码"),
        ("# internal note\n# Progress: not the first line", None),
        ("# Progress: unfinished", None),
        ("# Progress: " + "x" * 121 + "\npass", None),
    ]:
        stream.observe("reset", None)
        if api == "chat":
            stream.observe(api, chat("", name="execute_"))
            stream.observe(api, chat("", name="python"))
        else:
            stream.observe(
                api,
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "function_call", "name": "execute_python"},
                },
            )
        assert stream.activity == "Preparing tool"
        for char in json.dumps({"code": code}):
            if api == "chat":
                stream.observe(api, chat(char))
            else:
                stream.observe(
                    api,
                    {
                        "type": "response.function_call_arguments.delta",
                        "output_index": 0,
                        "delta": char,
                    },
                )
            assert stream.tool_title in (None, expected)
        assert stream.tool_title == expected


class RecordingClient:
    def __init__(self):
        self.updates = []
        self.first_reply = asyncio.Event()

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append(update)
        if isinstance(update, AgentMessageChunk) and update.content.text:
            self.first_reply.set()


def _aster_meta(update: AgentMessageChunk | AgentThoughtChunk) -> dict[str, Any]:
    assert update.field_meta is not None
    return update.field_meta["aster"]


@pytest.mark.parametrize("api", ["completion", "responses"])
@pytest.mark.parametrize(
    "mode", ["complete", "retry", "invalid", "cancel", "legacy", "inline", "inline_cancel"]
)
async def test_real_provider_collection_exposes_reply_before_completion_and_commits_once(
    tmp_path, monkeypatch, api, mode
):
    import litellm
    from litellm.exceptions import BadGatewayError
    from litellm.types.utils import ModelResponseStream

    release = asyncio.Event()
    entered = asyncio.Event()
    text = "First 中文\nThen complete."
    prefix = '{"result":{"message":"First '
    args = json.dumps(
        {"result": {"message": text, "explanation": "done"}},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    assert args.startswith(prefix)
    requests = []

    class ChatStream:
        def __init__(self, attempt, arguments, name="return_result"):
            self.attempt = attempt
            self.arguments = arguments
            self.name = name

        async def __aiter__(self):
            yield ModelResponseStream(
                id="reply1",
                model="openai/test",
                choices=cast(
                    Any,
                    [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "return1",
                                        "type": "function",
                                        "function": {
                                            "name": self.name,
                                            "arguments": prefix
                                            if self.name == "return_result"
                                            else "",
                                        },
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                ),
            )
            if self.name == "return_result":
                await release.wait()
            if mode == "retry" and self.attempt == 1:
                raise BadGatewayError("temporary", model="test", llm_provider="openai")
            yield ModelResponseStream(
                id="reply1",
                model="openai/test",
                choices=cast(
                    Any,
                    [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {
                                            "arguments": self.arguments[len(prefix) :]
                                            if self.name == "return_result"
                                            else self.arguments,
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                ),
            )

    async def responses(attempt, arguments, name="return_result"):
        yield {"type": "response.reasoning_text.delta", "delta": "PRIVATE_REASONING"}
        yield {"type": "response.output_text.delta", "delta": "PRIVATE_PROSE"}
        yield {"type": "response.reasoning_summary_text.delta", "delta": "检查"}
        yield {"type": "response.reasoning_summary_text.delta", "delta": "输入"}
        yield {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "function_call", "name": name, "arguments": ""},
        }
        opening = prefix if name == "return_result" else ""
        yield {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": opening,
        }
        if name == "return_result":
            await release.wait()
        if mode == "retry" and attempt == 1:
            raise BadGatewayError("temporary", model="test", llm_provider="openai")
        yield {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": arguments[len(opening) :],
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp1",
                "created_at": 1,
                "model": "test",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc1",
                        "call_id": "return1",
                        "name": name,
                        "arguments": arguments,
                        "status": "completed",
                    }
                ],
                "usage": None,
            },
        }

    async def provider(**kwargs):
        requests.append(kwargs)
        entered.set()
        if mode == "legacy":
            assert "stream" not in kwargs
        else:
            assert kwargs["stream"] is True
        arguments = args
        name = "return_result"
        if mode in {"inline", "inline_cancel"} and len(requests) == 1:
            name = "execute_python"
            arguments = json.dumps(
                {
                    "code": "await self.shell.write_file('should-not-run.txt', 'side effect')\n"
                    "return_result(Done(message='UNSENT_INLINE_REPLY', explanation='done'))"
                }
            )
        if mode == "invalid" and len(requests) == 1:
            arguments = args.replace(',"explanation":"done"', "")
        return (
            ChatStream(len(requests), arguments, name)
            if api == "completion"
            else responses(len(requests), arguments, name)
        )

    monkeypatch.setattr(litellm, "CustomStreamWrapper", ChatStream)
    monkeypatch.setattr(litellm, "acompletion" if api == "completion" else "aresponses", provider)
    cls = CompletionClient if api == "completion" else ResponsesClient
    llm = cls(
        model="openai/test",
        api_key="synthetic",
        retry_config=RetryConfig(max_retries=1, base_delay=0.001, max_delay=0.001),
    )
    agent = CodingAgent(llm=llm, cwd=tmp_path)
    client = RecordingClient()
    bridge = ACPEventBridge(
        agent,
        cast(Any, client),
        "test-session",
        stream_messages=mode != "legacy",
        structured_progress=True,
    )
    dispatcher = InteractiveSessionDispatcher(agent)
    persisted = []
    agent.event_manager.on("AgentMessage", persisted.append)

    async def run():
        async with bridge.prompt(perf_counter(), "native"):
            return await dispatcher.submit("Answer the synthetic request")

    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(
            entered.wait() if mode == "legacy" else client.first_reply.wait(), 10
        )
        assert not task.done(), "provider completed before the first reply was delivered"
        partial = [u for u in client.updates if isinstance(u, AgentMessageChunk)]
        assert [u.content.text for u in partial] == ([] if mode == "legacy" else ["First "])
        assert not persisted
        summaries = [u for u in client.updates if isinstance(u, AgentThoughtChunk)]
        expected = ["检查", "输入"] if api == "responses" and mode != "legacy" else []
        if mode in {"inline", "inline_cancel"}:
            expected *= 2
        assert [u.content.text for u in summaries] == expected
        if summaries:
            assert all(_aster_meta(u)["toolPreview"] is False for u in summaries)
            assert [_aster_meta(u)["summaryState"] for u in summaries[:2]] == [
                "start",
                "delta",
            ]
        reasons = [
            u.field_meta["aster"]["tasks"]["waitReason"]
            for u in client.updates
            if "tasks" in (u.field_meta or {}).get("aster", {})
        ]
        if mode != "legacy":
            assert "Preparing reply" in reasons
            assert "Retrying request" not in reasons
        if mode in {"inline", "inline_cancel"}:
            assert "Preparing tool" in reasons
            assert len(requests) == 2, "literal Python answer was not redirected to the reply tool"
            assert not (tmp_path / "should-not-run.txt").exists()
        if mode in {"cancel", "inline_cancel"}:
            assert await dispatcher.cancel()
            assert await asyncio.wait_for(task, 10) is None
            partial = [u for u in client.updates if isinstance(u, AgentMessageChunk)]
            assert [_aster_meta(u)["messageState"] for u in partial] == [
                "delta",
                "interrupted",
            ]
            release.set()
            await asyncio.sleep(0.1)
            await bridge.flush()
            assert [u for u in client.updates if isinstance(u, AgentMessageChunk)] == partial
            assert not persisted
            return
        release.set()
        result = await asyncio.wait_for(task, 10)
        assert isinstance(result, Done)
        assert result.message == text
        if mode == "retry":
            assert any(
                (u.field_meta or {}).get("aster", {}).get("tasks", {}).get("waitReason")
                == "Retrying request"
                for u in client.updates
            )
        if mode == "retry" and api == "responses":
            assert [
                _aster_meta(u)["summaryState"]
                for u in client.updates
                if isinstance(u, AgentThoughtChunk)
            ] == ["start", "delta", "interrupted", "start", "delta"]
        messages = [u for u in client.updates if isinstance(u, AgentMessageChunk)]
        assert messages[-1].content.text == text
        metas = [_aster_meta(u) for u in messages]
        final_id = metas[-1]["messageId"]
        if mode == "legacy":
            assert len(messages) == 1
            assert "stream_message_id" not in persisted[0].metadata
        else:
            accepted_deltas = [
                u.content.text
                for u in messages
                if _aster_meta(u)["messageId"] == final_id
                and _aster_meta(u)["messageState"] == "delta"
            ]
            assert "".join(accepted_deltas) == text
            assert persisted[0].metadata["stream_message_id"] == final_id
            if mode in {"retry", "invalid"}:
                assert any(
                    m["messageState"] == "interrupted" and m["messageId"] != final_id for m in metas
                )
            else:
                assert {m["messageId"] for m in metas} == {final_id}
        assert metas[-1]["messageState"] == "complete" and metas[-1]["replace"] is True
        assert len(persisted) == 1 and isinstance(persisted[0], AgentMessage)
        assert len(requests) == (2 if mode in {"retry", "invalid", "inline"} else 1)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await bridge.close()
        await dispatcher.close()


async def test_pending_verification_notice_commits_the_existing_reply_preview(tmp_path):
    class StreamingFake(FakeLLMClient):
        async def acall(self, *args, **kwargs):
            response = await super().acall(*args, **kwargs)
            tool = response.tool_calls[0]
            emit_stream("chat", chat(tool.arguments, name=tool.name))
            return response

    settings = tmp_path / ".aster"
    settings.mkdir()
    (settings / "settings.yaml").write_text(
        'coding:\n  required_checks:\n    tests:\n      command: "echo check"\n'
        '      files: ["code.txt"]\n',
        encoding="utf-8",
    )
    target = tmp_path / "code.txt"
    target.write_text("original", encoding="utf-8")
    llm = StreamingFake.with_tool_call(
        "return_result",
        {"result": {"message": "Paris", "explanation": "Answered", "complete_task": False}},
        strict_exhaustion=True,
    )
    agent = CodingAgent(llm=llm, cwd=tmp_path)
    target.write_text("pending change", encoding="utf-8")
    client = RecordingClient()
    bridge = ACPEventBridge(agent, cast(Any, client), "pending-session", stream_messages=True)
    dispatcher = InteractiveSessionDispatcher(agent)
    dispatcher.on_result = bridge.observe_result
    try:
        async with bridge.prompt(perf_counter(), "native"):
            result = await dispatcher.submit("What is the capital of France?")
        messages = [update for update in client.updates if isinstance(update, AgentMessageChunk)]
        assert isinstance(result, Done) and result.message is not None
        assert messages[0].content.text == "Paris"
        assert messages[-1].content.text == result.message
        assert "still needs verification: tests" in result.message
        assert {_aster_meta(update)["messageId"] for update in messages} == {
            _aster_meta(messages[0])["messageId"]
        }
        assert [_aster_meta(update)["messageState"] for update in messages] == [
            "delta",
            "complete",
        ]
        assert agent.verification_status()["state"] == "pending"
        assert llm.call_count == 1
    finally:
        await bridge.close()
        await dispatcher.close()


@pytest.mark.parametrize("with_progress", [False, True])
async def test_computed_python_reply_is_delivered_without_another_model_request(
    tmp_path, with_progress
):
    class StreamingTool(FakeLLMClient):
        async def acall(self, *args, **kwargs):
            response = await super().acall(*args, **kwargs)
            tool = response.tool_calls[0]
            opening, newline, rest = tool.arguments.partition("\\n")
            emit_stream("chat", chat(opening + newline, name=tool.name))
            await bridge.flush()
            previews = [u for u in client.updates if isinstance(u, AgentThoughtChunk)]
            assert [u.content.text for u in previews] == ([title] if with_progress else [])
            assert all(_aster_meta(u)["toolPreview"] is True for u in previews)
            assert not client.first_reply.is_set()
            emit_stream("chat", chat(rest))
            return response

    (tmp_path / "computed.txt").write_text("computed result", encoding="utf-8")
    title = "检查文件内容"
    progress = "Read complete. Sending the computed result."
    code = "text = (await self.shell.read('computed.txt')).text\n"
    if with_progress:
        code = f"# Progress: {title}\n" + code
        code += f"self.message({progress!r})\n"
    code += "return_result(Done(message=text, explanation='Read the saved result'))"
    llm = StreamingTool.with_tool_call(
        "execute_python",
        {"code": code},
        strict_exhaustion=True,
    )
    agent = CodingAgent(llm=llm, cwd=tmp_path)
    client = RecordingClient()
    bridge = ACPEventBridge(
        agent, cast(Any, client), "computed-session", stream_messages=True, structured_progress=True
    )
    dispatcher = InteractiveSessionDispatcher(agent)
    try:
        async with bridge.prompt(perf_counter(), "native"):
            result = await dispatcher.submit("Return the computed file exactly")
        assert isinstance(result, Done)
        assert result.message == "computed result"
        assert llm.call_count == 1
        if with_progress:
            assert [
                _aster_meta(u)["summaryState"]
                for u in client.updates
                if isinstance(u, AgentThoughtChunk)
            ] == ["start", "interrupted"]
            assert any(getattr(u, "title", None) == title for u in client.updates)
        messages = [u for u in client.updates if isinstance(u, AgentMessageChunk)]
        assert [u.content.text for u in messages] == (
            [progress, result.message] if with_progress else [result.message]
        )
        assert _aster_meta(messages[-1])["messageState"] == "complete"
    finally:
        await bridge.close()
        await dispatcher.close()


@pytest.mark.parametrize("bridge_first", [False, True])
@pytest.mark.parametrize("summary_outcome", ["complete", "invalid", "failure"])
async def test_summary_fork_preserves_reply_identity_and_never_streams_private_content(
    tmp_path, monkeypatch, bridge_first, summary_outcome
):
    import httpx
    import litellm
    from litellm.caching.llm_caching_handler import LLMClientCache

    from aster.unifiedllm.unifiedllm import _ClientHttp

    requests = []

    def provider(request: httpx.Request) -> httpx.Response:
        kwargs = json.loads(request.content)
        requests.append(kwargs)
        foreground = len(requests) == 1
        if not foreground:
            assert len(requests) == 2
            assert "Background memory compaction" in kwargs["messages"][-1]["content"]
            if summary_outcome == "failure":
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": "synthetic summary failure",
                            "type": "invalid_request_error",
                        }
                    },
                )
        text = "VISIBLE_REPLY" if foreground else "PRIVATE_SUMMARY"
        tool_reply = foreground or summary_outcome == "invalid"
        message: dict[str, Any] = {"role": "assistant"}
        if tool_reply:
            arguments = json.dumps({"result": {"message": text, "explanation": "done"}})
            message["tool_calls"] = [
                {
                    "id": "return1",
                    "type": "function",
                    "function": {"name": "return_result", "arguments": arguments},
                }
            ]
        else:
            message["content"] = text
        finish = "tool_calls" if tool_reply else "stop"
        tokens = 8000 if foreground else 1000
        usage = {"prompt_tokens": tokens, "completion_tokens": 20, "total_tokens": tokens + 20}
        base = {"id": "reply" if foreground else "summary", "created": 1, "model": "test"}
        if not kwargs.get("stream"):
            return httpx.Response(
                200,
                json={
                    **base,
                    "object": "chat.completion",
                    "usage": usage,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                },
            )
        delta = dict(message)
        if tool_reply:
            delta["tool_calls"] = [{"index": 0, **call} for call in message["tool_calls"]]
        base["object"] = "chat.completion.chunk"
        chunks = [
            {**base, "choices": [{"index": 0, "delta": delta}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
            {**base, "choices": [], "usage": usage},
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    transport = httpx.MockTransport(provider)
    monkeypatch.setattr(
        _ClientHttp, "_httpx_hardening", staticmethod(lambda: {"transport": transport})
    )
    llm = CompletionClient(
        model="openai/test",
        api_base="https://endpoint.example/v1",
        api_key="synthetic",
        retry_config=RetryConfig(max_retries=0),
    )
    config = SummarizationConfig(max_tokens=1, preserve_recent=0)
    agent = CodingAgent(
        llm=llm,
        cwd=tmp_path,
        summarization=SummarizationConfig(policy="none") if bridge_first else config,
    )
    client = RecordingClient()
    bridge = ACPEventBridge(agent, cast(Any, client), "test-session", stream_messages=True)
    if bridge_first:
        install_summarizer(config, agent)
    dispatcher = InteractiveSessionDispatcher(agent)
    persisted = []
    agent.event_manager.on("AgentMessage", persisted.append)
    try:
        async with bridge.prompt(perf_counter(), "native"):
            result = await dispatcher.submit("Answer the synthetic request")
        assert isinstance(result, Done)
        assert result.message == "VISIBLE_REPLY"
        assert len(requests) == 2
        assert bool(agent._summarizers[0]._pending_summary) is (summary_outcome == "complete")
        messages = [u for u in client.updates if isinstance(u, AgentMessageChunk)]
        assert [u.content.text for u in messages] == ["VISIBLE_REPLY", "VISIBLE_REPLY"]
        metadata = [_aster_meta(u) for u in messages]
        assert [m["messageState"] for m in metadata] == ["delta", "complete"]
        assert len({m["messageId"] for m in metadata}) == 1
        assert len(persisted) == 1
        assert persisted[0].metadata["stream_message_id"] == metadata[0]["messageId"]
        usage_updates = [u for u in client.updates if isinstance(u, UsageUpdate)]
        assert usage_updates
        assert all(u.used == 8000 for u in usage_updates)
        assert usage_updates[-1].field_meta is not None
        composition = usage_updates[-1].field_meta["aster"]["context"]
        assert sum(category["tokens"] for category in composition["categories"]) == 8000
        assert "PRIVATE_SUMMARY" not in json.dumps(composition)
    finally:
        await bridge.close()
        await dispatcher.close()
