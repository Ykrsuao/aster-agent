# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OTLP span loading and session tree parsing for trace_explorer."""

from __future__ import annotations

import json
import re
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from aster.trace_explorer._models import (
    AgentSession,
    ExecutionTurn,
    LLMMessage,
    LLMTurn,
    ToolCall,
    ToolDefinition,
    _short_id,
)

# =============================================================================
# Module Configuration
# =============================================================================

_quiet_mode: ContextVar[bool] = ContextVar("_quiet_mode", default=False)
_root_generation_index: ContextVar[int | None] = ContextVar("_root_generation_index", default=None)
_cli_mode: ContextVar[bool] = ContextVar("_cli_mode", default=False)


def set_quiet_mode(quiet: bool) -> None:
    """Enable or disable warning suppression.

    When quiet mode is enabled, parser warnings and other non-critical
    messages are suppressed. Errors are still reported.

    Args:
        quiet: True to suppress warnings, False to show them.
    """
    _quiet_mode.set(quiet)


def set_root_generation_index(index: int | None) -> None:
    """Set which root generation to use when multiple exist.

    Args:
        index: 0-based index into the sorted root generation IDs, or None for default (first).
    """
    _root_generation_index.set(index)


def get_root_generation_index() -> int | None:
    """Return the current root generation selection index."""
    return _root_generation_index.get()


def get_quiet_mode() -> bool:
    """Return the current quiet mode setting."""
    return _quiet_mode.get()


# =============================================================================
# Helper Functions
# =============================================================================


_PYTHON_TOOL_NAMES = ("execute_python", "python_cell")


def _is_python_tool(name: str) -> bool:
    """Return whether *name* denotes a model-facing Python cell tool."""
    return name in _PYTHON_TOOL_NAMES


def _extract_prefill_inputs(content: str) -> str | None:
    """Extract clean input arguments from prefill XML format.

    Prefill format looks like:
        <python_cell expr="self.events[3].content" tool_call_id="prefill_xxx">
        Execution successful.
        Stdout:
        Call: async def method(self, arg1: str, arg2: list) -> Result

        arg1 (str):
        'value1'

        arg2 (list):
        [1, 2, 3]

        Return type: Result { ... }
        </python_cell>

    Returns the clean arguments section or None if not prefill format.
    """
    try:
        tool_tag = next(
            (name for name in _PYTHON_TOOL_NAMES if re.search(rf"<{name}(?=[\s>])", content)),
            None,
        )
        if tool_tag is None or "Stdout:" not in content:
            return None

        # Try regex extraction first (more robust to format variations)
        match = re.search(
            rf"Stdout:\s*\n(.*?)(?:</{tool_tag}>|\Z)",
            content,
            re.DOTALL,
        )
        if not match:
            # Fallback to string-based extraction
            stdout_start = content.find("Stdout:")
            if stdout_start == -1:
                return None
            stdout_content = content[stdout_start + len("Stdout:") :].strip()
            closing_tag = f"</{tool_tag}>"
            if closing_tag in stdout_content:
                stdout_content = stdout_content[: stdout_content.find(closing_tag)].strip()
        else:
            stdout_content = match.group(1).strip()

        # Skip the "Call:" line and get to arguments
        lines = stdout_content.split("\n")
        result_lines = []
        skip_call_line = True

        for line in lines:
            if skip_call_line and line.strip().startswith("Call:"):
                skip_call_line = False
                continue
            if skip_call_line:
                continue
            # Stop at "Return type:" line
            if line.strip().startswith("Return type:"):
                break
            result_lines.append(line)

        # Clean up leading/trailing empty lines
        result = "\n".join(result_lines).strip()
        return result if result else None
    except Exception:
        # Don't fail on malformed input - just return None
        return None


# ---------------------------------------------------------------------------
# OpenInference-first attribute reads
#
# Spans now carry OpenInference-standard I/O attrs (``input.value`` /
# ``output.value``) as the canonical representation, with the legacy
# aster-native attrs (``agent.result``, ``code``, ``tool.arguments``,
# ``generation.result``, ``agent.args``/``kwargs``, ``result``, …) kept for a
# deprecation window. These helpers prefer the OI name and fall back to the
# native name(s), so the explorer renders BOTH new OI-only traces and old
# native-only traces.
# ---------------------------------------------------------------------------


def _io_value(attrs: dict[str, Any], oi_key: str, *native_keys: str) -> Any:
    """Return ``attrs[oi_key]`` if present, else the first present native key.

    Uses ``is not None`` (not truthiness) so a deliberately-empty value such as
    ``output.value == ""`` is preserved rather than skipped.
    """
    v = attrs.get(oi_key)
    if v is not None:
        return v
    for k in native_keys:
        v = attrs.get(k)
        if v is not None:
            return v
    return None


def _io_json_field(
    attrs: dict[str, Any], oi_key: str, field_name: str, *native_keys: str, default: Any = None
) -> Any:
    """Prefer ``json.loads(attrs[oi_key])[field_name]``, else first native key.

    The OI I/O value for tool/method/agent/code spans is a JSON object — e.g.
    agent/method inputs are ``{"args": [...], "kwargs": {...}}`` and code-exec
    input is ``{"code": "..."}``. This extracts one field from that object,
    falling back to the legacy flat native attr(s) for old traces.
    """
    raw = attrs.get(oi_key)
    if raw is not None:
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(parsed, dict) and field_name in parsed:
                return parsed[field_name]
        except json.JSONDecodeError, TypeError:
            pass
    for k in native_keys:
        v = attrs.get(k)
        if v is not None:
            return v
    return default


def _extract_any_value(value_obj: dict[str, Any]) -> Any:
    """Extract a scalar from an OTLP AnyValue dict."""
    if "stringValue" in value_obj:
        return value_obj["stringValue"]
    if "intValue" in value_obj:
        return int(value_obj["intValue"])
    if "doubleValue" in value_obj:
        return float(value_obj["doubleValue"])
    if "boolValue" in value_obj:
        return value_obj["boolValue"]
    if "bytesValue" in value_obj:
        return value_obj["bytesValue"]
    if "arrayValue" in value_obj:
        return [_extract_any_value(v) for v in value_obj["arrayValue"].get("values", [])]
    if "kvlistValue" in value_obj:
        return {
            kv["key"]: _extract_any_value(kv.get("value", {}))
            for kv in value_obj["kvlistValue"].get("values", [])
        }
    return None


def _otlp_attrs_to_dict(attrs: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert OTLP attribute array [{key, value}] to a flat dict."""
    result: dict[str, Any] = {}
    for attr in attrs:
        key = attr.get("key", "")
        value_obj = attr.get("value", {})
        if "stringValue" in value_obj:
            result[key] = value_obj["stringValue"]
        elif "intValue" in value_obj:
            result[key] = int(value_obj["intValue"])
        elif "doubleValue" in value_obj:
            result[key] = float(value_obj["doubleValue"])
        elif "boolValue" in value_obj:
            result[key] = value_obj["boolValue"]
        elif "arrayValue" in value_obj:
            result[key] = [_extract_any_value(v) for v in value_obj["arrayValue"].get("values", [])]
        elif "kvlistValue" in value_obj:
            result[key] = {
                kv["key"]: _extract_any_value(kv.get("value", {}))
                for kv in value_obj["kvlistValue"].get("values", [])
            }
        elif "bytesValue" in value_obj:
            result[key] = value_obj["bytesValue"]
    return result


def _normalize_otlp_span(span: dict[str, Any]) -> dict[str, Any]:
    """Normalize OTLP spans and preserve already flattened historical records."""
    if "span_id" in span:
        start = int(span.get("start_time") or 0)
        end = int(span.get("end_time") or 0)
        duration = span.get("duration_ns")
        if duration is None:
            duration = end - start if start and end else 0
        return {
            "trace_id": "",
            "parent_span_id": None,
            "name": "",
            "kind": None,
            "events": [],
            "status": {"status_code": "OK"},
            "resource": {},
            **span,
            "attributes": span.get("attributes") or {},
            "start_time": start,
            "end_time": end,
            "duration_ns": int(duration),
        }

    status = span.get("status", {})
    code = status.get("code", 0)
    # Map OTLP status: 0 (UNSET) and 1 (OK) both map to "OK" for compat
    status_map = {0: "OK", 1: "OK", 2: "ERROR"}

    start_ns = int(span.get("startTimeUnixNano", 0))
    end_ns = int(span.get("endTimeUnixNano", 0))

    resource = span.get("_resource", {})
    if isinstance(resource.get("attributes"), list):
        resource = {"attributes": _otlp_attrs_to_dict(resource["attributes"])}

    return {
        "span_id": span.get("spanId", ""),
        "trace_id": span.get("traceId", ""),
        "parent_span_id": span.get("parentSpanId"),
        "name": span.get("name", ""),
        "kind": span.get("kind"),
        "start_time": start_ns,
        "end_time": end_ns,
        "duration_ns": end_ns - start_ns if end_ns and start_ns else 0,
        "attributes": _otlp_attrs_to_dict(span.get("attributes", [])),
        "events": span.get("events", []),
        "status": {
            "status_code": status_map.get(code, "OK"),
            "description": status.get("message"),
        },
        "resource": resource,
    }


def _load_spans(trace_path: str | Path) -> list[dict[str, Any]]:
    """Load all spans from a .jsonl or portable .aster.jsonl journal file.

    Handles three formats:
    - OTLP TracesData envelope: ``{"resourceSpans": [...]}`` (one per line)
    - Portable ASTER message journal: ``{"asterJournal": {...}}`` interleaved
      with stripped OTLP ``{"resourceSpans": [...]}`` lines (reconstructed in memory)
    - Flat span objects: ``{"span_id": ..., "name": ..., ...}`` (one per line)

    Parse errors are logged to stderr but don't stop loading.
    """
    raw_otlp_spans: list[dict[str, Any]] = []
    flat_spans: list[dict[str, Any]] = []
    journal_blocks: dict[str, str] = {}
    journal_calls: dict[str, dict[str, Any]] = {}
    parse_errors = 0

    with open(trace_path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    continue
                if "asterJournal" in raw:
                    envelope = raw["asterJournal"]
                    if isinstance(envelope, dict):
                        rec_type = envelope.get("type")
                        if rec_type == "blocks":
                            for blk in envelope.get("blocks") or []:
                                if isinstance(blk, dict) and "hash" in blk and "content" in blk:
                                    journal_blocks[blk["hash"]] = blk["content"]
                        elif rec_type == "call":
                            call = envelope.get("call")
                            if isinstance(call, dict) and call.get("span_id"):
                                journal_calls[call["span_id"]] = call
                elif "resourceSpans" in raw:
                    # OTLP TracesData envelope — unwrap to individual spans
                    for rs in raw.get("resourceSpans", []):
                        resource = rs.get("resource", {})
                        for ss in rs.get("scopeSpans", []):
                            for span in ss.get("spans", []):
                                span["_resource"] = resource
                                raw_otlp_spans.append(span)
                elif "span_id" in raw or "spanId" in raw:
                    flat_spans.append(_normalize_otlp_span(raw))
            except json.JSONDecodeError as e:
                parse_errors += 1
                if not _quiet_mode.get() and parse_errors <= 3:  # Limit noise
                    print(f"Warning: Parse error at line {line_num}: {e}", file=sys.stderr)

    if not _quiet_mode.get() and parse_errors > 3:
        print(f"Warning: {parse_errors} total JSON parse errors in trace file", file=sys.stderr)

    if journal_calls and raw_otlp_spans:
        from aster.viewer.otlp_store import _augment_span_attrs

        for span in raw_otlp_spans:
            call = journal_calls.get(span.get("spanId", ""))
            if call is not None:
                span["attributes"] = _augment_span_attrs(
                    span.get("attributes", []), call, journal_blocks
                )

    spans = [_normalize_otlp_span(span) for span in raw_otlp_spans]
    spans.extend(flat_spans)
    return spans


def _build_span_index(spans: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build an index of spans by span_id.

    Note: If duplicate span_ids exist, later spans overwrite earlier ones.
    A warning is emitted for duplicates.
    """
    index: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for span in spans:
        span_id = span.get("span_id")
        if not span_id:
            continue
        if span_id in index:
            duplicates += 1
        index[span_id] = span

    if duplicates > 0 and not _quiet_mode.get():
        import warnings

        warnings.warn(f"Found {duplicates} duplicate span_id(s) in trace", stacklevel=2)

    return index


def _extract_messages(attrs: dict[str, Any]) -> list[LLMMessage]:
    """Extract ALL input messages from span attributes.

    The attributes contain flattened message data like:
        llm.input_messages.0.message.role = "system"
        llm.input_messages.0.message.content = "..."
        llm.input_messages.2.message.tool_calls.0.tool_call.function.name = "..."

    Handles non-contiguous indices (e.g., starting from index 4).
    """
    # Find all message indices present in attributes
    indices = set()
    for key in attrs:
        if key.startswith("llm.input_messages.") and ".message.role" in key:
            # Extract the index from the key
            try:
                idx_str = key.split(".")[2]
                indices.add(int(idx_str))
            except IndexError, ValueError:
                continue

    if not indices:
        return []

    # Extract messages in order
    messages = []
    for i in sorted(indices):
        role_key = f"llm.input_messages.{i}.message.role"
        content_key = f"llm.input_messages.{i}.message.content"
        tool_call_id_key = f"llm.input_messages.{i}.message.tool_call_id"

        role = attrs.get(role_key, "unknown")
        content = attrs.get(content_key) or ""
        tool_call_id = attrs.get(tool_call_id_key) or ""

        # Extract tool_calls for assistant messages
        tool_calls = []
        if role == "assistant":
            # Find tool call indices for this message
            tc_prefix = f"llm.input_messages.{i}.message.tool_calls."
            tc_indices = set()
            for key in attrs:
                if key.startswith(tc_prefix) and ".tool_call.function.name" in key:
                    try:
                        tc_idx = int(key.split(".")[5])
                        tc_indices.add(tc_idx)
                    except IndexError, ValueError:
                        continue

            for tc_idx in sorted(tc_indices):
                name_key = f"{tc_prefix}{tc_idx}.tool_call.function.name"
                args_key = f"{tc_prefix}{tc_idx}.tool_call.function.arguments"
                id_key = f"{tc_prefix}{tc_idx}.tool_call.id"

                tc_name = attrs.get(name_key, "")
                tc_args = attrs.get(args_key, "")
                tc_id = attrs.get(id_key, "")

                if tc_name:
                    tool_calls.append(
                        ToolCall(
                            function_name=tc_name,
                            arguments=tc_args,
                            tool_call_id=tc_id,
                        )
                    )

        messages.append(
            LLMMessage(
                role=role,
                content=content,
                tool_calls=tool_calls,
                tool_call_id=tool_call_id,
            )
        )

    return messages


def _extract_tool_calls(attrs: dict[str, Any]) -> list[ToolCall]:
    """Extract tool calls from LLM output messages.

    The attributes contain flattened tool call data like:
        llm.output_messages.0.message.tool_calls.0.tool_call.function.name = "execute_python"
        llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments = "{...}"
        llm.output_messages.0.message.tool_calls.0.tool_call.id = "call_xxx"

    Note: Iterates through all output messages (0, 1, 2...) not just the first one.
    """
    tool_calls = []

    # Iterate through output messages (most traces have only message 0, but handle multiple)
    msg_idx = 0
    max_empty_messages = 2  # Stop after 2 consecutive empty messages
    empty_count = 0

    while empty_count < max_empty_messages:
        found_in_message = False
        tc_idx = 0

        while True:
            name_key = (
                f"llm.output_messages.{msg_idx}.message.tool_calls.{tc_idx}.tool_call.function.name"
            )
            args_key = f"llm.output_messages.{msg_idx}.message.tool_calls.{tc_idx}.tool_call.function.arguments"
            id_key = f"llm.output_messages.{msg_idx}.message.tool_calls.{tc_idx}.tool_call.id"

            if name_key not in attrs:
                break

            found_in_message = True
            tool_calls.append(
                ToolCall(
                    function_name=attrs.get(name_key, "unknown"),
                    arguments=attrs.get(args_key, "{}"),
                    tool_call_id=attrs.get(id_key, ""),
                )
            )
            tc_idx += 1

        if found_in_message:
            empty_count = 0
        else:
            empty_count += 1

        msg_idx += 1

    return tool_calls


def _extract_response(attrs: dict[str, Any]) -> str:
    """Extract the LLM response from span attributes."""
    # Try the first output message content
    content = attrs.get("llm.output_messages.0.message.content", "")
    if content:
        return content
    # Fallback to output.value if available
    return attrs.get("output.value", "")


def _extract_reasoning_content(attrs: dict[str, Any]) -> str:
    """Extract model reasoning from span attributes."""
    reasoning_parts: list[str] = []

    def add(value: Any) -> None:
        if value is None:
            return
        if not isinstance(value, str):
            value = str(value)
        value = value.strip()
        if value and value not in reasoning_parts:
            reasoning_parts.append(value)

    add(attrs.get("llm.reasoning_content"))

    msg_idx = 0
    max_empty_messages = 2
    empty_count = 0
    while empty_count < max_empty_messages:
        found = False
        for suffix in (
            "message.reasoning_content",
            "message.additional_kwargs.reasoning_content",
            "message.provider_specific_fields.reasoning_content",
        ):
            key = f"llm.output_messages.{msg_idx}.{suffix}"
            if key in attrs:
                found = True
                add(attrs.get(key))
        if f"llm.output_messages.{msg_idx}.message.content" in attrs:
            found = True
        empty_count = 0 if found else empty_count + 1
        msg_idx += 1

    output_value = attrs.get("output.value")
    if isinstance(output_value, str) and "reasoning_content" in output_value:
        try:
            parsed = json.loads(output_value)
        except json.JSONDecodeError, TypeError:
            parsed = None
        if isinstance(parsed, dict):
            add(parsed.get("reasoning_content"))
            choices = parsed.get("choices")
            if isinstance(choices, list):
                for choice in choices:
                    if isinstance(choice, dict):
                        message = choice.get("message")
                        if isinstance(message, dict):
                            add(message.get("reasoning_content"))

    return "\n".join(reasoning_parts)


def _extract_token_counts(attrs: dict[str, Any]) -> dict[str, int] | None:
    """Extract reported counts; absent dimensions remain unknown, not zero."""
    counts = {
        name: value
        for name in ("prompt", "completion", "total")
        if type(value := attrs.get(f"llm.token_count.{name}")) is int and value >= 0
    }
    return counts or None


def _extract_invocation_parameters(attrs: dict[str, Any]) -> dict[str, Any]:
    """Extract invocation parameters (temperature, etc.) from span attributes."""
    params_str = attrs.get("llm.invocation_parameters", "")
    if params_str:
        try:
            return json.loads(params_str)
        except json.JSONDecodeError, TypeError:
            pass
    return {}


def _extract_tools(attrs: dict[str, Any]) -> list[ToolDefinition]:
    """Extract tool definitions from span attributes.

    The attributes contain flattened tool data like:
        llm.tools.0.tool.json_schema = '{"type": "function", "function": {...}}'
    """
    tools = []
    idx = 0

    while True:
        schema_key = f"llm.tools.{idx}.tool.json_schema"
        if schema_key not in attrs:
            break

        schema_str = attrs.get(schema_key, "")
        if schema_str:
            try:
                schema = json.loads(schema_str)
                # OpenAI format: {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}
                if schema.get("type") == "function" and "function" in schema:
                    func = schema["function"]
                    tools.append(
                        ToolDefinition(
                            name=func.get("name", ""),
                            description=func.get("description", ""),
                            parameters=func.get("parameters", {}),
                        )
                    )
            except json.JSONDecodeError, TypeError:
                pass

        idx += 1

    return tools


def _parse_execution_result(result_str: str) -> tuple[str, Any, str | None]:
    """Parse a JSON-encoded ExecutionResult.

    Returns:
        Tuple of (stdout, returned_value, error_message)
    """
    if not result_str:
        return "", None, None

    try:
        result = json.loads(result_str)
        stdout = result.get("stdout", "")
        returned = result.get("returned_value")
        error = result.get("error")
        return stdout, returned, error
    except json.JSONDecodeError:
        return result_str, None, None


def _get_all_sessions(sessions: list[AgentSession]) -> list[AgentSession]:
    """Flatten session tree into a list."""
    all_sessions = []
    for session in sessions:
        all_sessions.append(session)
        all_sessions.extend(_get_all_sessions(session.children))
    return all_sessions


def _parse_trace_from_spans(spans: list[dict[str, Any]]) -> list[AgentSession]:
    """Parse loaded spans into structured AgentSession objects.

    Builds a complete tree from AGENT spans with:
    - Parent-child relationships via parent_span_id
    - Depth calculated from tree structure
    - Content (turns) populated from associated generation/acompletion/execution spans

    Returns a list of root-level sessions (those with no parent AGENT span).
    """
    if not spans:
        return []

    span_index = _build_span_index(spans)

    # Step 1: Find all AGENT spans and build the tree structure.
    # Generation spans (kind=CHAIN, span name "generation") represent internal runs
    # within a session, not top-level sessions. They are excluded here both by the
    # kind check and by carrying a "generation.id" attribute (AGENT spans don't).
    agent_spans = [
        s
        for s in spans
        if s.get("attributes", {}).get("openinference.span.kind") == "AGENT"
        and not s.get("attributes", {}).get("generation.id")
    ]

    if not agent_spans:
        # Fallback to generation-based parsing if no AGENT spans
        return _parse_trace_from_generation_spans(spans, span_index)

    # Build session objects from AGENT spans
    sessions_by_span_id: dict[str, AgentSession] = {}

    for agent_span in agent_spans:
        span_id = agent_span.get("span_id", agent_span.get("context", {}).get("span_id", ""))
        if not span_id:
            continue

        attrs = agent_span.get("attributes", {})

        # Get agent name - prefer attributes.agent.name over parsing span name
        # This handles cases where span name is "plan.method" but actual agent is different
        agent_name = attrs.get("agent.name")
        method_name = attrs.get("agent.method")

        # Fall back to parsing from span name if attributes missing
        if not agent_name or not method_name:
            name = agent_span.get("name", "Unknown.unknown")
            if "." in name:
                parsed_agent, parsed_method = name.rsplit(".", 1)
                agent_name = agent_name or parsed_agent
                method_name = method_name or parsed_method
            else:
                agent_name = agent_name or name
                method_name = method_name or "unknown"

        parent_span_id = agent_span.get("parent_span_id")
        status = "OK"
        if agent_span.get("status", {}).get("status_code") == "ERROR":
            status = "ERROR"

        # Extract args, kwargs, and result from span attributes (OI-first, native
        # fallback). New traces carry input as ``input.value`` =
        # ``{"args": [...], "kwargs": {...}}`` and output as ``output.value``; old
        # traces carry ``agent.args``/``agent.kwargs``/``agent.result``.
        # These may be stored as JSON strings, so parse them downstream.
        # NOTE: the OI branch returns a pre-parsed list/dict (from input.value JSON)
        # while the native branch returns a JSON string — both are handled by the
        # ``isinstance(..., str)`` guard in the parsing block below. Keep that guard.
        span_args_raw = _io_json_field(attrs, "input.value", "args", "agent.args", default="[]")
        span_kwargs_raw = _io_json_field(
            attrs, "input.value", "kwargs", "agent.kwargs", default="{}"
        )
        span_result_raw = _io_value(attrs, "output.value", "agent.result")

        try:
            span_args = (
                json.loads(span_args_raw) if isinstance(span_args_raw, str) else span_args_raw
            )
        except json.JSONDecodeError, TypeError:
            span_args = []

        try:
            span_kwargs = (
                json.loads(span_kwargs_raw) if isinstance(span_kwargs_raw, str) else span_kwargs_raw
            )
        except json.JSONDecodeError, TypeError:
            span_kwargs = {}

        # Result might be JSON or plain string
        span_result = span_result_raw
        if isinstance(span_result_raw, str):
            try:
                span_result = json.loads(span_result_raw)
            except json.JSONDecodeError, TypeError:
                span_result = span_result_raw

        session = AgentSession(
            session_id=_short_id(span_id),
            agent_name=agent_name,
            method_name=method_name,
            parent_session_id=None,  # Will be set later
            depth=0,  # Will be calculated later
            start_time=agent_span.get("start_time", 0),
            end_time=agent_span.get("end_time", 0),
            result=span_result,
            status=status,
            span_id=span_id,
            method_signature=attrs.get("agent.method_signature", ""),
            docstring=attrs.get("agent.docstring", ""),
            file_path=attrs.get("agent.file_path", ""),
            args=span_args if isinstance(span_args, list) else [],
            kwargs=span_kwargs if isinstance(span_kwargs, dict) else {},
            error_message=attrs.get("error.message"),
            strategy=attrs.get("agent.strategy.name"),
            call_id=attrs.get("agent.call_id", ""),
        )
        sessions_by_span_id[span_id] = session

    # Step 2: Build parent-child relationships and calculate depth
    root_sessions: list[AgentSession] = []

    for span_id, session in sessions_by_span_id.items():
        agent_span = span_index.get(span_id)
        if not agent_span:
            continue

        parent_span_id = agent_span.get("parent_span_id")

        # Find parent AGENT span (may be indirect through LLM/TOOL spans)
        # Use visited set to prevent infinite loops from malformed span hierarchies
        parent_session = None
        current_parent_id = parent_span_id
        visited: set[str] = set()
        while current_parent_id and current_parent_id not in visited:
            visited.add(current_parent_id)
            if current_parent_id in sessions_by_span_id:
                parent_session = sessions_by_span_id[current_parent_id]
                break
            parent_span = span_index.get(current_parent_id)
            if not parent_span:
                break
            current_parent_id = parent_span.get("parent_span_id")

        if parent_session:
            session.parent_session_id = parent_session.session_id
            parent_session.children.append(session)
        else:
            root_sessions.append(session)

    # Step 3: Calculate depth via BFS from roots
    def set_depths(sessions: list[AgentSession], depth: int) -> None:
        for session in sessions:
            session.depth = depth
            set_depths(session.children, depth + 1)

    set_depths(root_sessions, 0)

    # Step 4: Populate turns for each session from associated spans
    # Must populate ALL sessions, not just roots - child sessions have their own turns
    children_by_parent: dict[str, list[str]] = {}
    for s in spans:
        pid = s.get("parent_span_id")
        sid = s.get("span_id", "")
        if pid and sid:
            children_by_parent.setdefault(pid, []).append(sid)

    all_sessions = _get_all_sessions(root_sessions)
    for session in all_sessions:
        _populate_session_turns(session, spans, span_index, children_by_parent=children_by_parent)

    # Sort by start_time
    root_sessions.sort(key=lambda s: s.start_time)
    return root_sessions


def _parse_trace_from_generation_spans(
    spans: list[dict[str, Any]], span_index: dict[str, dict]
) -> list[AgentSession]:
    """Fallback parser using generation spans when no AGENT spans exist."""
    # Group generation spans by their generation.id (first 6 chars)
    gen_id_to_spans: dict[str, list[dict]] = {}

    for span in spans:
        if span["name"] == "generation":
            attrs = span.get("attributes", {})
            gen_id = attrs.get("generation.id", "")
            parent_gen_id = attrs.get("generation.parent_id")

            # Only consider root generation spans (no parent generation)
            if not parent_gen_id:
                key = _short_id(gen_id)
                if key not in gen_id_to_spans:
                    gen_id_to_spans[key] = []
                gen_id_to_spans[key].append(span)

    if not gen_id_to_spans:
        return []

    sessions: list[AgentSession] = []

    for gen_key, gen_spans in gen_id_to_spans.items():
        first_span = gen_spans[0]
        attrs = first_span.get("attributes", {})
        agent_name = attrs.get("agent.name", "Unknown")
        method_name = attrs.get("agent.method", "Unknown")

        all_gen_spans = [
            s
            for s in spans
            if s["name"] == "generation"
            and _short_id(s.get("attributes", {}).get("generation.id", "")) == gen_key
        ]
        start_time = min(s.get("start_time", 0) for s in all_gen_spans)
        end_time = max(s.get("end_time", 0) for s in all_gen_spans)

        final_span = max(all_gen_spans, key=lambda s: s.get("end_time", 0))
        status = "ERROR" if final_span.get("status", {}).get("status_code") == "ERROR" else "OK"

        session = AgentSession(
            session_id=gen_key,
            agent_name=agent_name,
            method_name=method_name,
            parent_session_id=None,
            depth=0,
            start_time=start_time,
            end_time=end_time,
            result=_io_value(final_span.get("attributes", {}), "output.value", "generation.result"),
            status=status,
            span_id=first_span.get("span_id", ""),  # Capture span_id for correlation
        )

        _populate_session_turns_from_generation(session, gen_key, spans, span_index)
        sessions.append(session)

    sessions.sort(key=lambda s: s.start_time)
    return sessions


def _populate_session_turns(
    session: AgentSession,
    spans: list[dict[str, Any]],
    span_index: dict[str, dict],
    *,
    children_by_parent: dict[str, list[str]] | None = None,
) -> None:
    """Populate turns for a session from associated spans."""
    # Find generation spans that are descendants of this session's span
    session_span_id = session.span_id

    # Primary match: generation spans that stamp agent.call_id matching this session
    # This handles sub-agents whose generation spans are parented to a caller's span
    # rather than to the sub-agent's own AGENT span (cross-session parent links).
    gen_spans = []
    if session.call_id:
        gen_spans = [
            s
            for s in spans
            if s["name"] == "generation"
            and s.get("attributes", {}).get("agent.call_id") == session.call_id
            and s.get("attributes", {}).get("agent.name") == session.agent_name
            and s.get("attributes", {}).get("agent.method") == session.method_name
        ]

    # Fallback: find generation spans that are descendants of this session's span
    if not gen_spans:
        if children_by_parent is None:
            children_by_parent = {}
            for s in spans:
                pid = s.get("parent_span_id")
                sid = s.get("span_id", "")
                if pid and sid:
                    children_by_parent.setdefault(pid, []).append(sid)
        descendant_ids: set[str] = set()
        to_check = [session_span_id]
        while to_check:
            current_id = to_check.pop()
            for child_id in children_by_parent.get(current_id, ()):
                if child_id not in descendant_ids:
                    descendant_ids.add(child_id)
                    to_check.append(child_id)
        gen_spans = [
            s
            for s in spans
            if s["name"] == "generation"
            and s.get("span_id", "") in descendant_ids
            and s.get("attributes", {}).get("agent.name") == session.agent_name
            and s.get("attributes", {}).get("agent.method") == session.method_name
        ]
    # Final fallback: if no descendants found via parent links, try time-range matching
    # Note: This fallback is less reliable if sessions have overlapping time ranges
    used_time_fallback = False
    if not gen_spans:
        gen_spans = [
            s
            for s in spans
            if s["name"] == "generation"
            and s.get("attributes", {}).get("agent.name") == session.agent_name
            and s.get("attributes", {}).get("agent.method") == session.method_name
            and session.start_time <= s.get("start_time", 0) <= session.end_time
        ]
        if gen_spans:
            used_time_fallback = True

    if not gen_spans:
        return

    # Get the root generation ID (no parent_id) from THIS session's generations
    root_gen_ids = set()
    for gs in gen_spans:
        attrs = gs.get("attributes", {})
        if not attrs.get("generation.parent_id"):
            root_gen_ids.add(_short_id(attrs.get("generation.id", "")))

    if not root_gen_ids:
        return

    # Choose root generation for this session
    # Note: Multiple roots might indicate concurrent executions or parsing ambiguity
    sorted_root_ids = sorted(root_gen_ids)
    selected_index = 0
    _rgi = _root_generation_index.get()
    if _rgi is not None:
        if 0 <= _rgi < len(sorted_root_ids):
            selected_index = _rgi
        elif not _quiet_mode.get():
            import warnings

            warnings.warn(
                f"Session {session.session_id}: Requested root generation index "
                f"{_rgi} out of range (0..{len(sorted_root_ids) - 1}); "
                f"using 0",
                stacklevel=2,
            )

    gen_key = sorted_root_ids[selected_index]
    if not _quiet_mode.get() and (len(root_gen_ids) > 1 or used_time_fallback):
        import warnings

        if used_time_fallback:
            warnings.warn(
                f"Session {session.session_id}: Used time-range fallback to find "
                f"{len(gen_spans)} generation spans (may be inaccurate)",
                stacklevel=2,
            )
        if len(root_gen_ids) > 1:
            warnings.warn(
                f"Session {session.session_id}: Found {len(root_gen_ids)} root generations, using first",
                stacklevel=2,
            )
    _populate_session_turns_from_generation(session, gen_key, spans, span_index)


def _populate_session_turns_from_generation(
    session: AgentSession,
    gen_key: str,
    spans: list[dict[str, Any]],
    span_index: dict[str, dict],
) -> None:
    """Populate turns from generation/acompletion/execution spans."""
    # Find all generation spans for this session
    all_gen_spans = [
        s
        for s in spans
        if s["name"] == "generation"
        and _short_id(s.get("attributes", {}).get("generation.id", "")) == gen_key
    ]

    session_gen_ids = {
        _short_id(s.get("attributes", {}).get("generation.id", "")) for s in all_gen_spans
    }

    turn_spans: list[tuple[str, dict, str]] = []  # (type, span, generation_id)

    for span in spans:
        span_name = span["name"]
        span_attrs = span.get("attributes", {})

        if (
            span_name in ("acompletion", "aresponses")
            or span_attrs.get("openinference.span.kind") == "LLM"
        ):
            parent_id = span.get("parent_span_id")
            visited_parents: set[str] = set()
            while parent_id and parent_id not in visited_parents:
                visited_parents.add(parent_id)
                parent_span = span_index.get(parent_id)
                if not parent_span:
                    break
                if parent_span["name"] == "generation":
                    p_attrs = parent_span.get("attributes", {})
                    parent_gen_id = p_attrs.get("generation.id", "")
                    if _short_id(parent_gen_id) == gen_key:
                        # Store the generation.id from the parent span
                        turn_spans.append(("llm", span, parent_gen_id))
                        break
                parent_id = parent_span.get("parent_span_id")

        elif span_name == "code_execution":
            if span_attrs.get("agent.name") == session.agent_name:
                exec_gen_id = span_attrs.get("generation.id", "")
                if _short_id(exec_gen_id) == gen_key or _short_id(exec_gen_id) in session_gen_ids:
                    turn_spans.append(("exec", span, exec_gen_id))

    turn_spans.sort(key=lambda x: x[1].get("start_time", 0))

    for span_type, span, gen_id in turn_spans:
        attrs = span.get("attributes", {})
        duration_ns = span.get("duration_ns", 0)

        if span_type == "llm":
            turn = LLMTurn(
                session_id=_short_id(gen_id),
                messages=_extract_messages(attrs),
                response=_extract_response(attrs),
                model=attrs.get("llm.model_name", "unknown"),
                token_counts=_extract_token_counts(attrs),
                duration_ms=duration_ns / 1_000_000 if duration_ns else None,
                tool_calls=_extract_tool_calls(attrs),
                reasoning_content=_extract_reasoning_content(attrs),
                span_id=span.get("span_id", ""),
                provider=attrs.get("llm.provider", ""),
                invocation_parameters=_extract_invocation_parameters(attrs),
                tools=_extract_tools(attrs),
            )
            session.turns.append(turn)
        else:
            # OI-first: code-exec output is ``output.value`` (same JSON as the
            # legacy ``result`` attr); fall back to ``result`` for old traces.
            result_str = _io_value(attrs, "output.value", "result") or ""
            stdout, returned, error = _parse_execution_result(result_str)
            status_obj = span.get("status", {})
            error_msg = error or attrs.get("error.message") or status_obj.get("description")
            error_type = attrs.get("error.type")  # Capture error type (e.g., "_ReturnResultSignal")

            turn = ExecutionTurn(
                # OI-first: code lives in ``input.value`` = {"code": ...}; fall
                # back to the legacy flat ``code`` attr for old traces.
                code=_io_json_field(attrs, "input.value", "code", "code", default=""),
                stdout=stdout,
                error=error_msg,
                returned_value=returned,
                duration_ms=duration_ns / 1_000_000 if duration_ns else None,
                execution_id=_short_id(attrs.get("execution.id", "")),
                generation_id=_short_id(gen_id),
                error_type=error_type,
                span_id=span.get("span_id", ""),
                tool_call_id=attrs.get("tool_call_id", ""),
            )
            session.turns.append(turn)
