# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data models for trace_explorer."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _short_id(full_id: str | None) -> str:
    """Get a short 6-char ID for display."""
    if not full_id:
        return "------"
    return full_id[:6]



def _first_code_line(code: str, max_len: int = 60) -> str:
    """Return the first non-comment, non-docstring line of *code*, truncated.

    Appends ``; ...`` when there are additional meaningful lines so the caller
    can see at a glance that the cell contained more than just that one line.
    """
    lines = code.split("\n")
    first: str = ""
    has_more = False
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith('"""'):
            continue
        if not first:
            first = stripped
        else:
            has_more = True
            break
    if not first:
        return ""
    suffix = "; ..." if has_more else ""
    budget = max_len - len(suffix)
    if len(first) > budget:
        return first[: budget - 3] + "..." + suffix
    return first + suffix


def _extract_failing_line(error: str) -> str:
    """Extract the code line that caused the error, if the error carries one.

    Handles the IPython-style traceback emitted by the code validator::

        Cell In[34], line 1
            import numpy as np
            ^
        import of 'numpy' is forbidden...

    Returns the stripped code line, or ``""`` if the pattern is not found.
    """
    m = re.search(r"Cell In\[.*?\], line \d+\n\s+(.+?)(?:\n|$)", error)
    if m:
        line = m.group(1).strip()
        return line[:57] + "..." if len(line) > 60 else line
    return ""


def _format_turn_status(error: str | None) -> str:
    """Return a status label: ``[OK]`` or ``[ERR: <brief message>]``."""
    if not error:
        return "[OK]"
    # For Cell In traceback errors, the real message follows the caret line.
    m = re.search(r"Cell In\[.*?\], line \d+\n\s+.+?\n\s+\^\n(.+?)(?:\n|$)", error)
    if m:
        msg = m.group(1).strip()
    else:
        first_line = error.split("\n")[0].strip()
        # FileNotFoundError: shorten the path to just the filename
        path_m = re.search(r"No such file or directory: '(.+?)'", first_line)
        if path_m:
            msg = f"No such file: {Path(path_m.group(1)).name}"
        else:
            msg = first_line
    if len(msg) > 50:
        msg = msg[:47] + "..."
    return f"[ERR: {msg}]"



# =============================================================================
# Core Data Structures
# =============================================================================


@dataclass
class ToolCall:
    """A tool/function call made by the LLM."""

    function_name: str
    arguments: str  # JSON string of arguments
    tool_call_id: str = ""  # Tool call ID


@dataclass
class LLMMessage:
    """A single message in an LLM conversation."""

    role: str  # system, user, assistant, tool
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)  # For assistant messages
    tool_call_id: str = ""  # For tool messages


@dataclass
class ToolDefinition:
    """A tool definition available to the LLM."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema for parameters


@dataclass
class LLMTurn:
    """An LLM generation turn with full message history and response."""

    session_id: str  # Short 6-char ID from generation.id
    messages: list[LLMMessage]  # Full conversation history up to this point
    response: str  # LLM's generated code/response
    model: str
    token_counts: dict[str, int] | None = None
    duration_ms: float | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)  # Tool calls in response
    reasoning_content: str = ""  # Hidden/model reasoning emitted alongside response
    span_id: str = ""  # Span ID of the acompletion span
    provider: str = ""  # LLM provider (e.g., "openai", "anthropic")
    invocation_parameters: dict[str, Any] = field(default_factory=dict)  # temperature, etc.
    tools: list[ToolDefinition] = field(default_factory=list)  # Available tools


@dataclass
class ExecutionTurn:
    """A code execution result."""

    code: str
    stdout: str
    error: str | None
    returned_value: Any
    duration_ms: float | None = None
    execution_id: str = ""  # Short 6-char ID from execution.id
    generation_id: str = ""  # Short 6-char ID from generation.id (for correlation)
    error_type: str | None = None  # Error type (e.g., "_ReturnResultSignal", "NameError")
    span_id: str = ""  # Span ID for reference
    tool_call_id: str = ""  # Tool call ID (e.g., "call_xxx" or "prefill_xxx")


@dataclass
class AgentSession:
    """A complete agent method invocation session.

    Represents an agent invocation with:
    - Identity: session_id, agent_name, method_name
    - Tree structure: parent_session_id, children, depth
    - Content: turns (LLM messages and code executions)
    - Metadata: start_time, end_time, result, status
    """

    session_id: str  # Short 6-char ID (from span_id)
    agent_name: str
    method_name: str
    parent_session_id: str | None
    depth: int = 0  # Nesting depth in call tree (0 = root)
    turns: list[LLMTurn | ExecutionTurn] = field(default_factory=list)
    children: list[AgentSession] = field(default_factory=list)
    start_time: int = 0  # nanoseconds
    end_time: int = 0  # nanoseconds
    result: Any = None
    status: str = "OK"
    span_id: str = ""  # Full span_id for correlation
    method_signature: str = ""  # e.g., "handle_user_message(user_message: str) -> UserResponse"
    docstring: str = ""  # First line of docstring
    file_path: str = ""  # Relative path to agent file
    args: list[Any] = field(default_factory=list)  # Positional arguments from span
    kwargs: dict[str, Any] = field(default_factory=dict)  # Keyword arguments from span
    error_message: str | None = None  # Error message from span attributes (error.message)
    strategy: str | None = None  # Strategy used (e.g., STRUCTURED_OUTPUT, CODE_ACT)
    call_id: str = ""  # agent.call_id from AGENT span (for generation span correlation)

    @property
    def duration_ms(self) -> float:
        """Duration in milliseconds."""
        return (self.end_time - self.start_time) / 1_000_000

    @property
    def full_name(self) -> str:
        """Full method name like 'RouterTestWrapper.process'."""
        return f"{self.agent_name}.{self.method_name}"

    def get_error_turns(self) -> list[ExecutionTurn]:
        """Get all turns that have errors."""
        return [t for t in self.turns if isinstance(t, ExecutionTurn) and t.error]

    def get_llm_turns(self) -> list[LLMTurn]:
        """Get all LLM turns."""
        return [t for t in self.turns if isinstance(t, LLMTurn)]

    def get_execution_turns(self) -> list[ExecutionTurn]:
        """Get all execution turns."""
        return [t for t in self.turns if isinstance(t, ExecutionTurn)]



# =============================================================================
# Summary Data Structures (Agent-friendly views)
# =============================================================================


@dataclass
class SessionSummary:
    """Summary of a single agent session."""

    session_id: str
    agent_name: str
    method_name: str
    status: str
    turn_count: int
    llm_turns: int
    execution_turns: int
    duration_ms: float
    parent_session_id: str | None
    has_children: bool
    result_preview: str | None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    def __str__(self) -> str:
        status_label = "[OK]" if self.status == "OK" else "[ERR]"
        parent_info = f" (child of {self.parent_session_id})" if self.parent_session_id else ""
        return (
            f"[{self.session_id}] {self.agent_name}.{self.method_name}(){parent_info} "
            f"{status_label} - {self.turn_count} turns ({self.llm_turns} LLM, {self.execution_turns} exec) "
            f"in {self.duration_ms:.1f}ms"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "agent_name": self.agent_name,
            "method_name": self.method_name,
            "status": self.status,
            "turn_count": self.turn_count,
            "llm_turns": self.llm_turns,
            "execution_turns": self.execution_turns,
            "duration_ms": self.duration_ms,
            "parent_session_id": self.parent_session_id,
            "has_children": self.has_children,
            "result_preview": self.result_preview,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
        }


@dataclass
class TurnInfo:
    """Detailed info about a single turn."""

    session_id: str
    turn_index: int
    turn_type: str  # "llm" or "execution"

    # For LLM turns
    messages: list[dict] | None = None  # [{role, content}]
    response: str | None = None
    model: str | None = None
    token_counts: dict[str, int] | None = None
    tool_calls: list[dict] | None = None  # [{function_name, arguments}]
    reasoning_content: str | None = None

    # For execution turns
    code: str | None = None
    stdout: str | None = None
    error: str | None = None
    error_type: str | None = None  # Error type (e.g., "NameError", "_ReturnResultSignal")
    returned_value: Any = None

    duration_ms: float | None = None

    def __str__(self) -> str:
        if self.turn_type == "llm":
            msg_count = len(self.messages) if self.messages else 0
            response_preview = (
                (self.response[:100] + "...")
                if self.response and len(self.response) > 100
                else self.response
            )
            tool_info = f", {len(self.tool_calls)} tool calls" if self.tool_calls else ""
            return (
                f"Turn {self.turn_index} [LLM]: {msg_count} input messages{tool_info}\n"
                f"Response preview: {response_preview}"
            )
        else:
            status = self.error_type if self.error_type else ("ERROR" if self.error else "OK")
            code_preview = (
                (self.code[:80] + "...") if self.code and len(self.code) > 80 else self.code
            )
            return f"Turn {self.turn_index} [EXEC]: {status}\nCode: {code_preview}"

    def full_content(self) -> str:
        """Return full content for deep analysis."""
        if self.turn_type == "llm":
            lines = ["## LLM Turn", ""]
            lines.append(f"**Model**: {self.model}")
            if self.token_counts:
                lines.append(f"**Tokens**: {self.token_counts}")
            lines.append("")
            lines.append("### Input Messages")
            for i, msg in enumerate(self.messages or []):
                lines.append(f"**[{i}] {msg.get('role', 'unknown').upper()}**")
                lines.append("```")
                lines.append(msg.get("content", ""))
                lines.append("```")
                lines.append("")
            if self.reasoning_content:
                lines.append("### Reasoning")
                lines.append("```")
                lines.append(self.reasoning_content)
                lines.append("```")
                lines.append("")
            lines.append("### LLM Response")
            lines.append("```python")
            lines.append(self.response or "")
            lines.append("```")
            if self.tool_calls:
                lines.append("")
                lines.append("### Tool Calls")
                for tc in self.tool_calls:
                    lines.append(f"- **{tc.get('function_name', 'unknown')}**")
                    lines.append(f"  ```json\n  {tc.get('arguments', '{}')}\n  ```")
            return "\n".join(lines)
        else:
            lines = ["## Execution Turn", ""]
            lines.append("### Code Executed")
            lines.append("```python")
            lines.append(self.code or "")
            lines.append("```")
            if self.stdout:
                lines.append("")
                lines.append("### stdout")
                lines.append("```")
                lines.append(self.stdout)
                lines.append("```")
            if self.error:
                lines.append("")
                error_header = "### ERROR"
                if self.error_type:
                    error_header += f" ({self.error_type})"
                lines.append(error_header)
                lines.append("```")
                lines.append(self.error)
                lines.append("```")
            if self.returned_value is not None:
                lines.append("")
                lines.append("### Returned Value")
                lines.append("```json")
                lines.append(json.dumps(self.returned_value, indent=2, default=str))
                lines.append("```")
            return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a structured dict representation."""
        data: dict[str, Any] = {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "turn_type": self.turn_type,
            "duration_ms": self.duration_ms,
        }
        if self.turn_type == "llm":
            data.update(
                {
                    "messages": self.messages or [],
                    "response": self.response,
                    "model": self.model,
                    "token_counts": self.token_counts,
                    "tool_calls": self.tool_calls or [],
                    "reasoning_content": self.reasoning_content,
                }
            )
        else:
            data.update(
                {
                    "code": self.code,
                    "stdout": self.stdout,
                    "error": self.error,
                    "error_type": self.error_type,
                    "returned_value": self.returned_value,
                }
            )
        return data


@dataclass
class SessionData:
    """Structured session data for programmatic use."""

    session: SessionSummary
    turns: list[TurnInfo]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session": self.session.to_dict(),
            "turns": [t.to_dict() for t in self.turns],
        }


@dataclass
class ErrorInfo:
    """Information about an error in the trace."""

    session_id: str
    turn_index: int | None
    error_category: str  # "execution_error", "status_error", "validation_error"
    error_message: str
    context: str  # Brief context about where error occurred
    error_type: str | None = None  # Exception type (e.g., "_ReturnResultSignal", "NameError")
    # Additional fields for validation errors
    span_id: str | None = None
    tool_name: str | None = None
    tool_arguments: str | None = None

    def __str__(self) -> str:
        if self.error_category == "validation_error":
            # Format for validation errors: show span_id and tool name
            span_label = self.span_id[:6] if self.span_id else "?"
            return f"[{span_label}] {self.tool_name}: {self.error_type} - {self.error_message}"
        turn_info = f", turn {self.turn_index}" if self.turn_index is not None else ""
        # Show error_type if available, otherwise fall back to error_category
        type_label = self.error_type if self.error_type else self.error_category
        return f"[{self.session_id}{turn_info}] {type_label}: {self.error_message}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "error_category": self.error_category,
            "error_message": self.error_message,
            "context": self.context,
            "error_type": self.error_type,
            "span_id": self.span_id,
            "tool_name": self.tool_name,
            "tool_arguments": self.tool_arguments,
        }


@dataclass
class SearchResult:
    """Result of searching trace content."""

    session_id: str
    turn_index: int
    turn_type: str
    location: str  # "response", "message", "code", "stdout", "error"
    match_text: str  # The matched text with context

    def __str__(self) -> str:
        return (
            f"[{self.session_id}, turn {self.turn_index}] {self.location}: ...{self.match_text}..."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "turn_type": self.turn_type,
            "location": self.location,
            "match_text": self.match_text,
        }


@dataclass
class SearchMatches:
    """Structured search results for programmatic use."""

    pattern: str
    match_count: int
    matches: list[SearchResult]
    by_location: dict[str, int]

    def __str__(self) -> str:
        if not self.matches:
            return f"No matches found for pattern: {self.pattern}"
        lines = [f"Found {self.match_count} match(es) for '{self.pattern}':", ""]
        lines.append("By location:")
        for loc, count in sorted(self.by_location.items(), key=lambda x: -x[1]):
            lines.append(f"  • {loc}: {count}")
        lines.append("")
        lines.append("Matches:")
        for match in self.matches[:10]:  # Show first 10
            lines.append(f"  • {match}")
        if len(self.matches) > 10:
            lines.append(f"  ... and {len(self.matches) - 10} more")
        return "\n".join(lines)

    def __bool__(self) -> bool:
        """Allow `if search_results:` to check if any matches found."""
        return self.match_count > 0


@dataclass
class TimelineEvent:
    """A single event in the execution timeline."""

    time_ns: int
    span_id: str
    event_type: str  # "AGENT_START", "LLM", "EXEC", "AGENT_END"
    summary: str

    def __str__(self) -> str:
        return f"[{self.event_type}] {self.span_id}: {self.summary}"


@dataclass
class TimelineData:
    """Structured timeline of trace execution."""

    total_events: int
    max_events: int
    events: list[TimelineEvent]

    def __str__(self) -> str:
        lines = [f"Timeline: {len(self.events)} of {self.total_events} events", ""]
        for event in self.events:
            lines.append(f"  {event}")
        if self.total_events > self.max_events:
            lines.append(f"  ... and {self.total_events - self.max_events} more events")
        return "\n".join(lines)


@dataclass
class OverviewStats:
    """Statistics from trace overview."""

    duration_ms: float
    session_count: int
    turn_count: int
    runtime_errors: int
    eval_passed: bool | None  # None if no eval data

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_ms": self.duration_ms,
            "session_count": self.session_count,
            "turn_count": self.turn_count,
            "runtime_errors": self.runtime_errors,
            "eval_passed": self.eval_passed,
        }


@dataclass
class RootSessionInfo:
    """Info about the root/main session."""

    agent_name: str
    method_name: str
    session_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "method_name": self.method_name,
            "session_id": self.session_id,
        }


@dataclass
class OverviewData:
    """Structured overview of the trace."""

    trace_file: str
    root: RootSessionInfo
    stats: OverviewStats
    sessions: list[SessionSummary]
    eval_result: EvalContextData | None
    benchmark_context: str | None
    call_graph: list[dict[str, Any]] | dict[str, Any]  # Hierarchical agent call graph

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_file": self.trace_file,
            "root": self.root.to_dict(),
            "stats": self.stats.to_dict(),
            "sessions": [s.to_dict() for s in self.sessions],
            "eval_result": self.eval_result.to_dict() if self.eval_result else None,
            "benchmark_context": self.benchmark_context,
            "call_graph": self.call_graph,
        }


@dataclass
class ScoreDetail:
    """Detail for a single scorer in evaluation."""

    score: float
    passed: bool
    reasoning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "passed": self.passed,
            "reasoning": self.reasoning,
        }


@dataclass
class EvalContextData:
    """Evaluation context data extracted from trace spans.

    This replaces the dict-based eval_result for type safety.
    """

    test_id: str | None = None
    passed: bool | None = None
    weighted_score: float | None = None
    model: str | None = None
    agent_class: str | None = None
    method: str | None = None
    scores: dict[str, ScoreDetail] = field(default_factory=dict)
    input: Any = None
    expected: Any = None  # expected_output from task
    error: str | None = None

    # Additional eval context attributes that may be present
    task_description: str | None = None
    output: Any = None
    trajectory: Any = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalContextData:
        """Construct EvalContextData from a dictionary, handling nested structures.

        Args:
            data: Dictionary containing eval context data. Can be nested with
                  'eval_result' key or flat.

        Returns:
            Properly constructed EvalContextData with nested ScoreDetail objects.
        """
        # Extract from nested structure if present (e.g., from OTel spans)
        # But if 'test_id' is at top level, it's already flat (e.g., from .aster-eval.jsonl)
        if "eval_result" in data and "test_id" not in data:
            data = data["eval_result"]

        # Get valid field names
        from dataclasses import fields as dataclass_fields

        valid_fields = {f.name for f in dataclass_fields(cls)}

        # Filter to valid fields, excluding scores (we'll handle it separately)
        filtered_data = {k: v for k, v in data.items() if k in valid_fields and k != "scores"}

        # Handle scores - convert nested dicts to ScoreDetail objects
        if "scores" in data and isinstance(data["scores"], dict):
            scores_dict = {}
            for name, score_data in data["scores"].items():
                if isinstance(score_data, ScoreDetail):
                    # Already a ScoreDetail
                    scores_dict[name] = score_data
                elif isinstance(score_data, dict):
                    # Convert dict to ScoreDetail
                    scores_dict[name] = ScoreDetail(
                        score=score_data.get("score", 0.0),
                        passed=score_data.get("passed", False),
                        reasoning=score_data.get("reasoning"),
                    )
            filtered_data["scores"] = scores_dict

        # Normalize actual_output: unpack nested structure into separate fields
        actual_output = data.get("actual_output")
        if actual_output is not None:
            if isinstance(actual_output, dict):
                # Extract trajectory if present
                if "trajectory" in actual_output and filtered_data.get("trajectory") is None:
                    filtered_data["trajectory"] = actual_output["trajectory"]

                # Extract output from nested structure
                if filtered_data.get("output") is None:
                    if "output" in actual_output:
                        nested_output = actual_output["output"]
                        if isinstance(nested_output, dict):
                            filtered_data["output"] = (
                                nested_output.get("result")
                                or nested_output.get("response")
                                or nested_output
                            )
                        else:
                            filtered_data["output"] = nested_output
                    elif "result" in actual_output:
                        filtered_data["output"] = actual_output["result"]
                    elif "response" in actual_output:
                        filtered_data["output"] = actual_output["response"]
            elif filtered_data.get("output") is None:
                filtered_data["output"] = actual_output

        # Also normalize if 'output' itself is a nested dict (e.g., from eval files)
        # This handles the case where the eval file has output={'trajectory': ..., 'output': ...}
        output_val = filtered_data.get("output")
        if isinstance(output_val, dict) and ("trajectory" in output_val or "output" in output_val):
            # Extract trajectory if present and not already set
            if "trajectory" in output_val and filtered_data.get("trajectory") is None:
                filtered_data["trajectory"] = output_val["trajectory"]

            # Extract the actual output from nested structure
            if "output" in output_val:
                nested_output = output_val["output"]
                if isinstance(nested_output, dict):
                    filtered_data["output"] = (
                        nested_output.get("result")
                        or nested_output.get("response")
                        or nested_output
                    )
                else:
                    filtered_data["output"] = nested_output
            elif "result" in output_val:
                filtered_data["output"] = output_val["result"]
            elif "response" in output_val:
                filtered_data["output"] = output_val["response"]

        return cls(**filtered_data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_id": self.test_id,
            "passed": self.passed,
            "weighted_score": self.weighted_score,
            "model": self.model,
            "agent_class": self.agent_class,
            "method": self.method,
            "scores": {k: v.to_dict() for k, v in self.scores.items()},
            "input": self.input,
            "expected": self.expected,
            "error": self.error,
            "task_description": self.task_description,
            "output": self.output,
            "trajectory": self.trajectory,
        }


