# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Errors, search, timeline, telemetry, raw spans, and diff methods for TraceExplorer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from aster.trace_explorer._models import (
    AgentSession,
    ErrorInfo,
    EvalContextData,
    ExecutionTurn,
    LLMMessage,
    LLMTurn,
    SearchMatches,
    SearchResult,
    TimelineData,
    TimelineEvent,
    _short_id,
)
from aster.trace_explorer._parser import _io_value

if TYPE_CHECKING:
    from aster.trace_explorer.explorer import TraceExplorer


class _TraceAnalysisMixin:
    """Analysis, search, timeline, raw span, and diff methods mixed into TraceExplorer."""

    if TYPE_CHECKING:
        _all_sessions: list[AgentSession]
        _raw_spans: list[dict[str, Any]]
        eval_result: EvalContextData | None
        benchmark_context: str | None

        def _find_session(self, session_id: str) -> AgentSession | None: ...
        def _get_session_error(self, session: AgentSession) -> str | None: ...
        def _nav_hint(self, session_id: str) -> str: ...
        def _nav_hint_turn(self, session_id: str, turn_idx: int) -> str: ...
        def _nav_hint_cmd(self, method: str, flag: str) -> str: ...
        async def get_turn(self, session_id: str, turn_index: int) -> str: ...
        async def get_turn_data(self, session_id: str, turn_index: int) -> Any: ...

    # =========================================================================
    # Error Navigation
    # =========================================================================

    async def get_errors(self) -> str:
        """Get all errors found in the trace.

        Returns:
            List of all errors with context and navigation hints
        """
        errors = self._find_errors()
        if not errors:
            return "No errors found in trace."

        lines = [f"Found {len(errors)} error(s):", ""]

        for error in errors:
            session_id = (
                error.session_id[:6]
                if error.session_id
                else error.span_id[:6]
                if error.span_id
                else "?"
            )
            turn_info = f", turn {error.turn_index}" if error.turn_index is not None else ""
            err_type = error.error_type or error.error_category
            lines.append(f"  [{session_id}{turn_info}] {err_type}")
            # Show up to 300 chars of error message
            msg = error.error_message[:300]
            if len(error.error_message) > 300:
                msg += "..."
            lines.append(f"    {msg}")
            if error.context:
                lines.append(f"    Context: {error.context[:100]}")
            lines.append("")

        # Navigation hint
        first_sid = errors[0].session_id if errors else None
        lines.append("")
        if first_sid:
            lines.append(f"→ Drill into a session:  {self._nav_hint(first_sid)}")
        else:
            lines.append(f"→ Drill into a session:  {self._nav_hint('<session_id>')}")

        return "\n".join(lines)

    async def get_errors_data(self) -> dict[str, Any]:
        """Structured error list for programmatic use."""
        errors = self._find_errors()
        return {"count": len(errors), "errors": [e.to_dict() for e in errors]}

    # Alias for backwards compatibility
    # Alias removed: get_all_errors = get_errors

    # Control flow signals that should not be reported as errors
    # These are exceptions used internally for control flow, not actual failures
    CONTROL_FLOW_SIGNALS = frozenset(
        {
            "_ReturnResultSignal",  # Normal return_result() completion
            "_DelegateSignal",  # Agent delegation control flow
            "_CancelSignal",  # Cancellation control flow
            "StopIteration",  # Standard Python iterator exhaustion
            "GeneratorExit",  # Generator cleanup
        }
    )

    def _find_errors(self) -> list[ErrorInfo]:
        """Find all errors in the trace.

        Note: Control flow signals (like _ReturnResultSignal) are filtered out
        since they represent normal execution flow, not actual errors.

        Includes:
        - Session status errors (session ended with non-OK status)
        - Execution errors (code raised an exception)
        - Validation errors (tool received invalid arguments)
        """
        errors = []

        for session in self._all_sessions:
            # Check session status
            if session.status != "OK":
                # Get actual error message from session
                error_msg = self._get_session_error(session)
                if error_msg:
                    # Include error chain info if this session has failed children
                    child_errors = [
                        f"{c.agent_name}.{c.method_name}"
                        for c in session.children
                        if c.status != "OK"
                    ]
                    if child_errors:
                        error_msg = f"{error_msg} (caused by: {', '.join(child_errors)})"
                else:
                    error_msg = f"Session ended with status: {session.status}"

                errors.append(
                    ErrorInfo(
                        session_id=session.session_id,
                        turn_index=None,
                        error_category="status_error",
                        error_message=error_msg,
                        context=f"{session.agent_name}.{session.method_name}()",
                    )
                )

            # Check execution turns for errors (excluding control flow signals)
            for i, turn in enumerate(session.turns):
                if isinstance(turn, ExecutionTurn) and turn.error:
                    # Skip control flow signals - they're not real errors
                    if turn.error_type in self.CONTROL_FLOW_SIGNALS:
                        continue
                    errors.append(
                        ErrorInfo(
                            session_id=session.session_id,
                            turn_index=i,
                            error_category="execution_error",
                            error_message=turn.error[:500],
                            context=f"Code: {turn.code[:100]}..." if turn.code else "Unknown code",
                            error_type=turn.error_type,  # Include actual error type
                        )
                    )

        # Check raw spans for validation errors (tool argument validation failures)
        for span in self._raw_spans:
            name = span.get("name", "")
            attrs = span.get("attributes", {})

            # Look for tool execution spans with errors
            if name.startswith("tool_execution") and attrs.get("error.type"):
                span_id = span.get("span_id", "unknown")
                errors.append(
                    ErrorInfo(
                        session_id="",  # Validation errors don't have a session context
                        turn_index=None,
                        error_category="validation_error",
                        error_message=attrs.get("error.message", "")[:500],
                        context=f"Tool: {attrs.get('tool.name', name)}",
                        error_type=attrs.get("error.type"),
                        span_id=span_id,
                        tool_name=attrs.get("tool.name", name),
                        tool_arguments=_io_value(attrs, "input.value", "tool.arguments") or "{}",
                    )
                )

        return errors

    # =========================================================================
    # Result Access
    # =========================================================================

    async def get_eval_context(self, concise: bool = True) -> str:
        """Get evaluation context if available.

        Returns input, expected output, actual output, and scores from the
        eval result. This data comes from an 'eval' span in the trace file.

        **Note:** If this returns "No evaluation result", the trace file
        doesn't include eval metadata. Ensure your evaluation runner adds
        a span with name='eval' and these attributes:

        Required attributes:
        - eval.passed (bool): Whether the eval passed
        - eval.test_id (str): Test identifier

        Optional attributes:
        - eval.weighted_score (float): Overall score
        - eval.model (str): Model used
        - eval.agent_class (str): Agent class name
        - eval.method (str): Method name

        Scorer attributes (for detailed scoring):
        - eval.scorer.<name>.score (float): Score from scorer
        - eval.scorer.<name>.passed (bool): Whether scorer passed
        - eval.scorer.<name>.reasoning (str): Scorer's reasoning

        Example instrumentation:
        ```python
        with tracer.start_span("eval") as span:
            span.set_attribute("eval.passed", False)
            span.set_attribute("eval.test_id", "router_002")
            span.set_attribute("eval.scorer.output_check.passed", False)
            span.set_attribute("eval.scorer.output_check.reasoning", "...")
        ```

        Returns:
            Formatted eval context, or message if no eval data available.
        """
        if not self.eval_result:
            return (
                "No evaluation result provided.\n\n"
                "To enable eval context, the trace file must contain an 'eval' span "
                "with attributes like eval.passed, eval.test_id, etc.\n"
                "See `help(TraceExplorer.get_eval_context)` for details."
            )

        lines = ["# Evaluation Context", ""]

        if self.eval_result.input is not None:
            lines.append("## Input")
            lines.append("```json")
            if concise and len(json.dumps(self.eval_result.input, indent=2, default=str)) > 1000:
                lines.append(
                    json.dumps(self.eval_result.input, indent=2, default=str)[:1000] + "..."
                )
            else:
                lines.append(json.dumps(self.eval_result.input, indent=2, default=str))
            lines.append("```")
            lines.append("")

        if self.eval_result.expected is not None:
            lines.append("## Expected Output")
            lines.append("```json")
            if concise and len(json.dumps(self.eval_result.expected, indent=2, default=str)) > 1000:
                lines.append(
                    json.dumps(self.eval_result.expected, indent=2, default=str)[:1000] + "..."
                )
            else:
                lines.append(json.dumps(self.eval_result.expected, indent=2, default=str))
            lines.append("```")
            lines.append("")

        # Show actual output
        if self.eval_result.output is not None:
            lines.append("## Actual Output")
            lines.append("```json")
            output_str = json.dumps(self.eval_result.output, indent=2, default=str)
            if concise and len(output_str) > 1000:
                lines.append(output_str[:1000] + "...")
            else:
                lines.append(output_str)
            lines.append("```")
            lines.append("")

        if self.eval_result.passed is not None:
            status = "PASSED" if self.eval_result.passed else "FAILED"
            lines.append(f"## Result: {status}")

        if self.eval_result.scores:
            lines.append("")
            lines.append("## Scorer Results")
            for scorer_name, score_detail in self.eval_result.scores.items():
                passed_label = "[PASS]" if score_detail.passed else "[FAIL]"
                reason = score_detail.reasoning or ""
                lines.append(f"- **{scorer_name}** {passed_label}: {reason}")

        if self.eval_result.error:
            lines.append("")
            lines.append("## Error")
            lines.append(f"```\n{self.eval_result.error}\n```")

        return "\n".join(lines)

    async def get_eval_context_data(self) -> dict[str, Any]:
        """Structured eval context data."""
        if not self.eval_result:
            return {"error": "No evaluation result provided."}
        return {
            "eval_result": self.eval_result,
            "benchmark_context": self.benchmark_context,
        }

    # =========================================================================
    # Harness Telemetry
    # =========================================================================

    async def get_harness_telemetry(self, session_id: str | None = None) -> str:
        """Show harness telemetry for a session or all sessions.

        Extracts harness.* span attributes from generation spans and
        formats them as a readable table.  The display is driven by
        ``HarnessMetrics.span_attribute_schema()`` so it stays in sync
        with the metrics model automatically.
        """
        data = await self.get_harness_telemetry_data(session_id)
        if not data or "error" in data:
            return (
                data.get("error", "No harness telemetry found.")
                if data
                else "No harness telemetry found."
            )

        lines: list[str] = []
        title = data.get("title", "Harness Telemetry")
        lines.append(title)
        lines.append("\u2500" * len(title))
        lines.append("")

        metrics = data.get("metrics", {})
        if not metrics:
            lines.append("  (no harness interventions recorded)")
            return "\n".join(lines)

        # Use the schema to drive display (single source of truth)
        from aster.runtime.harness_metrics import get_span_schema

        schema = get_span_schema()

        # Group schema entries by category
        categories: dict[str, list[tuple[str, str, bool]]] = {}
        for entry in schema:
            cat = entry.category
            if cat not in categories:
                categories[cat] = []
            categories[cat].append((entry.key, entry.label, entry.is_detail))

        for cat_name, items in categories.items():
            cat_has_data = False
            cat_lines: list[str] = []
            for key, label, is_detail in items:
                value = metrics.get(key, 0 if not is_detail else [])
                if is_detail:
                    continue  # Show details inline with their count
                if value:
                    cat_has_data = True
                    # Find matching detail key
                    detail_str = ""
                    for dk, _, did in items:
                        if did and dk in metrics:
                            details = metrics[dk]
                            if isinstance(details, list) and details:
                                detail_str = f"  [{', '.join(str(d) for d in details[:5])}]"
                                if len(details) > 5:
                                    detail_str = (
                                        detail_str[:-1] + f", ... +{len(details) - 5} more]"
                                    )
                            break
                    cat_lines.append(f"  {label + ':':<35} {value}{detail_str}")

            if cat_has_data:
                lines.append(f"  {cat_name}")
                lines.extend(cat_lines)
                lines.append("")

        prefill = data.get("prefill_type", "")
        if prefill:
            lines.append(f"  Prefill: {prefill}")
            lines.append("")

        return "\n".join(lines)

    async def get_harness_telemetry_data(self, session_id: str | None = None) -> dict[str, Any]:
        """Structured harness telemetry data.

        Extracts all harness.* attributes from generation spans.
        Returns a dict with title, metrics (merged from all generation spans), and prefill_type.
        """
        # Determine which spans to search
        if session_id:
            session = self._find_session(session_id)
            if not session:
                return {"error": f"Session not found: {session_id}"}
            title = f"Harness Telemetry for session {session_id}"
            gen_spans = [
                s
                for s in self._raw_spans
                if s.get("name") == "generation"
                and s.get("attributes", {}).get("agent.call_id") == session.call_id
            ]
        else:
            title = "Harness Telemetry (all sessions)"
            gen_spans = [s for s in self._raw_spans if s.get("name") == "generation"]

        if not gen_spans:
            return {"title": title, "metrics": {}, "prefill_type": ""}

        # Merge harness.* attributes from all generation spans
        merged: dict[str, Any] = {}
        prefill_type = ""
        for span in gen_spans:
            attrs = span.get("attributes", {})
            for key, value in attrs.items():
                if not key.startswith("harness."):
                    continue
                if key == "harness.prefill_type":
                    prefill_type = value
                    continue

                if key in merged:
                    existing = merged[key]
                    if isinstance(existing, int) and isinstance(value, int):
                        merged[key] = existing + value
                    elif isinstance(existing, list) and isinstance(value, list):
                        merged[key] = existing + value
                else:
                    merged[key] = value

        return {"title": title, "metrics": merged, "prefill_type": prefill_type}

    # =========================================================================
    # Search
    # =========================================================================

    async def search(self, pattern: str, *, concise: bool = True) -> str:
        """Search for a pattern across all trace content.

        Args:
            pattern: Regex pattern to search for
            concise: If True, show one-line summaries; otherwise show details

        Returns:
            List of matches with context
        """
        results = self._search(pattern)
        if not results:
            return f"No matches found for pattern: {pattern}"

        # Group by location for summary
        loc_counts: dict[str, int] = {}
        for r in results:
            loc_counts[r.location] = loc_counts.get(r.location, 0) + 1

        lines = [f"Found {len(results)} match(es) for '{pattern}':", ""]

        # Summary
        lines.append("Summary:")
        for loc, count in sorted(loc_counts.items(), key=lambda x: -x[1]):
            lines.append(f"  • {loc}: {count}")
        lines.append("")

        # Results
        lines.append("Matches:")
        max_results = 20
        for result in results[:max_results]:
            match_text = result.match_text.replace("\n", " ").strip()
            # Format match text with ellipsis to show context around match
            if concise:
                if len(match_text) > 60:
                    match_text = "..." + match_text[:54] + "..."
                else:
                    match_text = "..." + match_text + "..."
                lines.append(
                    f"  • [{result.session_id[:6]} t{result.turn_index}] {result.location}: {match_text}"
                )
            else:
                if len(match_text) > 100:
                    match_text = "..." + match_text[:94] + "..."
                else:
                    match_text = "..." + match_text + "..."
                lines.append(
                    f"  [{result.session_id[:6]}, turn {result.turn_index}] {result.location}"
                )
                lines.append(f"    {match_text}")

        if len(results) > max_results:
            lines.append(f"  ... and {len(results) - max_results} more matches")

        # Navigation hint
        first_sid = results[0].session_id if results else None
        lines.append("")
        if first_sid:
            lines.append(f"→ Drill into a session:  {self._nav_hint(first_sid)}")
        else:
            lines.append(f"→ Drill into a session:  {self._nav_hint('<session_id>')}")

        return "\n".join(lines)

    async def search_data(self, pattern: str) -> SearchMatches:
        """Structured search results for programmatic use.

        Returns:
            SearchMatches with:
            - pattern: The search pattern
            - match_count: Number of matches found
            - matches: List of SearchResult objects
            - by_location: Dict mapping location to count
        """
        results = self._search(pattern)
        loc_counts: dict[str, int] = {}
        for r in results:
            loc_counts[r.location] = loc_counts.get(r.location, 0) + 1
        return SearchMatches(
            pattern=pattern,
            match_count=len(results),
            matches=results,
            by_location=loc_counts,
        )

    # Alias for backwards compatibility
    # Alias removed: search_content = search

    def _search(self, pattern: str) -> list[SearchResult]:
        """Search all trace content for a pattern."""
        results = []
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            return results

        for session in self._all_sessions:
            for i, turn in enumerate(session.turns):
                if isinstance(turn, LLMTurn):
                    # Search messages
                    for msg in turn.messages:
                        for match in regex.finditer(msg.content):
                            start = max(0, match.start() - 30)
                            end = min(len(msg.content), match.end() + 30)
                            results.append(
                                SearchResult(
                                    session_id=session.session_id,
                                    turn_index=i,
                                    turn_type="llm",
                                    location=f"message[{msg.role}]",
                                    match_text=msg.content[start:end],
                                )
                            )

                    # Search response
                    if turn.response:
                        for match in regex.finditer(turn.response):
                            start = max(0, match.start() - 30)
                            end = min(len(turn.response), match.end() + 30)
                            results.append(
                                SearchResult(
                                    session_id=session.session_id,
                                    turn_index=i,
                                    turn_type="llm",
                                    location="response",
                                    match_text=turn.response[start:end],
                                )
                            )
                else:
                    # Search code
                    if turn.code:
                        for match in regex.finditer(turn.code):
                            start = max(0, match.start() - 30)
                            end = min(len(turn.code), match.end() + 30)
                            results.append(
                                SearchResult(
                                    session_id=session.session_id,
                                    turn_index=i,
                                    turn_type="execution",
                                    location="code",
                                    match_text=turn.code[start:end],
                                )
                            )

                    # Search stdout
                    if turn.stdout:
                        for match in regex.finditer(turn.stdout):
                            start = max(0, match.start() - 30)
                            end = min(len(turn.stdout), match.end() + 30)
                            results.append(
                                SearchResult(
                                    session_id=session.session_id,
                                    turn_index=i,
                                    turn_type="execution",
                                    location="stdout",
                                    match_text=turn.stdout[start:end],
                                )
                            )

                    # Search error
                    if turn.error:
                        for match in regex.finditer(turn.error):
                            start = max(0, match.start() - 30)
                            end = min(len(turn.error), match.end() + 30)
                            results.append(
                                SearchResult(
                                    session_id=session.session_id,
                                    turn_index=i,
                                    turn_type="execution",
                                    location="error",
                                    match_text=turn.error[start:end],
                                )
                            )

        return results

    async def get_turn_context(
        self,
        session_id: str,
        turn_index: int,
        max_length: int | None = None,
        include_system: bool = False,
    ) -> str:
        """Get the full context text for a specific turn.

        Builds the complete context window from messages and tool calls in the turn.
        By default, excludes system messages to show just user/assistant conversation.

        Args:
            session_id: Session ID (6-character short ID or full ID)
            turn_index: Turn index (0-based)
            max_length: Optional max length to truncate (for preview)
            include_system: If True, include system messages (default: False)

        Returns:
            Full context text, or empty string if turn not found

        Example:
            # Get just user/assistant messages
            context = await trace.get_turn_context("abc123", 5)

            # Include system prompt too
            full_context = await trace.get_turn_context("abc123", 5, include_system=True)
        """
        session = self._find_session(session_id)
        if not session:
            return ""

        if turn_index < 0 or turn_index >= len(session.turns):
            return ""

        turn = session.turns[turn_index]
        if not isinstance(turn, LLMTurn):
            return ""

        # Build the full context string from messages (excluding system by default)
        context_parts = []
        for msg in turn.messages:
            # Skip system messages unless explicitly requested
            if not include_system and msg.role == "system":
                continue
            if msg.content:
                context_parts.append(
                    msg.content[:max_length] + "... [truncated]" if max_length else msg.content
                )
            # Also include tool call arguments
            for tc in msg.tool_calls:
                if tc.arguments:
                    context_parts.append(
                        tc.arguments[:max_length] + "..." if max_length else tc.arguments
                    )

        context_text = "\n".join(context_parts)

        return context_text

    async def search_in_turn_context(
        self,
        session_id: str,
        turn_index: int,
        pattern: str,
        max_matches: int = 10,
        include_system: bool = False,
    ) -> list[SearchResult]:
        """Search for a pattern in a specific turn's context.

        Returns matches with context around each match, useful for finding
        specific information that was present (or missing) at a given turn.

        Args:
            session_id: Session ID (6-character short ID or full ID)
            turn_index: Turn index (0-based)
            pattern: Regex pattern to search for
            max_matches: Maximum number of matches to return

        Returns:
            List of SearchResult objects

        Example:
            matches = await trace.search_in_turn_context("abc123", 5, "TypeError")
            for match in matches:
                print(f"Found: {match['match']} at position {match['start']}")
        """
        context_text = await self.get_turn_context(
            session_id, turn_index, include_system=include_system
        )
        if not context_text:
            return []

        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            return []

        matches = []
        for match_obj in regex.finditer(context_text):
            if len(matches) >= max_matches:
                break

            start = match_obj.start()
            end = match_obj.end()
            match_text = match_obj.group()

            # Get context around the match (50 chars before/after)
            context_before = context_text[max(0, start - 50) : start]
            context_after = context_text[end : min(len(context_text), end + 50)]

            # Include context in match_text for better readability
            match_with_context = f"{context_before}{match_text}{context_after}"
            matches.append(
                SearchResult(
                    session_id=session_id,
                    turn_index=turn_index,
                    turn_type="llm",
                    location="context",
                    match_text=match_with_context,
                )
            )

        return matches

    # =========================================================================
    # Recursion Analysis (via Session Tree)
    # =========================================================================

    @property
    def agent_count(self) -> int:
        """Total number of agent sessions (including nested)."""
        return len(self._all_sessions)

    @property
    def max_agent_depth(self) -> int:
        """Maximum depth of agent nesting."""
        if not self._all_sessions:
            return 0
        return max(s.depth for s in self._all_sessions)

    def _get_method_counts(self) -> dict[str, int]:
        """Internal: Get invocation count for each agent method."""
        counts: dict[str, int] = {}
        for session in self._all_sessions:
            name = session.full_name
            counts[name] = counts.get(name, 0) + 1
        return counts

    async def get_method_counts(self) -> dict[str, int]:
        """Get invocation count for each agent method.

        Returns:
            Dict mapping "AgentName.method_name" to invocation count
        """
        return self._get_method_counts()

    async def get_recursion_pattern(self) -> str:
        """Identify the recursion pattern (self-recursion, mutual, etc.).

        Returns:
            Description string like "self-recursion (Agent.method)" or "mutual recursion (A <-> B)"
        """
        method_counts = await self.get_method_counts()
        unique_methods = len(method_counts)

        if unique_methods == 0:
            return "no agent calls"
        elif unique_methods == 1:
            method = list(method_counts.keys())[0]
            return f"self-recursion ({method})"
        elif unique_methods == 2 and self.agent_count >= 4:
            methods = list(method_counts.keys())
            return f"mutual recursion ({methods[0]} <-> {methods[1]})"
        else:
            return f"{unique_methods} methods involved"

    # Backward compat alias
    _get_recursion_pattern = get_recursion_pattern

    # =========================================================================
    # Navigation Helpers
    # =========================================================================

    def _find_first_error(self) -> tuple[AgentSession, int, ExecutionTurn] | None:
        """Internal: Find the first error in the trace."""
        # Sort sessions by start_time to find chronologically first error
        for session in sorted(self._all_sessions, key=lambda s: s.start_time):
            for i, turn in enumerate(session.turns):
                if isinstance(turn, ExecutionTurn) and turn.error:
                    return (session, i, turn)
        return None

    # =========================================================================
    # Timeline View
    # =========================================================================

    def _get_timeline(self, max_events: int = 50) -> str:
        """Internal: Get a chronological timeline of events across all sessions.

        Prefer get_overview() for call graph view.
        """
        events: list[tuple[int, str, str, str]] = []  # (time, span_id, type, summary)

        for session in self._all_sessions:
            # Session start
            events.append(
                (
                    session.start_time,
                    session.session_id,
                    "AGENT_START",
                    f"{session.full_name} (depth {session.depth})",
                )
            )

            # Turns within session
            for i, turn in enumerate(session.turns):
                if isinstance(turn, LLMTurn):
                    # Show tool names instead of just count
                    if turn.tool_calls:
                        tool_names = [tc.function_name for tc in turn.tool_calls]
                        tool_info = f" → {', '.join(tool_names)}"
                    else:
                        tool_info = ""
                    summary = f"LLM {len(turn.messages)} msgs{tool_info}"
                    # Estimate time from session start + turn order
                    t = session.start_time + (i * 1000000)  # rough ordering
                    # Use turn's span_id for unique identification
                    turn_id = _short_id(turn.span_id) if turn.span_id else turn.session_id
                    events.append((t, turn_id, "LLM", summary))
                else:
                    status = "ERR" if turn.error else "OK"
                    summary = f"Exec [{status}]"
                    if turn.error:
                        summary += f": {turn.error[:50]}..."
                    elif turn.returned_value is not None:
                        val_preview = str(turn.returned_value)[:40]
                        summary += f" returned: {val_preview}"
                    t = session.start_time + (i * 1000000)
                    # Use turn's own span_id if available, otherwise fall back to execution_id
                    turn_id = (
                        _short_id(turn.span_id)
                        if turn.span_id
                        else (
                            turn.execution_id
                            if turn.execution_id != "------"
                            else session.session_id
                        )
                    )
                    events.append((t, turn_id, "EXEC", summary))

            # Session end
            events.append(
                (
                    session.end_time,
                    session.session_id,
                    "AGENT_END",
                    f"{session.status}",
                )
            )

        # Sort by time
        events.sort(key=lambda x: x[0])

        # Format output
        lines = ["# Timeline", ""]
        for _, sid, etype, summary in events[:max_events]:
            lines.append(f"[{sid}] {etype}: {summary}")

        if len(events) > max_events:
            lines.append(f"... ({len(events) - max_events} more events)")

        # Navigation hint
        lines.append("")
        lines.append(
            f"→ {self._nav_hint_cmd('get_span(span_id)', '--raw <span_id>')} to see full details"
        )

        return "\n".join(lines)

    # =========================================================================
    # Public Timeline & Error Navigation
    # =========================================================================

    async def get_timeline(self, max_events: int = 50) -> str:
        """Get a chronological timeline of events across all sessions.

        Shows spans in order with timestamps and durations.
        Useful for understanding execution flow in long traces.

        Args:
            max_events: Maximum number of events to show (default 50).

        Returns:
            Formatted timeline of events.
        """
        return self._get_timeline(max_events)

    async def get_timeline_data(self, max_events: int = 50) -> TimelineData:
        """Structured timeline events for programmatic use.

        Returns:
            TimelineData with chronological events from the trace.
        """
        raw_events: list[tuple[int, str, str, str]] = []

        for session in self._all_sessions:
            raw_events.append(
                (
                    session.start_time,
                    session.session_id,
                    "AGENT_START",
                    f"{session.full_name} (depth {session.depth})",
                )
            )

            for i, turn in enumerate(session.turns):
                if isinstance(turn, LLMTurn):
                    tool_names = (
                        [tc.function_name for tc in turn.tool_calls] if turn.tool_calls else []
                    )
                    summary = f"LLM {len(turn.messages)} msgs"
                    if tool_names:
                        summary += f" → {', '.join(tool_names)}"
                    t = session.start_time + (i * 1000000)
                    turn_id = _short_id(turn.span_id) if turn.span_id else turn.session_id
                    raw_events.append((t, turn_id, "LLM", summary))
                else:
                    status = "ERR" if turn.error else "OK"
                    summary = f"Exec [{status}]"
                    if turn.error:
                        summary += f": {turn.error[:50]}..."
                    elif turn.returned_value is not None:
                        summary += f" returned: {str(turn.returned_value)[:40]}"
                    t = session.start_time + (i * 1000000)
                    turn_id = (
                        _short_id(turn.span_id)
                        if turn.span_id
                        else (
                            turn.execution_id
                            if turn.execution_id != "------"
                            else session.session_id
                        )
                    )
                    raw_events.append((t, turn_id, "EXEC", summary))

            raw_events.append(
                (session.end_time, session.session_id, "AGENT_END", f"{session.status}")
            )

        raw_events.sort(key=lambda x: x[0])

        events = [
            TimelineEvent(time_ns=time_ns, span_id=span_id, event_type=kind, summary=summary)
            for time_ns, span_id, kind, summary in raw_events[:max_events]
        ]

        return TimelineData(
            total_events=len(raw_events),
            max_events=max_events,
            events=events,
        )

    async def find_first_error(self) -> str:
        """Navigate to the first error in the trace.

        Returns formatted output for the turn where the first error occurred,
        along with navigation hints.

        Returns:
            Formatted error details or "No errors found" message.
        """
        result = self._find_first_error()
        if not result:
            return "No errors found in trace."

        session, turn_idx, turn = result

        lines = [
            "# First Error",
            "",
            f"**Location:** Session `{session.session_id}` ({session.full_name}), Turn {turn_idx}",
            f"**Error Type:** {turn.error_type or 'Unknown'}",
            "",
            "## Error Message",
            "```",
            turn.error or "No error message",
            "```",
            "",
            "## Code That Caused Error",
            "```python",
            turn.code,
            "```",
            "",
            "## Navigation",
            f"→ {self._nav_hint_turn(session.session_id, turn_idx)} for full turn context",
            f"→ {self._nav_hint(session.session_id)} for all turns in this session",
        ]

        return "\n".join(lines)

    async def find_first_error_data(self) -> dict[str, Any]:
        """Structured first error info for programmatic use."""
        result = self._find_first_error()
        if not result:
            return {"error": "No errors found in trace."}
        session, turn_idx, turn = result
        return {
            "session_id": session.session_id,
            "session_name": session.full_name,
            "turn_index": turn_idx,
            "error_type": turn.error_type,
            "error_message": turn.error,
            "code": turn.code,
        }

    # =========================================================================
    # Raw Span Access
    # =========================================================================

    async def find_span(self, span_id: str, *, json_output: bool = False) -> str:
        """Find a span by ID and show it with navigation breadcrumbs.

        Searches all sessions for a turn matching the span ID. Shows the turn
        with context about where it is in the trace (session, position, total
        turns) so an agent can navigate up/down.

        Args:
            span_id: Full span_id or prefix to search for.
            json_output: If True, return structured JSON.

        Returns:
            Turn details with navigation breadcrumbs, or raw span if not
            associated with a turn.
        """
        # Search sessions for the span
        for session in self._all_sessions:
            for i, turn in enumerate(session.turns):
                if turn.span_id and (turn.span_id == span_id or turn.span_id.startswith(span_id)):
                    total = len(session.turns)
                    sid = _short_id(session.session_id)
                    header = (
                        f"# Span {span_id[:8]} → session {sid} "
                        f"({session.agent_name}.{session.method_name}), "
                        f"turn {i} of {total}\n"
                    )
                    nav = "\n## Navigation\n"
                    nav += f"→ trace-explorer ... --session {sid}              # all turns in this session\n"
                    if i > 0:
                        nav += f"→ trace-explorer ... --session {sid} --turn {i - 1}  # previous turn\n"
                    if i < total - 1:
                        nav += f"→ trace-explorer ... --session {sid} --turn {i + 1}  # next turn\n"

                    if json_output:
                        data = await self.get_turn_data(session.session_id, i)
                        result = {
                            "span_id": span_id,
                            "session_id": session.session_id,
                            "session_short_id": sid,
                            "agent": f"{session.agent_name}.{session.method_name}",
                            "turn_index": i,
                            "total_turns": total,
                            "turn": data,
                        }
                        return json.dumps(result, indent=2, default=str)

                    return header + await self.get_turn(session.session_id, i) + nav

        # Fallback: check raw spans
        raw = await self.get_raw_span(span_id)
        if "not found" in raw.lower():
            return f"Span {span_id} not found in any session or raw spans."
        return f"# Span {span_id[:8]} (raw, not associated with a turn)\n{raw}"

    async def get_raw_span(self, span_id: str) -> str:
        """Get raw span data as formatted JSON.

        Useful for debugging trace structure or accessing attributes
        not exposed by the high-level API.

        Args:
            span_id: Full span_id or 6-char prefix.

        Returns:
            JSON-formatted span with all attributes, or error message.
        """
        if not self._raw_spans:
            return "No raw spans available (trace was loaded without span data)."

        # Build index if not exists
        if not hasattr(self, "_span_index"):
            self._span_index = {
                s.get("span_id", ""): s for s in self._raw_spans if s.get("span_id")
            }

        # Find span by full or partial ID
        matched_span = None
        matched_id = None

        for sid, span in self._span_index.items():
            if sid == span_id:
                matched_span = span
                matched_id = sid
                break
            if sid.startswith(span_id) or span_id.startswith(sid[:6]):
                matched_span = span
                matched_id = sid
                break

        if not matched_span or matched_id is None:
            # List available spans for debugging
            available = list(self._span_index.keys())[:10]
            hint = f"Available span IDs (first 10): {[s[:6] for s in available]}"
            return f"No span found matching '{span_id}'\n{hint}"

        # Format as indented JSON
        lines = [
            f"# Raw Span: {matched_id[:6]}",
            f"Full ID: {matched_id}",
            "",
            "```json",
            json.dumps(matched_span, indent=2, default=str),
            "```",
        ]

        return "\n".join(lines)

    async def get_raw_span_data(self, span_id: str) -> dict[str, Any]:
        """Structured raw span data (dict) or error."""
        if not self._raw_spans:
            return {"error": "No raw spans available (trace was loaded without span data)."}

        if not hasattr(self, "_span_index"):
            self._span_index = {
                s.get("span_id", ""): s for s in self._raw_spans if s.get("span_id")
            }

        for sid, span in self._span_index.items():
            if sid == span_id or sid.startswith(span_id) or span_id.startswith(sid[:6]):
                return span

        available = list(self._span_index.keys())[:10]
        return {
            "error": f"No span found matching '{span_id}'",
            "available": [s[:6] for s in available],
        }

    async def get_raw_spans(self, session_id: str) -> str:
        """Get all raw spans for a session.

        Returns spans in chronological order with their relationships.

        Args:
            session_id: Session ID (6-char or full).

        Returns:
            JSON-formatted list of spans for the session.
        """
        session = self._find_session(session_id)
        if not session:
            return f"Session not found: {session_id}"

        if not self._raw_spans:
            return "No raw spans available."

        # Find all spans related to this session
        session_span_id = session.span_id

        # Collect spans that are the session span or descendants
        related_spans = []
        for span in self._raw_spans:
            sid = span.get("span_id", "")
            parent_id = span.get("parent_span_id", "")

            # Include the session span itself
            if sid == session_span_id:
                related_spans.append(span)
            # Include spans that are children of the session span
            elif parent_id == session_span_id:
                related_spans.append(span)
            # Include spans that reference this session (generation/execution)
            elif sid in [t.span_id for t in session.turns if hasattr(t, "span_id")]:
                related_spans.append(span)

        if not related_spans:
            return f"No raw spans found for session {session_id}"

        # Sort by start_time
        related_spans.sort(key=lambda s: s.get("start_time", 0))

        lines = [
            f"# Raw Spans for Session {session.session_id}",
            f"Session: {session.full_name}",
            f"Found {len(related_spans)} spans",
            "",
        ]

        for span in related_spans:
            sid = span.get("span_id", "")[:6]
            name = span.get("name", "unnamed")
            kind = span.get("attributes", {}).get("openinference.span.kind", "")
            lines.append(f"## {sid} - {name} ({kind})")
            lines.append("```json")
            lines.append(json.dumps(span, indent=2, default=str))
            lines.append("```")
            lines.append("")

        return "\n".join(lines)

    # =========================================================================
    # Trace Comparison / Diff
    # =========================================================================

    async def compare(self, other: TraceExplorer) -> str:
        """Compare this trace with another trace.

        Useful for regression analysis - comparing a failing MR trace
        with a passing main branch trace.

        Compares:
        - Session count and structure
        - Call graph (agents called, order)
        - Turn-by-turn prompt content differences
        - First point of divergence

        Args:
            other: Another TraceExplorer instance to compare against.

        Returns:
            Formatted diff report.
        """
        return await type(self).diff(cast("TraceExplorer", self), other)

    async def compare_data(self, other: TraceExplorer) -> dict[str, Any]:
        """Structured comparison data for programmatic diffing."""
        return await type(self).diff_data(cast("TraceExplorer", self), other)

    @classmethod
    async def diff(cls, trace1: TraceExplorer, trace2: TraceExplorer) -> str:
        """Compare two traces and show differences.

        Args:
            trace1: First trace (typically the one being tested/MR).
            trace2: Second trace (typically the baseline/main).

        Returns:
            Formatted diff report showing:
            - Summary table with metrics
            - Call graph comparison
            - First divergence point
            - Prompt differences if any
        """
        lines = ["# Trace Comparison", ""]

        # File names
        file1 = Path(trace1.trace_file).name
        file2 = Path(trace2.trace_file).name

        # Get all sessions for comparison
        sessions1 = trace1._all_sessions
        sessions2 = trace2._all_sessions

        # Calculate totals
        total_turns1 = sum(len(s.turns) for s in sessions1)
        total_turns2 = sum(len(s.turns) for s in sessions2)

        # Determine status
        status1 = "ERROR" if any(s.status == "ERROR" for s in sessions1) else "OK"
        status2 = "ERROR" if any(s.status == "ERROR" for s in sessions2) else "OK"

        # Eval status if available
        eval_status1 = "N/A"
        eval_status2 = "N/A"
        if trace1.eval_result:
            eval_status1 = "PASS" if trace1.eval_result.passed else "FAIL"
        if trace2.eval_result:
            eval_status2 = "PASS" if trace2.eval_result.passed else "FAIL"

        # Summary table
        lines.append("## Summary")
        lines.append("")
        lines.append("| Metric | Trace 1 | Trace 2 |")
        lines.append("|--------|---------|---------|")
        lines.append(f"| File | {file1} | {file2} |")
        lines.append(f"| Sessions | {len(sessions1)} | {len(sessions2)} |")
        lines.append(f"| Total Turns | {total_turns1} | {total_turns2} |")
        lines.append(f"| Status | {status1} | {status2} |")
        lines.append(f"| Eval | {eval_status1} | {eval_status2} |")
        lines.append("")

        # Call graph comparison
        lines.append("## Call Graphs")
        lines.append("")

        # Build call graph summaries
        def _build_call_graph_lines(sessions: list[AgentSession], prefix: str = "") -> list[str]:
            result = []
            for session in sessions:
                status_mark = "[ERR]" if session.status == "ERROR" else "[OK]"
                turn_count = len(session.turns)
                duration = session.duration_ms
                indent = "  " * session.depth
                result.append(
                    f"{indent}├─ {session.full_name} ({turn_count}t, {duration:.0f}ms) {status_mark}"
                )
            return result

        graph1 = _build_call_graph_lines(sessions1)
        graph2 = _build_call_graph_lines(sessions2)

        lines.append("### Trace 1")
        lines.append("```")
        lines.extend(graph1 if graph1 else ["(no sessions)"])
        lines.append("```")
        lines.append("")

        lines.append("### Trace 2")
        lines.append("```")
        lines.extend(graph2 if graph2 else ["(no sessions)"])
        lines.append("```")
        lines.append("")

        # Find first divergence
        lines.append("## Divergence Analysis")
        lines.append("")

        # Match sessions by method name and position
        matched_pairs: list[tuple[AgentSession | None, AgentSession | None]] = []

        # Group by full_name
        by_name1: dict[str, list[AgentSession]] = {}
        by_name2: dict[str, list[AgentSession]] = {}

        for s in sessions1:
            by_name1.setdefault(s.full_name, []).append(s)
        for s in sessions2:
            by_name2.setdefault(s.full_name, []).append(s)

        all_names = set(by_name1.keys()) | set(by_name2.keys())

        for name in sorted(all_names):
            list1 = by_name1.get(name, [])
            list2 = by_name2.get(name, [])
            max_len = max(len(list1), len(list2))

            for i in range(max_len):
                s1 = list1[i] if i < len(list1) else None
                s2 = list2[i] if i < len(list2) else None
                matched_pairs.append((s1, s2))

        # Find first difference
        divergence_found = False
        for s1, s2 in matched_pairs:
            if s1 is None and s2 is not None:
                lines.append(
                    f"**Missing in Trace 1:** `{s2.full_name}` (session `{s2.session_id}`)"
                )
                divergence_found = True
                break
            elif s2 is None and s1 is not None:
                lines.append(
                    f"**Missing in Trace 2:** `{s1.full_name}` (session `{s1.session_id}`)"
                )
                divergence_found = True
                break
            elif s1 is not None and s2 is not None:
                # Compare turn counts
                if len(s1.turns) != len(s2.turns):
                    lines.append(f"**Turn Count Difference:** `{s1.full_name}`")
                    lines.append(f"- Trace 1: {len(s1.turns)} turns (session `{s1.session_id}`)")
                    lines.append(f"- Trace 2: {len(s2.turns)} turns (session `{s2.session_id}`)")
                    divergence_found = True
                    break

                # Compare turn-by-turn
                for i, (t1, t2) in enumerate(zip(s1.turns, s2.turns, strict=False)):
                    if type(t1) is not type(t2):
                        lines.append(f"**Turn Type Difference:** `{s1.full_name}` turn {i}")
                        lines.append(f"- Trace 1: {type(t1).__name__}")
                        lines.append(f"- Trace 2: {type(t2).__name__}")
                        divergence_found = True
                        break

                    if isinstance(t1, LLMTurn) and isinstance(t2, LLMTurn):
                        # Compare prompts for expression path differences
                        prompt_diffs = cls._find_prompt_diffs(t1, t2)
                        if prompt_diffs:
                            lines.append(f"**Prompt Difference:** `{s1.full_name}` turn {i}")
                            lines.append("")
                            for diff_desc in prompt_diffs[:3]:  # Limit to first 3
                                lines.append(f"- {diff_desc}")
                            lines.append("")
                            lines.append(
                                "→ Compare with "
                                f"`get_turn('{s1.session_id}', {i})` vs "
                                f"`get_turn('{s2.session_id}', {i})`"
                            )
                            divergence_found = True
                            break

                        # Compare tool calls
                        tc1 = [tc.function_name for tc in t1.tool_calls]
                        tc2 = [tc.function_name for tc in t2.tool_calls]
                        if tc1 != tc2:
                            lines.append(f"**Tool Call Difference:** `{s1.full_name}` turn {i}")
                            lines.append(f"- Trace 1: {tc1}")
                            lines.append(f"- Trace 2: {tc2}")
                            divergence_found = True
                            break

                    elif isinstance(t1, ExecutionTurn) and isinstance(t2, ExecutionTurn):
                        # Compare execution status
                        if (t1.error is not None) != (t2.error is not None):
                            lines.append(
                                f"**Execution Status Difference:** `{s1.full_name}` turn {i}"
                            )
                            lines.append(f"- Trace 1: {'ERROR' if t1.error else 'OK'}")
                            lines.append(f"- Trace 2: {'ERROR' if t2.error else 'OK'}")
                            divergence_found = True
                            break

                if divergence_found:
                    break

        if not divergence_found:
            if len(sessions1) == len(sessions2) and total_turns1 == total_turns2:
                lines.append("No structural differences found. Traces appear equivalent.")
            else:
                lines.append(
                    "Session/turn structures differ but no specific divergence point identified."
                )

        lines.append("")

        # Prompt expression differences (even if divergence found earlier)
        prompt_diffs = cls._collect_prompt_expr_diffs(matched_pairs)
        if prompt_diffs:
            lines.append("## Prompt Expression Differences")
            lines.append("")
            for item in prompt_diffs[:10]:
                lines.append(f"- `{item['session']}` turn {item['turn_index']}: {item['diff']}")
            if len(prompt_diffs) > 10:
                lines.append(f"... ({len(prompt_diffs) - 10} more)")
            lines.append("")

        # Navigation hints
        lines.append("## Next Steps")
        lines.append("")
        if sessions1:
            lines.append(f"- Trace 1: `get_session('{sessions1[0].session_id}')`")
        if sessions2:
            lines.append(f"- Trace 2: `get_session('{sessions2[0].session_id}')`")

        return "\n".join(lines)

    @classmethod
    async def diff_data(cls, trace1: TraceExplorer, trace2: TraceExplorer) -> dict[str, Any]:
        """Structured diff data for programmatic consumption."""
        sessions1 = trace1._all_sessions
        sessions2 = trace2._all_sessions
        total_turns1 = sum(len(s.turns) for s in sessions1)
        total_turns2 = sum(len(s.turns) for s in sessions2)
        status1 = "ERROR" if any(s.status == "ERROR" for s in sessions1) else "OK"
        status2 = "ERROR" if any(s.status == "ERROR" for s in sessions2) else "OK"
        eval_status1 = (
            "PASS"
            if trace1.eval_result and trace1.eval_result.passed
            else "FAIL"
            if trace1.eval_result
            else "N/A"
        )
        eval_status2 = (
            "PASS"
            if trace2.eval_result and trace2.eval_result.passed
            else "FAIL"
            if trace2.eval_result
            else "N/A"
        )

        def _call_graph_data(sessions: list[AgentSession]) -> list[dict[str, Any]]:
            return [
                {
                    "session_id": s.session_id,
                    "full_name": s.full_name,
                    "depth": s.depth,
                    "status": s.status,
                    "turn_count": len(s.turns),
                    "duration_ms": s.duration_ms,
                }
                for s in sessions
            ]

        # Build matched pairs for prompt diffs
        matched_pairs: list[tuple[AgentSession | None, AgentSession | None]] = []
        by_name1: dict[str, list[AgentSession]] = {}
        by_name2: dict[str, list[AgentSession]] = {}
        for s in sessions1:
            by_name1.setdefault(s.full_name, []).append(s)
        for s in sessions2:
            by_name2.setdefault(s.full_name, []).append(s)
        all_names = set(by_name1.keys()) | set(by_name2.keys())
        for name in sorted(all_names):
            list1 = by_name1.get(name, [])
            list2 = by_name2.get(name, [])
            max_len = max(len(list1), len(list2))
            for i in range(max_len):
                s1 = list1[i] if i < len(list1) else None
                s2 = list2[i] if i < len(list2) else None
                matched_pairs.append((s1, s2))

        prompt_diffs = cls._collect_prompt_expr_diffs(matched_pairs)

        return {
            "summary": {
                "file_1": Path(trace1.trace_file).name,
                "file_2": Path(trace2.trace_file).name,
                "sessions_1": len(sessions1),
                "sessions_2": len(sessions2),
                "total_turns_1": total_turns1,
                "total_turns_2": total_turns2,
                "status_1": status1,
                "status_2": status2,
                "eval_1": eval_status1,
                "eval_2": eval_status2,
            },
            "call_graphs": {
                "trace_1": _call_graph_data(sessions1),
                "trace_2": _call_graph_data(sessions2),
            },
            "prompt_expression_differences": prompt_diffs,
        }

    @classmethod
    def _find_prompt_diffs(cls, turn1: LLMTurn, turn2: LLMTurn) -> list[str]:
        """Find differences in prompt content between two LLM turns.

        Looks for:
        - Different expression paths in XML tags (e.g., expr="self.events[0].prompt")
        - Missing sections
        - Content differences

        Returns list of difference descriptions.
        """
        diffs = []

        # Extract XML expr attributes from both prompts
        def extract_expr_paths(messages: list[LLMMessage]) -> dict[str, set[str]]:
            paths: dict[str, set[str]] = {}
            for msg in messages:
                for match in re.finditer(r"<(\w+)[^>]*\bexpr=\"([^\"]+)\"", msg.content, re.DOTALL):
                    tag = match.group(1)
                    expr = match.group(2)
                    paths.setdefault(tag, set()).add(expr)
            return paths

        paths1 = extract_expr_paths(turn1.messages)
        paths2 = extract_expr_paths(turn2.messages)

        # Compare paths
        all_tags = set(paths1.keys()) | set(paths2.keys())

        for tag in sorted(all_tags):
            p1 = paths1.get(tag, set())
            p2 = paths2.get(tag, set())

            if p1 and p2:
                if p1 != p2:
                    diffs.append(f"`<{tag}>` expr differs: {sorted(p1)} vs {sorted(p2)}")
            elif p1 and not p2:
                diffs.append(f"`<{tag}>` present in Trace 1 only")
            elif p2 and not p1:
                diffs.append(f"`<{tag}>` present in Trace 2 only")

        # Compare message counts
        if len(turn1.messages) != len(turn2.messages):
            diffs.append(f"Message count: {len(turn1.messages)} vs {len(turn2.messages)}")

        return diffs

    @classmethod
    def _collect_prompt_expr_diffs(
        cls,
        matched_pairs: list[tuple[AgentSession | None, AgentSession | None]],
    ) -> list[dict[str, Any]]:
        """Collect prompt expr differences across matched sessions."""
        diffs: list[dict[str, Any]] = []
        for s1, s2 in matched_pairs:
            if not s1 or not s2:
                continue
            for i, (t1, t2) in enumerate(zip(s1.turns, s2.turns, strict=False)):
                if isinstance(t1, LLMTurn) and isinstance(t2, LLMTurn):
                    prompt_diffs = cls._find_prompt_diffs(t1, t2)
                    for diff in prompt_diffs:
                        diffs.append(
                            {
                                "session": s1.full_name,
                                "session_id_1": s1.session_id,
                                "session_id_2": s2.session_id,
                                "turn_index": i,
                                "diff": diff,
                            }
                        )
        return diffs

    # =========================================================================
    # Removed Methods (Historical Notes)
    # =========================================================================
    # what_went_wrong() - removed, use get_overview(concise=True) + get_errors() instead
