# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Overview, session, and turn formatting methods for TraceExplorer."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from aster.agentdoc import pformat as _pformat
from aster.trace_explorer._models import (
    AgentSession,
    EvalContextData,
    ExecutionTurn,
    LLMTurn,
    OverviewData,
    OverviewStats,
    RootSessionInfo,
    SessionData,
    SessionSummary,
    TurnInfo,
    _extract_failing_line,
    _first_code_line,
    _format_turn_status,
)
from aster.trace_explorer._parser import (
    _PYTHON_TOOL_NAMES,
    _io_value,
    _is_python_tool,
)

if TYPE_CHECKING:
    pass


class _TraceViewsMixin:
    """Overview, session, and turn presentation methods mixed into TraceExplorer."""

    if TYPE_CHECKING:
        _all_sessions: list[AgentSession]
        _raw_spans: list[dict[str, Any]]
        sessions: list[AgentSession]
        trace_file: str
        eval_result: EvalContextData | None
        benchmark_context: str | None

        def _find_session(self, session_id: str) -> AgentSession | None: ...
        def _nav_hint(self, session_id: str) -> str: ...
        def _nav_hint_turn(self, session_id: str, turn_idx: int) -> str: ...
        def _nav_hint_cmd(self, method: str, flag: str) -> str: ...

    # =========================================================================
    # Overview Methods
    # =========================================================================

    async def get_overview(self, *, concise: bool = True) -> str:
        """Get a high-level summary of the trace.

        Args:
            concise: If True, use compact formatting with smart truncation. If False, show full details.

        Returns a text summary showing:
        - Status (PASSED/FAILED) in title
        - Duration, session count, turn count, error count
        - Call graph with IN/OUT for each method
        - Eval result summary for root
        - Navigation hints for drilling down
        """
        if not self.sessions:
            return "No sessions found in trace."

        root = self.sessions[0]
        lines = []

        # Title with pass/fail status
        status_icon = ""
        if self.eval_result:
            passed = self.eval_result.passed
            if passed is not None:
                status_icon = "  [PASSED]" if passed else "  [FAILED]"

        # Use test_id from eval if available, otherwise use agent.method name
        title = f"{root.agent_name}.{root.method_name}()"
        if self.eval_result:
            test_id = self.eval_result.test_id
            if test_id:
                title = f"{test_id} - {root.agent_name}.{root.method_name}()"

        lines.append(f"# {title}{status_icon}")
        lines.append("")

        # Stats line
        total_duration = sum(s.duration_ms for s in self._all_sessions)
        total_turns = sum(len(s.turns) for s in self._all_sessions)
        runtime_errors = sum(1 for s in self._all_sessions if s.status != "OK")
        session_count = len(self._all_sessions)

        # Always use consistent format with 1 decimal place
        if concise:
            duration_str = (
                f"{total_duration / 1000:.1f}s"
                if total_duration >= 1000
                else f"{total_duration:.1f}ms"
            )
        else:
            duration_str = f"{total_duration:.1f}ms"

        # Build stats parts
        stats_parts = [
            f"Duration: {duration_str}",
            f"Sessions: {session_count}",
            f"Turns: {total_turns}",
        ]

        # Show runtime errors if any
        if runtime_errors > 0:
            stats_parts.append(f"Runtime Errors: {runtime_errors}")

        # Show eval status if available
        if self.eval_result:
            eval_passed = self.eval_result.passed
            if eval_passed is not None:
                eval_status = "PASSED" if eval_passed else "FAILED"
                stats_parts.append(f"Eval: {eval_status}")

        lines.append(" | ".join(stats_parts))
        lines.append("")

        # Call graph with IN/OUT
        lines.append("## Call Graph")
        lines.extend(self._format_call_graph(concise=concise))
        lines.append("")

        # Navigation hints
        lines.append("## Navigation")
        if concise:
            lines.append(
                f"→ {self._nav_hint_cmd('get_overview(concise=False)', '-v')} - Full I/O details"
            )
        lines.append(f"→ {self._nav_hint(root.session_id[:6])} - Root session details")
        if self.eval_result:
            lines.append(
                f"→ {self._nav_hint_cmd('get_eval_context()', '--eval')} - Full eval comparison"
            )
        if runtime_errors > 0:
            lines.append(f"→ {self._nav_hint_cmd('get_errors()', '--errors')} - All errors")

        return "\n".join(lines)

    async def get_overview_data(self) -> OverviewData | None:
        """Structured overview data for programmatic use.

        Returns:
            OverviewData with trace overview, or None if no sessions found.
        """
        if not self.sessions:
            return None

        root = self.sessions[0]
        total_duration = sum(s.duration_ms for s in self._all_sessions)
        total_turns = sum(len(s.turns) for s in self._all_sessions)
        runtime_errors = sum(1 for s in self._all_sessions if s.status != "OK")

        return OverviewData(
            trace_file=self.trace_file,
            root=RootSessionInfo(
                agent_name=root.agent_name,
                method_name=root.method_name,
                session_id=root.session_id,
            ),
            stats=OverviewStats(
                duration_ms=total_duration,
                session_count=len(self._all_sessions),
                turn_count=total_turns,
                runtime_errors=runtime_errors,
                eval_passed=self.eval_result.passed if self.eval_result else None,
            ),
            call_graph=self._build_call_graph_data(),
            sessions=[self._build_session_summary(s) for s in self._all_sessions],
            eval_result=self.eval_result,
            benchmark_context=self.benchmark_context,
        )

    def _get_session_error(self, session: AgentSession) -> str | None:
        """Extract error message from a session."""
        # Check span-level error message first (most reliable for generation errors)
        if session.error_message:
            return session.error_message

        # Check if result contains an error message
        if isinstance(session.result, dict) and "error" in session.result:
            return session.result["error"]

        # Check execution turns for errors
        error_turns = session.get_error_turns()
        if error_turns:
            return error_turns[-1].error

        # Look for error in ancestor sessions that mentions this method
        for ancestor in self._all_sessions:
            if isinstance(ancestor.result, dict) and "error" in ancestor.result:
                ancestor_error = ancestor.result["error"]
                if session.method_name in ancestor_error:
                    return ancestor_error

        return None

    def _get_descendants(self, session: AgentSession) -> list[AgentSession]:
        """Get all descendants of a session."""
        descendants = []
        for child in session.children:
            descendants.append(child)
            descendants.extend(self._get_descendants(child))
        return descendants

    def _build_call_graph_data(self) -> list[dict[str, Any]]:
        """Build a structured call graph list for JSON output."""
        return [
            {
                "session_id": s.session_id,
                "full_name": s.full_name,
                "depth": s.depth,
                "status": s.status,
                "turn_count": len(s.turns),
                "duration_ms": s.duration_ms,
                "parent_session_id": s.parent_session_id,
            }
            for s in self._all_sessions
        ]

    def _format_call_graph(self, concise: bool = True) -> list[str]:
        """Format sessions as a tree-style call graph with IN/OUT details.

        Args:
            concise: If True, use compact formatting. If False, show full details with indentation.

        Produces output like (concise=True):
            RouterTestWrapper.process [45bdba] ───────────────────  6279.0ms [ERR]
              IN:  user_message='...', values=[1, 2, 3, 4, 5]
              OUT: {'agents_called': ['Transformer', 'Validator'], 'results': {dict: 2 items}}
              EVAL: [FAIL] 0.0 - Transformer output mismatch
            ├── TransformerSubAgent.transform [c4f60c] ───────────  1307.0ms [OK]
            │   IN:  [1, 2, 3, 4, 5], format='CSV and validate'
            │   OUT: 'Unsupported format: CSV and validate'  ⚠️
            └── ValidatorSubAgent.validate [973b70] ──────────────  2280.0ms [OK]
                IN:  [1, 2, 3, 4, 5]
                OUT: {'all_positive': True, ...}
        """
        lines = []

        # Build parent->children map using explicit parent_session_id
        children_map: dict[str | None, list[AgentSession]] = {}
        for session in self._all_sessions:
            parent = session.parent_session_id
            if parent not in children_map:
                children_map[parent] = []
            children_map[parent].append(session)

        # Sort children by start_time for chronological order
        for children in children_map.values():
            children.sort(key=lambda s: s.start_time)

        def render_session(
            session: AgentSession, prefix: str, is_last: bool, is_root: bool
        ) -> None:
            """Render a single session and its children recursively."""
            # Determine status - check both session.status and result['success'] if available
            is_ok = session.status == "OK"
            if is_ok and isinstance(session.result, dict):
                is_ok = session.result.get("success", True)
            status_label = "[OK]" if is_ok else "[ERR]"
            duration = f"{session.duration_ms:.1f}ms"
            turn_count = len(session.turns)

            # Build the session line
            method = f"{session.agent_name}.{session.method_name}"
            label = f"{method} [{session.session_id[:6]}]"

            # Tree connector
            if is_root:
                connector = ""
            elif is_last:
                connector = "└── "
            else:
                connector = "├── "

            # Calculate padding for alignment (target ~60 chars before duration)
            base_len = len(prefix) + len(connector) + len(label)
            min_dashes = 3
            target_width = 55
            dash_count = max(min_dashes, target_width - base_len)
            dashes = "─" * dash_count

            # Format: "method [id] ─── 5t  1234.0ms [OK]"
            line = (
                f"{prefix}{connector}{label} {dashes} {turn_count:>2}t {duration:>8} {status_label}"
            )
            lines.append(line)

            # Format input/output with proper tree continuation
            # Use box-drawing │ for tree continuation, plain indent for last/root
            has_children = (
                session.session_id in children_map and len(children_map[session.session_id]) > 0
            )
            if is_root and has_children:
                # Root with children: use │ to show tree continues
                io_prefix = "│ "
            elif is_root:
                # Root without children: just indent
                io_prefix = "  "
            elif is_last:
                # Last child: no continuation line
                io_prefix = "  "
            else:
                # Non-last child: show continuation
                io_prefix = "│ "
            indent = prefix + io_prefix

            # Input
            input_data = self._get_session_input(session)
            if input_data is not None:
                if concise:
                    # Concise: format as param=value, param2=value2 (no dict braces)
                    input_str = self._format_params_compact(input_data, max_str=60)
                else:
                    # Verbose: show much more detail (~10-20x more tokens)
                    input_str = _pformat(input_data, max_string=1200, max_length=100, max_depth=6)
                    input_str = " ".join(input_str.split())
                lines.append(f"{indent}IN:  {input_str}")

            # Output
            output_data = session.result
            if output_data is not None:
                output_str = self._format_value_smart(output_data, concise=concise)
                lines.append(f"{indent}OUT: {output_str}")

            # Error info for failed sessions
            if session.status != "OK":
                error_msg = self._get_session_error(session)
                # Show error if we found one
                if error_msg:
                    if concise and len(error_msg) > 100:
                        error_msg = error_msg[:100] + "..."
                    elif not concise and len(error_msg) > 1000:
                        # Verbose: show up to 1000 chars (10x concise limit)
                        error_msg = error_msg[:1000] + "..."
                    lines.append(f"{indent}ERR: {error_msg}")

            # Eval info (only for root)
            if is_root and self.eval_result:
                passed = self.eval_result.passed
                if passed is not None:
                    eval_label = "[PASS]" if passed else "[FAIL]"
                    scores = self.eval_result.scores

                    # Find the most relevant scorer to show:
                    # - If overall failed, show first failing scorer's name + reasoning
                    # - Otherwise show first passing scorer
                    score_summary = ""
                    if scores:
                        target_scorer_name = None
                        target_scorer = None

                        if not passed:
                            # Find first failed scorer
                            for name, scorer_data in scores.items():
                                if not scorer_data.passed:
                                    target_scorer_name = name
                                    target_scorer = scorer_data
                                    break

                        if target_scorer is None:
                            # Use first scorer
                            target_scorer_name = next(iter(scores.keys())) if scores else None
                            target_scorer = (
                                scores.get(target_scorer_name) if target_scorer_name else None
                            )

                        if target_scorer:
                            score_val = target_scorer.score
                            reasoning = target_scorer.reasoning or ""

                            if concise and reasoning:
                                # Concise: show reasoning only if short and clear
                                # Skip if it's a long JSON dump or starts with complex output
                                if len(reasoning) < 80 and not reasoning.startswith(("{", "[")):
                                    score_summary = (
                                        f"{score_val} ({target_scorer_name}) - {reasoning}"
                                    )
                                else:
                                    # Too long/complex, just show score
                                    score_summary = f"{score_val} ({target_scorer_name})"
                            elif reasoning and not concise:
                                # Verbose: show more reasoning (up to 800 chars, ~10x concise limit)
                                if len(reasoning) > 800:
                                    reasoning = reasoning[:800] + "..."
                                score_summary = f"{score_val} ({target_scorer_name})\n{indent}        {reasoning}"
                            else:
                                score_summary = f"{score_val} ({target_scorer_name})"

                    lines.append(f"{indent}EVAL: {eval_label} {score_summary}")

            # Get children of this session
            children = children_map.get(session.session_id, [])
            for i, child in enumerate(children):
                child_is_last = i == len(children) - 1
                # Update prefix for children
                if is_root:
                    child_prefix = ""
                elif is_last:
                    child_prefix = prefix + "    "
                else:
                    child_prefix = prefix + "│   "
                render_session(child, child_prefix, child_is_last, is_root=False)

        # Render root sessions (those without a parent)
        root_sessions = children_map.get(None, [])
        for i, root in enumerate(root_sessions):
            is_last = i == len(root_sessions) - 1
            render_session(root, "", is_last, is_root=True)

        return lines

    def _get_session_input(self, session: AgentSession) -> dict[str, Any] | None:
        """Extract input data from session's args and kwargs.

        Parses method_signature to get real parameter names instead of arg0, arg1.

        Returns:
            Combined args and kwargs as a dict with proper param names, or None if no input.
        """
        if not session.args and not session.kwargs:
            return None

        # Parse method_signature to get parameter names
        # Format: "method_name(param1: type, param2: type, ...) -> ReturnType"
        param_names = self._parse_param_names(session.method_signature)

        # Combine args and kwargs
        result = {}

        # Add positional args with proper names
        for i, arg in enumerate(session.args):
            if i == 0 and arg is not None:
                # Skip 'self' argument if it looks like an object
                if hasattr(arg, "__dict__"):
                    continue
            # Use parsed param name if available, else fallback to arg{i}
            if i < len(param_names):
                param_name = param_names[i]
            else:
                param_name = f"arg{i}"
            result[param_name] = arg

        # Add kwargs (these already have proper names)
        result.update(session.kwargs)

        return result if result else None

    def _parse_param_names(self, method_signature: str) -> list[str]:
        """Parse parameter names from a method signature.

        Examples:
            "find_rules(question: str) -> dict" -> ["question"]
            "compute_answer(q: str, g: str, h: str = '') -> R" -> ["q", "g", "h"]
        """
        if not method_signature:
            return []

        # Find the part between ( and )
        paren_start = method_signature.find("(")
        paren_end = method_signature.rfind(")")
        if paren_start == -1 or paren_end == -1 or paren_end <= paren_start:
            return []

        params_str = method_signature[paren_start + 1 : paren_end]
        if not params_str.strip():
            return []

        # Split by comma, but be careful of nested types like dict[str, int]
        params = []
        depth = 0
        current = ""
        for char in params_str:
            if char in "[{(":
                depth += 1
                current += char
            elif char in "]})":
                depth -= 1
                current += char
            elif char == "," and depth == 0:
                params.append(current.strip())
                current = ""
            else:
                current += char
        if current.strip():
            params.append(current.strip())

        # Extract just the parameter name (before : or =)
        names = []
        for param in params:
            # Skip 'self' parameter
            param = param.strip()
            if param == "self" or param.startswith("self,"):
                continue
            # Extract name before : or =
            name = param.split(":")[0].split("=")[0].strip()
            if name and name != "self":
                names.append(name)

        return names

    def _format_params_compact(self, params: dict[str, Any], max_str: int = 60) -> str:
        """Format parameters compactly as param=value, param2=value2.

        More readable than {'param': value} dict format.

        TODO: Simplify when _pformat supports __class__ handling natively.
        """
        if not params:
            return ""

        parts = []
        for name, value in params.items():
            # Format the value
            if isinstance(value, str):
                # Truncate long strings
                if len(value) > max_str:
                    val_str = repr(value[:max_str]) + f"+{len(value) - max_str}"
                else:
                    val_str = repr(value)
            elif isinstance(value, dict):
                # Handle Pydantic-style dicts with __class__
                if "__class__" in value:
                    class_name = value.get("__class__", "")
                    fields = {k: v for k, v in value.items() if k != "__class__"}
                    if len(fields) <= 2:
                        inner_parts = []
                        for k, v in fields.items():
                            v_str = _pformat(v, max_string=40, max_length=3, max_depth=1)
                            v_str = " ".join(v_str.split())
                            if len(v_str) > 50:
                                v_str = v_str[:50] + "..."
                            inner_parts.append(f"{k}={v_str}")
                        val_str = f"{class_name}({', '.join(inner_parts)})"
                    else:
                        val_str = f"{class_name}(...)"
                # Show dict keys only for compactness
                elif len(value) <= 3:
                    val_str = _pformat(value, max_string=max_str, max_length=5, max_depth=2)
                    val_str = " ".join(val_str.split())
                else:
                    keys = list(value.keys())[:3]
                    val_str = (
                        "{" + ", ".join(repr(k) for k in keys) + f", ... +{len(value) - 3}" + "}"
                    )
            elif isinstance(value, (list, tuple)):
                val_str = _pformat(value, max_string=max_str, max_length=5, max_depth=2)
                val_str = " ".join(val_str.split())
            else:
                val_str = _pformat(value, max_string=max_str, max_length=5, max_depth=2)
                val_str = " ".join(val_str.split())

            parts.append(f"{name}={val_str}")

        return ", ".join(parts)

    def _format_value_smart(self, value: Any, *, concise: bool = True) -> str:
        """Format a value smartly, handling Pydantic-style dicts with __class__.

        If dict has '__class__' key, format as: ClassName(key=val, ...)
        Otherwise use standard _pformat.

        TODO: Remove this custom handling when _pformat is updated to natively
        handle __class__ keys in Pydantic-serialized dicts. See agentdoc issue #XX.
        """
        if isinstance(value, dict) and "__class__" in value:
            # Extract class name and format nicely
            class_name = value.get("__class__", "")
            # Filter out __class__ for display
            fields = {k: v for k, v in value.items() if k != "__class__"}

            if concise:
                # Format as ClassName(key=val, key2=val2)
                parts = []
                for k, v in fields.items():
                    if isinstance(v, str):
                        if len(v) > 60:
                            v_str = repr(v[:60]) + f"+{len(v) - 60}"
                        else:
                            v_str = repr(v)
                    elif isinstance(v, dict):
                        if "__class__" in v:
                            # Nested Pydantic: just show class name
                            v_str = v.get("__class__", "{...}")
                        elif len(v) <= 2:
                            v_str = _pformat(v, max_string=40, max_length=3, max_depth=1)
                            v_str = " ".join(v_str.split())
                        else:
                            v_str = "{...}"
                    elif isinstance(v, (list, tuple)):
                        if len(v) <= 2:
                            v_str = _pformat(v, max_string=40, max_length=3, max_depth=1)
                            v_str = " ".join(v_str.split())
                        else:
                            v_str = f"[{len(v)} items]"
                    else:
                        v_str = _pformat(v, max_string=60, max_length=3, max_depth=1)
                        v_str = " ".join(v_str.split())
                    parts.append(f"{k}={v_str}")
                return f"{class_name}({', '.join(parts)})"
            else:
                # Verbose: show full content (~10-20x limits) but still use class name prefix
                fields_str = _pformat(fields, max_string=1200, max_length=100, max_depth=6)
                fields_str = " ".join(fields_str.split())
                return f"{class_name}({fields_str})"

        # Non-Pydantic values: use standard formatting
        if concise:
            result = _pformat(value, max_string=80, max_length=5, max_depth=2)
        else:
            # Verbose: ~10-20x truncation limits
            result = _pformat(value, max_string=1200, max_length=100, max_depth=6)
        return " ".join(result.split())

    def _get_session_output_preview(self, session: AgentSession, max_len: int = 80) -> str | None:
        """Extract output preview from session's return_result call or last execution."""
        # First, look for return_result tool calls in raw spans within this session's time range
        for span in self._raw_spans:
            if span.get("name", "").startswith("tool_execution.return_result"):
                span_start = span.get("start_time", 0)
                if session.start_time <= span_start <= session.end_time:
                    # Found a return_result call within this session (OI-first)
                    args = _io_value(span.get("attributes", {}), "input.value", "tool.arguments")
                    if args:
                        try:
                            args_dict = json.loads(args)
                            result = args_dict.get("result", "")
                            if result:
                                if len(result) > max_len:
                                    return result[:max_len] + "..."
                                return result
                        except json.JSONDecodeError, TypeError:
                            pass

        # Fallback: look at execution turns for errors or meaningful output
        for turn in reversed(session.turns):
            if isinstance(turn, ExecutionTurn):
                if turn.error:
                    return f"ERROR: {turn.error.split(chr(10))[0][:max_len]}"
        return None

    # =========================================================================
    # Session Navigation
    # =========================================================================

    def _build_session_summary(self, session: AgentSession) -> SessionSummary:
        """Build summary for a single session."""
        llm_count = sum(1 for t in session.turns if isinstance(t, LLMTurn))
        exec_count = sum(1 for t in session.turns if isinstance(t, ExecutionTurn))

        # Aggregate token counts across all LLM turns
        total_prompt = 0
        total_completion = 0
        for t in session.turns:
            if isinstance(t, LLMTurn) and t.token_counts:
                total_prompt += t.token_counts.get("prompt", 0)
                total_completion += t.token_counts.get("completion", 0)

        result_preview = None
        if session.result:
            result_str = str(session.result)
            result_preview = result_str[:80] + "..." if len(result_str) > 80 else result_str

        return SessionSummary(
            session_id=session.session_id,
            agent_name=session.agent_name,
            method_name=session.method_name,
            status=session.status,
            turn_count=len(session.turns),
            llm_turns=llm_count,
            execution_turns=exec_count,
            duration_ms=session.duration_ms,
            parent_session_id=session.parent_session_id,
            has_children=len(session.children) > 0,
            result_preview=result_preview,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
        )

    async def get_session(
        self, session_id: str, *, concise: bool = False, include_reasoning: bool = True
    ) -> str:
        """Get detailed execution info about a specific session.

        Shows how a method executed: turns, tool calls, reasoning, errors.
        Answer: "How did this method work? What decisions were made?"

        Args:
            session_id: The 6-character session ID
            concise: If True, truncate long content. If False, show full details.

        Returns:
            Detailed session info including all turns with reasoning
        """
        session = self._find_session(session_id)
        if not session:
            return (
                f"Session '{session_id}' not found. Use get_overview() to see available sessions."
            )

        lines = []

        # Context header - what trace is this from?
        root = self.sessions[0] if self.sessions else None
        trace_name = ""
        if self.eval_result:
            trace_name = self.eval_result.test_id or ""
        if not trace_name and root:
            trace_name = f"{root.agent_name}.{root.method_name}()"

        # Overall trace status
        trace_status = ""
        if self.eval_result:
            passed = self.eval_result.passed
            if passed is not None:
                trace_status = "[PASSED]" if passed else "[FAILED]"

        # Build context header
        lines.append(f"# Trace: {trace_name} {trace_status}")
        if session.parent_session_id:
            lines.append(f"# Context: Child of session [{session.parent_session_id}]")
        else:
            lines.append("# Context: Root session")
        lines.append("")

        # Status
        is_ok = session.status == "OK"
        if is_ok and isinstance(session.result, dict):
            is_ok = session.result.get("success", True)
        status_label = "[OK]" if is_ok else "[ERR]"

        # Counts
        total_turns = len(session.turns)
        duration = f"{session.duration_ms:.1f}ms"

        # Build header line matching call graph format:
        # "Agent.method [id] (STRATEGY) ────────  5t  1234.0ms [OK]"
        method = f"{session.agent_name}.{session.method_name}"
        strategy_label = f" ({session.strategy})" if session.strategy else ""
        label = f"{method} [{session.session_id[:6]}]{strategy_label}"
        target_width = 55
        dash_count = max(3, target_width - len(label))
        dashes = "─" * dash_count

        lines.append(f"{label} {dashes} {total_turns:>2}t {duration:>8} {status_label}")

        # Input line (same as call graph IN:)
        input_data = self._get_session_input(session)
        if input_data:
            if concise:
                input_str = self._format_params_compact(input_data, max_str=80)
            else:
                input_str = _pformat(input_data, max_string=800, max_length=50, max_depth=5)
                input_str = " ".join(input_str.split())  # Collapse to single line
            lines.append(f"IN:  {input_str}")

        # Output line (same as call graph OUT:)
        if session.result is not None:
            output_str = self._format_value_smart(session.result, concise=concise)
            lines.append(f"OUT: {output_str}")

        # Error info for failed sessions
        if session.status != "OK":
            error_msg = self._get_session_error(session)
            if error_msg:
                error_msg = _pformat(error_msg, max_string=100 if concise else 500)
                lines.append(f"ERR: {error_msg}")

        lines.append("")

        # Execution section - turn-by-turn details with XML structure
        lines.extend(
            self._format_session_execution(
                session, concise=concise, include_reasoning=include_reasoning
            )
        )

        # Navigation
        lines.append("")
        lines.append("## Navigation")
        if session.turns:
            lines.append(
                f"→ {self._nav_hint_turn(session.session_id[:6], 0)} - Full LLM context at turn 0"
            )
            if not is_ok:
                # Find first error turn
                for i, turn in enumerate(session.turns):
                    if isinstance(turn, ExecutionTurn) and turn.error:
                        lines.append(
                            f"→ {self._nav_hint_turn(session.session_id[:6], i)} - Error details"
                        )
                        break

        return "\n".join(lines)

    async def get_session_data(self, session_id: str) -> SessionData:
        """Structured session data for programmatic use.

        Returns:
            SessionData with session summary and turns.

        Raises:
            ValueError: If the session is not found.
        """
        session = self._find_session(session_id)
        if not session:
            raise ValueError(f"Session '{session_id}' not found.")

        summary = self._build_session_summary(session)
        turns = [
            self._build_turn_info(session.session_id, i, t) for i, t in enumerate(session.turns)
        ]
        return SessionData(session=summary, turns=turns)

    def _format_session_turns_summary(
        self, session: AgentSession, *, include_reasoning: bool = True
    ) -> list[str]:
        """Format session turns as one-line summaries (concise mode).

        Format: Turn N: [TYPE] code_preview → STATUS (duration)
        """
        lines = []
        lines.append(f"## Turns ({len(session.turns)} total)")

        turn_num = 0
        i = 0
        while i < len(session.turns):
            turn = session.turns[i]
            next_turn = session.turns[i + 1] if i + 1 < len(session.turns) else None

            if isinstance(turn, LLMTurn):
                exec_turn = next_turn if isinstance(next_turn, ExecutionTurn) else None
                duration = (turn.duration_ms or 0) + (
                    (exec_turn.duration_ms or 0) if exec_turn else 0
                )
                error = exec_turn.error if exec_turn else None
                status = _format_turn_status(error)
                reasoning_marker = (
                    " [reasoning]" if include_reasoning and turn.reasoning_content else ""
                )

                # Determine turn type based on tool_call_id pattern
                if exec_turn and exec_turn.tool_call_id.startswith("prefill"):
                    turn_type = "PREFILL"
                else:
                    turn_type = "EXECUTE"

                # Get code preview from the tool call
                code_preview = ""
                if turn.tool_calls:
                    tc = turn.tool_calls[0]
                    if _is_python_tool(tc.function_name):
                        try:
                            args = json.loads(tc.arguments)
                            code = args.get("code", "") if isinstance(args, dict) else ""
                            # When the turn errored, prefer the failing line extracted from
                            # the error message (e.g. "Cell In[N], line M\n    <code>").
                            # Fall back to the first meaningful code line.
                            if error:
                                code_preview = _extract_failing_line(error) or _first_code_line(
                                    code
                                )
                            else:
                                code_preview = _first_code_line(code)
                        except json.JSONDecodeError, TypeError:
                            pass
                    elif tc.function_name == "return_result":
                        code_preview = "return_result(...)"
                    else:
                        code_preview = f"{tc.function_name}(...)"
                elif turn.response and turn.response.strip():
                    # Text response (no tool call)
                    resp = turn.response.strip().split("\n")[0]
                    if len(resp) > 50:
                        code_preview = resp[:47] + "..."
                    else:
                        code_preview = resp

                # Token info for the summary line
                tok_str = ""
                if turn.token_counts:
                    p = turn.token_counts.get("prompt", 0)
                    c = turn.token_counts.get("completion", 0)
                    tok_str = f", {p}→{c}tok"

                lines.append(
                    f"  Turn {turn_num}: [{turn_type}]{reasoning_marker} {code_preview} → {status} ({duration:.0f}ms{tok_str})"
                )

                turn_num += 1
                if exec_turn:
                    i += 2
                else:
                    i += 1
            else:
                # Standalone execution turn (rare)
                exec_turn = turn
                error = exec_turn.error
                status = _format_turn_status(error)
                if error:
                    code_preview = _extract_failing_line(error) or _first_code_line(
                        exec_turn.code or ""
                    )
                else:
                    code_preview = _first_code_line(exec_turn.code or "")
                lines.append(f"  Turn {turn_num}: [EXEC] {code_preview} → {status}")
                turn_num += 1
                i += 1

        return lines

    def _format_session_execution(
        self,
        session: AgentSession,
        *,
        concise: bool = True,
        include_reasoning: bool = True,
    ) -> list[str]:
        """Format session turns as XML mirroring OpenAI message format.

        Args:
            session: The session to format
            concise: If True, show one-line summaries per turn. If False, show full XML content.

        Uses actual roles from messages and function names from tool calls.
        """
        lines = []

        # Concise mode: show one-line summaries per turn
        if concise:
            return self._format_session_turns_summary(session, include_reasoning=include_reasoning)

        max_len = 5000  # Full content in verbose mode

        def trunc(text: str) -> str:
            if len(text) > max_len:
                return text[:max_len] + f"... (+{len(text) - max_len} chars)"
            return text

        def indent(content: str, prefix: str) -> list[str]:
            return [f"{prefix}{line}" for line in content.split("\n")]

        def format_args(args_json: str, tool_name: str) -> str:
            """Parse and format tool arguments. Extract code for readability."""
            try:
                args = json.loads(args_json)
                # Extract Python cell code for readability
                if _is_python_tool(tool_name) and isinstance(args, dict) and "code" in args:
                    return args["code"]
                return _pformat(args, max_string=200 if concise else 5000)
            except json.JSONDecodeError, TypeError:
                return args_json

        def format_exec_output(exec_turn: ExecutionTurn) -> str | None:
            """Get execution output: error, stdout, or returned_value."""
            if exec_turn.error:
                return exec_turn.error
            if exec_turn.stdout and exec_turn.stdout.strip():
                return exec_turn.stdout.strip()
            if exec_turn.returned_value is not None:
                return _pformat(exec_turn.returned_value, max_string=200 if concise else 5000)
            return None

        turn_num = 0
        shown_messages = False
        i = 0
        while i < len(session.turns):
            turn = session.turns[i]
            next_turn = session.turns[i + 1] if i + 1 < len(session.turns) else None

            if isinstance(turn, LLMTurn):
                exec_turn = next_turn if isinstance(next_turn, ExecutionTurn) else None
                duration = (turn.duration_ms or 0) + (
                    (exec_turn.duration_ms or 0) if exec_turn else 0
                )
                # Turn status: whether this turn's execution had an error (not the overall session status)
                turn_status = "[ERR]" if (exec_turn and exec_turn.error) else "[OK]"

                # Token counts from the LLM generation
                tokens_str = ""
                if turn.token_counts:
                    prompt = turn.token_counts.get("prompt", 0)
                    completion = turn.token_counts.get("completion", 0)
                    tokens_str = f' tokens="{prompt}→{completion}"'

                lines.append(
                    f'<turn n="{turn_num}" duration="{duration:.1f}ms"{tokens_str} status="{turn_status}">'
                )

                # Show messages once (first LLMTurn) - skip system messages
                if turn.messages and not shown_messages:
                    shown_messages = True
                    for msg in turn.messages:
                        # Skip system messages and empty messages without tool_calls
                        if msg.role == "system":
                            continue
                        if not msg.content and not msg.tool_calls:
                            continue

                        # Tool response messages get special formatting
                        if msg.role == "tool":
                            id_attr = f' id="{msg.tool_call_id}"' if msg.tool_call_id else ""
                            lines.append(f"  <tool_response{id_attr}>")
                            if msg.content:
                                lines.extend(indent(trunc(msg.content.strip()), "    "))
                            lines.append("  </tool_response>")
                        else:
                            lines.append(f"  <{msg.role}>")
                            if msg.content:
                                lines.extend(indent(trunc(msg.content.strip()), "    "))

                            # Show tool_calls for assistant messages
                            for tc in msg.tool_calls:
                                id_attr = f' id="{tc.tool_call_id}"' if tc.tool_call_id else ""
                                lines.append(f'    <tool_call name="{tc.function_name}"{id_attr}>')
                                lines.extend(
                                    indent(
                                        trunc(format_args(tc.arguments, tc.function_name)), "      "
                                    )
                                )
                                lines.append("    </tool_call>")

                            lines.append(f"  </{msg.role}>")

                # Assistant response (from this turn's LLM call)
                has_response = turn.response and turn.response.strip()
                has_reasoning = include_reasoning and bool(turn.reasoning_content.strip())
                has_tool_calls = bool(turn.tool_calls)

                if has_response or has_reasoning or has_tool_calls:
                    lines.append("  <assistant>")

                    if has_reasoning:
                        lines.append("    <reasoning>")
                        lines.extend(indent(trunc(turn.reasoning_content.strip()), "      "))
                        lines.append("    </reasoning>")

                    # Text response (if any)
                    if has_response:
                        lines.extend(indent(trunc(turn.response.strip()), "    "))

                    # Tool calls with actual function names
                    # Use exec_turn's tool_call_id if available (LLM output doesn't have it)
                    for i_tc, tc in enumerate(turn.tool_calls):
                        # Get ID from tc if available, otherwise from exec_turn (for single tool call)
                        tc_id = tc.tool_call_id
                        if not tc_id and exec_turn and i_tc == 0:
                            tc_id = exec_turn.tool_call_id
                        id_attr = f' id="{tc_id}"' if tc_id else ""
                        lines.append(f'    <tool_call name="{tc.function_name}"{id_attr}>')
                        lines.extend(
                            indent(trunc(format_args(tc.arguments, tc.function_name)), "      ")
                        )
                        lines.append("    </tool_call>")

                    lines.append("  </assistant>")

                # Execution result as tool_response
                if exec_turn:
                    output = format_exec_output(exec_turn)
                    if output:
                        exec_status = "[ERR]" if exec_turn.error else "[OK]"
                        id_attr = (
                            f' id="{exec_turn.tool_call_id}"' if exec_turn.tool_call_id else ""
                        )
                        lines.append(f'  <tool_response{id_attr} status="{exec_status}">')
                        lines.extend(indent(trunc(output), "    "))
                        lines.append("  </tool_response>")

                lines.append("</turn>")
                lines.append("")
                turn_num += 1
                i += 2 if exec_turn else 1

            elif isinstance(turn, ExecutionTurn):
                # Skip if followed by LLMTurn (prefill - output in LLMTurn messages)
                if isinstance(next_turn, LLMTurn):
                    i += 1
                    continue

                # Standalone execution turn
                output = format_exec_output(turn)
                if output:
                    duration = f"{turn.duration_ms:.0f}ms" if turn.duration_ms else ""
                    status = "error" if turn.error else "ok"
                    lines.append(f'<turn n="{turn_num}" duration="{duration}" status="{status}">')
                    lines.extend(indent(trunc(output), "  "))
                    lines.append("</turn>")
                    lines.append("")
                turn_num += 1
                i += 1

        return lines

    # =========================================================================
    # Turn Navigation
    # =========================================================================

    async def get_turn(
        self, session_id: str, turn_index: int, *, include_reasoning: bool = True
    ) -> str:
        """Get full context window, LLM response, and execution output for a specific turn.

        Shows exactly what the LLM saw and produced. Answer: "What was the exact
        context? Why did it make this decision?"

        Format: [CONTEXT] → [LLM OUTPUT] → [EXECUTION RESULT]

        Args:
            session_id: The 6-character session ID
            turn_index: 0-based index of the turn

        Returns:
            Full turn content including all messages/code/output
        """
        session = self._find_session(session_id)
        if not session:
            return (
                f"Session '{session_id}' not found. Use get_overview() to see available sessions."
            )

        if turn_index < 0 or turn_index >= len(session.turns):
            return f"Turn index {turn_index} out of range (session has {len(session.turns)} turns)"

        turn = session.turns[turn_index]

        if isinstance(turn, LLMTurn):
            return self._format_llm_turn_full(
                session, turn_index, turn, include_reasoning=include_reasoning
            )
        else:
            return self._format_exec_turn_full(session, turn_index, turn)

    async def get_turn_data(self, session_id: str, turn_index: int) -> TurnInfo | None:
        """Structured turn data for programmatic use.

        Returns:
            TurnInfo with turn details, or None if session/turn not found.
        """
        session = self._find_session(session_id)
        if not session:
            return None

        if turn_index < 0 or turn_index >= len(session.turns):
            return None

        turn = session.turns[turn_index]
        return self._build_turn_info(session.session_id, turn_index, turn)

    def _format_llm_turn_full(
        self,
        session: AgentSession,
        turn_index: int,
        turn: LLMTurn,
        *,
        include_reasoning: bool = True,
    ) -> str:
        """Format an LLM turn with full context window using XML-style tags.

        Format: [CONTEXT] → [LLM OUTPUT] → [EXECUTION RESULT]
        """
        max_len = 10000  # Full content always

        def trunc(text: str) -> str:
            if len(text) > max_len:
                return text[:max_len] + f"... (+{len(text) - max_len} chars)"
            return text

        def indent(content: str, prefix: str) -> list[str]:
            return [f"{prefix}{line}" for line in content.split("\n")]

        def format_args(args_json: str, tool_name: str) -> str:
            """Format tool arguments, extracting code for readability."""
            try:
                args = json.loads(args_json)
                if _is_python_tool(tool_name) and isinstance(args, dict) and "code" in args:
                    return args["code"]
                return _pformat(args, max_string=5000)
            except json.JSONDecodeError, TypeError:
                return args_json

        lines = []

        # Self-documenting header
        lines.append(f"# Turn {turn_index}: LLM Turn")
        lines.append("#")
        lines.append("# Shows: Context Window → LLM Output → Execution Result (if any)")
        lines.append("")

        # Section header
        lines.append("## LLM Context Window")

        # Header with metadata
        tokens_str = ""
        if turn.token_counts:
            prompt = turn.token_counts.get("prompt", 0)
            completion = turn.token_counts.get("completion", 0)
            tokens_str = f" tokens={prompt}→{completion}"

        duration_str = f" duration={turn.duration_ms:.0f}ms" if turn.duration_ms else ""
        model_str = f' model="{turn.model}"' if turn.model else ""
        lines.append(f'<llm_turn n="{turn_index}"{model_str}{duration_str}{tokens_str}>')

        # Provider and params as attributes
        if turn.provider:
            lines.append(f"  provider: {turn.provider}")

        if turn.invocation_parameters:
            key_params = {
                k: v
                for k, v in turn.invocation_parameters.items()
                if k not in ("tools", "model", "api_base")
            }
            if key_params:
                params_str = ", ".join(f"{k}={v}" for k, v in list(key_params.items())[:5])
                if len(params_str) > 80:
                    params_str = params_str[:80] + "..."
                lines.append(f"  params: {params_str}")

        if turn.tools:
            tool_names = [t.name for t in turn.tools]
            lines.append(f"  tools: {', '.join(tool_names)}")

        lines.append("")

        # Messages (context window) - using same format as get_session
        for msg in turn.messages:
            if not msg.content and not msg.tool_calls:
                continue

            # Tool response messages get special formatting
            if msg.role == "tool":
                id_attr = f' id="{msg.tool_call_id}"' if msg.tool_call_id else ""
                lines.append(f"  <tool_response{id_attr}>")
                if msg.content:
                    lines.extend(indent(trunc(msg.content.strip()), "    "))
                lines.append("  </tool_response>")
            else:
                lines.append(f"  <{msg.role}>")
                if msg.content:
                    lines.extend(indent(trunc(msg.content.strip()), "    "))

                for tc in msg.tool_calls:
                    id_attr = f' id="{tc.tool_call_id}"' if tc.tool_call_id else ""
                    lines.append(f'    <tool_call name="{tc.function_name}"{id_attr}>')
                    lines.extend(
                        indent(trunc(format_args(tc.arguments, tc.function_name)), "      ")
                    )
                    lines.append("    </tool_call>")

                lines.append(f"  </{msg.role}>")

        lines.append("")
        lines.append("  <!-- LLM OUTPUT -->")

        # Get the following exec_turn if any (for tool_call_id)
        next_turn = session.turns[turn_index + 1] if turn_index + 1 < len(session.turns) else None
        exec_turn = next_turn if isinstance(next_turn, ExecutionTurn) else None

        # LLM response
        has_response = turn.response and turn.response.strip()
        has_reasoning = include_reasoning and bool(turn.reasoning_content.strip())
        has_tool_calls = bool(turn.tool_calls)

        if has_response or has_reasoning or has_tool_calls:
            lines.append("  <assistant>")

            if has_reasoning:
                lines.append("    <reasoning>")
                lines.extend(indent(trunc(turn.reasoning_content.strip()), "      "))
                lines.append("    </reasoning>")

            if has_response:
                lines.extend(indent(trunc(turn.response.strip()), "    "))

            for i_tc, tc in enumerate(turn.tool_calls):
                # Get ID from tc if available, otherwise from exec_turn (for single tool call)
                tc_id = tc.tool_call_id
                if not tc_id and exec_turn and i_tc == 0:
                    tc_id = exec_turn.tool_call_id
                id_attr = f' id="{tc_id}"' if tc_id else ""
                lines.append(f'    <tool_call name="{tc.function_name}"{id_attr}>')
                lines.extend(indent(trunc(format_args(tc.arguments, tc.function_name)), "      "))
                lines.append("    </tool_call>")

            lines.append("  </assistant>")

        # Include execution output if the next turn is an ExecutionTurn
        if exec_turn:
            lines.append("")
            lines.append("  <!-- EXECUTION RESULT -->")
            exec_status = "[ERR]" if exec_turn.error else "[OK]"
            id_attr = f' id="{exec_turn.tool_call_id}"' if exec_turn.tool_call_id else ""
            lines.append(f'  <tool_response{id_attr} status="{exec_status}">')

            if exec_turn.error:
                lines.extend(indent(trunc(exec_turn.error), "    "))
            elif exec_turn.stdout and exec_turn.stdout.strip():
                lines.extend(indent(trunc(exec_turn.stdout.strip()), "    "))
            elif exec_turn.returned_value is not None:
                val_str = _pformat(exec_turn.returned_value, max_string=5000)
                lines.append(f"    Returned: {val_str}")

            lines.append("  </tool_response>")

        lines.append("</llm_turn>")
        return "\n".join(lines)

    def _format_exec_turn_full(
        self, session: AgentSession, turn_index: int, turn: ExecutionTurn
    ) -> str:
        """Format an execution turn with full details using XML-style tags.

        Also includes the LLM context that led to this execution so the agent can
        understand why this code was generated. Looks for:
        1. Preceding LLM turn (standard flow)
        2. Following LLM turn (prefill flow where execution comes first)
        """
        max_len = 10000  # Full content always

        def trunc(text: str) -> str:
            if len(text) > max_len:
                return text[:max_len] + f"... (+{len(text) - max_len} chars)"
            return text

        def indent(content: str, prefix: str) -> list[str]:
            return [f"{prefix}{line}" for line in content.split("\n")]

        lines = []

        # Match either neighboring LLM turn: later prefills can follow an
        # unrelated completed turn, and their calls can be in request history.
        context_llm_turn: LLMTurn | None = None
        context_turn_idx = None
        context_source = ""
        matching_call = None
        adjacent_turns: list[tuple[int, LLMTurn, str]] = []
        for indices, source in (
            (range(turn_index - 1, -1, -1), "preceding"),
            (range(turn_index + 1, len(session.turns)), "following"),
        ):
            for i in indices:
                t = session.turns[i]
                if isinstance(t, LLMTurn):
                    adjacent_turns.append((i, t, source))
                    break
        if adjacent_turns:
            context_turn_idx, context_llm_turn, context_source = adjacent_turns[0]
        for i, candidate, source in adjacent_turns:
            calls = candidate.tool_calls + [
                tc for message in candidate.messages for tc in message.tool_calls
            ]
            for tc in calls:
                if not _is_python_tool(tc.function_name):
                    continue
                if turn.tool_call_id:
                    matches = tc.tool_call_id == turn.tool_call_id
                else:
                    # Missing IDs alone are not evidence of a prefill. Require
                    # matching code before borrowing a later turn's context.
                    try:
                        args = json.loads(tc.arguments)
                    except TypeError, ValueError:
                        continue
                    matches = (
                        bool(turn.code) and isinstance(args, dict) and args.get("code") == turn.code
                    )
                if matches:
                    matching_call = tc
                    break
            if matching_call is not None:
                context_turn_idx, context_llm_turn, context_source = i, candidate, source
                break

        # Add self-documenting header
        lines.append(f"# Turn {turn_index}: Execution Turn")
        lines.append("#")
        if context_llm_turn and context_turn_idx is not None:
            if context_source == "preceding":
                lines.append(
                    f"# This is an execution turn. Including LLM context and tool call from turn {context_turn_idx}."
                )
            else:
                # Prefill case - LLM turn comes after but contains the context
                lines.append("# This is a prefill execution (code runs before LLM completes).")
                lines.append(
                    f"# Including LLM context from turn {context_turn_idx} (system prompt + task)."
                )
        else:
            lines.append("# This is an execution turn. No associated LLM turn found.")
        lines.append("")

        # If we found an LLM turn with context, show relevant messages
        if context_llm_turn:
            lines.append(f"## LLM Context (from turn {context_turn_idx})")

            # For prefill flow, only show the initial context (system + user task)
            # not the execution results that came from this turn
            messages_to_show = context_llm_turn.messages
            if context_source.startswith("following"):
                # Only show system and first user message for prefill
                messages_to_show = [
                    m
                    for m in context_llm_turn.messages
                    if m.role in ("system", "user")
                    and not any(
                        re.search(rf"<{name}(?=[\s>])", m.content or "")
                        for name in _PYTHON_TOOL_NAMES
                    )
                    and "<tool_result" not in (m.content or "")
                ]

            for msg in messages_to_show:
                if not msg.content and not msg.tool_calls:
                    continue

                if msg.role == "tool":
                    id_attr = f' id="{msg.tool_call_id}"' if msg.tool_call_id else ""
                    lines.append(f"<tool_response{id_attr}>")
                    if msg.content:
                        lines.extend(indent(trunc(msg.content.strip()), "  "))
                    lines.append("</tool_response>")
                else:
                    lines.append(f"<{msg.role}>")
                    if msg.content:
                        lines.extend(indent(trunc(msg.content.strip()), "  "))

                    for tc in msg.tool_calls:
                        id_attr = f' id="{tc.tool_call_id}"' if tc.tool_call_id else ""
                        lines.append(f'  <tool_call name="{tc.function_name}"{id_attr}>')
                        try:
                            args = json.loads(tc.arguments)
                            if (
                                _is_python_tool(tc.function_name)
                                and isinstance(args, dict)
                                and "code" in args
                            ):
                                lines.extend(indent(trunc(args["code"]), "    "))
                            else:
                                lines.extend(indent(trunc(_pformat(args, max_string=5000)), "    "))
                        except json.JSONDecodeError, TypeError:
                            lines.extend(indent(trunc(tc.arguments), "    "))
                        lines.append("  </tool_call>")

                    lines.append(f"</{msg.role}>")

            lines.append("")

        # Now show the execution turn itself
        lines.append(f"## Execution (turn {turn_index})")
        status = "[ERR]" if turn.error else "[OK]"
        duration_str = f" duration={turn.duration_ms:.1f}ms" if turn.duration_ms else ""

        lines.append(f'<exec_turn n="{turn_index}"{duration_str} status="{status}">')

        # Code executed (tool call). Preserve the provider-facing name when the
        # correlated LLM turn is available; legacy traces fall back to execute_python.
        if turn.code:
            tool_name = "execute_python"
            if not turn.tool_call_id and context_llm_turn:
                calls = context_llm_turn.tool_calls + [
                    tc for message in context_llm_turn.messages for tc in message.tool_calls
                ]
                matching_call = next(
                    (tc for tc in calls if _is_python_tool(tc.function_name)),
                    None,
                )
            if matching_call is not None:
                tool_name = matching_call.function_name
            id_attr = f' id="{turn.tool_call_id}"' if turn.tool_call_id else ""
            lines.append(f'  <tool_call name="{tool_name}"{id_attr}>')
            lines.extend(indent(trunc(turn.code), "    "))
            lines.append("  </tool_call>")

        # Output (tool response)
        if turn.stdout or turn.returned_value is not None or turn.error:
            id_attr = f' id="{turn.tool_call_id}"' if turn.tool_call_id else ""
            exec_status = "[ERR]" if turn.error else "[OK]"
            lines.append(f'  <tool_response{id_attr} status="{exec_status}">')

            if turn.stdout:
                lines.extend(indent(trunc(turn.stdout.strip()), "    "))

            if turn.returned_value is not None:
                ret_str = _pformat(
                    turn.returned_value,
                    max_string=5000,
                    max_length=100,
                    max_depth=6,
                )
                lines.append(f"    Returned: {ret_str}")

            if turn.error:
                lines.extend(indent(trunc(turn.error), "    "))

            lines.append("  </tool_response>")

        lines.append("</exec_turn>")
        return "\n".join(lines)

    def _build_turn_info(
        self,
        session_id: str,
        turn_index: int,
        turn: LLMTurn | ExecutionTurn,
    ) -> TurnInfo:
        """Build TurnInfo from a turn object."""
        if isinstance(turn, LLMTurn):
            return TurnInfo(
                session_id=session_id,
                turn_index=turn_index,
                turn_type="llm",
                messages=[{"role": m.role, "content": m.content} for m in turn.messages],
                response=turn.response,
                reasoning_content=turn.reasoning_content or None,
                model=turn.model,
                token_counts=turn.token_counts,
                tool_calls=[
                    {"function_name": tc.function_name, "arguments": tc.arguments}
                    for tc in turn.tool_calls
                ],
                duration_ms=turn.duration_ms,
            )
        else:
            return TurnInfo(
                session_id=session_id,
                turn_index=turn_index,
                turn_type="execution",
                code=turn.code,
                stdout=turn.stdout,
                error=turn.error,
                error_type=turn.error_type,
                returned_value=turn.returned_value,
                duration_ms=turn.duration_ms,
            )

