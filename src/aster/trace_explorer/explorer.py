# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Navigable trace structure for agent-driven analysis.

Provides a programmatic interface for exploring agent traces.
Supports loading from OTLP .jsonl files or from a viewer API.

Usage:
    from aster.trace_explorer import TraceExplorer

    # From file (OTLP format)
    trace = await TraceExplorer.from_file("path/to/trace.jsonl")

    # From viewer API
    trace = await TraceExplorer.from_viewer("http://localhost:5001", "session-id")

    print(await trace.get_overview())

    for session in await trace.get_session_list():
        print(session)
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

from aster.agentdoc import pformat as _pformat  # noqa: F401
from aster.trace_explorer._analysis import _TraceAnalysisMixin
from aster.trace_explorer._cli import (
    _async_main as _async_main,
)
from aster.trace_explorer._cli import (
    _handle_experiment as _handle_experiment,
)
from aster.trace_explorer._cli import (
    _handle_experiment_errors as _handle_experiment_errors,
)
from aster.trace_explorer._cli import (
    _handle_experiment_failures as _handle_experiment_failures,
)
from aster.trace_explorer._cli import (
    _handle_experiment_search as _handle_experiment_search,
)
from aster.trace_explorer._cli import (
    _handle_install_skill as _handle_install_skill,
)
from aster.trace_explorer._cli import (
    _try_thin_client as _try_thin_client,
)
from aster.trace_explorer._cli import (
    main as main,
)
from aster.trace_explorer._models import (
    AgentSession as AgentSession,
)
from aster.trace_explorer._models import (
    ErrorInfo as ErrorInfo,
)
from aster.trace_explorer._models import (
    EvalContextData as EvalContextData,
)
from aster.trace_explorer._models import (
    ExecutionTurn as ExecutionTurn,
)
from aster.trace_explorer._models import (
    LLMMessage as LLMMessage,
)
from aster.trace_explorer._models import (
    LLMTurn as LLMTurn,
)
from aster.trace_explorer._models import (
    OverviewData as OverviewData,
)
from aster.trace_explorer._models import (
    OverviewStats as OverviewStats,
)
from aster.trace_explorer._models import (
    RootSessionInfo as RootSessionInfo,
)
from aster.trace_explorer._models import (
    ScoreDetail as ScoreDetail,
)
from aster.trace_explorer._models import (
    SearchMatches as SearchMatches,
)
from aster.trace_explorer._models import (
    SearchResult as SearchResult,
)
from aster.trace_explorer._models import (
    SessionData as SessionData,
)
from aster.trace_explorer._models import (
    SessionSummary as SessionSummary,
)
from aster.trace_explorer._models import (
    TimelineData as TimelineData,
)
from aster.trace_explorer._models import (
    TimelineEvent as TimelineEvent,
)
from aster.trace_explorer._models import (
    ToolCall as ToolCall,
)
from aster.trace_explorer._models import (
    ToolDefinition as ToolDefinition,
)
from aster.trace_explorer._models import (
    TurnInfo as TurnInfo,
)
from aster.trace_explorer._models import (
    _extract_failing_line as _extract_failing_line,
)
from aster.trace_explorer._models import (
    _first_code_line as _first_code_line,
)
from aster.trace_explorer._models import (
    _format_turn_status as _format_turn_status,
)
from aster.trace_explorer._models import (
    _short_id as _short_id,
)
from aster.trace_explorer._parser import (
    _PYTHON_TOOL_NAMES as _PYTHON_TOOL_NAMES,
)
from aster.trace_explorer._parser import (
    _build_span_index as _build_span_index,
)
from aster.trace_explorer._parser import (
    _cli_mode as _cli_mode,
)
from aster.trace_explorer._parser import (
    _extract_any_value as _extract_any_value,
)
from aster.trace_explorer._parser import (
    _extract_invocation_parameters as _extract_invocation_parameters,
)
from aster.trace_explorer._parser import (
    _extract_messages as _extract_messages,
)
from aster.trace_explorer._parser import (
    _extract_prefill_inputs as _extract_prefill_inputs,
)
from aster.trace_explorer._parser import (
    _extract_reasoning_content as _extract_reasoning_content,
)
from aster.trace_explorer._parser import (
    _extract_response as _extract_response,
)
from aster.trace_explorer._parser import (
    _extract_token_counts as _extract_token_counts,
)
from aster.trace_explorer._parser import (
    _extract_tool_calls as _extract_tool_calls,
)
from aster.trace_explorer._parser import (
    _extract_tools as _extract_tools,
)
from aster.trace_explorer._parser import (
    _get_all_sessions as _get_all_sessions,
)
from aster.trace_explorer._parser import (
    _io_json_field as _io_json_field,
)
from aster.trace_explorer._parser import (
    _io_value as _io_value,
)
from aster.trace_explorer._parser import (
    _is_python_tool as _is_python_tool,
)
from aster.trace_explorer._parser import (
    _load_spans as _load_spans,
)
from aster.trace_explorer._parser import (
    _normalize_otlp_span as _normalize_otlp_span,
)
from aster.trace_explorer._parser import (
    _otlp_attrs_to_dict as _otlp_attrs_to_dict,
)
from aster.trace_explorer._parser import (
    _parse_execution_result as _parse_execution_result,
)
from aster.trace_explorer._parser import (
    _parse_trace_from_generation_spans as _parse_trace_from_generation_spans,
)
from aster.trace_explorer._parser import (
    _parse_trace_from_spans as _parse_trace_from_spans,
)
from aster.trace_explorer._parser import (
    _populate_session_turns as _populate_session_turns,
)
from aster.trace_explorer._parser import (
    _populate_session_turns_from_generation as _populate_session_turns_from_generation,
)
from aster.trace_explorer._parser import (
    _quiet_mode as _quiet_mode,
)
from aster.trace_explorer._parser import (
    _root_generation_index as _root_generation_index,
)
from aster.trace_explorer._parser import (
    get_quiet_mode as get_quiet_mode,
)
from aster.trace_explorer._parser import (
    get_root_generation_index as get_root_generation_index,
)
from aster.trace_explorer._parser import (
    set_quiet_mode as set_quiet_mode,
)
from aster.trace_explorer._parser import (
    set_root_generation_index as set_root_generation_index,
)
from aster.trace_explorer._views import _TraceViewsMixin
from aster.trace_explorer.client import _viewer_headers

# =============================================================================
# TraceExplorer Class
# =============================================================================


class TraceExplorer(_TraceViewsMixin, _TraceAnalysisMixin):
    """Programmatic interface for exploring .jsonl files.

    Designed for agent-driven analysis - an AI agent uses these methods to
    navigate large agent traces and perform root cause analysis.

    # TraceExplorer API Guide

    ## Quick Start
    Use these methods to investigate agent traces and find root causes.

    ## Truncation Format
    Values are formatted with `pprint(max_length=N, max_string=M, max_depth=D)`.
    Truncated content shows: `'text'+42` (42 more chars), `[...]+5` (5 more items).

    ## Core Methods

    ### 1. get_overview(concise=True)
    Start here. Shows the call graph with inputs, outputs, and errors.
    - concise=True: Compact view with truncated I/O (~500 chars max)
    - concise=False: Full details with 10-20x more content

    ### 2. get_session(session_id, concise=True)
    Drill into a specific session to see all turns.
    - session_id: 6-character ID from call graph (e.g., '278a10')
    - concise=True: Turn summaries only (one line per turn)
    - concise=False: Full turn content with messages and tool calls
    - Note: A session can have 0 turns if the agent method only orchestrates
      child sessions or if no generation/execution spans are linked.

    ### 2b. get_session_list()
    Get a list of all sessions as structured summaries.

    ### 3. get_turn(session_id, turn_index)
    Get full details for a specific turn with self-documenting headers.
    - **LLM turns**: Shows context window → LLM output → execution result
    - **Execution turns**: Includes LLM context from the related turn:
      - Standard flow: Context from preceding LLM turn (turn N-1)
      - Prefill flow: Context from following LLM turn (turn N+1)
    - Headers explain what type of turn and where context came from
    - Use this to understand why the LLM made a specific decision

    ### 4. get_errors()
    List all errors in the trace with context.
    - Shows error chain for failed sessions
    - Points to specific turns where errors occurred

    ### 5. get_eval_context()
    See evaluation inputs, expected outputs, and scorer results.
    - Use this to understand why a trace failed evaluation
    - Requires trace to have an 'eval' span with eval.* attributes
    - Returns help message if no eval data available

    ### 6. search(pattern)
    Find occurrences of a pattern across all trace content.
    - Searches messages, code, stdout, and responses
    - Returns matches with session/turn location

    ### 7. compare(other_trace) / TraceExplorer.diff(trace1, trace2)
    Compare two traces for regression analysis.
    - Side-by-side call graph comparison
    - Finds first divergence point
    - Detects prompt expression path differences
    - Useful for MR vs main branch comparison

    ### 8. get_timeline(max_events=50)
    Chronological timeline of events across all sessions.
    - Shows spans in order with timestamps
    - Useful for understanding execution flow

    ### 9. find_first_error()
    Jump directly to the first error in the trace.
    - Shows error details with navigation hints
    - Saves time when debugging failures

    ### 10. get_raw_span(span_id)
    ### 11. *_data() structured outputs
    Use `get_overview_data()`, `get_session_data()`, `get_turn_data()`,
    `get_errors_data()`, `get_eval_context_data()`, `search_data()`,
    `get_timeline_data()`, `find_first_error_data()`, and `diff_data()`
    for programmatic JSON-friendly output.

    Access raw span data as JSON.
    - Useful for debugging trace structure
    - Access attributes not exposed by high-level API

    ## Navigation Pattern

    1. Start with `get_overview()` to see the big picture
    2. Find a failed session in the call graph
    3. Use `get_session(id)` to see turn-by-turn execution
    4. Use `get_turn(id, n)` to see exact LLM context at turn n
    5. Use `get_eval_context()` if it's an eval failure
    6. Use `get_errors()` to see all errors at once
    7. Use `compare(other)` for regression analysis

    ## Status Labels
    - [OK] - Session/turn completed successfully
    - [ERR] - Session/turn had a runtime error
    - [PASS] - Evaluation passed
    - [FAIL] - Evaluation failed
    """

    def __init__(
        self,
        sessions: list[AgentSession],
        trace_file: str,
        eval_result: EvalContextData | None = None,
        benchmark_context: str | None = None,
        raw_spans: list[dict[str, Any]] | None = None,
        viewer_url: str | None = None,
        viewer_session_id: str | None = None,
    ):
        self._sessions = sessions
        self._trace_file = trace_file
        self._eval_result = eval_result
        self._benchmark_context = benchmark_context
        self._raw_spans = raw_spans or []
        self._viewer_url = viewer_url  # set when loaded via from_viewer
        # Viewer session id that loaded this trace; needed to emit valid
        # viewer-mode CLI nav hints (the CLI requires --session-id with --viewer).
        self._viewer_session_id = viewer_session_id

        # Build flat session index for quick lookup
        # This is the unified tree structure with depth and parent-child relationships
        self._all_sessions = _get_all_sessions(sessions)
        self._session_by_id = {s.session_id: s for s in self._all_sessions}

    def _find_session(self, session_id: str) -> AgentSession | None:
        """Find a session by ID (supports both short 6-char and full IDs)."""
        # Try exact match first
        if session_id in self._session_by_id:
            return self._session_by_id[session_id]

        # Try prefix match (for 6-char short IDs)
        for sid, session in self._session_by_id.items():
            if sid.startswith(session_id) or session_id.startswith(sid[:6]):
                return session

        return None

    def _source_prefix(self) -> str:
        """Return the base trace-explorer CLI invocation for this trace source.

        In viewer mode the CLI requires ``--session-id`` alongside ``--viewer``
        (see ``_async_main``), so the hint includes the session id that loaded
        this trace to stay valid against the parser's own argument validation.
        """
        if self._viewer_url:
            prefix = f"trace-explorer --viewer {shlex.quote(self._viewer_url)}"
            if self._viewer_session_id:
                prefix += f" --session-id {shlex.quote(self._viewer_session_id)}"
            return prefix
        return f"trace-explorer {shlex.quote(str(self._trace_file))}"

    def _nav_hint(self, session_id: str) -> str:
        """Return a navigation hint appropriate for the current context.

        In CLI mode: emits a trace-explorer shell command.
        In API mode: emits a Python method call.
        """
        if not _cli_mode.get():
            return f"await self.get_session('{session_id}')"
        return f"{self._source_prefix()} -s '{session_id}'"

    def _nav_hint_turn(self, session_id: str, turn_idx: int) -> str:
        """Drill-into-turn hint, context-aware (CLI vs API)."""
        if not _cli_mode.get():
            return f"await self.get_turn('{session_id}', {turn_idx})"
        return f"{self._source_prefix()} -s '{session_id}' -t {turn_idx}"

    def _nav_hint_cmd(self, method: str, flag: str) -> str:
        """Hint for a top-level command (e.g. get_errors / --errors).

        method: the Python call expression, e.g. 'get_errors()' (already includes parens)
        flag: the CLI flag, e.g. '--errors'
        """
        if not _cli_mode.get():
            return f"await self.{method}"
        return f"{self._source_prefix()} {flag}"

    # =========================================================================
    # Properties (for internal access - LLM should use get_* methods instead)
    # =========================================================================

    @property
    def sessions(self) -> list[AgentSession]:
        """Access sessions (prefer get_overview() or get_session_list() for analysis)."""
        return self._sessions

    @property
    def trace_file(self) -> str:
        """Path to the trace file."""
        return self._trace_file

    @property
    def trace_path(self) -> str:
        """Alias for trace_file (for compatibility)."""
        return self._trace_file

    @property
    def eval_result(self) -> EvalContextData | None:
        """Eval result data (prefer get_eval_context() for analysis)."""
        return self._eval_result

    @property
    def benchmark_context(self) -> str | None:
        """Additional benchmark context."""
        return self._benchmark_context

    async def help(self) -> str:
        """Return the usage guide from the class docstring."""
        import inspect

        return inspect.cleandoc(self.__doc__ or "No documentation available.")

    async def get_session_list(self) -> list[SessionSummary]:
        """Return a list of session summaries (root-first, including children)."""
        return [self._build_session_summary(s) for s in self._all_sessions]

    async def get_span_id(self, session_id: str, turn_index: int) -> str | None:
        """Get the span ID for a specific turn.

        Args:
            session_id: The 6-character session ID
            turn_index: The turn index (0, 1, 2, ...)

        Returns:
            The full hex span ID (e.g., "c2f8ead1ae87273f"), or None if not found
        """
        session = self._find_session(session_id)
        if not session:
            return None

        if turn_index < 0 or turn_index >= len(session.turns):
            return None

        return session.turns[turn_index].span_id or None

    @classmethod
    async def from_file(
        cls,
        trace_path: str | Path,
        eval_result: EvalContextData | None = None,
        benchmark_context: str | None = None,
        root_generation_index: int | None = None,
    ) -> TraceExplorer:
        """Load a trace from a .jsonl file.

        Reads the file once and builds a unified session tree with:
        - Parent-child relationships
        - Depth at each level
        - Full span_id for correlation
        - Turns with messages and code executions

        Raises:
            ValueError: If the file is an eval-results file (e.g. .aster-eval.jsonl)
                or otherwise does not contain OTLP execution spans.
        """
        trace_path = Path(trace_path)

        # Evaluation records, including historical filenames, are not traces.
        if any(marker in trace_path.name for marker in (".aster-eval.", ".noo-eval.", ".006eval.")):
            raise ValueError(
                f"Cannot load eval file as trace: {trace_path.name}\n"
                "Use .jsonl trace files instead. Eval files contain evaluation "
                "results, not agent execution traces."
            )

        import asyncio

        def _load():
            # Load spans once
            raw_spans = _load_spans(trace_path)

            # Structural guard for eval files that slipped past the name check
            # (e.g. renamed). Eval records are JSONL objects tagged with a
            # top-level ``_type`` of metadata/result/completion (see
            # eval_pipeline.eval_types) and carry no OTLP span identity, so a
            # normalized "span" from such a file has neither a name nor a span_id.
            if raw_spans and not raw_spans[0]["name"] and not raw_spans[0]["span_id"]:
                raise ValueError(
                    f"File does not appear to be a valid trace file: {trace_path.name}\n"
                    "Expected JSONL with OTLP span objects (each with a 'name' and "
                    "'span_id'). This may be an eval results file or another format."
                )

            # Build unified session tree from spans
            prev_root_index = get_root_generation_index()
            try:
                if root_generation_index is not None:
                    set_root_generation_index(root_generation_index)
                sessions = _parse_trace_from_spans(raw_spans)
            finally:
                set_root_generation_index(prev_root_index)

            # Extract eval result from trace file if not provided
            er = eval_result
            if er is None:
                er = cls._extract_eval_from_spans(raw_spans)

            return cls(sessions, str(trace_path), er, benchmark_context, raw_spans)

        return await asyncio.to_thread(_load)

    @classmethod
    def from_otlp_spans(
        cls,
        otlp_spans: list[dict[str, Any]],
        *,
        trace_file: str,
        viewer_url: str | None = None,
        extract_eval: bool = True,
        quiet: bool = True,
    ) -> TraceExplorer:
        """Build a TraceExplorer from raw OTLP span dicts.

        Encapsulates OTLP span normalization, trace parsing, and (optionally)
        eval-context extraction. Warning suppression is controlled per call via
        ``quiet`` and scoped with a ContextVar token, so callers never toggle the
        process-wide quiet mode themselves — avoiding a race where concurrent
        request handlers could silence or unsilence each other's work.

        This is a synchronous, CPU-bound builder; callers running inside an event
        loop should wrap it in ``asyncio.to_thread``.

        Args:
            otlp_spans: Raw OTLP span dicts (as returned by the viewer store).
            trace_file: Identifier for the trace source (e.g. ``viewer://<id>``).
            viewer_url: Base viewer URL, if the spans came from a viewer.
            extract_eval: Whether to extract eval-context data from the spans.
            quiet: Suppress parser warnings for the duration of this build.
        """
        raw_spans = [_normalize_otlp_span(s) for s in otlp_spans]

        token = _quiet_mode.set(quiet)
        try:
            sessions = _parse_trace_from_spans(raw_spans)
            eval_result = cls._extract_eval_from_spans(raw_spans) if extract_eval else None
        finally:
            _quiet_mode.reset(token)

        return cls(
            sessions=sessions,
            trace_file=trace_file,
            eval_result=eval_result,
            raw_spans=raw_spans,
            viewer_url=viewer_url,
        )

    @classmethod
    async def from_viewer(
        cls,
        base_url: str,
        session_id: str,
        eval_result: EvalContextData | None = None,
        root_generation_index: int | None = None,
    ) -> TraceExplorer:
        """Load a trace from the viewer API.

        Fetches all spans for the given session via paginated API calls
        and builds a TraceExplorer instance.

        Args:
            base_url: Viewer base URL (e.g., "http://localhost:5001")
            session_id: Session ID to load
            eval_result: Optional pre-computed eval result
            root_generation_index: Select Nth root generation (0-based)

        Raises:
            ConnectionError: If the viewer is unreachable
            ValueError: If the session is not found or response is invalid
        """
        import asyncio
        import urllib.parse

        import httpx

        base_url = base_url.rstrip("/")
        encoded_sid = urllib.parse.quote(session_id, safe="")
        all_spans: list[dict[str, Any]] = []
        offset = 0
        page_size = 500

        async with httpx.AsyncClient(timeout=30, headers=_viewer_headers(base_url)) as client:
            while True:
                url = f"{base_url}/api/trace?session_id={encoded_sid}&limit={page_size}&offset={offset}"
                try:
                    resp = await client.get(url)
                    if resp.status_code == 404:
                        raise ValueError(f"Session not found: {session_id}")
                    resp.raise_for_status()
                    data = resp.json()
                except httpx.ConnectError as e:
                    raise ConnectionError(f"Cannot reach viewer at {base_url}: {e}") from e
                except httpx.HTTPStatusError as e:
                    raise ValueError(
                        f"Viewer returned HTTP {e.response.status_code}: {e.response.reason_phrase}"
                    ) from e

                raw_spans = data.get("events", [])
                all_spans.extend(_normalize_otlp_span(s) for s in raw_spans)

                if not data.get("has_more", False):
                    break
                offset += page_size

        if not all_spans:
            raise ValueError(f"No spans found for session: {session_id}")

        # Offload CPU-bound parsing to a thread
        def _build():
            prev_root_index = get_root_generation_index()
            try:
                if root_generation_index is not None:
                    set_root_generation_index(root_generation_index)
                sessions = _parse_trace_from_spans(all_spans)
            finally:
                set_root_generation_index(prev_root_index)

            er = eval_result
            if er is None:
                er = cls._extract_eval_from_spans(all_spans)

            return cls(
                sessions=sessions,
                trace_file=f"viewer://{session_id}",
                eval_result=er,
                raw_spans=all_spans,
                viewer_url=base_url,
                viewer_session_id=session_id,
            )

        return await asyncio.to_thread(_build)

    @classmethod
    async def load_experiment_sessions(
        cls,
        base_url: str,
        experiment_id: str,
        root_generation_index: int | None = None,
    ) -> dict[str, TraceExplorer]:
        """Bulk-load all sessions from an experiment in a single HTTP request.

        Uses ``GET /api/experiment/{id}/traces`` to fetch all spans in one call,
        avoiding the N+1 request problem of calling ``from_viewer()`` per session.

        Spans are grouped by OTel ``trace_id`` so that sub-agent spans stored
        under a different viewer ``session.id`` (but sharing the same OTel trace)
        are merged into one TraceExplorer per test case. If a session's spans
        carry no ``trace_id``, that session is kept as its own group.

        Args:
            base_url: Viewer base URL (e.g., "http://localhost:5001")
            experiment_id: Experiment name / ID
            root_generation_index: Select Nth root generation (0-based)

        Returns:
            Dict mapping viewer session_id → TraceExplorer, one entry per
            distinct OTel trace. The key is the session_id of the first viewer
            session encountered for each trace (by viewer ordering, typically
            the root agent session).

        Raises:
            ConnectionError: If the viewer is unreachable
            ValueError: If the experiment is not found, has no sessions, or the
                response cannot be parsed
        """
        import asyncio
        import urllib.parse

        import httpx

        base_url = base_url.rstrip("/")
        encoded_exp = urllib.parse.quote(experiment_id, safe="")
        url = f"{base_url}/api/experiment/{encoded_exp}/traces"

        async with httpx.AsyncClient(timeout=60, headers=_viewer_headers(base_url)) as client:
            try:
                resp = await client.get(url)
                if resp.status_code == 404:
                    raise ValueError(f"Experiment not found: {experiment_id}")
                resp.raise_for_status()
                data = resp.json()
            except httpx.ConnectError as e:
                raise ConnectionError(f"Cannot reach viewer at {base_url}: {e}") from e
            except httpx.HTTPStatusError as e:
                raise ValueError(
                    f"Viewer returned HTTP {e.response.status_code}: {e.response.reason_phrase}"
                ) from e
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Viewer returned invalid JSON for experiment {experiment_id}: {e}"
                ) from e

        raw_sessions = data.get("sessions", [])
        if not raw_sessions:
            raise ValueError(f"No sessions found for experiment: {experiment_id}")

        def _build():
            # Group all spans by trace_id so sub-agent spans (different viewer session.id
            # but same OTel trace) are merged into one TraceExplorer per test case.
            trace_id_to_spans: dict[str, list[dict[str, Any]]] = {}
            trace_id_to_primary_session: dict[str, str] = {}

            for viewer_session in raw_sessions:
                session_id = viewer_session.get("session_id", "")
                raw_spans = viewer_session.get("spans", [])
                normalized = [_normalize_otlp_span(s) for s in raw_spans]

                trace_id = ""
                for span in normalized:
                    tid = span.get("trace_id", "")
                    if tid:
                        trace_id = tid
                        break

                if not trace_id:
                    trace_id = session_id

                if trace_id not in trace_id_to_spans:
                    trace_id_to_spans[trace_id] = []
                    trace_id_to_primary_session[trace_id] = session_id

                trace_id_to_spans[trace_id].extend(normalized)

            # Build one TraceExplorer per trace_id group
            result: dict[str, TraceExplorer] = {}
            prev_root_index = get_root_generation_index()
            try:
                if root_generation_index is not None:
                    set_root_generation_index(root_generation_index)

                for trace_id, spans in trace_id_to_spans.items():
                    primary_session_id = trace_id_to_primary_session[trace_id]
                    sessions = _parse_trace_from_spans(spans)
                    eval_result = cls._extract_eval_from_spans(spans)
                    explorer = cls(
                        sessions=sessions,
                        trace_file=f"viewer://{primary_session_id}",
                        eval_result=eval_result,
                        raw_spans=spans,
                        viewer_url=base_url,
                        viewer_session_id=primary_session_id,
                    )
                    result[primary_session_id] = explorer
            finally:
                set_root_generation_index(prev_root_index)

            return result

        return await asyncio.to_thread(_build)

    @staticmethod
    def _extract_eval_from_spans(raw_spans: list[dict]) -> EvalContextData | None:
        """Extract eval result from an 'eval' span in the trace.

        Looks for a span with name='eval' and extracts attributes like:
        - eval.test_id -> test_id
        - eval.passed -> passed
        - eval.scorer.X.score -> scores[X].score
        - eval.scorer.X.passed -> scores[X].passed
        - eval.scorer.X.reasoning -> scores[X].reasoning
        - eval.expected_output -> expected
        - eval.actual_output -> output
        - eval.input -> input
        - eval.task_description -> task_description
        """

        def _normalize_output(eval_data: EvalContextData, value: Any) -> Any:
            if isinstance(value, dict):
                # Check if there's a nested "output" dict with "response" or "result"
                output_dict = value.get("output")
                if output_dict and isinstance(output_dict, dict):
                    eval_data.output = (
                        output_dict.get("response") or output_dict.get("result") or output_dict
                    )
                else:
                    # Fallback to top-level keys
                    eval_data.output = (
                        value.get("response") or value.get("result") or value.get("output")
                    )
                eval_data.trajectory = value.get("trajectory", None)
            else:
                eval_data.output = value

        for span in raw_spans:
            if span.get("name") != "eval":
                continue

            attrs = span.get("attributes", {})
            if not attrs:
                continue

            # Build eval context data
            eval_data = EvalContextData()
            actual_output_raw: Any = None  # Track actual_output for normalization

            # Extract top-level eval attributes
            for key, value in attrs.items():
                if key == "eval.test_id":
                    eval_data.test_id = value
                elif key == "eval.passed":
                    eval_data.passed = value
                elif key == "eval.weighted_score":
                    eval_data.weighted_score = value
                elif key == "eval.model":
                    eval_data.model = value
                elif key == "eval.agent_class":
                    eval_data.agent_class = value
                elif key == "eval.method":
                    eval_data.method = value
                elif key == "eval.expected_output" or key == "eval.expected":
                    try:
                        eval_data.expected = json.loads(value)
                    except json.JSONDecodeError:
                        eval_data.expected = value
                elif key == "eval.actual_output" or key == "eval.output":
                    # Parse actual_output for later normalization into output
                    try:
                        actual_output_raw = json.loads(value)
                    except json.JSONDecodeError:
                        actual_output_raw = value
                    _normalize_output(eval_data, actual_output_raw)
                elif key == "eval.input" or key == "eval.input_messages":
                    try:
                        eval_data.input = json.loads(value)
                    except json.JSONDecodeError:
                        eval_data.input = value
                elif key == "eval.task_description":
                    eval_data.task_description = value

            # Extract scorer data
            scorer_data: dict[str, dict[str, Any]] = {}
            for key, value in attrs.items():
                if key.startswith("eval.scorer."):
                    # Parse: eval.scorer.<scorer_name>.<field>
                    parts = key.split(".")
                    if len(parts) >= 4:
                        scorer_name = parts[2]
                        field = parts[3]
                        if scorer_name not in scorer_data:
                            scorer_data[scorer_name] = {}
                        scorer_data[scorer_name][field] = value

            # Convert scorer dicts to ScoreDetail objects
            for scorer_name, fields in scorer_data.items():
                eval_data.scores[scorer_name] = ScoreDetail(
                    score=fields.get("score", 0.0),
                    passed=fields.get("passed", False),
                    reasoning=fields.get("reasoning"),
                )

            # Only return if we found at least some eval data
            if eval_data.test_id or eval_data.passed is not None:
                return eval_data

        return None


if __name__ == "__main__":
    main()
