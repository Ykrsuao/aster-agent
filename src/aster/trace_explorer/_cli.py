# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint and experiment inspection commands for trace_explorer."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aster.trace_explorer._parser import (
    _cli_mode,
    set_quiet_mode,
)
from aster.trace_explorer.client import _viewer_headers

if TYPE_CHECKING:
    from aster.trace_explorer.client import TraceExplorerClient


def _explorer_cls():
    from aster.trace_explorer.explorer import TraceExplorer

    return TraceExplorer


# =============================================================================
# CLI
# =============================================================================


async def _handle_experiment_errors(
    base_url: str, experiment_id: str, *, failed_only: bool = True
) -> None:
    """Load each session in an experiment and print errors across all traces."""
    import urllib.parse

    import httpx

    base_url = base_url.rstrip("/")
    encoded_eid = urllib.parse.quote(experiment_id, safe="")

    async with httpx.AsyncClient(timeout=30, headers=_viewer_headers(base_url)) as _client:
        try:
            _resp = await _client.get(f"{base_url}/api/eval/experiment/{encoded_eid}/tests")
            if _resp.status_code == 404:
                print(f"Error: Experiment not found: {experiment_id}", file=sys.stderr)
                sys.exit(1)
            _resp.raise_for_status()
            tests_data = _resp.json()
        except httpx.ConnectError as e:
            print(f"Error: Cannot reach viewer at {base_url}: {e}", file=sys.stderr)
            sys.exit(1)
        except httpx.HTTPStatusError as e:
            print(f"Error: HTTP {e.response.status_code} from viewer", file=sys.stderr)
            sys.exit(1)
    tests = tests_data.get("tests", [])
    if failed_only:
        tests = [t for t in tests if t.get("passed") == False]  # noqa: E712 — explicit False, not None/missing

    if not tests:
        print("No failed tests found." if failed_only else "No tests found.")
        return

    print(f"# Errors across experiment: {experiment_id}")
    print(f"# Checking {len(tests)} {'failed ' if failed_only else ''}session(s)...\n")

    any_errors = False
    load_errors = 0
    for t in tests:
        sid = t.get("session_id", "")
        name = t.get("display_name") or t.get("test_name") or t.get("test_id", sid)
        if not sid:
            continue
        try:
            trace = await _explorer_cls().from_viewer(base_url, sid)
        except (ValueError, ConnectionError) as e:
            load_errors += 1
            print(f"## {name}\n  Error loading trace: {e}\n")
            continue

        errors_data = await trace.get_errors_data()
        if errors_data["count"] > 0:
            any_errors = True
            print(f"## {name}")
            print(
                f"   trace-explorer --viewer {shlex.quote(base_url)} --session-id {shlex.quote(sid)}"
            )
            print(await trace.get_errors())
            print()

    if not any_errors:
        if load_errors:
            print(f"No errors found ({load_errors} session(s) failed to load).")
        else:
            print("No errors found in any session.")


async def _handle_experiment_search(base_url: str, experiment_id: str, pattern: str) -> None:
    """Search for a pattern across all sessions in an experiment."""
    import urllib.parse

    import httpx

    base_url = base_url.rstrip("/")
    encoded_eid = urllib.parse.quote(experiment_id, safe="")

    async with httpx.AsyncClient(timeout=30, headers=_viewer_headers(base_url)) as _client:
        try:
            _resp = await _client.get(f"{base_url}/api/eval/experiment/{encoded_eid}/tests")
            if _resp.status_code == 404:
                print(f"Error: Experiment not found: {experiment_id}", file=sys.stderr)
                sys.exit(1)
            _resp.raise_for_status()
            tests_data = _resp.json()
        except httpx.ConnectError as e:
            print(f"Error: Cannot reach viewer at {base_url}: {e}", file=sys.stderr)
            sys.exit(1)
        except httpx.HTTPStatusError as e:
            print(f"Error: HTTP {e.response.status_code} from viewer", file=sys.stderr)
            sys.exit(1)
    tests = tests_data.get("tests", [])
    if not tests:
        print("No tests found.")
        return

    print(f"# Search '{pattern}' across experiment: {experiment_id}")
    print(f"# Checking {len(tests)} session(s)...\n")

    total_matches = 0
    sessions_with_matches = 0
    load_errors = 0
    for t in tests:
        sid = t.get("session_id", "")
        name = t.get("display_name") or t.get("test_name") or t.get("test_id", sid)
        if not sid:
            continue
        try:
            trace = await _explorer_cls().from_viewer(base_url, sid)
        except (ValueError, ConnectionError) as e:
            load_errors += 1
            print(f"## {name}\n  Error loading trace: {e}\n")
            continue

        data = await trace.search_data(pattern)
        if data.match_count > 0:
            total_matches += data.match_count
            sessions_with_matches += 1
            print(f"## {name}  ({data.match_count} match(es))")
            cmd = (
                f"   trace-explorer --viewer {shlex.quote(base_url)}"
                f" --session-id {shlex.quote(sid)} --search {shlex.quote(pattern)}"
            )
            print(cmd)
            # Print concise match list without nav hint
            for result in data.matches[:10]:
                match_text = result.match_text.replace("\n", " ").strip()
                if len(match_text) > 80:
                    match_text = match_text[:77] + "..."
                print(
                    f"  [{result.session_id} t{result.turn_index}] {result.location}: ...{match_text}..."
                )
            if data.match_count > 10:
                print(f"  ... and {data.match_count - 10} more matches")
            print()

    if total_matches == 0:
        suffix = f" ({load_errors} session(s) failed to load)" if load_errors else ""
        print(f"No matches found for '{pattern}' in any session{suffix}.")
    else:
        print(f"Total: {total_matches} match(es) across {sessions_with_matches} session(s).")


async def _handle_experiment_failures(base_url: str, experiment_id: str) -> None:
    """Show eval failure reasons (wrong answer, wrong schema) across all failed sessions.

    Complements --errors (which shows Python exceptions) by surfacing the scorer's
    failure reason and the agent's actual output — useful for wrong-answer failures
    that don't produce any exception.
    """
    import urllib.parse

    import httpx

    base_url = base_url.rstrip("/")
    encoded_eid = urllib.parse.quote(experiment_id, safe="")

    async with httpx.AsyncClient(timeout=30, headers=_viewer_headers(base_url)) as _client:
        try:
            _resp = await _client.get(f"{base_url}/api/eval/experiment/{encoded_eid}/tests")
            if _resp.status_code == 404:
                print(f"Error: Experiment not found: {experiment_id}", file=sys.stderr)
                sys.exit(1)
            _resp.raise_for_status()
            tests_data = _resp.json()
        except httpx.ConnectError as e:
            print(f"Error: Cannot reach viewer at {base_url}: {e}", file=sys.stderr)
            sys.exit(1)
        except httpx.HTTPStatusError as e:
            print(f"Error: HTTP {e.response.status_code} from viewer", file=sys.stderr)
            sys.exit(1)
    tests = tests_data.get("tests", [])
    failed_tests = [t for t in tests if t.get("passed") == False]  # noqa: E712

    if not failed_tests:
        print("No failed tests found.")
        return

    print(f"# Eval failures: {experiment_id}")
    print(f"# {len(failed_tests)} failed session(s)\n")

    load_errors = 0
    for t in failed_tests:
        sid = t.get("session_id", "")
        name = t.get("display_name") or t.get("test_name") or t.get("test_id", sid)
        if not sid:
            continue
        try:
            trace = await _explorer_cls().from_viewer(base_url, sid)
        except (ValueError, ConnectionError) as e:
            load_errors += 1
            print(f"## {name}\n  Error loading trace: {e}\n")
            continue

        er = trace.eval_result
        if er is None:
            print(f"## {name}\n  (no eval result in trace)\n")
            continue

        score = er.weighted_score if er.weighted_score is not None else 0.0

        # Find failure reason from first failing scorer, fall back to error field
        reason = ""
        scorer_name = ""
        if er.scores:
            for sname, sdata in er.scores.items():
                if not sdata.passed:
                    scorer_name = sname
                    reason = sdata.reasoning or ""
                    break
            if not reason:
                sname, sdata = next(iter(er.scores.items()))
                scorer_name, reason = sname, sdata.reasoning or ""
        if not reason and er.error:
            reason = er.error

        # Format actual output: show in full if short, truncate if long
        output_str = ""
        if er.output is not None:
            raw = str(er.output).strip()
            lines = raw.splitlines()
            if len(lines) <= 4:
                output_str = raw
            else:
                output_str = "\n".join(lines[:4]) + f"\n  ... ({len(lines)} lines total)"

        print(f"## {name}  [score={score:.2f}]")
        print(f"   trace-explorer --viewer {shlex.quote(base_url)} --session-id {shlex.quote(sid)}")
        print(
            f"   trace-explorer --viewer {shlex.quote(base_url)} --session-id {shlex.quote(sid)} --eval"
        )
        if reason:
            if len(reason) > 200:
                reason = reason[:197] + "..."
            scorer_label = f" ({scorer_name})" if scorer_name else ""
            print(f"   Reason{scorer_label}: {reason}")
        if output_str:
            output_lines = output_str.splitlines()
            print(f"   Output: {output_lines[0]}")
            for line in output_lines[1:]:
                print(f"           {line}")
        print()

    if load_errors:
        print(f"({load_errors} session(s) failed to load)")


async def _handle_experiment(
    base_url: str, experiment_id: str, *, json_output: bool = False
) -> None:
    """Fetch and display experiment summary from the viewer API."""
    import urllib.parse

    import httpx

    base_url = base_url.rstrip("/")
    encoded_eid = urllib.parse.quote(experiment_id, safe="")

    # Fetch summary
    async with httpx.AsyncClient(timeout=30, headers=_viewer_headers(base_url)) as _client:
        try:
            _resp = await _client.get(f"{base_url}/api/eval/experiment/{encoded_eid}/summary")
            if _resp.status_code == 404:
                print(f"Error: Experiment not found: {experiment_id}", file=sys.stderr)
                sys.exit(1)
            _resp.raise_for_status()
            summary = _resp.json()
        except httpx.ConnectError as e:
            print(f"Error: Cannot reach viewer at {base_url}: {e}", file=sys.stderr)
            sys.exit(1)
        except httpx.HTTPStatusError as e:
            print(f"Error: HTTP {e.response.status_code} from viewer", file=sys.stderr)
            sys.exit(1)
    # Fetch test results
    tests_data: dict = {"tests": []}
    async with httpx.AsyncClient(timeout=30, headers=_viewer_headers(base_url)) as _client:
        try:
            _resp = await _client.get(f"{base_url}/api/eval/experiment/{encoded_eid}/tests")
            _resp.raise_for_status()
            tests_data = _resp.json()
        except httpx.HTTPError:
            pass  # Fall back to empty tests

    tests = tests_data.get("tests", [])

    if json_output:
        print(json.dumps({"summary": summary, "tests": tests}, indent=2, default=str))
        return

    # Format summary
    overall = summary.get("overall", {})
    total = overall.get("total", 0)
    passed = overall.get("passed", 0)
    failed = total - passed
    rate = overall.get("success_rate", 0)
    avg_score = overall.get("avg_score", 0)

    print(f"# Experiment: {experiment_id}")
    print()
    print(
        f"Total: {total} | Passed: {passed} | Failed: {failed} | Success rate: {rate:.0%} | Avg score: {avg_score:.2f}"
    )

    # By model
    by_model = summary.get("by_model", {})
    if by_model:
        print()
        print("## By Model")
        for model, stats in sorted(by_model.items()):
            m_total = stats.get("total", 0)
            m_passed = stats.get("passed", 0)
            m_rate = m_passed / m_total if m_total else 0
            print(f"  {model}: {m_passed}/{m_total} ({m_rate:.0%})")

    # By test type
    by_type = summary.get("by_test_type", {})
    if by_type:
        print()
        print("## By Test Type")
        for ttype, stats in sorted(by_type.items()):
            t_total = stats.get("total", 0)
            t_passed = stats.get("passed", 0)
            t_rate = t_passed / t_total if t_total else 0
            print(f"  {ttype}: {t_passed}/{t_total} ({t_rate:.0%})")

    # Failed tests
    failed_tests = [t for t in tests if t.get("passed") == False]  # noqa: E712 — explicit False, not None/missing
    if failed_tests:
        print()
        print(f"## Failed Tests ({len(failed_tests)})")
        for t in failed_tests[:20]:  # Show max 20
            sid = t.get("session_id", "?")
            name = t.get("display_name") or t.get("test_name") or t.get("test_id", "?")
            score = t.get("score")
            score_str = f" score={score:.2f}" if score is not None else ""
            print(f"  {name}{score_str}")
            if sid and sid != "?":
                print(f"    trace-explorer --viewer {base_url} --session-id '{sid}'")
        if len(failed_tests) > 20:
            print(f"  ... and {len(failed_tests) - 20} more")

    # Navigation
    print()
    print("## Navigation")
    print("→ Drill into a trace:")
    print(f"  trace-explorer --viewer {base_url} --session-id '<session_id>'")
    print("→ Show this as JSON:")
    print(f"  trace-explorer --viewer {base_url} --experiment '{experiment_id}' --json")


def _handle_install_skill() -> None:
    """Install the trace-explorer Claude Code skill to ~/.claude/skills/.

    Idempotent: prints 'already up to date' if the installed skill matches
    the current version, 'updated' if it was changed.
    """
    import hashlib
    import shutil

    skill_src = Path(__file__).parent / "skill" / "SKILL.md"
    if not skill_src.exists():
        print(f"Error: Skill file not found: {skill_src}", file=sys.stderr)
        sys.exit(1)

    skill_dir = Path.home() / ".claude" / "skills" / "trace-explorer"
    skill_dir.mkdir(parents=True, exist_ok=True)
    dest = skill_dir / "SKILL.md"

    src_hash = hashlib.md5(skill_src.read_bytes()).hexdigest()
    if dest.exists() and hashlib.md5(dest.read_bytes()).hexdigest() == src_hash:
        print(f"trace-explorer skill already up to date ({dest})")
        return

    action = "Updated" if dest.exists() else "Installed"
    shutil.copy2(skill_src, dest)
    print(f"{action} trace-explorer skill: {dest}")


def main() -> None:
    """Command-line interface for trace_explorer."""
    import asyncio

    asyncio.run(_async_main())


async def _try_thin_client(viewer_url: str, session_id: str) -> TraceExplorerClient | None:
    """Try to connect via thin-client endpoints; return None if unavailable."""
    import httpx

    from aster.trace_explorer.client import TraceExplorerClient

    base = viewer_url.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=5, headers=_viewer_headers(base)) as client:
            resp = await client.get(
                f"{base}/api/explorer/summary",
                params={"session_id": session_id},
            )
            if resp.status_code == 200:
                return TraceExplorerClient(viewer_url, session_id)
    except httpx.RequestError:
        pass
    return None


async def _async_main() -> None:
    from aster.trace_explorer.explorer import TraceExplorer

    """Async implementation of the CLI."""
    import argparse

    _cli_mode.set(True)

    parser = argparse.ArgumentParser(
        prog="trace-explorer",
        description="Explore agent traces from .jsonl files or a viewer API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (file mode):
  trace-explorer trace.jsonl                    # Show overview
  trace-explorer trace.jsonl --verbose          # Show full details
  trace-explorer trace.jsonl --session abc123   # Show session details
  trace-explorer trace.jsonl --session abc123 --turn 0  # Show turn details
  trace-explorer trace.jsonl --errors           # Show all errors
  trace-explorer trace.jsonl --search "pattern" # Search for pattern
  trace-explorer trace.jsonl --diff other.jsonl # Compare two traces
  trace-explorer trace.jsonl --json             # Structured JSON output
  trace-explorer trace.jsonl --root-generation 1  # Select root generation
  trace-explorer trace.jsonl --timeline         # Show event timeline
  trace-explorer trace.jsonl --first-error      # Jump to first error
  trace-explorer trace.jsonl --raw abc123       # Show raw span data
  trace-explorer trace.jsonl --api-help         # Show API guide

Examples (viewer mode):
  trace-explorer --viewer http://localhost:5001 --session-id abc123
  trace-explorer --viewer http://localhost:5001 --session-id abc123 --errors
  trace-explorer --viewer http://localhost:5001 --session-id abc123 --session abc123 --turn 0
  trace-explorer --viewer http://localhost:5001 --session-id abc123 --span-id deadbeef

Examples (experiment mode):
  trace-explorer --viewer http://localhost:5001 --experiment my_eval_run
  trace-explorer --viewer http://localhost:5001 --experiment my_eval_run --errors    # Python exceptions
  trace-explorer --viewer http://localhost:5001 --experiment my_eval_run --failures  # Wrong answers
  trace-explorer --viewer http://localhost:5001 --experiment my_eval_run --search "task_dir"
  trace-explorer --viewer http://localhost:5001 --experiment my_eval_run --json
        """,
    )

    # Data source (mutually exclusive: file or viewer)
    parser.add_argument("trace_file", nargs="?", help="Path to .jsonl trace file")
    parser.add_argument(
        "--viewer", metavar="URL", help="Viewer base URL (e.g., http://localhost:5001)"
    )
    parser.add_argument(
        "--session-id", metavar="ID", help="Session ID to load from viewer (requires --viewer)"
    )
    parser.add_argument(
        "--span-id",
        metavar="ID",
        help="Jump to a specific span (requires --viewer and --session-id)",
    )
    parser.add_argument(
        "--experiment",
        metavar="ID",
        help="Show experiment summary with test results (requires --viewer)",
    )
    parser.add_argument(
        "--install-skill",
        action="store_true",
        help="Install Claude Code skill to ~/.claude/skills/",
    )

    # Display options
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Show full details (concise=False)"
    )
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress parser warnings")
    parser.add_argument("--session", "-s", metavar="ID", help="Show details for session ID")
    parser.add_argument(
        "--turn", "-t", type=int, metavar="N", help="Show turn N (requires --session)"
    )
    parser.add_argument("--errors", "-e", action="store_true", help="Show all errors")
    parser.add_argument(
        "--failures",
        action="store_true",
        help="Show eval failure reasons across all failed sessions (requires --experiment)",
    )
    parser.add_argument("--eval", action="store_true", help="Show evaluation context")
    parser.add_argument("--search", metavar="PATTERN", help="Search for regex pattern")
    parser.add_argument("--diff", metavar="OTHER", help="Compare with another trace file")
    parser.add_argument("--timeline", action="store_true", help="Show chronological event timeline")
    parser.add_argument("--first-error", action="store_true", help="Jump to the first error")
    parser.add_argument("--raw", metavar="SPAN_ID", help="Show raw span data for given span ID")
    parser.add_argument("--api-help", action="store_true", help="Show API guide")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    parser.add_argument(
        "--root-generation",
        type=int,
        metavar="N",
        help="Select Nth root generation (0-based) when multiple roots exist",
    )
    parser.add_argument(
        "--harness",
        action="store_true",
        help="Show harness telemetry (model-helping patterns tracked via OTLP spans)",
    )
    parser.add_argument(
        "--no-reasoning",
        action="store_true",
        help="Hide model reasoning_content in session and turn output",
    )

    args = parser.parse_args()

    # Handle --api-help and --install-skill without requiring trace file
    if args.api_help:
        print(TraceExplorer.__doc__ or "No documentation available.")
        return

    if args.install_skill:
        _handle_install_skill()
        return

    # Validate data source arguments
    if args.viewer:
        if not args.session_id and not args.experiment:
            print("Error: --viewer requires --session-id or --experiment", file=sys.stderr)
            sys.exit(1)
        if args.trace_file:
            print("Error: Cannot specify both trace_file and --viewer", file=sys.stderr)
            sys.exit(1)
    elif args.session_id or args.span_id or args.experiment:
        print("Error: --session-id, --span-id, and --experiment require --viewer", file=sys.stderr)
        sys.exit(1)
    elif not args.trace_file:
        parser.print_help()
        sys.exit(1)

    # Set quiet mode before loading trace
    if args.quiet:
        set_quiet_mode(True)

    # Handle --experiment: show experiment summary (no trace loading needed)
    if args.experiment:
        exclusive = [args.errors, args.failures, bool(args.search)]
        if sum(exclusive) > 1:
            print(
                "Error: --errors, --failures, and --search are mutually exclusive with --experiment",
                file=sys.stderr,
            )
            sys.exit(1)
        if args.errors:
            await _handle_experiment_errors(args.viewer, args.experiment)
        elif args.failures:
            await _handle_experiment_failures(args.viewer, args.experiment)
        elif args.search:
            await _handle_experiment_search(args.viewer, args.experiment, args.search)
        else:
            await _handle_experiment(args.viewer, args.experiment, json_output=args.json)
        return

    # Load trace from file or viewer
    trace: Any
    try:
        if args.viewer:
            # Try thin-client path first (server-side execution, much faster)
            if (
                not args.json
                and not args.diff
                and not args.raw
                and not args.harness
                and args.root_generation is None
            ):
                trace = await _try_thin_client(args.viewer, args.session_id)
            else:
                trace = None
            # Fall back to full loading if thin client unavailable
            if trace is None:
                trace = await _explorer_cls().from_viewer(
                    args.viewer,
                    args.session_id,
                    root_generation_index=args.root_generation,
                )
        else:
            trace = await TraceExplorer.from_file(
                args.trace_file,
                root_generation_index=args.root_generation,
            )
    except FileNotFoundError:
        print(f"Error: File not found: {args.trace_file}", file=sys.stderr)
        sys.exit(1)
    except (ValueError, ConnectionError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Handle commands
    def _print_json(data: Any) -> None:
        print(json.dumps(data, indent=2, default=str))

    # --span-id takes priority: jump directly to that span
    if args.span_id:
        print(await trace.find_span(args.span_id, json_output=args.json))
        return

    if args.diff:
        # Load second trace for comparison
        try:
            trace2 = await TraceExplorer.from_file(
                args.diff, root_generation_index=args.root_generation
            )
        except FileNotFoundError:
            print(f"Error: File not found: {args.diff}", file=sys.stderr)
            sys.exit(1)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        if args.json:
            _print_json(await trace.compare_data(trace2))
        else:
            print(await trace.compare(trace2))
    elif args.raw:
        if args.json:
            _print_json(await trace.get_raw_span_data(args.raw))
        else:
            print(await trace.get_raw_span(args.raw))
    elif args.timeline:
        if args.json:
            _print_json(await trace.get_timeline_data())
        else:
            print(await trace.get_timeline())
    elif args.first_error:
        if args.json:
            _print_json(await trace.find_first_error_data())
        else:
            print(await trace.find_first_error())
    elif args.turn is not None:
        if not args.session:
            print("Error: --turn requires --session", file=sys.stderr)
            sys.exit(1)
        if args.json:
            turn = await trace.get_turn_data(args.session, args.turn)
            _print_json(turn.to_dict() if turn else None)
        else:
            print(
                await trace.get_turn(
                    args.session, args.turn, include_reasoning=not args.no_reasoning
                )
            )
    elif args.harness:
        session_id = args.session if args.session else None
        if args.json:
            _print_json(await trace.get_harness_telemetry_data(session_id))
        else:
            print(await trace.get_harness_telemetry(session_id))
    elif args.session:
        if args.json:
            _print_json((await trace.get_session_data(args.session)).to_dict())
        else:
            print(
                await trace.get_session(
                    args.session, concise=not args.verbose, include_reasoning=not args.no_reasoning
                )
            )
    elif args.errors:
        if args.json:
            _print_json(await trace.get_errors_data())
        else:
            print(await trace.get_errors())
    elif args.eval:
        if args.json:
            _print_json(await trace.get_eval_context_data())
        else:
            print(await trace.get_eval_context())
    elif args.search:
        if args.json:
            _print_json(await trace.search_data(args.search))
        else:
            print(await trace.search(args.search, concise=not args.verbose))
    else:
        # Default: show overview
        if args.json:
            overview = await trace.get_overview_data()
            _print_json(overview.to_dict() if overview else None)
        else:
            print(await trace.get_overview(concise=not args.verbose))


if __name__ == "__main__":
    main()
