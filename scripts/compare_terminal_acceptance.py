# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two frozen CodingAgent runs offline, using their original task reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import terminal_acceptance as acceptance
from scripts.check_release_evidence import EvidenceError, json_data


def _read_run(path: Path, task_ids: list[str], repeats: int) -> tuple[dict, list[dict]]:
    if path.is_file():
        paths = [path]
    else:
        paths = sorted(path.glob("repeat-*/report.json"))
        if (path / "report.json").exists():
            paths.append(path / "report.json")
    reports = [json_data(p.read_bytes()) for p in paths]
    try:
        summary = acceptance.aggregate_reports(
            reports, expected_task_ids=task_ids, expected_repeats=repeats
        )
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("malformed terminal acceptance report") from exc
    for report in reports:
        for task in report["tasks"]:
            if task["attempted_calls"] > summary["limits"]["max_calls"]:
                raise ValueError("task exceeded the declared call budget")
            if task["agent_completed"] and not task["completed_calls"]:
                raise ValueError("completed task has no model response")
            if task.get("total_tokens_complete") is True and (
                task.get("input_tokens_complete") is not True
                or task.get("output_tokens_complete") is not True
                or task["total_tokens"] != task["input_tokens"] + task["output_tokens"]
            ):
                raise ValueError("total tokens contradict the input and output counts")
    return summary, reports


def _task_results(reports: list[dict], task_ids: list[str]) -> dict[str, list[dict]]:
    return {
        task_id: [task for report in reports for task in report["tasks"] if task["id"] == task_id]
        for task_id in task_ids
    }


def _metrics(run: dict) -> dict:
    cost = run["cost_usd"]
    passed = run["passed"]
    return {
        "agent_completed": run["agent_completed"],
        "verification_passed": run["verification_passed"],
        "passed": passed,
        "passed_rate": run["passed_rate"],
        "manual_interventions": run["manual_interventions"],
        "attempted_calls": run["attempted_calls"],
        "completed_calls": run["completed_calls"],
        "elapsed_seconds": run["elapsed_seconds"],
        "input_tokens": run["input_tokens"],
        "output_tokens": run["output_tokens"],
        "total_tokens": run["total_tokens"],
        "cached_input_tokens": run["cached_input_tokens"],
        "uncached_input_tokens": run["uncached_input_tokens"],
        "cache_write_input_tokens": run["cache_write_input_tokens"],
        "reasoning_tokens": run["reasoning_tokens"],
        "cache_hit_ratio": run["cache_hit_ratio"],
        "cost_usd": cost,
        "cost_per_success_usd": cost / passed if passed and cost is not None else None,
    }


def _task_metrics(rows: list[dict]) -> dict:
    passed = sum(row["passed"] for row in rows)
    result = {
        "observations": len(rows),
        "agent_completed": sum(row["agent_completed"] for row in rows),
        "verification_passed": sum(row["verification_passed"] for row in rows),
        "passed": passed,
        "passed_rate": passed / len(rows),
        "manual_interventions": sum(row["manual_interventions"] for row in rows),
        "attempted_calls": sum(row["attempted_calls"] for row in rows),
        "completed_calls": sum(row["completed_calls"] for row in rows),
        "elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
    }
    known_usage: dict[str, int] = {}
    complete_usage: dict[str, bool] = {}
    for name in (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cached_input_tokens",
        "uncached_input_tokens",
        "cache_write_input_tokens",
        "reasoning_tokens",
    ):
        subtotal, complete = f"known_{name}", f"{name}_complete"
        known = sum(row.get(subtotal) or 0 for row in rows)
        is_complete = all(row.get(complete) is True for row in rows)
        result[name] = known if is_complete else None
        known_usage[name] = known
        complete_usage[name] = is_complete
        result[f"known_{name}"] = known
        result[f"{name}_complete"] = is_complete
    known_cost = sum(row.get("known_cost_subtotal_usd") or 0 for row in rows)
    cost_complete = all(row.get("cost_complete") is True for row in rows)
    result["cost_usd"] = known_cost if cost_complete else None
    result["cost_per_success_usd"] = known_cost / passed if cost_complete and passed else None
    input_tokens = result["input_tokens"]
    cached_tokens = result["cached_input_tokens"]
    result["cache_hit_ratio"] = (
        cached_tokens / input_tokens
        if input_tokens is not None
        and cached_tokens is not None
        and result["uncached_input_tokens_complete"]
        and input_tokens
        else None
    )
    result.update({f"known_{name}": value for name, value in known_usage.items()})
    result.update({f"{name}_complete": value for name, value in complete_usage.items()})
    result["known_cost_subtotal_usd"] = known_cost
    result["cost_complete"] = cost_complete
    return result


def compare(baseline: Path, candidate: Path, *, repeats: int = 1) -> dict:
    tasks, _ = acceptance.load_tasks()
    task_ids = [task["id"] for task in tasks]
    categories = {task["id"]: task["category"] for task in tasks}
    before, before_reports = _read_run(baseline, task_ids, repeats)
    after, after_reports = _read_run(candidate, task_ids, repeats)
    conditions = (
        "fixture_sha256",
        "runner_sha256",
        "model_fingerprint",
        "measurement_kind",
        "limits",
        "recovery_scopes",
    )
    for key in conditions:
        if before[key] != after[key]:
            raise ValueError(f"incompatible reports: {key} differs")

    # Aggregation orders tasks by frozen ID, even when workers returned them out of order.
    regressions = {}
    for old, new in zip(before["tasks"], after["tasks"], strict=True):
        drops = {
            name: {"baseline": old[name], "candidate": new[name]}
            for name in ("agent_completed", "verification_passed", "passed")
            if new[name] < old[name]
        }
        if drops:
            regressions[old["id"]] = drops

    previous, current = _metrics(before), _metrics(after)
    baseline_tasks = _task_results(before_reports, task_ids)
    candidate_tasks = _task_results(after_reports, task_ids)
    if regressions or current["manual_interventions"] > previous["manual_interventions"]:
        verdict = "regression"
    else:
        verdict = "non_regressing"
    task_comparisons = []
    for task_id in task_ids:
        before_row = _task_metrics(baseline_tasks[task_id])
        after_row = _task_metrics(candidate_tasks[task_id])
        task_comparisons.append(
            {
                "id": task_id,
                "category": categories[task_id],
                "baseline": before_row,
                "candidate": after_row,
                "delta": {
                    key: after_row[key] - before_row[key]
                    if after_row[key] is not None and before_row[key] is not None
                    else None
                    for key in before_row
                },
            }
        )
    return {
        "quality": verdict,
        "regressions": regressions,
        **{key: before[key] for key in conditions},
        "repeats": repeats,
        "observations_per_run": before["observations"],
        "baseline": {"source": before["candidate"], **previous},
        "candidate": {"source": after["candidate"], **current},
        "tasks": task_comparisons,
        "delta": {
            key: value - previous[key] if value is not None and previous[key] is not None else None
            for key, value in current.items()
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Baseline report.json or run directory")
    parser.add_argument("candidate", type=Path, help="Candidate report.json or run directory")
    parser.add_argument("--repeats", type=int, default=1, help="Expected complete runs per version")
    args = parser.parse_args(argv)
    try:
        result = compare(args.baseline, args.candidate, repeats=args.repeats)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, EvidenceError) as exc:
        parser.error(str(exc))
    return 0 if result["quality"] == "non_regressing" else 1


if __name__ == "__main__":
    raise SystemExit(main())
