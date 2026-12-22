# SPDX-License-Identifier: Apache-2.0
"""New evaluation outputs and archived results stay out of trace operations."""

import json
from datetime import datetime

import pytest
from aster_cli.commands import traces
from click.testing import CliRunner

from aster.trace_explorer import TraceExplorer
from eval_pipeline.eval_parser import EvalFileParser
from eval_pipeline.experiment_writer import ExperimentWriter


def test_writer_uses_aster_filename_and_roundtrips(tmp_path):
    writer = ExperimentWriter(tmp_path, "sample", datetime(2026, 11, 12, 12, 0))
    path = writer.start(models=["synthetic"])
    writer.finalize()

    assert path.name == "sample_20261112_120000.aster-eval.jsonl"
    metadata, results, completion, _annotations = EvalFileParser().parse_file(path)
    assert metadata is not None
    assert metadata.metadata.suite_name == "sample"
    assert results == []
    assert completion is not None
    assert completion.status == "completed"


def test_trace_cleanup_excludes_current_and_archived_eval_files(tmp_path):
    eval_files = []
    for suffix in (".aster-eval.jsonl", ".noo-eval.jsonl", ".006eval.json"):
        path = tmp_path / f"result{suffix}"
        path.write_text("{}\n", encoding="utf-8")
        eval_files.append(path)
    trace = tmp_path / "run.jsonl"
    trace.write_text('{"span_id": "abc123", "name": "test"}\n', encoding="utf-8")
    journal = tmp_path / "session.aster.jsonl"
    journal.write_text('{"resourceSpans": []}\n', encoding="utf-8")
    (tmp_path / "run.annotations.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "dataset.jsonl").write_text('{"prompt": "not a trace"}\n', encoding="utf-8")
    (tmp_path / "tui-input-history.jsonl").write_text('{"text": "hi"}\n', encoding="utf-8")

    assert traces._find_trace_files(tmp_path) == sorted([trace, journal])
    assert traces._find_eval_files(tmp_path) == sorted(eval_files)

    result = CliRunner().invoke(traces.command, ["delete", str(tmp_path), "--all", "--dry-run"])
    assert result.exit_code == 0
    assert "Found 2 trace files" in result.output
    assert "dataset.jsonl" not in result.output
    assert "tui-input-history.jsonl" not in result.output
    assert all(path.name not in result.output for path in eval_files)
    assert all(path.exists() for path in [trace, journal, *eval_files])


def test_cleanup_preserves_sessions_and_ambiguous_files(tmp_path):
    from aster.tracing._journal_file_exporter import JournalFileWriter

    JournalFileWriter(tmp_path).append_call("tracked", {"call_id": "abc"})
    attributes = [{"key": "session.id", "value": {"stringValue": "demo"}}]
    untracked = {"span_id": "abc", "name": "run"}
    for name, resource in (
        ("resource", {"resource": {"attributes": attributes}}),
        ("span", {"scopeSpans": [{"spans": [{"attributes": attributes}]}]}),
    ):
        record = {"padding": "x" * 5000, "resourceSpans": [resource]}
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "late.jsonl").write_text(
        json.dumps(untracked) + "\n" + json.dumps({**untracked, "session.id": "late"}),
        encoding="utf-8",
    )
    (tmp_path / "partial.jsonl").write_text(json.dumps(untracked) + "\n{", encoding="utf-8")
    (tmp_path / "survey.jsonl").write_text('{"trace_id":"review-1","rating":5}', encoding="utf-8")
    kept = set(tmp_path.iterdir())
    (tmp_path / "orphan.jsonl").write_text(json.dumps(untracked), encoding="utf-8")
    stats = CliRunner().invoke(traces.command, ["stats", str(tmp_path)])
    assert stats.exit_code == 0, stats.output
    assert "With session.id: 4" in stats.output
    assert "Without session: 1" in stats.output
    result = CliRunner().invoke(traces.command, ["delete", str(tmp_path), "-y"])
    assert result.exit_code == 0, result.output
    assert set(tmp_path.iterdir()) == kept

    mixed = tmp_path / "mixed.aster.jsonl"
    mixed.write_text(json.dumps(untracked) + '\n{"rating":5}', encoding="utf-8")
    invalid = tmp_path / "bad-scope.jsonl"
    invalid.write_text('{"resourceSpans":[{"scopeSpans":[{"spans":null}]}]}', encoding="utf-8")
    unknown = tmp_path / "unknown.aster.jsonl"
    manifest = json.loads((tmp_path / "tracked.aster.jsonl").read_text().splitlines()[0])
    manifest["asterJournal"]["type"] = "unknown"
    unknown.write_text(json.dumps(manifest), encoding="utf-8")
    exported = tmp_path / "export.jsonl"
    exported.write_text(json.dumps(untracked) + '\n{"annotations":[]}', encoding="utf-8")
    result = CliRunner().invoke(traces.command, ["delete", str(tmp_path), "--all", "-y"])
    assert result.exit_code == 0, result.output
    assert set(tmp_path.iterdir()) == {
        mixed,
        invalid,
        unknown,
        tmp_path / "partial.jsonl",
        tmp_path / "survey.jsonl",
    }


def test_cleanup_skips_trace_updated_during_confirmation(tmp_path, monkeypatch):
    path = tmp_path / "active.jsonl"
    path.write_text('{"span_id":"abc","name":"run"}\n', encoding="utf-8")

    def append_session(*args, **kwargs):
        with path.open("a", encoding="utf-8") as stream:
            stream.write('{"span_id":"next","name":"run","session_id":"active"}\n')
        return True

    monkeypatch.setattr("click.confirm", append_session)
    result = CliRunner().invoke(traces.command, ["delete", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "changed since scan" in result.output
    assert path.exists()


def test_traces_default_stats_and_delete_only_scan_discovered_trace_dirs(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    fixture = tmp_path / "tests" / "fixture.jsonl"
    fixture.write_text('{"span_id": "should-not-scan"}\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRACE_DIR", raising=False)

    res_stats = CliRunner().invoke(traces.command, ["stats"])
    assert res_stats.exit_code == 0
    assert "No trace directories found." in res_stats.output

    res_del = CliRunner().invoke(traces.command, ["delete", "--all", "--dry-run"])
    assert res_del.exit_code == 0
    assert "No trace directories found." in res_del.output

    trace_dir = tmp_path / ".aster" / "traces"
    trace_dir.mkdir(parents=True)
    real_trace = trace_dir / "run.aster.jsonl"
    real_trace.write_text('{"resourceSpans": []}\n', encoding="utf-8")

    res_stats2 = CliRunner().invoke(traces.command, ["stats"])
    assert res_stats2.exit_code == 0
    assert "Trace files:     1" in res_stats2.output
    assert "fixture.jsonl" not in res_stats2.output


@pytest.mark.parametrize("suffix", [".aster-eval.jsonl", ".noo-eval.jsonl", ".006eval.json"])
async def test_trace_explorer_rejects_evaluation_artifacts(tmp_path, suffix):
    path = tmp_path / f"result{suffix}"
    with pytest.raises(ValueError, match="Cannot load eval file as trace"):
        await TraceExplorer.from_file(path)


async def test_trace_explorer_loads_portable_aster_journal_and_reconstructs_messages(tmp_path):
    """Portable .aster.jsonl files with asterJournal envelopes load and reconstruct LLM turns."""
    import json

    journal_path = tmp_path / "sess_demo.aster.jsonl"
    records = [
        {
            "asterJournal": {
                "format": "aster.message_journal",
                "version": 1,
                "type": "manifest",
                "session_id": "sess_demo",
            }
        },
        {
            "asterJournal": {
                "format": "aster.message_journal",
                "version": 1,
                "type": "blocks",
                "session_id": "sess_demo",
                "blocks": [
                    {"hash": "h_in", "content": "What is 2+2?"},
                    {"hash": "h_out", "content": "4"},
                ],
            }
        },
        {
            "resourceSpans": [
                {
                    "resource": {"attributes": []},
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "traceId": "t1",
                                    "spanId": "sp_agent",
                                    "name": "method.solve",
                                    "startTimeUnixNano": "1000000",
                                    "endTimeUnixNano": "5000000",
                                    "attributes": [
                                        {
                                            "key": "openinference.span.kind",
                                            "value": {"stringValue": "AGENT"},
                                        },
                                        {
                                            "key": "agent.name",
                                            "value": {"stringValue": "DemoAgent"},
                                        },
                                        {
                                            "key": "agent.method",
                                            "value": {"stringValue": "solve"},
                                        },
                                    ],
                                    "status": {"code": 1},
                                },
                                {
                                    "traceId": "t1",
                                    "spanId": "sp_gen",
                                    "parentSpanId": "sp_agent",
                                    "name": "generation",
                                    "startTimeUnixNano": "1500000",
                                    "endTimeUnixNano": "4500000",
                                    "attributes": [
                                        {
                                            "key": "generation.id",
                                            "value": {"stringValue": "gen123456"},
                                        },
                                        {
                                            "key": "agent.name",
                                            "value": {"stringValue": "DemoAgent"},
                                        },
                                        {
                                            "key": "agent.method",
                                            "value": {"stringValue": "solve"},
                                        },
                                    ],
                                    "status": {"code": 1},
                                },
                                {
                                    "traceId": "t1",
                                    "spanId": "sp_llm",
                                    "parentSpanId": "sp_gen",
                                    "name": "aresponses",
                                    "startTimeUnixNano": "2000000",
                                    "endTimeUnixNano": "4000000",
                                    "attributes": [
                                        {
                                            "key": "openinference.span.kind",
                                            "value": {"stringValue": "LLM"},
                                        },
                                        {
                                            "key": "llm.model_name",
                                            "value": {"stringValue": "demo-model"},
                                        },
                                    ],
                                    "status": {"code": 1},
                                },
                            ]
                        }
                    ],
                }
            ]
        },
        {
            "asterJournal": {
                "format": "aster.message_journal",
                "version": 1,
                "type": "call",
                "session_id": "sess_demo",
                "call": {
                    "call_id": "call_1",
                    "span_id": "sp_llm",
                    "input_skeleton": [{"role": "user", "parts": [{"block_hash": "h_in"}]}],
                    "output_messages": [{"role": "assistant", "parts": [{"block_hash": "h_out"}]}],
                },
            }
        },
    ]
    journal_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    explorer = await TraceExplorer.from_file(journal_path)
    sessions = await explorer.get_session_list()
    assert len(sessions) == 1
    assert sessions[0].agent_name == "DemoAgent"
    assert sessions[0].method_name == "solve"
    assert sessions[0].turn_count == 1
    turn = await explorer.get_turn(sessions[0].session_id, 0)
    assert "What is 2+2?" in turn
    assert "4" in turn
