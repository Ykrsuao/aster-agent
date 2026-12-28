# Frozen terminal coding baseline

This is a small, deterministic coding-workspace baseline for the existing
`CodingAgent`. The ten tasks cover boundary bugs, Unicode, CSV, timezones,
cross-file changes, a shared-helper refactor, failing-test diagnosis, path input
validation, CLI exit behavior and configuration preservation.

Run without a provider:

```powershell
uv run --no-sync python scripts/terminal_acceptance.py --list
uv run --no-sync python scripts/terminal_acceptance.py --self-check
uv run --no-sync pytest tests/test_terminal_acceptance.py
```

Run a saved model alias explicitly on native Windows (this sends real,
potentially billable requests):

```powershell
uv run --no-sync python scripts/terminal_acceptance.py --model ALIAS --output artifacts/terminal-candidate
```

`--task ID` selects a frozen task for diagnosis. The defaults are 180 seconds per
task, eight model calls across the shared client, 4,096 output tokens per call,
and no endpoint retries. These settings do not modify saved model configuration.
Use a fresh output directory for each attempt; failures and their workspaces are
retained. Run the complete ten-task set for comparisons and keep the fixture,
runner and candidate hashes with the result. Do not replace failed tasks after a run.

Live runs currently require native Windows: the runner invokes the real coding
agent in a separate process and uses a Windows Job Object to terminate its process
tree at the deadline. `--list` and `--self-check` also work on other platforms;
POSIX process groups alone cannot clean up shell children that create new sessions. Only seed files and the prompt enter the workspace;
reference solutions and final checks are not copied there. After the agent has
stopped, the parent supplies independent checks over stdin. Completion messages
alone never pass a task; protected public tests must stay unchanged. Self-check
proves that every original seed fails and each reference solution passes.

Reports include the overall success verdict and separate `verification_passed` /
`verification_reason` fields, elapsed time, attempted/completed calls, provider
token usage and cost, and manual intervention count (zero for unattended runs).
Provider-reported cache reads, cache writes and reasoning tokens stay separately
labelled. A derived cache-hit ratio is shown only when both input and cache-read
counts are reported for every response; an unavailable cache counter remains unknown.
Correct files do not count as an overall pass if the agent failed to complete
within the declared budget. Missing usage or an unfinished billed request makes totals unknown; a known
subtotal is retained separately. Raw provider responses and exception messages
are not exported. Generated files remain in each task workspace for inspection.

## Compare an optimization with its baseline

Use clean checkouts and the same runner, fixture, resolved model configuration,
and limits. Start with commit `14bcf99e` for prompt-cache work. Run the original
acceptance command in each checkout and save its report. Use the same machine,
dependency versions, runner options (including `--serial-calls`) and provider route.
For repeated live runs, interleave
versions and record whether provider cache state was warm or unknown. The model
fingerprint records settings from the client and the endpoint origin. Keep the
full endpoint route and provider settings fixed when collecting reports.

Run the comparison from the checkout that has the comparison script:

```powershell
uv run --offline --no-sync python scripts/compare_terminal_acceptance.py .aster/baseline/report.json .aster/candidate/report.json
```

For multiple runs, pass the directories containing `repeat-1/report.json`,
`repeat-2/report.json`, and onward, plus the same `--repeats` count. The comparison
reads original per-task records and requires all ten tasks in every repeat.
It rejects mismatched runner and fixture hashes, model fingerprints, evidence
type, and limits. Label local changes using the source metadata in each report.
Scripted reports carry `measurement_kind: offline-scripted` in the comparison.

The comparison reports changes in autonomous completion, independent verification,
full passes, calls, token counts, latency and known cost for the suite and each task.
Losing a pass on one task fails the comparison even if another task improves.
Exit 0 means no observed per-task loss in completion or independent verification
and no increase in manual intervention. Exit 1 signals a regression or increased
intervention. Exit 2 signals invalid or incompatible evidence. Repeated runs of
both versions help measure model variation before attributing a change to an
optimization. A non-regressing result does not mean failed tasks now pass.

The JSON also gives candidate-minus-baseline deltas for total elapsed worker time,
model calls, input and output tokens, and cost. `cost_per_success_usd` divides the
cost of the entire run, including failed attempts, by the number of full passes.
When a run has missing cost evidence or zero passes, the ratio is `null`.
Compare costs and latency once the candidate clears the quality checks.

The archived 2026-11-20 reports are historical context rather than compatible
baseline inputs: the 6/10 run used an eight-call budget, the 10/10 run used twelve
calls, and the saved reports predate the resolved model identity/fingerprint.
The runs therefore do not prove a quality change from commit `14bcf99e` or satisfy
the comparison command's matched-run requirements.

The offline tests exercise each frozen task using a scripted client, real file
edits and the independent verifier. Windows baseline checks rejected all 10
broken seeds and accepted all 10 reference edits through the worker. The
comparison tests include a lost pass hidden by a gain on a different task.

This measures small programming tasks through `CodingAgent`, not terminal input,
session recovery, installation, upgrade compatibility or real-world project
success rates. Native execution is not an OS sandbox: subprocess deadlines and
keeping verifier files outside the workspace do not contain hostile generated
Python. Use a disposable OS-isolated environment for untrusted models or inputs.
