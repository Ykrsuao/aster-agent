# Prompt-cache continuity in terminal coding workflows

Research question: does a terminal coding conversation preserve reusable prompt
content through file edits, verification, follow-up questions and session resume?

`offline_baseline.py` drives the real `CodingAgent`, file tools, verification and
SQLite save/restore using scripted `FakeLLMClient` responses. Its workspace and
configuration are synthetic and temporary; HTTP requests are blocked. The existing
ACP `ContextObserver` supplies context composition boundaries. History summarizing
is disabled so this experiment isolates ordinary turns and persistence. No provider
calls, private request contents, credentials or prompt hashes are emitted.

Metrics: per-block character counts, stable/dynamic character totals, emitted
dynamic-block names and whether the previous stable prefix and complete request remain
identical. `request_chars` counts the full neutral request serialized as JSON.
These are structural measurements, **not provider tokens or cache-hit rates**.

Run from the checkout with its CLI and ACP extras installed:

```powershell
uv run --no-sync python experiments/prompt_cache/offline_baseline.py
```

The driver asserts the edit, completed verification, eight model calls and stable
prefix continuity. It prints a JSON report for read/edit/verify, follow-up and
SQLite resume phases. The `run_baseline()` coroutine returns the same report for
use by other offline checks. Counts sum rendered block content; separator and
outer-envelope text are excluded. Historical user messages are before the cache
boundary and are not counted as dynamic context.

## Results — December 1, 2026

Windows checkout, eight model requests. Before the snapshot fix, the first
request after closing and reopening SQLite moved `python_tools` (9,208 characters)
and `repository_instructions` (182 characters) out of the stable prefix. The
command failed its prefix-continuity assertion. Literal snapshot blocks had lost
their `prefix=True` declaration.

| Measurement | Before snapshot fix | After snapshot fix |
| --- | ---: | ---: |
| Stable system block characters before resume | 20,470 | 20,470 |
| Stable system block characters after resume | 11,080 | 20,470 |
| Dynamic block characters, first resumed request | 11,982 | 2,592 |
| Dynamic block characters, second resumed request | 12,175 | 2,785 |
| Prefix continuity, first resumed request | Failed | Passed |
| Prefix continuity, all seven request transitions | 6 / 7 | 7 / 7 |

The fix keeps **9,390 characters per resumed request** in the reusable prefix.
This is structural evidence, not a measured cache-hit improvement or token saving.
Provider tokenization, cache lifetime and backend routing are outside this offline
experiment. Absolute sizes depend on the platform and installed tool surface.

### Long tool output and SQLite resume

```powershell
uv run --offline --no-sync python experiments/prompt_cache/offline_baseline.py --long-output
```

The eight-call workflow also reads a generated 300-line diagnostic file. It
checks that all 12,600 characters of the tool output reach the next model request
and remain in the first request after closing and reopening SQLite. The required
host check must stay passed through restore, and all seven previous-request
transitions must remain intact. The test suite also removes one middle line to
verify that the check detects missing evidence. Only sizes and counters are
reported. On Windows with the `14bcf99e` runtime and the new fixture, the run
preserved the full output and passed 7/7 transitions across eight scripted calls.
Use the [terminal task comparison](../../tests/fixtures/terminal_acceptance/README.md#compare-an-optimization-with-its-baseline)
to assess task completion, independently verified correctness and cost with a
real model. The archived 6/10 and 10/10 task runs used different call budgets and
old reports without model fingerprints. They cannot establish a quality change
from the cache baseline. This offline workflow checks availability of the original
content and task runner contracts. After the fix, two live ten-task comparisons
used the same resolved high-reasoning DeepSeek-compatible model route, frozen
fixture, runner, and budgets. Both revisions passed 10/10 on the first run. On a
second run, the candidate passed 10/10 and the baseline passed 8/10. The two
baseline failures were provider generation errors before a completed response.
Across both runs, the candidate sent 42 and 39 requests, while the baseline sent
37 and 35. Cache-read/write counters and costs were absent from provider usage,
so this run cannot establish prompt-cache hit rate or billed savings. Per-task
input counts varied across repeats, so the evidence shows comparable task quality
in this sample but no stable aggregate input-token improvement. It does not show
that Codex blocked Aster. The [saved comparison](quality-comparison-20261228.json)
includes each task and each completed response subtotal.
The task report records cache reads, writes and reasoning only when the model
reports each counter. The comparison shows cache-hit rate only when every
request reports cache reads. Missing counters and provider costs stay unknown.

After the fix the largest ordinary live blocks in this fixture are skills status
(1,110 characters), agent state (818) and context usage (up to 291). Their values
may change during real work; moving them into the prefix without measuring those
changes could invalidate more history than it saves. The host-neutral driver does
not attach ACP permission controls, so its empty `execution_policy` block does not
represent the size of an interactive permission policy.

## Bounded live workflow (requires approval before running)

`live_workflow.py` loads an existing registry alias and credentials from the
invocation directory, then creates a temporary project containing a broken
`add(a, b)` function, immutable test fixture and required `unittest` check. The
real CodingAgent reads, edits and verifies it, answers a follow-up, saves to
SQLite, closes/reopens the session and verifies again. Only `arithmetic.py` is
supposed to change; changing tests/settings or ending without a passing host
check fails the benchmark. The temporary project is removed on exit.

The December 1 run used the historical `magpie-casa` route.

```powershell
uv run --no-sync python experiments/prompt_cache/live_workflow.py --model magpie-casa --output experiments/prompt_cache/magpie-casa-current.jsonl
```

The output path must be new. The script prints completed stages, a typed outcome
and budget counters; the JSONL records `CacheDiagnostics` counts and change
positions, with no prompts, generated code, credentials or provider error text.
No full tracing or automatic model-catalogue fetch is enabled. It measures the
current implementation; it does not revert production code for a before/after
comparison.

Limits are eight provider attempts across all stages, 2,048 requested output
tokens per attempt, 120,000 observed input-plus-output tokens and 300 seconds of
active task time. Endpoint/SDK retries are disabled. The call cap is reserved
before dispatch; the token allowance is settled after each response and can be
exceeded by the final request. It is **not a hard billed-token ceiling**. The
eight-request fixture is expected to fit below this allowance, but actual model
behavior may use the budget before all stages finish. A stage failure stops the
run; no success or cache improvement is inferred from incomplete results.

Before any live approval, the script is exercised through the real client/SDK
with `httpx.MockTransport`, including call-cap exhaustion:

```powershell
uv run --no-sync pytest packages/aster-cli/tests/test_cache_workflow_experiment.py -q -p no:cacheprovider
```

### Live result — December 1, 2026

The user approved one run with the limits above. It made exactly **8 provider
requests**, consumed **65,543 input + 472 output tokens**, and stopped on the
call cap during the resumed turn. Editing and follow-up stages completed with
passing host checks and unchanged tests/settings. The resumed conversation made
two successful model requests but did not complete its final response before
the cap. A ninth middleware row is the blocked attempt: it has `requests=0`,
`wire_observed=false`, and unknown usage; it is not a ninth provider request.

| Request | Input tokens | Cached input tokens | Cache/input | Prefix comparison |
| --- | ---: | ---: | ---: | --- |
| 1 | 6,087 | 0 | 0.0% | Initial |
| 2 | 6,408 | 5,120 | 79.9% | Stable |
| 3 | 8,315 | 0 | 0.0% | Stable |
| 4 | 8,467 | 5,120 | 60.5% | Stable |
| 5 | 8,786 | 0 | 0.0% | Stable |
| 6 | 8,920 | 5,120 | 57.4% | Stable |
| 7 | 9,171 | 5,120 | 55.8% | Stable after resume |
| 8 | 9,389 | 5,120 | 54.5% | Stable |

Total reported cache reads were **25,600 tokens**, or **39.1%** of all input.
Excluding the initial request, the weighted rate was **43.1%**. All seven
observed transitions retained the preceding stable request content, route and
cache key. Request durations ranged from 8.8 to 35.9 seconds; there was no
paired pre-fix latency or cost run, so no latency/cost improvement is claimed.
The SDK reported zero cost, which is not independent billing evidence.

This run preceded the full-history and automatic cache-mode fixes described
below. Its `stable` comparison excluded the previous live suffix; that suffix
was then removed from the next request. Thus the report did **not** establish
complete request continuity and does not identify a gateway fault. It is a
historical baseline, not evidence of the final implementation's live hit rate.
No further paid comparison was run under that allowance. The user separately
authorized the incremental-context run reported below.

The content-free per-request evidence is in
[`magpie-casa-current.jsonl`](magpie-casa-current.jsonl), and the typed completion
status is in [`magpie-casa-current-summary.json`](magpie-casa-current-summary.json).

### Existing local records

Read-only inspection found 115 usage-bearing DeepSeek Chat replies dated
November 8–14, 2026, but no suitable current GPT workload baseline. These old
records omit cache-reporting flags, so a zero counter cannot distinguish a miss
from missing usage. Viewer GPT records had tiny fixture-like inputs and were
excluded. They were not used to claim a before/after improvement.

Offline validation: **2 tests passed** on December 1, 2026. The eight-request
case completed edit, follow-up and resume, with an initial measurement followed
by seven stable wire-prefix comparisons and a 2,048-token output request cap on
every call. The one-request case stopped before a second provider dispatch.
During preparation this also exposed the default cache routing key changing
after session restore; preserving a separate snapshot-backed cache identity
fixed that transition while leaving the agent's trace identity independent.

### Full-history continuity — December 1, 2026

The actual runtime/SDK/MockHTTP matrix in
`tests/integration/test_agent_context_cache_replay.py` checks the entire preceding
request, including dynamic context, after stripping cache-marker metadata only.
Before the replay fix, all **6 cases failed**: GPT Chat, GPT Responses, Anthropic,
DeepSeek, GLM and Kimi. After the fix, all **6 passed**, with real tool execution
and SQLite response roundtrips. Mock usage is fixture data, not a measured hit rate.

The terminal workflow also asserts full request continuity across all
**7 transitions**, including follow-up and SQLite close/reopen. Its eight JSON
request sizes were **24,875; 28,185; 31,616; 35,042; 39,321; 42,692; 46,778;
50,149 characters** before incremental context updates. Retaining sent dynamic snapshots grows
history, so compare total and uncached input/cost in a subsequent live benchmark,
not cache percentage alone. Existing compaction and history filtering remove
the attached snapshots with their responses.

Automatic OpenAI checkpoints now retain implicit caching instead of forcing
explicit-only mode. Caller-selected modes are respected, and unsupported
Responses routes no longer receive OpenAI cache fields automatically. These
changes have offline HTTP compatibility coverage; their online cache impact
has not yet been measured.

### Pi source comparison

Read-only inspection of the official Pi repository at revision
`a68fa7bf9e371b34c50ae062dd404f56311f0cb9` found that
`packages/coding-agent/src/core/agent-session.ts` (`_preparePromptAndToolLoadout`)
compares current and newly built system-prompt sections, appending an update
only when `diffSystemPromptSections` finds a change. Skills and project context
are sections in `core/system-prompt.ts`; `packages/agent/src/agent-loop.ts`
appends messages and tool results to existing history. This is source evidence,
not a measurement of Pi's provider cache-hit rate.

This prompted the incremental update implementation below. Per-provider Pi
caching parameters were not verified in this comparison.

### Incremental context updates — December 1, 2026

Aster now retains prior request context and sends only changed dynamic blocks.
Unchanged state adds no user message; removals are explicit. Comparison happens
after middleware and uses only context still present in the dispatched history.
If compaction/filtering removes the baseline, the next request sends a full
current snapshot. Edited envelopes are passed through without inferring their
contents from stale block metadata.

The same eight-call terminal workflow completed read, edit, host verification,
follow-up and SQLite close/reopen. Full prior request continuity remained **7/7**.

| Measurement | Original suffix removal (simulated) | Full snapshots | Incremental updates |
| --- | ---: | ---: | ---: |
| Cumulative request JSON characters | 219,053 | 298,658 | 227,337 |
| Final request JSON characters | 30,174 | 50,149 | 32,154 |
| Full request continuity | 0/7 | 7/7 | 7/7 |

Cumulative input characters fell by **71,321 (23.88%)**. Per-request sizes were
**24,938; 25,810; 26,675; 27,535; 29,248; 29,695; 31,282; 32,154**. Dynamic block
characters sent per request were **2,536; 291; 231; 230; 221; 0; 98; 291**.
The first request included all blocks; subsequent updates changed only
`context_usage` or `verification_status`. The sixth request had no dynamic update.

The reduction above is relative to full snapshot retention. A paired offline
control disabled compaction and removed historical context envelopes in memory,
simulating the original suffix-removal behavior without changing production
files. Against that control, incremental retention uses **8,284 more characters
(3.78%)**, while restoring full preceding-request continuity. All controls used
the same prompt and workflow. This tradeoff still needs provider measurements;
it is not proof that total billed tokens or costs decreased.

`total_request_chars` is the sum of all neutral JSON request sizes, including
history, and `emitted_dynamic_keys` lists only this request's changes (including
removal notifications). These measurements do not count provider tokens and do
not establish a cache-hit, latency, or billing improvement. The offline change
was followed by the separately authorized online run below.

### Incremental-context live result — December 1, 2026

After explicit user authorization, the unchanged live driver ran `magpie-casa`
again with the same eight-call, 2,048 output tokens/request, 120,000 observed
tokens and 300 active seconds limits. The new report paths are
`magpie-casa-incremental.jsonl` and `magpie-casa-incremental-summary.json`.
The sandbox attempt stopped at uv cache access before running Python; the
authorized execution outside the sandbox made exactly eight provider requests.
Both runs completed editing and follow-up with host verification and unchanged
tests/settings, then reached the call cap during resume before final completion.
The ninth diagnostic row again represents a blocked call, with zero dispatches.

| Request | Input tokens | Cached input tokens | Cache/input |
| --- | ---: | ---: | ---: |
| 1 | 6,098 | 0 | 0.0% |
| 2 | 6,431 | 5,888 | 91.6% |
| 3 | 6,749 | 6,272 | 92.9% |
| 4 | 7,080 | 0 | 0.0% |
| 5 | 7,592 | 6,528 | 86.0% |
| 6 | 7,838 | 6,912 | 88.2% |
| 7 | 8,207 | 8,064 | 98.3% |
| 8 | 8,575 | 8,064 | 94.0% |

| Measurement | Earlier live run | Incremental-context live run |
| --- | ---: | ---: |
| Provider requests | 8 | 8 |
| Input tokens | 65,543 | 58,570 |
| Cached input tokens | 25,600 | 41,728 |
| Uncached input tokens | 39,943 | 16,842 |
| Weighted cache/input | 39.1% | 71.2% |
| Weighted cache/input excluding first request | 43.1% | 79.5% |
| Output tokens | 472 | 467 |
| Active seconds | 158.0 | 232.9 |

Observed total input decreased **10.6%** and uncached input decreased **57.8%**.
Nonzero cache reads now grew from **5,888 to 8,064 tokens**; all nonzero reads in
the earlier run were 5,120. One later request still reported zero cache reads.
The final two requests together reported **96.1%** cache/input. All seven
diagnostic stable-prefix comparisons passed; the full request continuity
guarantee is separately tested offline and is not inferred from that diagnostic.

These are two bounded observations on one alias, not a randomized or repeated
benchmark. Equal request positions need not represent equal generated actions,
and the reports do not retain per-request phase or raw prompts. Both runs left
resume incomplete at the call cap. This run was slower, so it demonstrates no
latency improvement. The SDK again reported zero cost; no billing savings can
be calculated from that value. It does not establish results for other models.

### December 2, 2026 live repeat

`magpie-casa` reported cache reads on 5 of 8 requests. It reused **34,560 of
58,760 input tokens (58.82%)**, or **65.62%** across the seven requests after
the initial miss. All seven prefix comparisons were stable. Requests 4 and 5
reported zero cache reads, and request 8 reused 8,064 of 8,601 tokens (93.76%).

The edit and follow-up stages passed host verification. The run reached its
eight-call limit during resume, after 454 output tokens and 191.5 active
seconds. The ninth diagnostic entry records the blocked attempt with zero
provider requests. [Per-request results](magpie-casa-20261202T1105.jsonl)

### December 2, 2026 Casa model comparison via Magpie

Each of the four `casa/` model IDs registered on Magpie received two consecutive
Aster Chat requests. Each pair used its own random `prompt_cache_key`. The fixed system
message began with that key and ended with 4,096 repetitions of ` amber`.
`CacheBoundary()` followed the system message. Only the final word of the user
request changed, from `RED` to `BLUE`. The output cap was 256 tokens per request
and retries were disabled.

| Model ID | Reported input per request | Cached tokens, first | Cached tokens, repeat | Cached share of repeat input |
| --- | ---: | ---: | ---: | ---: |
| `casa/gpt-6-astra` | 13 | 0 | 0 | 0% |
| `casa/gpt-6.1-sol` | 4,143 | 0 | 0 | 0% |
| `casa/gpt-6.2-astra` | 4,147 | 0 | 0 | 0% |
| `casa/gpt-6.2-sol` | 4,146 | 0 | 3,200 | 77.2% |

All eight replies matched the requested word and included a cache-read count.
`casa/gpt-6-astra` reported only 13 input tokens on both requests. In a
separate offline HTTP check for the four model IDs, Aster serialized the full
24,669-character system message, the cache key and the session affinity header.
How the gateway handled or counted that system message remains unknown. Each
model has a single repeat measurement in this comparison.

### December 2, 2026 raw usage and HTTP replay via Magpie

Does Magpie return a zero cache count in the raw Chat response after a confirmed
hit? All five series sent requests to Magpie, including the two that used HTTP
directly. Each series used a fresh random session key, 4,096 copies
of ` amber`, and a random calibration code at the end of the system message.
Only the system message contained the answer. Each request used at most 256
output tokens. All 20 replies contained the correct code.

| Model | How the four requests were sent | Raw `prompt_tokens`, in order | Raw `prompt_tokens_details.cached_tokens`, in order |
| --- | --- | --- | --- |
| `casa/gpt-6.1-sol` | Aster, new client per call | 4,158 each | 0 / 0 / 3,968 / 3,968 |
| `casa/gpt-6.1-sol` | Aster, one client | 4,156 each | 0 / 0 / 3,968 / 3,968 |
| `casa/gpt-6.1-sol` | Direct HTTP, one client, manually constructed Chat body | 4,159 each | 0 / 3,968 / 3,968 / 3,968 |
| `casa/gpt-6.1-sol` | Direct HTTP, one client, original Aster request bytes and headers | 4,160 each | **0 / 3,968 / 0 / 0** |
| `casa/gpt-6-astra` | Aster, alternating automatic markers / plain text / automatic markers / plain text | 4,156 / 4,156 / 4,950 / 4,156 | 0 / 0 / 4,762 / 0 |

The Sol series changed only the request number at the end of the user message
within each group. The direct replay generated all four requests locally with
Aster, then sent the original headers and body bytes through one HTTP client.
The system block, `prompt_cache_key`, `x-session-affinity`, and generation
settings stayed fixed. The raw third and fourth replies explicitly reported
zero after the second reply had reported a 95.4% hit. The manual HTTP control
used `max_tokens` and `stream: false`. The byte replay retained Aster's
`max_completion_tokens` and omitted `stream`.

Aster's input and cache-read counts matched the raw HTTP counts on all 12
calls that ran through its response parser. On Astra, the two automatic-marker
requests repeated the same payload, yet the gateway reported different input
totals. The earlier 13-input-token observation did not recur. Both system
message formats conveyed the calibration code on this run.

In the [coding session](magpie-casa-20261202T1105.jsonl), requests 4 and 5
accounted for 14,740 of the 18,110 uncached input tokens after the first call
(81.4%). The other five follow-ups reused 34,560 of 37,930 tokens (91.1%).
The wire replay reproduces the same kind of full miss with a synthetic prompt.
Determining which cache or upstream handled each call requires routing and
cache lookup records. These `x-request-id` values from consecutive direct
replay calls identify a hit and the immediately following miss:

| Direct replay | `x-request-id` |
| --- | --- |
| Request 2, 3,968 cached | `c988072c-a54c-4318-bc4a-5ab4f038cd7a, 9de44031-4689-4ee3-8b7a-8a1130f2f23e, b8e9dd43-3d1b-49d0-9f46-103f73c3fed7, 493c0928-0c6c-4187-b09b-fa25f8be096a` |
| Request 3, 0 cached | `3f8f6255-9596-4344-b7c3-a3cd09a83de7, 6aea56b1-43d1-4261-906a-60e7eb0e7886, abc15831-606a-4944-9eac-992608e5a851, 24344375-86cc-4fe6-b24d-c4d517182f29` |

To repeat the historical four-call replay through Magpie, run the command
below with the original `casa/` registry entries and credential. `--live --shared-sol` runs
the four-call Aster control. `--live` alone runs the eight-call Astra and Sol
comparison. Each invocation starts with a fresh prefix and session key.

```powershell
uv run --no-sync python experiments/prompt_cache/casa_wire_probe.py --live --wire-replay
```

### December 2, 2026 Casa origin replay

Does the Casa endpoint report cache reads consistently when Aster sends its
Chat requests straight to `https://apikey.casa/v1/chat/completions`? The
authenticated model listing returned nine IDs. All nine were registered under
their advertised names. This replay used `gpt-6.1-sol`, the project terminal
default, and the same four-request design as the Magpie byte replay above.
Each series had a fresh random prefix and session key. Within each series,
the system message, cache key and affinity header stayed fixed. Only the
request number at the end of the user message changed. Retries were disabled
and the reply cap was 256 tokens.

| Route | Input tokens per request | Cached tokens 1 | Cached tokens 2 | Cached tokens 3 | Cached tokens 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Magpie, `casa/gpt-6.1-sol` | 4,160 | 0 | 3,968 | 0 | 0 |
| Casa origin, `gpt-6.1-sol` | 4,158 | Unreported | 3,968 | Unreported | Unreported |

All four origin requests returned HTTP 200 and the correct calibration code.
Request 2 reused **3,968 of 4,158 input tokens (95.43%)**. Responses 1, 3
and 4 omitted `prompt_tokens_details`. Cache counts covered 25% of the
16,632 input tokens, so the overall cache-hit rate is unknown. An offline
replay of those four usage records through Aster's `CompletionClient` and
terminal `HudMetrics` gave `null / 3968 / null / null` and an unknown
cumulative cache count. Casa can use the request IDs for calls 2 through 4
to check backend routing and actual cache reads after the known hit.
[Per-request usage and request IDs](casa-origin-gpt-6.1-sol-20261202.jsonl)

To repeat directly against the origin with the registered Casa credential,
run the following command. The probe checks the model ID and endpoint before
sending any request.

```powershell
uv run --no-sync python experiments/prompt_cache/casa_wire_probe.py --live --wire-replay --model gpt-6.1-sol --endpoint https://apikey.casa/v1/chat/completions
```

### December 2, 2026 official DeepSeek comparison

Aster sent four consecutive requests for `deepseek-flash` directly to
`https://api.deepseek.com/chat/completions` through the registered client.
As in the Casa experiment, the system message started with a fresh random
identifier, contained 4,096 copies of ` amber`, and ended with a calibration
code. Only the request number at the end of the user message changed.
The client and cache key stayed fixed. All four requests returned HTTP 200
and the correct code, with a 256-token reply cap and retries disabled.

| Request | Official input tokens | Official cache hit | Official cache miss | Aster cached input |
| --- | ---: | ---: | ---: | ---: |
| 1 | 4,181 | 0 | 4,181 | 0 |
| 2 | 4,181 | 3,968 | 213 | 3,968 |
| 3 | 4,181 | 3,968 | 213 | 3,968 |
| 4 | 4,181 | 3,968 | 213 | 3,968 |

DeepSeek reported `prompt_cache_hit_tokens` and `prompt_cache_miss_tokens`
on every response. Aster's input and cache-read counts matched the raw usage
on all four. The three repeats reused **11,904 of 12,543 input tokens (94.91%)**.
Including the first request gives **11,904 of 16,724 (71.18%)**. The Casa
origin tested a different model, `gpt-6.1-sol`, and supplied a cache count
only on request 2. Its three missing counts leave its overall rate unknown.

To reproduce the four calls with the configured official credential, run

```powershell
uv run --no-sync python experiments/prompt_cache/casa_wire_probe.py --live --model deepseek-flash --endpoint https://api.deepseek.com
```

### December 2, 2026 official DeepSeek coding workflow

The live `CodingAgent` ran the temporary arithmetic project above using the
registered official `deepseek-flash` model. It fixed `add()`, passed the host
unit check and answered the follow-up. The run reached its eight-call limit
during session resume. The ninth diagnostic row records the blocked attempt
with zero provider requests.

| Requests | Input tokens | Cached input tokens | Cached share of input |
| --- | ---: | ---: | ---: |
| First | 6,824 | 4,224 | 61.90% |
| Remaining seven | 60,343 | 56,704 | 93.97% |
| All eight | 67,167 | 60,928 | 90.71% |

All eight requests had reported input and cache-read counts. Each of the seven
follow-up requests reused between 90.69% and 96.28% of its input. The wire
diagnostic found the preceding stable prefix intact on all seven transitions.
[Per-request results](deepseek-flash-coding-20261202.jsonl)

To repeat the eight-call workflow, use a new output filename for each run.

```powershell
uv run --no-sync python experiments/prompt_cache/live_workflow.py --model deepseek-flash --output experiments/prompt_cache/deepseek-flash-coding-repeat.jsonl
```

### December 2, 2026 context management guidance

How much does repeating the two lines about compacting history and editing
context blocks add to a coding session? The coding assistant now puts these
instructions in the system message. Current usage and capacity warnings still
appear with the live context.

The offline comparison drives both versions through the same eight scripted
replies, including verification and SQLite resume. It gives each reply the
input count from the original DeepSeek coding run so the usage display changes
on the same turns. The before case restores the original guidance placement
in memory. To repeat the comparison without contacting a provider, run

```powershell
uv run --no-sync python experiments/prompt_cache/offline_baseline.py --compare-guidance
```

| Windows replay, eight requests | Before | After |
| --- | ---: | ---: |
| Characters in newly appended messages after the cache boundary, summed | 6,518 | 5,636 |
| Copies of the two fixed lines in those messages | 6 | 0 |
| Total request characters, including replayed history and JSON formatting | 236,251 | 233,657 |
| Transitions retaining the full prior request | 7/7 | 7/7 |

The new suffixes shrank by **882 characters (13.53%)** and the total request
size shrank by **2,594 characters (1.10%)**. The offline counts describe text
sizes. The following measurements come from three live runs of the arithmetic
workflow against the official `deepseek-flash` endpoint. Each run started in
a fresh temporary workspace with a fresh session. The live model chose its
own tool calls and replies.

| Live run | First request, cached / input | Requests 2 through 8, cached / input | Uncached input on requests 2 through 8 | All eight, cached / input |
| --- | ---: | ---: | ---: | ---: |
| [Before](deepseek-flash-coding-20261202.jsonl) | 4,224 / 6,824 (61.90%) | 56,704 / 60,343 (93.97%) | 3,639 | 90.71% |
| [After, first run](deepseek-flash-coding-guidance-20261202.jsonl) | 640 / 6,865 (9.32%) | 56,704 / 60,037 (94.45%) | 3,333 | 85.71% |
| [After, repeat](deepseek-flash-coding-guidance-repeat-20261202.jsonl) | 4,224 / 6,869 (61.49%) | 56,576 / 59,686 (94.79%) | 3,110 | 91.35% |

The wire diagnostic found the preceding stable prefix intact on all seven
transitions in every run. In the original run, request 4 reused 7,552 of
8,017 input tokens (94.20%). Request 5 reused 7,936 of 8,751 (90.69%).
The rate fell because the input grew by 734 tokens while the reused portion
grew by 384. The two runs on the same revised code show how much the first
request can affect the session-wide percentage. The exact cache state and
lookup decisions at the provider are unknown.

An offline first-message check created the same arithmetic fixture in two
temporary directories and gave each fresh agent the same user prompt. In this
Windows checkout the two system messages shared 19,146 leading characters.
The first difference was the directory name in `workspace_paths`. The only
other differing system block was `repository_instructions`, which includes
the instruction file's path. These character offsets describe the rendered
system text. The provider reports a token count for the entire request.

All three runs passed the host unit check and completed the edit and first
follow-up. The original and first revised runs reached the eight-call limit
during resume. Their ninth diagnostic rows record zero requests. The second
revised run also finished resume in eight calls. The offline replay isolates
the change in prompt size. Live token counts also reflect the model's chosen
actions and the provider's cache state.

### December 2, 2026 Casa origin GPT coding workflow

The eight-request arithmetic workflow ran directly against the registered Casa
origin route, `https://apikey.casa/v1/chat/completions`, using the exact
`gpt-6.1-sol` model ID. The default Aster `auto` cache mapping produced four
`prompt_cache_breakpoint` markers, which Casa rejected with HTTP 400. For this
run only, the client used `cache_breakpoint=None`; the outgoing requests had no
breakpoint markers or cache options. This bypassed Magpie and left implicit
prefix matching available to Casa.

| Requests | Input tokens | Cached input tokens | Cached share of input |
| --- | ---: | ---: | ---: |
| First | 6,135 | not reported | unknown |
| Remaining seven | 52,737 | 49,024 | 92.96% |
| All eight | 58,872 | incomplete | unknown |

All eight provider requests returned HTTP 200 and reported input usage. The
first response omitted the cached-token field, so it is not counted as zero.
Every one of the seven transitions retained the full prior stable prefix.
The workflow fixed `add()`, passed the host unit check, and completed its
follow-up. It reached the eight-call budget during session resume; the ninth
diagnostic row is a blocked attempt with zero provider requests. The seven
follow-ups reused 92.96% of input, compared with 94.45% and 94.79% in the two
revised official DeepSeek runs above. These are route-specific observations;
the differing first-call cache reporting makes the session-wide GPT rate
unknown.

[Per-request diagnostics](casa-origin-gpt-6.1-sol-coding-implicit-20261202.jsonl)

### December 5, 2026 LiteLLM upgrade comparison

Question: does upgrading LiteLLM from 1.109.1 to 1.112.2 reduce cache reuse
on the official DeepSeek endpoint? The user requested the upgrade and follow-up
testing after the earlier offline investigation.

Before and after the upgrade, `casa_wire_probe.py` sent four sequential,
non-streaming requests through the configured `deepseek-flash` alias to
`https://api.deepseek.com/chat/completions`. Each version used its own fresh
synthetic reference and cache/session key, one shared client, a 256-token output
limit, 60-second timeout and no retries. The repeated reference stayed fixed
within each run; only the question's request number changed. No registry or
credential configuration was changed.

```powershell
uv run --no-sync python experiments/prompt_cache/casa_wire_probe.py --live --model deepseek-flash --endpoint https://api.deepseek.com
```

This command sends four paid provider requests and requires authorization
before additional runs. The December 5 comparison made eight requests in total,
all HTTP 200, with 33,424 input tokens and 1,111 output tokens. Every response
returned the synthetic calibration code, and Aster's input/cache counters
matched the provider's raw counters exactly.

| LiteLLM | First request cached/input | Each of requests 2–4 cached/input | Warm cache share | All four cached/input |
| --- | ---: | ---: | ---: | ---: |
| 1.109.1 | 0 / 4,174 | 3,968 / 4,174 | 95.06% | 11,904 / 16,696 |
| 1.112.2 | 0 / 4,182 | 3,968 / 4,182 | 94.88% | 11,904 / 16,728 |

Both versions reused exactly 3,968 tokens on every warm request. The small
percentage difference reflects the eight-token input-size difference between
the independently randomized fixtures. This short non-streaming test did not
reproduce the reported cache decline; it does not establish the hit rate of
the complete streaming coding workflow or identify the original root cause.

The upgraded environment also passed the existing offline 36-case SDK probe,
covering streaming, reasoning, tool replay, native/OpenAI routes, and both
usage-chunk layouts. Its 72 outgoing request bodies matched the earlier
1.109.1 baseline exactly. Synthetic usage values are not live hit-rate evidence.

The first wider regression run exposed two issues after the upgrade:
an absent provider usage block let a local streaming cost estimate appear
known, and native Anthropic `extra_body` merging no longer matched Connect's
configuration snapshot. Aster now discards the former estimate's upstream
cost attribution and uses the pinned SDK's native admission hook for the latter.
The upgraded CLI Connect selection passed 1,645 tests with 34 skips.
The sequential core/tracing/cache selection passed 4,090 tests with two
skips and 53 deselections. An earlier run overlapping other tests encountered
one broker timing failure; the isolated module and final sequential selection
passed without broker changes. Ruff lint/format, `uv lock --check`,
`uv pip check` and the manifest/lockfile/installed-version consistency check
also passed.

The snapshot now calls the pinned SDK directly, without legacy-version
detection or fallback. After removing that branch and its test, the focused
configuration-verification and observed-stream-usage selection passed 110 tests
with LiteLLM 1.112.2; Ruff lint/format and `git diff --check` also passed.

A review follow-up raised the published LiteLLM dependency floor to 1.112.2
and converted native Anthropic parameter validation errors to `ValueError`,
so invalid configuration edits invalidate prior verification. The Connect,
usage, dependency, lazy-import and CLI baseline/save regression selection
passed 1,257 tests with two skips; lint, format and lockfile checks also passed.

```powershell
uv run --no-sync pytest tests/unifiedllm tests/tracing tests/runtime/test_prompt_cache_key.py tests/context_blocks packages/aster-cli/tests/test_cache_workflow_experiment.py -q
uv run --no-sync pytest packages/aster-cli/tests -k connect -q
uv run --no-sync pytest tests/unifiedllm/connect/test_connect_current_verification.py tests/unifiedllm/test_observed_stream_usage.py -q
```

Evidence: [old per-request counters](litellm-1.109.1-20261205.jsonl),
[new per-request counters](litellm-1.112.2-20261205.jsonl), and
[numeric summary](litellm-upgrade-20261205.json). Logs contain counters and
request IDs, without credentials or prompt contents.

## Environment isolation — December 7, 2026

Both runners restore only the environment variables they override. Clearing and
rebuilding the whole environment removed inherited empty Git configuration values
from native Windows child processes, so a later memory-evidence run failed with
`missing config value GIT_CONFIG_VALUE_0`. The regression checks that unrelated
variables are never removed, including when a workflow exhausts its call budget.

The cache-workflow and memory-evidence selection passed all 14 tests. The offline
baseline completed eight scripted calls with all seven prior-prefix and
prior-request transitions unchanged; it rendered 227,461 total request characters.
These are local structural checks, with no live provider calls. Both script
entrypoints also passed direct `--help` subprocess checks.

```powershell
uv run --no-sync pytest -q packages/aster-cli/tests/test_cache_workflow_experiment.py packages/aster-memory/tests/memory/test_memory_evidence_harness.py
uv run --no-sync python experiments/prompt_cache/offline_baseline.py
```

## Compact usage updates — December 28, 2026

How much input does the shorter context usage display save when the task,
tool results and reported input counts stay fixed? Run the offline comparison
from the repository root.

```powershell
uv run --no-sync python experiments/prompt_cache/offline_baseline.py --compare-guidance
```

The replay uses the eight successful input counts from the December 2
DeepSeek coding run. The `before` case repeats the management instructions in
the live context. Both `detailed_usage` and `after` keep those instructions in
the system prompt. Comparing the latter two isolates the shorter expression
and the omission of category estimates on ordinary turns.

| Windows replay | `before` | `detailed_usage` | `after` |
| --- | ---: | ---: | ---: |
| Newly appended context, characters | 6,518 | 5,636 | 4,779 |
| Newly appended context, estimated DeepSeek tokens | 1,745 | 1,527 | 1,304 |
| Total serialized request characters | 238,035 | 235,441 | 231,633 |
| Transitions retaining the full previous request | 7/7 | 7/7 | 7/7 |

Compact usage reduced the new context by 857 characters (15.2%) and the
total request size by 3,808 characters (1.62%). The replay checks both the
stable prefix and full prior request across SQLite resume. It counts each
new suffix once with LiteLLM 1.112.2's bundled DeepSeek tokenizer, excluding
special tokens. Temporary directory names can shift the estimates by a few
tokens. Provider cache reads require live usage data.
