# Prompts and context

Aster builds prompts from Python structure. The goal is not to place everything
in one large instruction string, but to give each kind of information a clear
home.

## Where information belongs

| Information | Put it here |
|---|---|
| Agent-wide role and stable constraints | Short class docstring |
| Instructions for one task | Method name and docstring |
| Data for the current call | Method parameters |
| Images, audio, video, and PDFs | Typed Media parameters, or captured CodeAct `show()`; [media guide](../media.md) |
| Trusted instance configuration | `{self.attribute}` in a docstring |
| Cross-call facts that should stay visible | Context blocks |
| Chronological interaction history | Events |
| Intermediate values used only by Python | Local variables and private/hidden fields |

This separation controls prompt size and keeps untrusted data out of the
instruction channel.

## Class and method docstrings

```python
class Translator(Agent, llm=llm):
    """Translate faithfully without adding new information."""

    def __init__(self, language: str, **kwargs):
        super().__init__(**kwargs)
        self.language = language

    async def translate(self, text: str) -> str:
        """Translate the text into {self.language}."""
        ...
```

The class docstring applies to every agentic method. Keep it short. The method
docstring describes only the current task. `{self.language}` is appropriate
because it is trusted configuration not present in the method signature.

Pass `Image`, `Audio`, `Video`, or PDF `File` objects as method arguments.
CodeAct can also use `show()` while generated code runs. Set the model's
`media_inputs` to the formats it accepts. See [media inputs](../media.md).

The `text` parameter is already rendered by the strategy. Do not repeat it as
`{text}` in the docstring.

## Input inspection limits

CodeAct and PurePython initially print bounded argument previews: by default,
2,000 characters per string, 25 items per container, and depth 4. The full
objects remain live REPL variables. `print_prompt()` shows the generated
inspection code, while an execution trace shows the captured output actually
sent to the model.

Set `Annotated[str, spec(max_string=None)]` to print a complete string (import
`Annotated` from `typing` and `spec` from `aster`). Per-parameter `max_length`
and `max_depth` overrides work the same way. Defaults resolve through agent
class, instance, and method-level `@strategy(..., truncation=...)` settings;
per-parameter `spec()` overrides have final precedence.

Actual formatting or capture omissions emit a developer-facing
`PrefillTruncationWarning` identifying the method and the limits involved.
Raise the relevant `TruncationConfig.prefill_format` limits or set parameter
overrides when complete input matters. Formatting and stdout capture are
independent: even `spec(max_string=None)` can produce a clipped preview if
printed output exceeds `capture.max_stdout` (50,000 characters by default).
Raise that capture budget explicitly, or arrange to inspect the input in
smaller pieces. Warnings do not include parameter contents or enter the model's
captured stderr, and can be filtered with Python's standard warnings filters.

## Context blocks are deliberate prompt input

Context blocks are named sections added to the system prompt:

```python
from aster import Context

# Fixed content placed in the stable, cache-friendly prefix.
agent.context["policy"] = Context(POLICY_TEXT, prefix=True)

# Live content re-evaluated for every LLM turn.
agent.context["progress"] = Context(expr="self.render_progress()")
```

Use context for bounded information that several calls should see, such as a
plan, current project state, or a stable policy. Context is eager: every selected
block consumes prompt space on every turn. It is not a general object store.

Fixed versus expression-backed content and prefix versus suffix placement are
independent choices. A bare `agent.context["key"] = value` is fixed content in
the volatile suffix.

For context that can be retrieved again, such as a skill catalog, use
`Context(expr="self.render_catalog()", prefix=True, optional=True)`. It stays
in the cacheable prefix while it fits. When the context budget is exceeded,
optional blocks are replaced by an `EVICTED` notice before other blocks.
Ordinary prefix blocks remain protected from budget eviction.

### Provider prompt caching

The default renderer puts stable instructions and reusable history before a
`CacheBoundary()`, with live context after it. After a request, its actual dynamic
context is retained before the corresponding response, so the next request can
reuse the whole preceding input. Dynamic blocks are compared after middleware:
the first request sends a full snapshot, later requests send only changed blocks,
and unchanged state adds no message. A `<removed_context name="..." />` entry
withdraws a deleted block. The newest update takes precedence over older state.

This applies across models and survives session restore. Filtering or archiving
a response removes its attached context too; if a complete baseline is no longer
visible, Aster sends a fresh full snapshot. Middleware-edited envelopes pass
through unchanged and are not treated as proof that the original blocks reached
the model. Older diagnostic snapshots are not promoted to trusted update metadata.

`cache_breakpoint="auto"` maps the boundary to Anthropic markers or supported
GPT Chat/Responses checkpoints, retaining OpenAI's implicit cache mode alongside
the checkpoints. Unsupported routes keep their provider-default behavior.
`cache_breakpoint="openai"` forces that dialect and defaults to explicit mode;
an explicitly configured `prompt_cache_options.mode` takes precedence. Recent
checkpoints remain available as history grows. For Responses checkpoints, the
renderer-generated system instructions stay in the same input slot as history
grows. On Anthropic, Aster reserves space for caller controls, then marks
the latest reusable history and, when space permits, the system prefix. This
keeps a checkpoint available when new history exceeds the 20-block lookback.
Aster respects the four-checkpoint limit and places its five-minute markers
after any one-hour markers. Only the stable prefix receives Aster checkpoints.

Keep changing state in the suffix. Moving an expression into `prefix=True`
does not make its value stable: changing it can invalidate the history after
it. A stable prefix alone is also insufficient on providers that require a
checkpoint at the reusable boundary.

The terminal coding agent puts its shared Python tools and host-shell guidance
ahead of workspace-specific details such as sandbox paths. Its per-turn context
update includes the reported total, its usable window and reserve when known,
and capacity warnings. It adds the category breakdown when blocks or events
were dropped. The context inspector shows the detailed breakdown.

`prompt_cache_key` can be configured on the client or registry alias. Runtime
defaults use a saved conversation identity and strategy; new agents start with
distinct identities, and new snapshots retain that identity on resume. Explicit
call parameters and
middleware overrides take precedence over the configured key. A routing key
does not make different prompt contents interchangeable. Branches copied from
the same snapshot share this cache identity; independently created agents do not.

Retained state also consumes context space and is included in history size
statistics. Keep live blocks bounded and use summarization for long sessions;
a higher cache percentage alone does not demonstrate lower cost.
Compare total input, uncached input, cost, and provider-reported
`cached_input_tokens / input_tokens` on later turns,
after the initial cache write. A missing cache counter is unknown, not a proven
miss. Cache thresholds, expiration and gateway routing still affect the result.
For gateways that reject explicit fields, `cache_breakpoint=None` disables
Aster's markers while retaining the provider's implicit behavior.

### Diagnose a terminal coding session

Enable content-free request diagnostics before starting the terminal. On native
Windows, use PowerShell:

```powershell
$env:ASTER_CACHE_DIAGNOSTICS = "$PWD/cache-diagnostics.jsonl"
uv run aster --model magpie-casa
```

Use one of your configured aliases. On Linux, set the same environment variable
before `uv run aster`. Unset it to disable collection. The observer adds no model
requests and does not change streaming or retries. It compares the serialized
HTTP requests in memory and appends only counters, flags and change positions.
Prompt text, credentials, model names, URLs and provider identifiers are not
written. Each observer has a random `series` identifier for grouping its rows.

- `comparison="changed"` identifies the first differing section, message index
  and character offset. `stable` means the previous observed stable prefix was
  preserved, not that the provider necessarily returned a cache hit.
- `stable_prefix_chars`, `matched_prefix_chars` and `dynamic_suffix_chars` count
  canonical JSON characters, not tokens or byte-for-byte HTTP prefixes. Compare
  them within the same route; they are not provider cache-capacity estimates.
- `input_tokens`, `cached_input_tokens`, `uncached_input_tokens` and
  `cache_hit_ratio` use reported provider usage. Missing counters and unknown
  costs are `null`. `elapsed_ms` includes queueing and retries, not just model time.
- Route/key changes, overlapping calls, retries, missing transports, requests
  above 8 MiB and unrecognized live suffixes are labeled separately instead of
  being called cache misses. Summary forks and filtered histories are excluded
  from this foreground comparison. A new observer starts a new series on resume.

For a custom agent, install the same opt-in middleware:

```python
from aster.unifiedllm.cache_diagnostics import CacheDiagnostics

diagnostics = CacheDiagnostics("cache-diagnostics.jsonl")
agent.event_manager.intercept("llm_call", diagnostics.middleware)
```

An [offline coding workflow](../../experiments/prompt_cache/README.md) exercises
edits, verification, follow-up and SQLite resume without model requests. New
snapshots preserve literal context's `prefix` setting. Older snapshots without
that field retain their legacy restore behavior because their placement cannot
be recovered reliably.

## Events are history, not configuration

Each call records task, model, code-execution, error, and result events. The
selected event history supplies the conversation seen by later calls.

Use events when sequence matters: what was asked, tried, observed, and returned.
Use context when a fact should be deliberately restated as current information.

Long-running agents should summarize or filter history instead of copying the
entire past into a context block. See the
[summarization quickstart](../../examples/quickstart/09_summarization.py).

## Lifetime, persistence, and memory

Context blocks, events, and ordinary fields remain available across calls while
the same agent object is alive. By default, Aster uses in-memory storage. A new
process or a newly constructed instance does not automatically continue that
state.

For durable checkpoints, pass a persistent `StorageManager`, save a snapshot,
and restore it into a freshly constructed compatible agent. Snapshots can
preserve event history, context blocks, and snapshotable fields. This is an
explicit application workflow, not an automatically checkpointed graph after
every node.

Long-term semantic memory is different again. The optional `aster-memory`
package provides remember/recall behavior across sessions; it is not the same
as event history or an agent snapshot. See the
[memory quickstart](../../examples/quickstart/12_memory.py).

## Prompt layers are a trust boundary

Method parameters often contain user messages, documents, repository files, or
tool output. Treat those values as data. Method and class docstrings, trusted
context, and framework instructions are the instruction layer.

This is why raw argument interpolation is discouraged: it promotes untrusted,
potentially large data into trusted instructions and bypasses the normal
rendering limits.

Long trusted instructions can live in a versioned file, be read into a private
instance attribute, and be referenced as `{self._instructions}` by the one
method that needs them. Avoid placing method-specific instructions in a global
context block sent to every call.

## Let Python retain non-prompt state

Not every value the application knows must be shown to the model. Keep caches,
credentials, full datasets, open connections, and intermediate artifacts in
ordinary hidden fields or external storage. Expose a bounded rendering or a
deterministic method when the agent actually needs access.

## Common mistakes

- Writing a long class prompt that every method pays for.
- Repeating method arguments with `{argument}`.
- Using context as a database or dumping an unbounded project into it.
- Confusing event history with current authoritative state.
- Assuming a new process or agent instance automatically resumes prior state.
- Giving every method instructions intended for only one phase.
- Rendering secrets or raw internal clients into the visible agent state.

## Continue

- [Agents and methods](agents-and-methods.md)
- [Orchestration](orchestration.md)
- [Architecture](../architecture.md)
- Runnable examples: [dynamic prompts](../../examples/quickstart/07_dynamic_prompts.py)
  and [context blocks](../../examples/quickstart/08_context_blocks.py)
