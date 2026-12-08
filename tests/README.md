# Test Suite

## Structure

### Root-level tests
Broad framework tests: metaclass behavior, event system, sandbox, error formatting, actor, decorator/strategy wiring, method definition, media handling, storage compatibility, skill registry, visibility, and module imports.

`test_native_windows.py` covers host imports and CLI startup without a platform override, scripted agent execution, file-backed storage locking, and native PowerShell behavior. PowerShell-specific tests run only on Windows. The `windows-core-smoke` job in `.github/workflows/ci.yml` installs built wheels into a clean environment and runs `scripts/windows_smoke.py` plus targeted regressions. The separate `.github/workflows/wsl.yml` workflow provides additional Linux host coverage inside WSL 2: focused regressions in quick mode and the full non-integration, non-stress, non-sandbox suite in full mode. Real microVM containment is verified by the `Linux sandbox` job in `.github/workflows/ci.yml`, which installs the sandbox runtime and checks virtualization before running sandbox tests.

### `agentdoc/` - Agent documentation and visibility
`doc(self)` rendering, visibility rules, referenced types, annotated parameters and fields, truncating `pformat`/`pprint`, metadata, protocols, and fixture modules under `agentdoc/fixtures/`.

### `agents/` - Agent-level behavior
Agent imports, render configuration, method summarization, and summarization agents.

### `atif/` - Agent Trace Interchange Format
ATIF schema validation, exporter state machines, event typing, nested traces, standalone entrypoints, and end-to-end CodeAct traces.

### `capability/` - Capability routing
Router repeated runs, class method replacement, scorer behavior, structured output scoring, and support agents/data under `capability/agents/` and `capability/data/`.

### `config/` - Configuration resolution
Execution, strategy, summarizer, blocked, and resolved configuration behavior.

### `context_blocks/` - Context block rendering
Context block models, renderers, scoped blocks, cached rendering, event formatting, stats, and truncation.

### `coordinator/` - Code validation
AST validation, forbidden features, and retry logic.

### `core_runtime/` - Task lifecycle
Task queuing and serialization, code caching (ONCE vs AGENT lifetime), execution, LLM client reuse, and implemented plan behavior.

### `edge_cases/` - Boundary conditions
Generation lock contention, nested generation, child agent edge cases, sandbox edge cases, signal edge cases, missing await detection, builtin shadowing, task wrappers, and agent initialization.

### `external/` - Public API surface
Decorator semantics, stub layer, agent method requirements, provider configuration, and end-to-end notebook scenarios (gold standard for user-facing behavior).

### `helpers/` - Shared support modules
Reusable helper modules for cross-module inheritance, OpenTelemetry assertions, and signature utilities. These are support files, not standalone test suites.

### `integration/` - Cross-cutting tests
Nested generation, concurrent traces, hook failure traces, nested agent history, CodeAct structured output, archival behavior, journal fanout, import round-trips, nested bug fixtures under `integration/nested_bug/`, and fixture data under `integration/fixtures/`.

### `onboarding/` - Model onboarding
Tests for evaluating model performance on framework capabilities (code generation, REPL behavior, validation retry, working context), with sample inputs under `onboarding/test_data/`. Used for model onboarding optimization. See `tests/onboarding/README.md`.

### `performance/` - Performance benchmarks
Client creation overhead.

### `provider_compat/` - Provider compatibility
Provider compatibility checks across model backends and API shapes.

### `runtime/` - Runtime internals
Context building, event manager, code execution, hooks, pure Python executor/REPL, structured output executor, async deadlock prevention, span relationships, truncation behavior, and runtime evaluation.

### `runtime/sandbox/` - Sandbox executor
Sandbox executor behavior, broker deadlines, CodeAct sandbox integration, guard enforcement, sandbox config, nested async proxies, read-only module state, teardown behavior, and implicit return handling.

### `storage/` - Storage backends
In-memory storage, snapshot markers, serialization, snapshot variables, and snapshot persistence.

### `strategies/` - Generation strategies
`CodeActStrategy`, `PurePythonStrategy`, `ReflexionStrategy`, `TemplateStrategy`, argument validation, return type validation, helper method manager, and `RuntimeServices`.

### `test_mcp/` - MCP client and tool integration
MCP client, tool calls, OAuth discovery, browser detection, exception descriptions, and timeout refresh behavior.

### `tools/` - Built-in tools
Bash tool and file tool tests.

### `trace_explorer/` - Trace explorer storage and queries
Trace explorer cache, client, database queries, filtered loading, OTLP span conversion, fast path loading, and OpenInference backcompat.

### `tracing/` - Tracing pipeline
Span context isolation, exporters, journal invariants, metadata, OpenInference conformance, OTLP probing, secret scrubbing, subprocess hooks, viewer attributes, and wire-format stripping.

### `unifiedllm/` - Unified LLM client
Provider detection, cache control, context windows, retries, HTTP config/logging, JSON parsing, schema sanitization, Responses client behavior, strict schema fallback, and tool schema cleanup.

### `unit/` - Isolated unit tests
Focused coverage for context vars, actor behavior, prompts, pragma replacements, skill loading, strategy behavior, utilities, and remaining coverage gaps.

### `utils/` - Utility modules
`doc`, `logger`, `message`, and `task` utility tests.

### `viewer/` - Trace viewer API and stores
Viewer main routes, journal and OTLP stores, OTLP ingest, stress coverage, image resolution, message resolution, and block export.

---

## Running Tests

The default Python collection includes the core framework, all five workspace
packages, regression tests alongside library code, and the ARC/CyberGym example
tests. It excludes tests marked `integration`, `stress`, or `sandbox`. Live model
calls and real microVM checks must be selected explicitly.

Use `monkeypatch.setenv()` and `monkeypatch.delenv()` for environment overrides.
Restoring the whole `os.environ` can drop inherited empty values from Windows
child processes, breaking Git configuration in tests that run afterward.

### Prerequisites

- `ripgrep` (`rg`) and `grep` must be on `PATH`. The 145 tests in
  `tests/tools/test_shell_tools_modern.py` skipif-away without them, and a
  clean skip is indistinguishable from a pass in the summary line. Install
  with `apt install ripgrep` on Debian/Ubuntu or `brew install ripgrep` on
  macOS.

```bash
uv sync --locked --all-extras --no-extra sandbox
uv run pytest                          # full local Python regression suite
uv run pytest tests/runtime/ -v        # single directory
uv run pytest tests/runtime/sandbox/   # nested runtime area
uv run pytest tests/test_metaclass.py  # single file
uv run pytest -k "test_codeact" -v     # by name pattern
```

Coverage includes the core, CLI, ACP, bench, memory, and evaluation pipeline, with
line and branch measurements. The HTML report includes unexecuted modules:

```bash
uv run pytest --cov --cov-report=term --cov-report=html --junitxml=tmp/python-tests.xml
```

The viewer frontend and Rust terminal use their existing test runners:

```bash
npm --prefix src/aster/viewer/frontend-react ci
npm --prefix src/aster/viewer/frontend-react test
npm --prefix src/aster/viewer/frontend-react run build
cargo test --locked --manifest-path packages/aster-tui/Cargo.toml
```

Frontend tests bundle the actual TypeScript modules with the existing `esbuild`
dependency and run under Node's built-in test runner. They exercise trace
conversion and tree ordering, API error and authorization handling, evaluation
filters, and time formatting without a server or browser.

Run viewer ingestion pressure separately with
`uv run pytest -m stress tests/viewer`. Real provider and microVM instructions
are in [CONTRIBUTING.md](../CONTRIBUTING.md). Skips reflect optional services,
dependencies, and platform requirements; they are not executed coverage.
