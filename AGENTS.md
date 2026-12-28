# Repository Guidelines

## Project Structure

- `src/aster/` contains the Python framework, runtime, tracing, and viewer.
  The React/TypeScript frontend lives in `src/aster/viewer/frontend-react/`.
- `packages/` contains the CLI, ACP server, memory, benchmarks, Rust terminal UI
  (`aster-tui`), and native sandbox (`aster-mxc`). The evaluation pipeline lives in
  `util/eval_pipeline/`.
- Core tests live in `tests/` and package tests beside their sources. See
  `examples/`, `docs/`, and `assets/` for examples, documentation, and branding.
- Give each `experiments/` project a README covering its question, design,
  metrics, run instructions, and results.

## Build, Test, and Development

- Use `uv` for Python 3.15 dependencies. From the root, run
  `uv sync --locked --all-extras --no-extra sandbox`.
- Package the core with `uv build --no-sources --package aster`. Serve the trace
  viewer on port 5001 with `uv run --extra cli --extra viewer aster start-dev`.
- Build the terminal with
  `cargo build --locked --release --manifest-path packages/aster-tui/Cargo.toml`
  and launch it with `uv run --extra tui aster`.
- In the viewer frontend, run `npm ci --ignore-scripts`, `npm test`, and `npm run build`.
  Rebuild from a clean `dist/` for UI changes and commit the bundle. Use the Node
  version pinned in the [CI workflow](.github/workflows/ci.yml).

## Coding Style

- Use four-space Python indentation, `snake_case` for modules and functions,
  and `PascalCase` for classes. Ruff targets 100 columns. Run `uv run ruff check .`,
  `uv run ruff format --check .`, and `uv run python scripts/check_pyright.py`.
- Use `cargo fmt` and Clippy for Rust. In the viewer, run `npm run format:check`.
- Use public `aster` APIs across packages and keep platform-specific imports local.
  For LLM-generated methods, prompts, and visibility, see
  [Aster agent authoring](skills/aster-agent-authoring/SKILL.md).

## Testing

- Use pytest and pytest-asyncio with `test_*.py` files and `test_*` functions.
  Run `uv run --no-sync pytest` offline or append `tests/runtime/` to narrow the run.
  Add `--cov --cov-report=term-missing` for line and branch coverage.
- Select integration, stress, and sandbox tests with `-m`. Keep `rg` and `grep`
  on `PATH` for shell-tool tests. For terminal and platform checks, see
  [CONTRIBUTING.md](CONTRIBUTING.md).

## Commits and Pull Requests

- Use short, imperative subjects such as `fix(tui): preserve input history`.
  Sign off every commit with `git commit -s`.
- Explain the motivation and change, link related issues, and report checks run.
  Update docs for behavior or API changes and add SPDX headers to new source files.
  Use the [PR template](.github/PULL_REQUEST_TEMPLATE.md).
- Automated contributors must append 🤖🤖🤖 to commit subjects and to issue and PR
  titles, comments, and replies. See [CONTRIBUTING.md](CONTRIBUTING.md).
