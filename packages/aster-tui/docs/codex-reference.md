# Codex terminal reference

Reference captured on December 5, 2026 against the installed `codex-cli 0.174.0`.
The matching OpenAI source tag is `rust-v0.174.0`, commit
`2d42293d1d32079068f1e4ed8aa70fdbf146ec01`.

Primary references in the [Codex source](https://github.com/openai/codex/tree/rust-v0.174.0/codex-rs/tui/src):

- `history_cell/session.rs`: compact `>_` title, dim version, directory below it.
- `bottom_pane/chat_composer/snapshot_tests.rs` and its snapshots: borderless
  composer, `›` prefix, two-column text indent, vertical input padding.
- `bottom_pane/chat_composer/status_surface_tests.rs` and its snapshots: command
  suggestions above the draft, reversed selected row, model and reasoning below.
- `bottom_pane/footer.rs`: `? for shortcuts`, `tab to queue message`, context
  remaining, and transient quit/rewind feedback.
- `history_cell/separators.rs`: completion metadata belongs to the conversation,
  with two-column indentation, dim styling and spaced duration units.
- `bottom_pane/list_selection_view.rs` and `bottom_pane/approval_overlay.rs`:
  bottom panels with plain titles, numbered choices and reversed selection.
- `exec_cell/render.rs`: tool output starts with `  └ ` and indents continuations.
- `style.rs`: terminal-owned foreground and background, semantic tool colors.

Aster uses its own name, version, model aliases and backend capabilities. Its
empty-conversation hint lists available Aster commands. The input area uses a
gray background, including its prompt and padding. The HUD keeps Aster's original
lavender model in brackets, gray directory, bold values and muted `│` separators.
`NO_COLOR` keeps the terminal palette. Saved-input recovery
keeps the shortcuts hint visible when it fits.
These details follow the Windows Terminal screenshots supplied on December 6, 2026.
Aster's additional inspectors and configurable compact/expanded HUDs remain available
through their existing commands. Saved HUD preferences remain effective.
The Codex HUD keeps its original compact model/workspace row and context
remaining in the footer. Compact and expanded layouts retain their existing
configurable status rows, context bar and compact token units. The shaded
composer keeps a blank row above and below its input.

Keyboard behavior: Enter sends text corrections during a turn when the backend
supports steering; Tab queues the next message. Attachments use the queue because
the ACP steering method accepts text. Ctrl+J inserts a newline. Empty-input `?`
toggles the short guide, and typing returns to the draft.

Verification uses `tests/codex_layout.rs`, the existing controller, rendering,
mouse selection, usage and session tests, and the offline `preview` example.
These checks exercise actual Ratatui cells without sending model requests.
The regression cases include saved drafts through ready/running/completed states,
two consecutive completed turns, cancellation, narrow running indicators, and
model/effort/permissions selections. The `completed` preview also checks the
completion line alongside tool output and the next empty composer. Saved drafts
offer recovery on an empty conversation without reverting the normal footer.
Settings search appears when typing a query; searchable history/file lists keep
their visible search fields. Approval code paging and scope labels remain intact.
The December 6 screenshots provide the reference for the startup hint, shaded
composer and status colors. The corrected frame is checked with the offline
preview and the full TUI test suite. Platform key encoding and provider behavior
still need interactive verification; these checks do not establish identical
behavior for every backend feature or every terminal host.
