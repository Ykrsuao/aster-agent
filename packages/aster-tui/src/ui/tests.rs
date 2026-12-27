// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::state::Tool;
use ratatui::{backend::TestBackend, Terminal};
use std::time::{Duration, Instant};

#[test]
fn session_header_shows_installed_app_version() {
    for version in ["0.0.13.dev48", "0.0.14"] {
        for columns in [48, 80, 120] {
            let mut state = State::new("C:/workspace".into(), "model".into(), false);
            state.app_version = version.into();
            for phase in [Phase::Connecting, Phase::Ready] {
                state.phase = phase;
                let (text, _) = snapshot(&mut state, columns, 32);
                assert!(text.contains(&format!(">_ Aster (v{version})")), "{text}");
                assert!(text
                    .lines()
                    .last()
                    .unwrap()
                    .contains(&format!("Aster {version}")));
            }
        }
    }
}

fn mcp_state() -> State {
    let mut state = State::new("C:/workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.editor.insert_str("keep this 中文 draft");
    state.mcp.supported = true;
    state.mcp.servers = vec![
        serde_json::json!({"name":"local", "source":"project", "transport":"stdio", "state":"ready", "toolCount":2, "error":null,
            "env":{"TOKEN":"secret-not-for-display"}, "url":"https://secret-not-for-display", "headers":{"Authorization":"secret-not-for-display"}}),
        serde_json::json!({"name":"broken", "source":"user", "transport":"http", "state":"failed", "toolCount":0, "error":"Discovery timed out.\u{1b}[2J"}),
        serde_json::json!({"name":"off", "source":"client", "transport":"stdio", "state":"disabled", "toolCount":0, "error":null}),
    ];
    state.open(Overlay::Mcp);
    state
}

#[test]
fn mcp_browser_shows_safe_status_details_and_searches_at_narrow_widths() {
    for columns in [48, 80, 120] {
        let mut state = mcp_state();
        let draft = state.editor.lines().to_vec();
        let cursor = state.editor.cursor();
        let (text, hits) = snapshot(&mut state, columns, 24);
        assert!(text.contains("MCP servers · /mcp"), "{text}");
        assert!(text.contains("local · ready"), "{text}");
        assert!(text.contains("off · disabled"), "{text}");
        assert!(text.contains("project · stdio · 2 tools loaded"), "{text}");
        assert!(text.contains("Ctrl+K retry"), "{text}");
        assert!(text.contains("Ctrl+R refresh"), "{text}");
        assert!(!text.contains("secret-not-for-display"), "{text}");
        assert_eq!(hits.choice_rows.len(), 3);
        assert!(hits.query.is_some());
        assert!(hits
            .choice_rows
            .iter()
            .all(|(area, _)| area.right() <= columns));
        state.selected = 1;
        let (error, _) = snapshot(&mut state, columns, 24);
        assert!(error.contains("Discovery timed out."), "{error}");
        assert!(!error.contains('\u{1b}'));
        state.query = "client".into();
        let (filtered, hits) = snapshot(&mut state, columns, 24);
        assert!(filtered.contains("off · disabled"), "{filtered}");
        assert!(!filtered.contains("local · ready"), "{filtered}");
        assert_eq!(hits.choice_rows.len(), 1);
        assert_eq!(state.editor.lines(), draft);
        assert_eq!(state.editor.cursor(), cursor);
    }
}

#[test]
fn mcp_empty_and_error_states_show_configuration_and_trust_guidance() {
    for columns in [48, 80, 120] {
        let mut state = mcp_state();
        state.mcp.servers.clear();
        state.mcp.warnings = vec!["Project configuration requires trust.".into()];
        let (top, hits) = snapshot(&mut state, columns, 24);
        assert!(top.contains("Warning:"), "{top}");
        assert!(top.contains("No MCP servers"), "{top}");
        assert!(hits.choice_rows.is_empty());
        state.detail_scroll = u16::MAX;
        let (bottom, _) = snapshot(&mut state, columns, 24);
        let all = format!("{top}\n{bottom}");
        assert!(all.contains("User:") && all.contains("Project:"), "{all}");
        assert!(all.contains(".mcp.json"), "{all}");
        assert!(all.contains("mcpServers"), "{all}");
        assert!(all.contains("workspace trust"), "{all}");
        state.mcp.warnings.clear();
        state.detail_scroll = 0;
        state.mcp.loading = true;
        assert!(snapshot(&mut state, columns, 24)
            .0
            .contains("Loading MCP status"));
        state.mcp.loading = false;
        state.mcp.error = Some("Backend does not support MCP controls. Update aster-acp.".into());
        let (error, hits) = snapshot(&mut state, columns, 24);
        assert!(
            error.contains("Update") && error.contains("aster-acp"),
            "{error}"
        );
        assert!(error.contains("Ctrl+R refreshes"), "{error}");
        assert!(hits.choice_rows.is_empty());
    }
}

fn skills_state() -> State {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Busy;
    state.active_turn_id = Some("task-1".into());
    state.editor.insert_str("keep this draft 中文");
    state.skills.supported = true;
    state.skills.items = vec![
        serde_json::json!({"name":"aster.repo", "description":"Inspect repository files and changes", "active":true, "loaded":true, "kind":"python"}),
        serde_json::json!({"name":"cmd.review", "description":"Review source changes with repository guidance", "active":false, "loaded":true, "kind":"text"}),
        serde_json::json!({"name":"plugin.tools", "description":"Not loaded; browse metadata without importing code", "active":false, "loaded":false, "kind":"python"}),
    ];
    state.skills.total = state.skills.items.len();
    state.open(Overlay::Skills);
    state
}

#[test]
fn skills_browser_lists_filters_and_preserves_the_draft_at_narrow_widths() {
    for columns in [48, 80, 120] {
        let mut state = skills_state();
        let draft = state.editor.lines().to_vec();
        let cursor = state.editor.cursor();
        let (text, hits) = snapshot(&mut state, columns, 24);
        assert!(text.contains("Skills"), "{text}");
        assert!(text.contains("1 active · 3 total · Read-only"), "{text}");
        assert!(text.contains("aster.repo"), "{text}");
        assert!(text.contains("Not loaded"), "{text}");
        assert!(text.contains("Enter view"), "{text}");
        assert!(text.contains("Ctrl+R refresh"), "{text}");
        assert_eq!(hits.choice_rows.len(), 3);
        assert!(hits.query.is_some());
        assert!(hits
            .choice_rows
            .iter()
            .all(|(area, _)| area.right() <= columns));
        state.query = "guidance".into();
        let (filtered, hits) = snapshot(&mut state, columns, 24);
        assert!(filtered.contains("cmd.review"), "{filtered}");
        assert!(!filtered.contains("aster.repo"), "{filtered}");
        assert_eq!(hits.choice_rows.len(), 1);
        assert_eq!(state.editor.lines(), draft);
        assert_eq!(state.editor.cursor(), cursor);
        assert_eq!(state.phase, Phase::Busy);

        state.query.clear();
        state.selected = 2;
        state.skills.loading = true;
        snapshot(&mut state, columns, 24);
        assert_eq!(state.selected, 2);
        state.skills.loading = false;
        state.skills.error = Some("Refresh unavailable".into());
        snapshot(&mut state, columns, 24);
        assert_eq!(state.selected, 2);
        state.skills.error = None;
        snapshot(&mut state, columns, 24);
        assert_eq!(state.selected, 2);
    }
}

#[test]
fn skills_browser_details_scroll_plain_documentation_without_losing_selection() {
    for columns in [48, 80, 120] {
        let mut state = skills_state();
        state.selected = 1;
        state.skills.detail = Some(serde_json::json!({
            "name":"cmd.review", "active":false, "loaded":true, "kind":"text",
            "text":format!("# Review skill\n\n{}\nfinal documentation line\u{1b}[2J", "Read the source before proposing a focused change.\n".repeat(40)),
            "truncated":true,
        }));
        let (text, hits) = snapshot(&mut state, columns, 24);
        assert!(text.contains("cmd.review"), "{text}");
        assert!(
            text.contains("Inactive · Loaded · text · Read-only"),
            "{text}"
        );
        assert!(text.contains("# Review skill"), "{text}");
        assert!(text.contains("PgUp/PgDn scroll"), "{text}");
        assert!(text.contains("of ") && text.contains("lines"), "{text}");
        assert!(hits.query.is_none());
        assert!(hits.choice_rows.is_empty());
        assert!(hits.text_regions.iter().any(|region| region.id == 2));
        assert_eq!(state.selected, 1);
        state.detail_scroll = u16::MAX;
        let (bottom, _) = snapshot(&mut state, columns, 24);
        assert!(bottom.contains("final documentation line"), "{bottom}");
        assert!(bottom.contains("Documentation truncated"), "{bottom}");
        assert!(!bottom.contains('\u{1b}'));
        assert_eq!(state.selected, 1);
    }
}

#[test]
fn skills_browser_loading_empty_and_error_states_have_clear_next_steps() {
    for columns in [48, 80, 120] {
        let mut state = skills_state();
        state.skills.items.clear();
        state.skills.total = 0;
        let (text, hits) = snapshot(&mut state, columns, 18);
        assert!(text.contains("No skills were discovered"), "{text}");
        assert!(hits.choice_rows.is_empty());
        state.query = "missing".into();
        assert!(snapshot(&mut state, columns, 18)
            .0
            .contains("No skills match"));
        state.skills.loading = true;
        assert!(snapshot(&mut state, columns, 18)
            .0
            .contains("Loading skills"));
        state.skills.loading = false;
        state.skills.error = Some("Skills browser unavailable. Update aster-acp.".into());
        let (error, hits) = snapshot(&mut state, columns, 18);
        assert!(
            error.contains("Update") && error.contains("aster-acp"),
            "{error}"
        );
        assert!(error.contains("Ctrl+R retries"), "{error}");
        assert!(hits.choice_rows.is_empty());
        state.skills.detail = Some(serde_json::json!({"name":"missing"}));
        let (error, _) = snapshot(&mut state, columns, 18);
        assert!(
            error.contains("Esc returns") && error.contains("the list"),
            "{error}"
        );
        state.skills.error = None;
        state.skills.loading = true;
        assert!(snapshot(&mut state, columns, 18)
            .0
            .contains("Loading skill details"));
    }
}

#[test]
fn effort_picker_keeps_current_and_preview_distinct_in_narrow_windows() {
    for columns in [24, 80] {
        let mut state = State::new("workspace".into(), "demo".into(), false);
        state.phase = Phase::Ready;
        state.runtime = serde_json::json!({
            "reasoningLevel":"high", "reasoningSelection":"high",
            "reasoningDefault":"low", "reasoningLevels":["low", "high"]
        });
        state.open(Overlay::Reasoning);
        let (text, hits) = snapshot(&mut state, columns, 18);
        assert!(text.contains("3. high (current)"), "{text}");
        assert!(text.contains("› 3."), "{text}");
        assert!(hits.query.is_none());
        assert!(hits.choice_rows.iter().any(|(_, index)| *index == 2));
        state.selected = 1;
        let (text, _) = snapshot(&mut state, columns, 18);
        assert!(text.contains("3. high (current)"), "{text}");
        assert!(text.contains("› 2. low"), "{text}");
    }
}

#[test]
fn combined_model_picker_shows_only_the_selected_models_declared_effort() {
    for columns in [24, 80] {
        let mut state = State::new("workspace".into(), "demo".into(), false);
        state.phase = Phase::Ready;
        state.runtime = serde_json::json!({
            "reasoningLevel":null, "reasoningSelection":null, "reasoningLevels":null,
            "models":[
                {"id":"demo", "reasoningLevels":null},
                {"id":"secondary", "reasoningLevels":["low","high"], "reasoningSelection":null}
            ]
        });
        state.open(Overlay::Models);
        let (text, _) = snapshot(&mut state, columns, 18);
        assert!(text.contains("Levels unknown"), "{text}");
        assert!(!text.contains("[high]"), "{text}");
        state.selected = 1;
        state
            .model_effort_drafts
            .insert("secondary".into(), Some("high".into()));
        let (text, hits) = snapshot(&mut state, columns, 18);
        assert!(text.contains("secondary"), "{text}");
        assert!(text.contains("Effort: high"), "{text}");
        assert!(text.contains("←→"), "{text}");
        assert!(hits.query.is_none());
    }
}

#[test]
fn sandbox_picker_shows_its_scope_and_keeps_both_choices_reachable() {
    for (columns, rows) in [(24, 12), (48, 18), (100, 24)] {
        let mut state = State::new("workspace".into(), "model".into(), false);
        state.phase = Phase::Ready;
        state.runtime = serde_json::json!({
            "executionBackend":"native", "executionBackends":["native", "sandbox"]
        });
        state.open(Overlay::Sandbox);
        for (selected, label) in ["Native", "Python sandbox"].into_iter().enumerate() {
            state.selected = selected;
            let (text, hits) = snapshot(&mut state, columns, rows);
            assert!(text.contains(label), "{columns}x{rows}: {text}");
            assert!(
                hits.choice_rows.iter().any(|(_, index)| *index == selected),
                "{columns}x{rows}: {text}"
            );
            assert!(text.contains("Python sandbox"), "{columns}x{rows}: {text}");
            if columns == 100 {
                assert!(text.contains("Shell/file tools stay on host"), "{text}");
                assert!(text.contains("not migrated"), "{text}");
            }
        }
    }
}

#[test]
fn sandbox_picker_explains_missing_backend_capability() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.runtime = serde_json::json!({"executionBackend":"native"});
    state.open(Overlay::Sandbox);
    let (text, _) = snapshot(&mut state, 100, 24);
    assert!(text.contains("Update aster-acp"), "{text}");
}

#[test]
fn permissions_menu_keeps_all_four_choices_reachable_on_narrow_terminals() {
    for columns in [24, 48, 80] {
        for rows in [12, 18] {
            let mut state = State::new("workspace".into(), "model".into(), false);
            state.phase = Phase::Ready;
            state.runtime_supported = true;
            state.mode = "code".into();
            state.approval_policy = "ask".into();
            state.runtime = serde_json::json!({"permissionMode":"manual"});
            state.open(Overlay::Permissions);
            assert_eq!(state.selected, 1);
            for (selected, label) in ["Auto", "Manual", "Accept edits", "Plan"]
                .into_iter()
                .enumerate()
            {
                state.selected = selected;
                let (text, hits) = snapshot(&mut state, columns, rows);
                assert!(text.contains(label), "{columns}x{rows}: {text}");
                assert!(
                    hits.choice_rows.iter().any(|(_, index)| *index == selected),
                    "{columns}x{rows}: {text}"
                );
                assert!(text.contains("Permissions"), "{columns}x{rows}: {text}");
                assert!(text.contains("Enter"), "{columns}x{rows}: {text}");
                if rows >= 18 {
                    for label in ["Auto", "Manual", "Accept edits", "Plan"] {
                        assert!(text.contains(label), "{columns}x{rows}: {text}");
                    }
                }
            }
        }
    }
}

fn tool() -> Tool {
    Tool {
        id: "edit-1".into(),
        title: "Update welcome screen".into(),
        status: "completed".into(),
        content: "Applied patch successfully".into(),
        diff: "--- a/main.py\n+++ b/main.py\n@@ -1 +1 @@\n-old_title\n+new_title".into(),
        expanded: false,
        started: Some(Instant::now()),
        elapsed: Some(1.2),
    }
}

fn snapshot(state: &mut State, columns: u16, rows: u16) -> (String, HitAreas) {
    let mut terminal = Terminal::new(TestBackend::new(columns, rows)).unwrap();
    let mut hits = HitAreas::default();
    terminal.draw(|frame| hits = draw(frame, state)).unwrap();
    let text = terminal
        .backend()
        .buffer()
        .content
        .chunks(columns as usize)
        .map(|row| {
            let mut text = String::new();
            let mut skip = 0;
            for cell in row {
                if skip > 0 {
                    skip -= 1;
                    continue;
                }
                text.push_str(cell.symbol());
                skip = width(cell.symbol()).saturating_sub(1);
            }
            text
        })
        .collect::<Vec<_>>()
        .join("\n");
    (text, hits)
}

#[test]
fn welcome_orbit_animates_without_reflow_or_selectable_glyphs() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.hud.config.layout = crate::hud::Layout::Hidden;
    state.phase = Phase::Ready;
    state.reduce_motion = false;
    for (columns, rows) in [(117, 38), (80, 24), (42, 32), (48, 14)] {
        state.motion_started = Some(Instant::now() - Duration::from_millis(120));
        let (first, before) = snapshot(&mut state, columns, rows);
        state.motion_started = Some(Instant::now() - Duration::from_millis(1330));
        let (second, after) = snapshot(&mut state, columns, rows);
        assert_ne!(first, second, "{columns}x{rows}");
        assert!(after.animation_interval.is_some());
        assert_eq!(before.cursor, after.cursor);
        assert_eq!(second.lines().nth(2).unwrap().trim(), "workspace");
        assert!(Arc::ptr_eq(
            &before.text_regions[0].document,
            &after.text_regions[0].document
        ));
        if rows >= 24 {
            assert!(
                second
                    .chars()
                    .any(|c| matches!(c, '\u{2580}'..='\u{259f}' | '\u{2801}'..='\u{28ff}')),
                "{second}"
            );
        }
    }
    state.open(Overlay::Help);
    assert!(snapshot(&mut state, 117, 38).1.animation_interval.is_none());
}

#[test]
fn native_welcome_fits_the_screen_and_rejects_stale_frames() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.monochrome = false;
    state.reduce_motion = false;
    state.terminal_graphics = crate::terminal_input::GraphicsCapabilities {
        sixel: true,
        cell_pixels: crate::terminal_image::CellPixels::new(9, 17),
        sixel_display_mode: Some(false),
    };
    snapshot(&mut state, 112, 32);
    let first = state.terminal_image.take_request().unwrap();
    snapshot(&mut state, 80, 24);
    let resized = state.terminal_image.take_request().unwrap();
    assert!(!state.terminal_image.complete(first.render()));
    assert!(state.terminal_image.complete(resized.render()));
    let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
    let hits = render(&mut terminal, &mut state).unwrap();
    assert_eq!(hits.image_areas.len(), 1);
    let area = hits.image_areas[0];
    assert_eq!(area.intersection(hits.transcript), area);
    let image = state.terminal_image.ready().unwrap();
    assert_eq!(
        (image.pixel_width, image.pixel_height),
        (9 * area.width, 17 * area.height)
    );
    assert!(hits.text_regions[0].excluded.contains(&area));
    assert!(terminal.backend().buffer()[(area.x, area.y)]
        .symbol()
        .contains("\x1bP"));
    render(&mut terminal, &mut state).unwrap();
    assert!(state.terminal_image.take_request().is_none());
    state.open(Overlay::Help);
    let overlay = render(&mut terminal, &mut state).unwrap();
    assert!(overlay.image_areas.is_empty());
    assert!(state.terminal_image.ready().is_none());
}

#[test]
fn status_changes_and_timer_digits_keep_the_wave_in_place() {
    use crate::hud::Layout;

    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Busy;
    state.active_turn_id = Some("turn".into());
    state.reduce_motion = false;
    let wave = |state: &mut State, columns| {
        let (screen, hits) = snapshot(state, columns, 24);
        let status = screen
            .lines()
            .nth(usize::from(hits.composer.y - 1))
            .unwrap();
        status
            .chars()
            .enumerate()
            .filter_map(|(x, ch)| ('⠁'..='⣿').contains(&ch).then_some(x))
            .collect::<Vec<_>>()
    };
    for (layout, columns, length) in [
        (Layout::Compact, 86, 24),
        (Layout::Codex, 86, 24),
        (Layout::Compact, 44, 5),
    ] {
        state.hud.config.layout = layout;
        state.status = "Waiting for model".into();
        state.started = Some(Instant::now() - Duration::from_secs(9));
        let waiting = wave(&mut state, columns);
        assert_eq!(waiting.len(), length);
        state.started = Some(Instant::now() - Duration::from_secs(10));
        assert_eq!(wave(&mut state, columns), waiting);
        state.status = "Executing Python".into();
        assert_eq!(wave(&mut state, columns), waiting);
        state.status = "Response ready".into();
        state.entries.push(Entry::Assistant("hello".into()));
        state.streaming_entry = Some(0);
        assert_eq!(wave(&mut state, columns), waiting);
        state.streaming_entry = None;
        state.entries.clear();
    }
}

#[test]
fn native_activity_wave_stays_in_the_status_gap_and_yields_to_copy_feedback() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Busy;
    state.status = "Waiting for model".into();
    state.active_turn_id = Some("turn".into());
    state.monochrome = false;
    state.reduce_motion = false;
    state.hud.config.layout = crate::hud::Layout::Compact;
    state.terminal_graphics = crate::terminal_input::GraphicsCapabilities {
        sixel: true,
        cell_pixels: crate::terminal_image::CellPixels::new(9, 17),
        sixel_display_mode: Some(false),
    };
    let mut terminal = Terminal::new(TestBackend::new(64, 24)).unwrap();
    state.motion_started = Some(Instant::now() - Duration::from_secs(1));
    let hits = render(&mut terminal, &mut state).unwrap();
    let [area] = hits.image_areas.as_slice() else {
        panic!("expected a single star on the wave");
    };
    assert_eq!(
        (area.y, area.width, area.height),
        (hits.composer.y - 1, 3, 1)
    );
    assert!(hits.text_regions[0].excluded.contains(area));
    let buf = terminal.backend().buffer();
    assert!(buf[(area.x, area.y)].symbol().contains("\x1bP0;1q"));
    let right: String = (area.right()..64)
        .map(|x| buf[(x, area.y)].symbol())
        .collect();
    assert!(right
        .chars()
        .any(|c| ('\u{2801}'..='\u{28ff}').contains(&c)));
    assert!(right.ends_with("[Esc] Stop"));

    state.confirm_copy(5);
    let copied = render(&mut terminal, &mut state).unwrap();
    assert!(copied.image_areas.is_empty());
    let buf = terminal.backend().buffer();
    let status: String = (0..64).map(|x| buf[(x, area.y)].symbol()).collect();
    assert!(status.ends_with("copied 5 chars to clipboard"));
    assert!(!status.contains("\x1bP"));
    state.copy_confirmation = None;
    state.motion_started = Some(Instant::now() - Duration::from_millis(1600));
    let restored = render(&mut terminal, &mut state).unwrap();
    assert!(restored.image_areas[0].x > area.x);
    assert_eq!(restored.cursor, hits.cursor);
    state.motion_started = Some(Instant::now());
    let between = render(&mut terminal, &mut state).unwrap();
    assert!(between.image_areas.is_empty());
    let buf = terminal.backend().buffer();
    for x in restored.image_areas[0].left()..restored.image_areas[0].right() {
        let symbol = buf[(x, area.y)].symbol();
        assert!(symbol
            .chars()
            .any(|c| ('\u{2801}'..='\u{28ff}').contains(&c)));
    }
}

#[test]
fn thinking_keeps_the_reply_row_clear_and_cursor_follows_wide_text() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.hud.config.layout = crate::hud::Layout::Compact;
    state.phase = Phase::Busy;
    state.active_turn_id = Some("turn".into());
    state.status = "Waiting for model".into();
    state.entries.push(Entry::User("hello".into()));
    state.reduce_motion = false;
    let (waiting, before) = snapshot(&mut state, 80, 24);
    assert!(waiting.contains("Thinking"));
    assert!(!waiting.contains("Waiting for model"));
    let has_wave = |screen: &str| {
        screen
            .lines()
            .find(|line| line.contains("[Esc] Stop"))
            .expect("the stop shortcut stays visible")
            .chars()
            .any(|c| ('\u{2801}'..='\u{28ff}').contains(&c))
    };
    assert!(has_wave(&waiting));

    state.entries.push(Entry::Assistant("中文🦀".into()));
    state.streaming_entry = Some(1);
    state.status = "Response ready".into();
    let (live, after) = snapshot(&mut state, 80, 24);
    assert!(live.contains("Streaming reply"));
    let reply_row = live
        .lines()
        .position(|line| line.starts_with("• 中文"))
        .unwrap();
    assert!(waiting.lines().nth(reply_row).unwrap().trim().is_empty());
    let reply = live.lines().nth(reply_row).unwrap().trim_end();
    assert_eq!(reply.strip_prefix("• 中文🦀").unwrap().chars().count(), 1);
    assert_eq!(before.cursor, after.cursor);
    assert!(!reply.contains('✦'));

    state.reduce_motion = true;
    let (still, reduced) = snapshot(&mut state, 80, 24);
    assert!(reduced.animation_interval.is_none());
    assert_eq!(still.lines().nth(reply_row).unwrap().trim_end(), "• 中文🦀");
    assert!(Arc::ptr_eq(
        &after.text_regions[0].document,
        &reduced.text_regions[0].document
    ));
    assert!(!has_wave(&still));
}

#[test]
fn monochrome_tool_spinner_stops_when_work_finishes() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Busy;
    state.monochrome = true;
    state.reduce_motion = false;
    state.entries.push(Entry::Tool(Tool {
        status: "in_progress".into(),
        ..tool()
    }));
    let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
    let hits = render(&mut terminal, &mut state).unwrap();
    let row = hits.tool_rows[0].0.y;
    let spinner = &terminal.backend().buffer()[(0, row)];
    assert_ne!(spinner.symbol(), "•");
    assert_eq!(spinner.fg, Color::Reset);
    assert!(hits.animation_interval.is_some());
    state.phase = Phase::Ready;
    state.entries[0] = Entry::Tool(tool());
    let done = render(&mut terminal, &mut state).unwrap();
    assert!(done.animation_interval.is_none());
    assert_eq!(terminal.backend().buffer()[(0, row)].symbol(), "•");
}

fn saved_drafts_state() -> State {
    use crate::drafts::{DraftSnapshot, LoadedDraft};

    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.saved_drafts = vec![
        LoadedDraft {
            session_id: Some("local-draft-offline".into()),
            revision: 2,
            snapshot: DraftSnapshot {
                composer: "Review 中文 parser".into(),
                queued: vec!["Run checks".into()],
                ..Default::default()
            },
            warning: None,
        },
        LoadedDraft {
            session_id: Some("saved-session".into()),
            revision: 1,
            snapshot: DraftSnapshot {
                composer: "Update DOCS".into(),
                in_flight: Some("Inspect output".into()),
                ..Default::default()
            },
            warning: None,
        },
    ];
    state
}

fn approval_state() -> State {
    use crate::state::{ApprovalOption, ApprovalPreview, ApprovalRequest};

    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Busy;
    state.approvals.push_back(ApprovalRequest {
        id: serde_json::json!(7),
        title: "Run shell command?".into(),
        code: "result = await self.shell.run('Get-Location')\nprint(result)".into(),
        preview: Some(ApprovalPreview {
            summary: "Run shell command".into(),
            details: vec!["Command: Get-Location".into()],
            complete: true,
        }),
        show_code: false,
        options: vec![
            ApprovalOption {
                id: "allow_once".into(),
                name: "Allow once".into(),
                kind: "allow_once".into(),
            },
            ApprovalOption {
                id: "allow_session".into(),
                name: "Allow all code for this session".into(),
                kind: "allow_always".into(),
            },
            ApprovalOption {
                id: "reject".into(),
                name: "Reject".into(),
                kind: "reject_once".into(),
            },
        ],
    });
    state.open(Overlay::Approval);
    state.selected = state.approvals[0].default_selection();
    state
}

#[test]
fn short_execution_approval_keeps_the_conversation_visible() {
    let mut state = approval_state();
    let (text, hits) = snapshot(&mut state, 110, 36);
    let panel_rows = hits.overlay_area.unwrap().height;
    assert!(
        panel_rows <= 22,
        "short approval fills the terminal:\n{text}"
    );
    assert_eq!(hits.choice_rows.len(), 3);
    assert!(text.contains("Command: Get-Location"));
    assert!(text.contains("Allow once approves the entire Python cell."));
    assert!(text.contains("Allow all code for this session"));
    assert!(text.contains("Tab full code"));
    assert!(!text.contains("self.shell.run"));
    assert!(text.find("Command: Get-Location").unwrap() < text.find("1. Allow once").unwrap());
}

#[test]
fn compact_approvals_keep_the_python_execution_location_visible() {
    for sandbox in [false, true] {
        for (columns, rows) in [(40, 12), (48, 10), (48, 16)] {
            let mut state = approval_state();
            state.sandbox = sandbox;
            let (text, hits) = snapshot(&mut state, columns, rows);
            assert!(
                text.contains(if sandbox {
                    "Python sandbox"
                } else {
                    "Native execution"
                }),
                "{columns}x{rows}:\n{text}"
            );
            assert!(text.to_lowercase().contains("entire python"), "{text}");
            assert!(text.contains("Command: Get-Location"), "{text}");
            assert_eq!(hits.choice_rows.len(), 3, "{text}");
        }
    }
}

#[test]
fn approval_keeps_scope_choices_and_review_controls_on_narrow_terminals() {
    for (columns, rows) in [(48, 24), (80, 24), (110, 36)] {
        for show_code in [false, true] {
            let mut state = approval_state();
            state.approvals[0].show_code = show_code;
            let (text, hits) = snapshot(&mut state, columns, rows);
            assert_eq!(hits.choice_rows.len(), 3, "{columns}x{rows}:\n{text}");
            assert!(text.contains("entire Python"), "{text}");
            assert!(text.contains("Allow all code for this session"), "{text}");
            assert!(text.contains("esc to cancel"), "{text}");
            assert!(text.contains("enter to confirm"), "{text}");
            assert!(text.contains("PgUp/PgDn"), "{text}");
            assert!(
                text.contains(if show_code {
                    "Tab summary"
                } else {
                    "Tab full code"
                }),
                "{text}"
            );
            assert!(
                text.contains(if show_code {
                    "print(result)"
                } else {
                    "Command: Get-Location"
                }),
                "{text}"
            );
        }
    }
}

#[test]
fn long_approval_details_scroll_without_hiding_permission_choices() {
    for complete in [false, true] {
        let mut state = approval_state();
        let approval = &mut state.approvals[0];
        approval.code = (0..50)
            .map(|index| format!("print('code-line-{index}')\n"))
            .collect();
        let preview = approval.preview.as_mut().unwrap();
        preview.complete = complete;
        preview.details = vec![format!(
            "Command: {}final-command-marker",
            "Get-Location; ".repeat(80)
        )];
        let (_, hits) = snapshot(&mut state, 48, 24);
        assert_eq!(hits.choice_rows.len(), 3);
        state.detail_scroll = u16::MAX;
        let (text, hits) = snapshot(&mut state, 48, 24);
        assert!(state.detail_scroll > 0);
        assert_eq!(hits.choice_rows.len(), 3);
        assert!(text.contains("Allow all code for this session"), "{text}");
        assert!(
            text.contains(if complete {
                "final-command-marker"
            } else {
                "code-line-49"
            }),
            "{text}"
        );
    }
}

#[test]
fn short_terminals_keep_an_approval_preview_that_can_be_scrolled() {
    for show_code in [false, true] {
        let mut state = approval_state();
        let approval = &mut state.approvals[0];
        approval.show_code = show_code;
        approval.code = (0..30)
            .map(|index| format!("print('code-line-{index}')\n"))
            .collect();
        approval.preview.as_mut().unwrap().details = vec![format!(
            "Command: {}final-command-marker",
            "Get-Location; ".repeat(30)
        )];
        let (text, hits) = snapshot(&mut state, 48, 16);
        assert!(
            text.contains(if show_code {
                "Full Python code"
            } else {
                "Command:"
            }),
            "{text}"
        );
        assert!(text.contains("entire Python"), "{text}");
        assert_eq!(hits.choice_rows.len(), 3);
        state.detail_scroll = u16::MAX;
        let (text, hits) = snapshot(&mut state, 48, 16);
        assert!(state.detail_scroll > 0);
        assert!(
            text.contains(if show_code {
                "code-line-29"
            } else {
                "final-command-marker"
            }),
            "{text}"
        );
        assert_eq!(hits.choice_rows.len(), 3);
        assert!(text.contains("Allow all code for this session"), "{text}");
    }
}

#[test]
fn small_approvals_keep_the_operation_visible_and_full_code_reachable() {
    use crate::controller::Controller;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    for (columns, rows) in [(40, 12), (41, 12), (48, 11)] {
        let mut controller = Controller::new(approval_state(), None, false);
        let (text, hits) = snapshot(&mut controller.state, columns, rows);
        assert!(
            text.contains("Command: Get-Location"),
            "{columns}x{rows}:\n{text}"
        );
        assert_eq!(hits.choice_rows.len(), 3, "{text}");
        assert_eq!(controller.state.selected, 0);
        assert!(controller
            .key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
            .is_empty());
        let mut saw_result = false;
        for _ in 0..20 {
            let (text, hits) = snapshot(&mut controller.state, columns, rows);
            saw_result |= text.contains("print(result)");
            assert_eq!(hits.choice_rows.len(), 3, "{text}");
            assert_eq!(controller.state.selected, 0);
            assert!(controller
                .key(KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE))
                .is_empty());
        }
        assert!(saw_result, "{columns}x{rows}: full code was never visible");
        assert!(controller
            .key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
            .is_empty());
        let (text, _) = snapshot(&mut controller.state, columns, rows);
        assert!(text.contains("Command: Get-Location"), "{text}");
    }
}

#[test]
fn approval_paging_visits_every_code_line_in_both_directions() {
    use crate::controller::Controller;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::collections::BTreeSet;

    let markers: Vec<_> = (0..37).map(|index| format!("line_{index:02}")).collect();
    for (columns, rows, complete) in [
        (24, 10, true),
        (32, 10, true),
        (40, 12, true),
        (41, 12, true),
        (48, 11, true),
        (40, 12, false),
        (41, 12, false),
        (48, 11, false),
        (48, 12, true),
        (48, 16, true),
        (80, 24, true),
    ] {
        let mut state = approval_state();
        state.approvals[0].show_code = true;
        state.approvals[0].preview.as_mut().unwrap().complete = complete;
        state.approvals[0].code = markers
            .iter()
            .map(|marker| format!("print('{marker}')\n"))
            .collect();
        let mut controller = Controller::new(state, None, false);
        for direction in [KeyCode::PageDown, KeyCode::PageUp] {
            let mut seen = BTreeSet::new();
            for _ in 0..80 {
                let (text, hits) = snapshot(&mut controller.state, columns, rows);
                assert_eq!(hits.choice_rows.len(), 3, "{columns}x{rows}:\n{text}");
                for marker in &markers {
                    if text.contains(marker) {
                        seen.insert(marker.clone());
                    }
                }
                let before = controller.state.detail_scroll;
                assert!(controller
                    .key(KeyEvent::new(direction, KeyModifiers::NONE))
                    .is_empty());
                snapshot(&mut controller.state, columns, rows);
                if controller.state.detail_scroll == before {
                    break;
                }
            }
            let missing: Vec<_> = markers
                .iter()
                .filter(|marker| !seen.contains(*marker))
                .collect();
            assert!(
                missing.is_empty(),
                "{columns}x{rows} {direction:?} skipped {missing:?}"
            );
        }
    }
}

#[test]
fn approval_fallback_never_hides_unknown_python() {
    let mut state = approval_state();
    state.approvals[0].preview = None;
    state.approvals[0].show_code = false;
    let (text, hits) = snapshot(&mut state, 80, 24);
    assert!(text.contains("preview unavailable or incomplete"));
    assert!(text.contains("print(result)"));
    assert!(!text.contains("Tab summary"));
    assert!(!text.contains("Tab full code"));
    assert_eq!(hits.choice_rows.len(), 3);
    for (columns, rows) in [(4, 4), (8, 8), (24, 12)] {
        snapshot(&mut state, columns, rows);
    }
}

fn attachment_state() -> State {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.editor.insert_str("keep draft");
    for name in [
        "a.txt",
        "source.rs",
        "长文件名称.png",
        "context.txt",
        "👩🏽‍💻 中文 e\u{301} image.png",
    ] {
        state
            .attachments
            .push(crate::attachments::Attachment::Text {
                name: name.into(),
                uri: format!("file:///{name}"),
                text: "snapshot".into(),
            });
    }
    state
}

fn image_attachment_state() -> State {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, 48, 48);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&[80, 140, 200].repeat(48 * 48))
            .unwrap();
        writer.finish().unwrap();
    }
    let mut state = attachment_state();
    state.monochrome = false;
    state.attachments =
        vec![crate::attachments::Attachment::from_image("photo.png", &bytes).unwrap()];
    state.open(Overlay::Attachments);
    state
}

#[test]
fn native_image_preview_is_fitted_below_controls_and_preserves_the_draft() {
    for (columns, rows) in [(48, 18), (80, 24), (132, 40)] {
        let mut state = image_attachment_state();
        state.terminal_graphics = crate::terminal_input::GraphicsCapabilities {
            sixel: true,
            cell_pixels: crate::terminal_image::CellPixels::new(10, 20),
            sixel_display_mode: Some(false),
        };
        let mut terminal = Terminal::new(TestBackend::new(columns, rows)).unwrap();
        let mut hits = HitAreas::default();
        let pending = terminal
            .draw(|frame| hits = draw(frame, &mut state))
            .unwrap();
        assert!(!pending
            .buffer
            .content
            .iter()
            .any(|cell| cell.symbol().contains("\x1bP")));
        assert!(!pending
            .buffer
            .content
            .iter()
            .any(|cell| cell.symbol() == "▀"));
        let request = state
            .terminal_image
            .take_request()
            .expect("visible PNG requests a pixel preview");
        assert!(state.terminal_image.complete(request.render()));
        state.detail_scroll = u16::MAX;
        let completed = terminal
            .draw(|frame| hits = draw(frame, &mut state))
            .unwrap();
        let images: Vec<_> = completed
            .buffer
            .content
            .iter()
            .enumerate()
            .filter(|(_, cell)| cell.symbol().contains("\x1bP"))
            .collect();
        assert_eq!(images.len(), 1, "{columns}x{rows}");
        let origin = completed.buffer.pos_of(images[0].0);
        let image = state.terminal_image.ready().unwrap();
        let area = Rect::new(origin.0, origin.1, image.columns, image.rows);
        assert!(hits.attachment_original.contains(&area));
        let scope = state.text_scope();
        let selection = state.reading_selection.mouse(
            &scope,
            &hits.text_regions,
            crossterm::event::MouseEvent {
                kind: crossterm::event::MouseEventKind::Down(crossterm::event::MouseButton::Left),
                column: area.x,
                row: area.y,
                modifiers: crossterm::event::KeyModifiers::NONE,
            },
        );
        assert!(
            !selection.handled,
            "native image keeps its original-image action"
        );
        assert!(selection.copy.is_none());
        assert!(area.right() <= columns && area.bottom() < rows);
        assert!(!hits.query.unwrap().intersects(area));
        assert!(hits
            .choice_rows
            .iter()
            .all(|(rect, _)| !rect.intersects(area)));
        assert_eq!(state.detail_scroll, 0);
        assert_eq!(state.editor.lines(), &["keep draft"]);
        assert!(state.terminal_image.take_request().is_none());

        state.overlay = None;
        let closed = terminal
            .draw(|frame| hits = draw(frame, &mut state))
            .unwrap();
        assert!(hits.attachment_original.is_empty());
        assert!(!closed.buffer.content.iter().any(|cell| cell.diff_option
            == ratatui::buffer::CellDiffOption::Skip
            || cell.symbol().contains("\x1bP")));
        assert!(state.terminal_image.ready().is_none());
        assert_eq!(state.editor.lines(), &["keep draft"]);
    }
}

#[test]
fn native_preview_falls_back_for_small_viewports_and_recovers_when_pixels_fit() {
    let mut state = image_attachment_state();
    state.terminal_graphics = crate::terminal_input::GraphicsCapabilities {
        sixel: true,
        cell_pixels: crate::terminal_image::CellPixels::new(1, 1),
        sixel_display_mode: Some(false),
    };
    let (fallback, hits) = snapshot(&mut state, 48, 18);
    assert!(fallback.contains('▀'));
    assert!(!fallback.contains("Rendering image…"));
    assert!(!hits.attachment_original.is_empty());
    assert!(state.terminal_image.take_request().is_none());
    assert!(state.terminal_image.ready().is_none());
    assert_eq!(state.editor.lines(), &["keep draft"]);

    state.terminal_graphics.cell_pixels = crate::terminal_image::CellPixels::new(10, 20);
    let (pending, _) = snapshot(&mut state, 48, 18);
    assert!(pending.contains("Rendering image…"));
    assert!(!pending.contains('▀'));
    let request = state
        .terminal_image
        .take_request()
        .expect("a supported viewport queues the pixel preview");
    assert!(state.terminal_image.complete(request.render()));
    let (ready, hits) = snapshot(&mut state, 48, 18);
    assert!(!ready.contains("Rendering image…"));
    assert!(!ready.contains('▀'));
    assert!(!hits.attachment_original.is_empty());
    assert!(state.terminal_image.ready().is_some());
    assert!(state.terminal_image.take_request().is_none());
    assert_eq!(state.editor.lines(), &["keep draft"]);
}

#[test]
fn native_preview_requires_complete_capabilities_and_cancels_when_hidden() {
    let mut state = image_attachment_state();
    for capabilities in [
        crate::terminal_input::GraphicsCapabilities::default(),
        crate::terminal_input::GraphicsCapabilities {
            sixel: true,
            cell_pixels: crate::terminal_image::CellPixels::new(10, 20),
            sixel_display_mode: None,
        },
        crate::terminal_input::GraphicsCapabilities {
            sixel: true,
            cell_pixels: None,
            sixel_display_mode: Some(false),
        },
    ] {
        state.terminal_graphics = capabilities;
        let (text, _) = snapshot(&mut state, 132, 40);
        assert!(text.contains('▀'));
        assert!(state.terminal_image.take_request().is_none());
    }
    state.terminal_graphics.cell_pixels = crate::terminal_image::CellPixels::new(10, 20);
    if let crate::attachments::Attachment::Image { name, .. } = &mut state.attachments[0] {
        *name = format!("{}.png", "long-name-".repeat(30));
    }
    snapshot(&mut state, 132, 40);
    let request = state
        .terminal_image
        .take_request()
        .expect("long names leave room for the image");
    state.open(Overlay::Help);
    snapshot(&mut state, 132, 40);
    assert!(
        !state.terminal_image.complete(request.render()),
        "closing rejects a late image"
    );
    assert!(state.terminal_image.ready().is_none());
    state.open(Overlay::Attachments);
    state.monochrome = true;
    snapshot(&mut state, 132, 40);
    assert!(state.terminal_image.take_request().is_none());
}

#[test]
fn original_image_targets_cover_visible_actions_and_thumbnail_cells() {
    for (columns, rows) in [(24, 8), (48, 18), (80, 24), (132, 40)] {
        let mut state = image_attachment_state();
        let mut terminal = Terminal::new(TestBackend::new(columns, rows)).unwrap();
        let mut hits = HitAreas::default();
        terminal
            .draw(|frame| hits = draw(frame, &mut state))
            .unwrap();
        assert!(!hits.attachment_original.is_empty(), "{columns}x{rows}");
        for rect in &hits.attachment_original {
            assert!(rect.width > 0 && rect.height > 0);
            assert!(rect.right() <= columns && rect.bottom() <= rows);
            assert!(!hits.query.unwrap().intersects(*rect));
            assert!(hits
                .choice_rows
                .iter()
                .all(|(choice, _)| !choice.intersects(*rect)));
            let text: String = (rect.x..rect.right())
                .map(|x| terminal.backend().buffer()[(x, rect.y)].symbol())
                .collect();
            assert!(!text.trim().is_empty(), "{rect:?}");
            assert!(
                !text.contains("snapshot") && !text.contains("of "),
                "{text}"
            );
        }
        let mut thumbnail_cells = 0;
        for y in 0..rows {
            for x in 0..columns {
                if terminal.backend().buffer()[(x, y)].symbol() == "▀" {
                    thumbnail_cells += 1;
                    assert!(hits
                        .attachment_original
                        .iter()
                        .any(|rect| rect.contains(Position::new(x, y))));
                }
            }
        }
        if columns >= 48 {
            assert!(thumbnail_cells > 0, "{columns}x{rows}");
        }
        assert_eq!(state.editor.lines(), &["keep draft"]);
    }
}

#[test]
fn original_image_actions_follow_filtered_selection_and_popup_focus() {
    let mut state = image_attachment_state();
    state
        .attachments
        .insert(0, attachment_state().attachments.remove(0));
    let (text, hits) = snapshot(&mut state, 100, 30);
    assert!(hits.attachment_original.is_empty());
    assert!(!text.contains("Enter open original"));
    state.query = "photo".into();
    let (text, hits) = snapshot(&mut state, 100, 30);
    assert!(text.contains("Open original"));
    assert!(!hits.attachment_original.is_empty());
    state.query = "no-matching-attachment".into();
    assert!(snapshot(&mut state, 100, 30)
        .1
        .attachment_original
        .is_empty());
    state.query.clear();
    state.selected = 1;
    assert!(!snapshot(&mut state, 100, 30)
        .1
        .attachment_original
        .is_empty());
    for overlay in [
        None,
        Some(Overlay::Commands),
        Some(Overlay::Files),
        Some(Overlay::Help),
        Some(Overlay::Approval),
    ] {
        state.overlay = overlay;
        assert!(snapshot(&mut state, 100, 30)
            .1
            .attachment_original
            .is_empty());
    }
}

#[test]
fn metadata_only_images_keep_original_controls_and_visible_errors() {
    for image in [
        image_attachment_state().attachments.remove(0),
        crate::attachments::Attachment::from_image("photo.jpg", &[0xff, 0xd8, 0xff]).unwrap(),
        crate::attachments::Attachment::from_image("photo.gif", b"GIF89a").unwrap(),
        crate::attachments::Attachment::from_image("photo.webp", b"RIFF0000WEBP").unwrap(),
    ] {
        let mut state = image_attachment_state();
        state.monochrome = true;
        state.attachments = vec![image];
        state.original_image_notice = Some((
            "Could not open photo: no image viewer is installed.".into(),
            true,
        ));
        let (text, hits) = snapshot(&mut state, 80, 24);
        assert!(text.contains("no image viewer is installed"), "{text}");
        assert!(text.contains("Open original"), "{text}");
        assert!(!text.contains('▀'));
        assert!(!hits.attachment_original.is_empty());
        state.query = "no-match".into();
        let (text, hits) = snapshot(&mut state, 80, 24);
        assert!(text.contains("no image viewer is installed"), "{text}");
        assert!(hits.attachment_original.is_empty());
    }
}

#[test]
fn scrolled_original_actions_do_not_overlap_detail_scroll_indicator() {
    let mut state = image_attachment_state();
    if let crate::attachments::Attachment::Image { name, .. } = &mut state.attachments[0] {
        *name = format!("{}.png", "long-name-".repeat(30));
    }
    state.detail_scroll = u16::MAX;
    let mut terminal = Terminal::new(TestBackend::new(48, 18)).unwrap();
    let mut hits = HitAreas::default();
    terminal
        .draw(|frame| hits = draw(frame, &mut state))
        .unwrap();
    assert!(state.detail_scroll > 0);
    assert!(hits.attachment_original.len() >= 2);
    for rect in &hits.attachment_original {
        let line: String = (0..48)
            .map(|x| terminal.backend().buffer()[(x, rect.y)].symbol())
            .collect();
        assert!(!line.contains("of "), "{line}");
        assert!(
            line.contains("Open original") || line.contains("Enter open original"),
            "{line}"
        );
    }
}

#[test]
fn attachment_close_targets_match_visible_buttons_and_keep_the_latest_on_narrow_screens() {
    for monochrome in [false, true] {
        for (columns, rows) in [(4, 8), (8, 8), (24, 12), (48, 18), (80, 24), (132, 40)] {
            let mut state = attachment_state();
            state.monochrome = monochrome;
            let mut terminal = Terminal::new(TestBackend::new(columns, rows)).unwrap();
            let mut hits = HitAreas::default();
            terminal
                .draw(|frame| hits = draw(frame, &mut state))
                .unwrap();
            assert!(!hits.attachment_remove.is_empty(), "{columns}x{rows}");
            assert_eq!(
                hits.attachment_remove.last().unwrap().1,
                state.attachments.len() - 1
            );
            for (button, index) in &hits.attachment_remove {
                assert!(*index < state.attachments.len());
                assert_eq!((button.width, button.height), (1, 1));
                assert_eq!(
                    terminal.backend().buffer()[(button.x, button.y)].symbol(),
                    "×"
                );
                assert!(button.bottom() <= hits.composer.y);
                assert!(button.right() <= columns);
            }
            assert_eq!(state.editor.lines(), &["keep draft"]);
        }
    }
}

#[test]
fn attachment_close_targets_are_disabled_while_a_panel_is_open() {
    for overlay in [
        Overlay::Commands,
        Overlay::Attachments,
        Overlay::Help,
        Overlay::Files,
        Overlay::Queue,
        Overlay::Approval,
    ] {
        let mut controller = crate::controller::Controller::new(attachment_state(), None, false);
        assert!(controller.remove_attachment(0));
        controller.state.open(overlay);
        let (_, hits) = snapshot(&mut controller.state, 100, 30);
        assert!(hits.attachment_preview.is_empty());
        assert!(hits.attachment_remove.is_empty());
        assert!(hits.attachment_overflow.is_none());
        assert!(hits.attachment_undo.is_none());
    }
}

#[test]
fn attachment_preview_remove_overflow_and_undo_have_separate_visible_targets() {
    for monochrome in [false, true] {
        for columns in [24, 48, 132] {
            let mut controller =
                crate::controller::Controller::new(attachment_state(), None, false);
            controller.state.monochrome = monochrome;
            assert!(controller.remove_attachment(2));
            assert!(controller.state.can_undo_attachment());
            let mut terminal = Terminal::new(TestBackend::new(columns, 30)).unwrap();
            let mut hits = HitAreas::default();
            terminal
                .draw(|frame| hits = draw(frame, &mut controller.state))
                .unwrap();
            assert!(!hits.attachment_preview.is_empty());
            let undo = hits
                .attachment_undo
                .expect("last removal should be undoable");
            for (offset, character) in "Undo".chars().enumerate() {
                assert_eq!(
                    terminal.backend().buffer()[(undo.x + offset as u16, undo.y)].symbol(),
                    character.to_string()
                );
            }
            let mut controls = vec![undo];
            for (preview, index) in &hits.attachment_preview {
                let remove = hits
                    .attachment_remove
                    .iter()
                    .find(|(_, removed_index)| removed_index == index)
                    .unwrap()
                    .0;
                assert!(preview.right() < remove.x);
                assert_eq!(
                    terminal.backend().buffer()[(remove.x, remove.y)].symbol(),
                    "×"
                );
                controls.extend([*preview, remove]);
            }
            if let Some(overflow) = hits.attachment_overflow {
                assert_eq!(
                    terminal.backend().buffer()[(overflow.x, overflow.y)].symbol(),
                    "+"
                );
                controls.push(overflow);
            } else {
                assert_eq!(
                    hits.attachment_preview.len(),
                    controller.state.attachments.len()
                );
            }
            for (index, control) in controls.iter().enumerate() {
                assert!(control.right() <= columns && control.bottom() <= hits.composer.y);
                assert!(controls[index + 1..]
                    .iter()
                    .all(|other| !control.intersects(*other)));
            }
        }
    }
}

#[test]
fn removing_the_last_attachment_keeps_a_visible_undo_control() {
    for columns in [24, 80, 132] {
        let mut state = attachment_state();
        state.attachments.truncate(1);
        let mut controller = crate::controller::Controller::new(state, None, false);
        assert!(controller.remove_attachment(0));
        let (text, hits) = snapshot(&mut controller.state, columns, 24);
        assert!(text.contains("Undo"), "{text}");
        assert!(hits.attachment_undo.is_some());
        assert!(hits.attachment_preview.is_empty());
        assert!(hits.attachment_remove.is_empty());
        assert!(hits.attachment_overflow.is_none());
        if columns >= 80 {
            assert!(text.contains("Attachment removed"), "{text}");
            assert!(text.contains("Ctrl+Z:undo attachment"), "{text}");
        }
    }
}

#[test]
fn composer_text_hit_area_matches_the_padded_input() {
    for columns in [8, 24, 48, 80, 132] {
        let mut state = State::new("workspace".into(), "model".into(), false);
        state.phase = Phase::Ready;
        state.editor.insert_str("CURSOR");
        state.editor.move_cursor(tui_textarea::CursorMove::Head);
        let mut terminal = Terminal::new(TestBackend::new(columns, 24)).unwrap();
        let mut hits = HitAreas::default();
        terminal
            .draw(|frame| hits = draw(frame, &mut state))
            .unwrap();
        let text = hits.composer_text;
        assert_eq!(terminal.backend().buffer()[(text.x, text.y)].symbol(), "C");
        assert_eq!(hits.cursor, Some(Position::new(text.x, text.y)));
        assert!(text.x > hits.composer.x);
        assert_eq!(text.y, hits.composer.y + 1);
        assert_eq!(text.right(), hits.composer.right());
        assert_eq!(text.bottom(), hits.composer.bottom() - 1);
        state.editor.select_all();
        state
            .editor
            .insert_str(format!("{}Y", "X".repeat(text.width as usize)));
        state.editor.move_cursor(tui_textarea::CursorMove::Head);
        terminal
            .draw(|frame| hits = draw(frame, &mut state))
            .unwrap();
        let text = hits.composer_text;
        assert_eq!(
            terminal.backend().buffer()[(text.right() - 1, text.y)].symbol(),
            "X"
        );
        assert_eq!(
            terminal.backend().buffer()[(text.x, text.y + 1)].symbol(),
            "Y"
        );
    }
}

#[test]
fn composer_hints_follow_empty_input_selection_attachments_and_running_work() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    let (text, _) = snapshot(&mut state, 132, 30);
    assert!(
        text.contains("@ attach · Ctrl+V paste · / commands"),
        "{text}"
    );
    state.editor.insert_str("select this draft");
    let (text, _) = snapshot(&mut state, 132, 30);
    assert!(
        text.lines().last().unwrap().contains("Enter:send"),
        "{text}"
    );
    assert!(!text.lines().last().unwrap().contains("Drag"), "{text}");
    state.editor.select_all();
    let (text, _) = snapshot(&mut state, 132, 30);
    assert!(text.contains("Ctrl+C:copy"), "{text}");
    assert!(text.contains("Ctrl+X:cut"), "{text}");
    state.editor.cancel_selection();
    state.attachments = attachment_state().attachments;
    let (text, _) = snapshot(&mut state, 132, 30);
    assert!(text.contains("Click:preview"), "{text}");
    assert!(text.contains("×:remove"), "{text}");
    assert!(text.contains("Alt+Backspace:remove last"), "{text}");
    state.phase = Phase::Busy;
    state.steering_supported = true;
    state.active_turn_id = Some("turn-1".into());
    let (text, _) = snapshot(&mut state, 132, 30);
    assert!(text.contains("Enter:queue"), "{text}");
    assert!(text.contains("Tab:queue"), "{text}");
}

#[test]
fn composer_footer_keeps_permissions_and_help_reachable_at_narrow_widths() {
    for columns in [48, 80, 120] {
        for running in [false, true] {
            let mut state = State::new("workspace".into(), "model".into(), false);
            state.hud.config.layout = crate::hud::Layout::Compact;
            state.runtime_supported = true;
            state.runtime = serde_json::json!({"permissionMode": "manual"});
            state.phase = if running { Phase::Busy } else { Phase::Ready };
            state.active_turn_id = running.then(|| "turn-1".into());
            state.steering_supported = true;
            state.editor.insert_str("keep this draft");
            let (text, _) = snapshot(&mut state, columns, 24);
            let footer = text.lines().last().unwrap();
            assert!(footer.contains("Shift+Tab"), "{columns}: {footer}");
            assert!(footer.contains("F1"), "{columns}: {footer}");
            assert!(footer.contains(if running { "Enter:steer" } else { "Enter:send" }));
            assert!(!footer.contains("Drag"));
            if running && columns >= 80 {
                assert!(footer.contains("Tab:queue"), "{footer}");
            }
        }
    }
}

#[test]
fn active_plan_keeps_the_live_action_and_elapsed_time_visible() {
    use crate::hud::Layout;

    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Busy;
    state.active_turn_id = Some("turn".into());
    state.started = Some(Instant::now() - Duration::from_secs(4));
    state.hud.config.language = "zh".into();
    state.entries.push(Entry::User("请检查配置".into()));
    state.tasks = serde_json::json!({
        "currentTask":"检查配置", "steps":[{"title":"检查配置","status":"in_progress"}]
    });
    for (reason, expected) in [
        ("Waiting for model", "正在思考"),
        ("Preparing tool", "正在准备工具"),
        ("读取项目配置", "读取项目配置"),
        ("Running command: check", "正在执行命令"),
        ("Retrying request", "正在重试请求"),
        ("Preparing reply", "正在组织回复"),
    ] {
        state.status = format!("检查配置 · {reason}");
        state.tasks["waitReason"] = serde_json::json!(reason);
        for (layout, columns) in [
            (Layout::Band, 90),
            (Layout::Compact, 36),
            (Layout::Codex, 24),
        ] {
            state.hud.config.layout = layout;
            let (text, hits) = snapshot(&mut state, columns, 32);
            let row = text.lines().nth(usize::from(hits.composer.y - 1)).unwrap();
            assert!(row.contains(expected) && row.contains("4s"), "{row}");
            assert_eq!(text.matches(expected).count(), 1, "{text}");
        }
    }
    state.entries.push(Entry::Tool(tool()));
    state.status = "Waiting for model".into();
    assert!(snapshot(&mut state, 80, 24).0.contains("正在分析结果"));
    state.entries.push(Entry::Assistant("正在回复".into()));
    state.streaming_entry = Some(2);
    assert!(snapshot(&mut state, 80, 24).0.contains("正在生成回复"));
    state.status = "Waiting for execution approval".into();
    assert!(snapshot(&mut state, 80, 24)
        .0
        .contains("Waiting for execution approval"));
}

#[test]
fn task_status_is_not_repeated_below_the_composer() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.hud.config.layout = crate::hud::Layout::Compact;
    state.phase = Phase::Busy;
    state.active_turn_id = Some("turn-1".into());
    state.status = "Waiting for model".into();
    state.tasks = serde_json::json!({"waitReason": "Waiting for model", "steps": [], "jobs": []});
    state.hud.config.elements = vec!["tasks".into()];
    state.editor.insert_str("keep this draft");
    for height in [10, 24] {
        let (text, _) = snapshot(&mut state, 100, height);
        assert_eq!(text.matches("Thinking").count(), 1, "{text}");
        assert!(!text.contains("Waiting for model"), "{text}");
    }
    state.tasks["steps"] = serde_json::json!([{"title":"Review layout", "status":"in_progress"}]);
    let (text, _) = snapshot(&mut state, 100, 24);
    assert!(text.contains("0/1"), "{text}");
    state.tasks["steps"] = serde_json::json!([]);
    state.tasks["currentTask"] = serde_json::json!("Review layout");
    let (text, _) = snapshot(&mut state, 100, 24);
    assert!(text.contains("Review layout"), "{text}");
    state.tasks["steps"] = serde_json::json!([{"title":"Review layout", "status":"in_progress"}]);
    state.tasks["jobs"] = serde_json::json!([{"title":"Check files", "status":"running"}]);
    let (text, _) = snapshot(&mut state, 100, 24);
    assert_eq!(text.matches("0/1").count(), 1, "{text}");
    assert!(text.contains("Background work · 1 running"), "{text}");
    state.tasks["steps"] = serde_json::json!([]);
    state.tasks["jobs"] = serde_json::json!([]);
    let current = "Review the long workspace configuration and compatibility settings";
    state.tasks["currentTask"] = serde_json::json!(current);
    state.status = format!("{current} · Waiting for model");
    let (text, _) = snapshot(&mut state, 48, 24);
    assert!(text.contains("Thinking"), "{text}");
    assert!(!text.contains("Waiting for model"), "{text}");
}

#[test]
fn long_command_appears_once_and_keeps_the_status_band_steady() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.hud.config.layout = crate::hud::Layout::Band;
    state.hud.config.elements = vec![
        "tools".into(),
        "tasks".into(),
        "tokens".into(),
        "session".into(),
    ];
    state.hud.details_open = true;
    state.hud.telemetry.tokens.input = Some(2000);
    state.hud.telemetry.latest.responded_at = Some(chrono::Local::now().timestamp() as f64);
    state.hud.config.max_rows = 2;
    state.phase = Phase::Busy;
    state.active_turn_id = Some("turn".into());
    state.started = Some(Instant::now());
    state.status = "Waiting for model".into();
    state.tasks = serde_json::json!({"waitReason": state.status});
    let (_, waiting) = snapshot(&mut state, 112, 32);
    state.entries.push(Entry::Tool(tool()));
    let command = format!("curl https://example.org/?q={}", "x".repeat(180));
    state.entries.push(Entry::Tool(Tool {
        id: "fetch".into(),
        title: format!("$ {command}"),
        status: "in_progress".into(),
        ..tool()
    }));
    state.status = format!("Running command: {command}");
    state.tasks = serde_json::json!({"waitReason": state.status});
    let (text, active) = snapshot(&mut state, 112, 32);
    assert_eq!(text.matches("curl").count(), 1, "{text}");
    assert!(
        text.contains("Running command") && text.contains("[Esc] Stop"),
        "{text}"
    );
    assert!(text.contains("Tools ◐ 1 · ✓ 1"), "{text}");
    assert!(
        text.contains("last model call") && !text.contains("More details"),
        "{text}"
    );
    assert_eq!(waiting.composer, active.composer);
    assert_eq!(waiting.cursor, active.cursor);
    let [(tokens, "/hud info"), (tools, "/tools"), (_, "/hud info")] = active.hud_rows.as_slice()
    else {
        panic!("unexpected hit areas: {:?}", active.hud_rows);
    };
    assert_eq!(tokens.y, tools.y);
    assert_eq!(tokens.right(), tools.x);
    let summary = text.lines().nth(tools.y as usize).unwrap();
    assert_eq!(
        tools.x as usize,
        width(summary.split_once("Tools").unwrap().0)
    );
}

#[test]
fn recoverable_outcomes_use_distinct_markers_without_a_duplicate_status() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.hud.config.layout = crate::hud::Layout::Band;
    state.hud.config.elements = vec!["tasks".into()];
    state.phase = Phase::Ready;
    state.last_elapsed = Some(3.0);
    state.entries.push(Entry::User("搜索马斯克".into()));
    state.monochrome = false;
    let p = Palette::new(false);
    for (status, reason, marker, color) in [
        ("Request failed", "Response failed", "!", p.red),
        ("Cancelled", "Cancelled", "−", p.muted),
        ("Request stopped", "", "!", p.amber),
    ] {
        state.status = status.into();
        state.tasks = serde_json::json!({"waitReason":reason});
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        let hits = render(&mut terminal, &mut state).unwrap();
        let y = hits.composer.y - 1;
        let buf = terminal.backend().buffer();
        let line: String = (0..80).map(|x| buf[(x, y)].symbol()).collect();
        assert_eq!(line.trim(), format!("{marker} {status} · 3s"));
        assert_eq!(buf[(0, y)].fg, color);
        assert!(hits.hud_rows.is_empty());
    }
    state.monochrome = true;
    state.status = "Request failed".into();
    state.tasks = serde_json::json!({"waitReason":"Response failed"});
    let (text, hits) = snapshot(&mut state, 24, 16);
    assert!(
        text.contains("! Failed") && hits.hud_rows.is_empty(),
        "{text}"
    );
    state.tasks["currentTask"] = serde_json::json!("Check results");
    assert!(snapshot(&mut state, 80, 24).0.contains("Check results"));
}

#[test]
fn expanded_full_hud_keeps_activity_rows_at_a_stable_height() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.hud.config.layout = crate::hud::Layout::Expanded;
    state.hud.config.elements = crate::hud::config::ELEMENTS
        .iter()
        .map(|element| (*element).to_owned())
        .collect();
    state.hud.config.max_rows = 16;

    let (idle, idle_hits) = snapshot(&mut state, 120, 50);
    assert!(idle.contains("Tools"), "{idle}");
    assert!(idle.contains("idle"), "{idle}");
    assert!(idle.contains("Jobs"), "{idle}");

    state.phase = Phase::Busy;
    state.active_turn_id = Some("turn-1".into());
    state.started = Some(Instant::now());
    state.status = "Waiting for model".into();
    state.tasks = serde_json::json!({
        "waitReason": "Waiting for model",
        "jobs": [{"id":"job-1", "title":"Background task", "status":"running"}]
    });
    state.entries.push(Entry::Tool(tool()));
    let (active, active_hits) = snapshot(&mut state, 120, 50);
    assert_eq!(active_hits.hud_rows.len(), idle_hits.hud_rows.len());
    assert!(
        active.contains("Tools") && active.contains("Jobs"),
        "{active}"
    );
    assert!(active.contains("Status shown above"), "{active}");

    state.phase = Phase::Ready;
    state.active_turn_id = None;
    state.started = None;
    state.tasks = serde_json::json!({});
    state.entries.clear();
    let (_, finished_hits) = snapshot(&mut state, 120, 50);
    assert_eq!(finished_hits.hud_rows.len(), idle_hits.hud_rows.len());
}

#[test]
fn ready_divider_fades_once_without_moving_text_or_the_cursor() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.hud.config.layout = crate::hud::Layout::Band;
    state.phase = Phase::Ready;
    state.status = "Ready".into();
    state.last_elapsed = Some(65.7);
    state.entries.push(Entry::TurnComplete { elapsed: 65.7 });
    state.monochrome = false;
    state.reduce_motion = false;
    let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
    let idle = render(&mut terminal, &mut state).unwrap();
    assert!(idle.animation_interval.is_none());
    let row = idle.composer.y - 1;
    let baseline = terminal.backend().buffer().clone();
    let check = &baseline[(0, row)];
    assert_eq!(check.symbol(), "✓");
    assert_eq!(check.fg, Color::Rgb(136, 221, 201));
    let line: String = (0..80).map(|x| baseline[(x, row)].symbol()).collect();
    assert!(!snapshot(&mut state, 80, 24).0.contains("Worked for"));
    assert!(line.starts_with("✓ Ready  ─"));
    assert!(line.ends_with("─  1m 5s"));
    assert!(line.contains("╴✦╶"));
    assert!((0..80).all(|x| baseline[(x, row)].bg == Color::Reset));
    state.turn_completed_at = Some(Instant::now() - Duration::from_millis(240));
    let active = render(&mut terminal, &mut state).unwrap();
    assert!(active.animation_interval.is_some());
    assert_eq!(idle.cursor, active.cursor);
    assert!(Arc::ptr_eq(
        &idle.text_regions[0].document,
        &active.text_regions[0].document
    ));
    let lit = terminal.backend().buffer();
    for x in 0..80 {
        assert_eq!(lit[(x, row)].symbol(), baseline[(x, row)].symbol());
    }
    let star = line.chars().position(|ch| ch == '✦').unwrap() as u16;
    assert_ne!(lit[(star, row)].fg, baseline[(star, row)].fg);
    state.turn_completed_at = Some(Instant::now() - Duration::from_secs(2));
    let done = render(&mut terminal, &mut state).unwrap();
    assert!(done.animation_interval.is_none());
    assert_eq!(terminal.backend().buffer(), &baseline);
    state.turn_completed_at = Some(Instant::now());
    state.reduce_motion = true;
    let still = render(&mut terminal, &mut state).unwrap();
    assert!(still.animation_interval.is_none());
    assert_eq!(terminal.backend().buffer(), &baseline);
    state.reduce_motion = false;
    state.status = "Cancelled".into();
    let (cancelled, hits) = snapshot(&mut state, 80, 24);
    assert!(cancelled.contains("Cancelled"));
    assert!(cancelled.contains("Worked for 1m 5s"));
    assert!(hits.animation_interval.is_none());
}

#[test]
fn narrow_and_monochrome_ready_rows_keep_the_duration_inline() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.hud.config.layout = crate::hud::Layout::Compact;
    state.phase = Phase::Ready;
    state.status = "Ready".into();
    state.last_elapsed = Some(7.3);
    state.entries.push(Entry::TurnComplete { elapsed: 7.3 });
    state.reduce_motion = false;
    state.turn_completed_at = Some(Instant::now());
    for (columns, mono) in [
        (12, false),
        (18, false),
        (27, false),
        (34, true),
        (80, true),
    ] {
        state.monochrome = mono;
        let mut terminal = Terminal::new(TestBackend::new(columns, 24)).unwrap();
        let hits = render(&mut terminal, &mut state).unwrap();
        let y = hits.composer.y - 1;
        let mut line = String::new();
        for x in 0..columns {
            let cell = &terminal.backend().buffer()[(x, y)];
            if mono {
                assert_eq!((cell.fg, cell.bg), (Color::Reset, Color::Reset));
            }
            line.push_str(cell.symbol());
        }
        assert_eq!(line.trim_end(), "✓ Ready · 7s");
        assert!(hits.animation_interval.is_none());
    }
}

#[test]
fn activity_timer_uses_stable_whole_seconds() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.status = "Ready".into();
    state.entries.push(Entry::TurnComplete { elapsed: 12.87 });
    let (text, _) = snapshot(&mut state, 80, 24);
    assert!(text.contains("  Worked for 12s"), "{text}");
    assert!(!text.contains("12.87"), "{text}");
    state.entries = vec![Entry::TurnComplete { elapsed: 65.87 }];
    let (text, _) = snapshot(&mut state, 80, 24);
    assert!(text.contains("  Worked for 1m 5s"), "{text}");
}

#[test]
fn activity_status_keeps_actions_visible_on_narrow_rows() {
    let actions = [("Esc", "Stop", "Esc stop", "Esc")];
    for columns in [22, 34, 40, 62] {
        let line = activity_status_line(
            Rect::new(0, 0, columns, 1),
            "● Thinking",
            "Thinking",
            Some("5s"),
            &actions,
            Style::default(),
            Style::default(),
        );
        let text = line
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();
        assert!(text.contains("Esc"), "{columns} columns: {text}");
        assert!(text.contains("5s"), "{columns} columns: {text}");
        assert_eq!(
            text.starts_with("Thinking"),
            columns < 42,
            "{columns} columns: {text}"
        );
        assert!(
            width(&text) <= columns as usize,
            "{columns} columns: {text}"
        );
    }

    let cancelling = activity_status_line(
        Rect::new(0, 0, 22, 1),
        "● Cancelling…",
        "Stopping",
        Some("5s"),
        &[("Ctrl+C", "twice to exit", "Ctrl+C x2", "Ctrl+C x2")],
        Style::default(),
        Style::default(),
    );
    let text = cancelling
        .spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect::<String>();
    assert!(text.contains("Ctrl+C x2"), "{text}");
    assert!(width(&text) <= 22, "{text}");
}

#[test]
fn saved_drafts_hint_keeps_new_conversations_empty() {
    for (columns, rows) in [(40, 12), (48, 12), (80, 24)] {
        for phase in [Phase::Connecting, Phase::Preparing, Phase::Ready] {
            let mut state = saved_drafts_state();
            state.phase = phase;
            let (text, hits) = snapshot(&mut state, columns, rows);
            assert!(
                text.contains("/drafts recover saved input"),
                "{columns}x{rows} {phase:?}\n{text}"
            );
            assert!(!text.contains("Review 中文 parser"), "{text}");
            assert!(!text.contains("Update DOCS"), "{text}");
            assert!(state.entries.is_empty());
            assert_eq!(state.editor.lines(), &[""]);
            assert!(state.queued.is_empty());
            assert!(state.recovery.is_none());
            assert!(hits.cursor.is_some());
        }
    }
}

#[test]
fn saved_drafts_picker_keeps_previews_and_filtered_selection_visible() {
    for (columns, rows) in [(40, 12), (48, 12), (80, 24)] {
        let mut state = saved_drafts_state();
        state.editor.insert_str("keep this draft");
        state.open(Overlay::Drafts);
        let (text, hits) = snapshot(&mut state, columns, rows);
        for label in [
            "Saved drafts",
            "newest first",
            "Find saved input",
            "Enter restore",
            "Review 中文 parser",
            "New conversation",
            "Update DOCS",
            "Saved conversation",
        ] {
            assert!(text.contains(label), "{columns}x{rows} {label:?}\n{text}");
        }
        assert_eq!(hits.choice_rows.len(), 2, "{text}");
        assert!(hits.query.is_some());
        if columns >= 80 {
            assert!(text.contains("restore for review"), "{text}");
            assert!(text.contains("interrupted input"), "{text}");
        }

        state.selected = 1;
        state.query = "docs".into();
        let (filtered, hits) = snapshot(&mut state, columns, rows);
        assert!(filtered.contains("› 1. Update DOCS"), "{filtered}");
        assert!(!filtered.contains("Review 中文 parser"), "{filtered}");
        assert!(filtered.contains("Enter restore"), "{filtered}");
        assert_eq!(state.selected, 0);
        assert_eq!(state.choices()[0].value, "1");
        assert_eq!(hits.choice_rows.len(), 1, "{filtered}");
        assert_eq!(hits.choice_rows[0].1, 0);
        assert_eq!(state.editor.lines(), &["keep this draft"]);
    }
}

#[test]
fn saved_drafts_picker_distinguishes_empty_list_from_no_matches() {
    for (columns, rows) in [(40, 12), (48, 12), (80, 24)] {
        let mut state = saved_drafts_state();
        state.saved_drafts.clear();
        state.open(Overlay::Drafts);
        let (empty, hits) = snapshot(&mut state, columns, rows);
        assert!(empty.contains("Saved drafts"), "{empty}");
        assert!(empty.contains("No saved drafts to recover."), "{empty}");
        assert!(
            empty
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .contains("saved as you type."),
            "{empty}"
        );
        assert!(empty.contains("Enter restore"), "{empty}");
        assert!(hits.choice_rows.is_empty());

        state.saved_drafts = saved_drafts_state().saved_drafts;
        state.query = "missing".into();
        let (filtered, hits) = snapshot(&mut state, columns, rows);
        assert!(
            filtered.contains("No matches. Try another search."),
            "{filtered}"
        );
        assert!(!filtered.contains("No saved drafts"), "{filtered}");
        assert!(!filtered.contains("Update DOCS"), "{filtered}");
        assert!(hits.choice_rows.is_empty());
        assert_eq!(state.saved_drafts.len(), 2);
    }
}

#[test]
fn attachment_row_keeps_loading_recovery_and_keyboard_hints() {
    let mut state = attachment_state();
    state.recovery = Some("interrupted input".into());
    state.attachment_loading = true;
    let (text, hits) = snapshot(&mut state, 132, 30);
    assert!(text.contains("Reading attachment…"), "{text}");
    assert!(text.contains("/retry"), "{text}");
    assert!(!hits.attachment_remove.is_empty());
    state.attachment_loading = false;
    let (text, _) = snapshot(&mut state, 132, 30);
    assert!(text.contains("Alt+Backspace remove last"), "{text}");
    assert!(text.contains("/retry"), "{text}");
    state.attachments.clear();
    let (text, hits) = snapshot(&mut state, 132, 30);
    assert!(text.contains("Interrupted input saved"), "{text}");
    assert!(hits.attachment_remove.is_empty());
}

#[test]
fn rewind_picker_shows_scope_latest_selection_and_handles_small_terminals() {
    for (columns, rows) in [(24, 6), (48, 12), (80, 24), (120, 36)] {
        let mut state = State::new("workspace".into(), "model".into(), false);
        state.phase = Phase::Ready;
        state.rewind_points = vec![
            crate::state::RewindPoint {
                user_message_index: 0,
                prompt: "First request".into(),
            },
            crate::state::RewindPoint {
                user_message_index: 2,
                prompt: "Latest 中文 request\nsearchable detail".into(),
            },
        ];
        state.open(Overlay::Rewind);
        let (text, hits) = snapshot(&mut state, columns, rows);
        assert!(text.contains("Rewind"), "{columns}x{rows}\n{text}");
        if columns >= 48 {
            assert!(text.contains("Files unchanged"), "{columns}x{rows}\n{text}");
            assert!(
                text.contains("Original conversation kept"),
                "{columns}x{rows}\n{text}"
            );
            assert!(
                text.contains("Latest 中文 request"),
                "{columns}x{rows}\n{text}"
            );
            assert!(!hits.choice_rows.is_empty());
        }
        assert_eq!(state.selected, 0);
        assert_eq!(state.choices()[0].value, "2");
        state.query = "searchable detail".into();
        assert_eq!(state.choices().len(), 1);
        assert_eq!(state.choices()[0].value, "2");
    }
}

#[test]
fn rewind_picker_distinguishes_loading_empty_and_filtered_results() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.open(Overlay::Rewind);
    state.rewind_loading = true;
    assert!(snapshot(&mut state, 100, 30)
        .0
        .contains("Loading rewind points"));
    state.rewind_loading = false;
    let (text, _) = snapshot(&mut state, 100, 30);
    assert!(text.contains("No saved rewind points"));
    assert!(text.contains("Older messages without a checkpoint"));
    state.query = "missing".into();
    assert!(snapshot(&mut state, 100, 30).0.contains("No matches"));
}

#[test]
fn copy_confirmation_is_above_the_composer_and_restores_the_covered_row() {
    for (columns, rows) in [(10, 3), (24, 6), (40, 16), (80, 28)] {
        let expected = fit("copied 5 chars to clipboard", columns as usize);
        for overlay in [
            None,
            Some(Overlay::Help),
            Some(Overlay::Tools),
            Some(Overlay::Context),
            Some(Overlay::Diagnostics),
            Some(Overlay::Attachments),
            Some(Overlay::Approval),
        ] {
            for (monochrome, phase) in [
                (false, Phase::Ready),
                (true, Phase::Ready),
                (false, Phase::Busy),
                (true, Phase::Busy),
            ] {
                let mut state = State::new("workspace".into(), "model".into(), false);
                state.phase = phase;
                state.monochrome = monochrome;
                // Compare the restored row without the busy waveform advancing between frames.
                state.reduce_motion = true;
                state.status = "Ready".into();
                state.editor.insert_str("keep draft");
                state.entries.push(Entry::Tool(tool()));
                state.overlay = overlay;
                let cursor = state.editor.cursor();
                let (before, _) = snapshot(&mut state, columns, rows);
                assert!(!before.contains("copied"));

                state.confirm_copy(5);
                let (text, hits) = snapshot(&mut state, columns, rows);
                let hint_y = hits.composer.y.saturating_sub(1);
                let footer_y = rows - 1;
                assert!(
                    text.lines()
                        .nth(hint_y as usize)
                        .unwrap()
                        .trim_end()
                        .ends_with(&expected),
                    "{columns}x{rows}, {overlay:?}, monochrome: {monochrome}\n{text}"
                );
                assert_eq!(
                    text.lines().nth(footer_y as usize),
                    before.lines().nth(footer_y as usize),
                );
                assert_eq!(state.status, "Ready");
                assert_eq!(state.editor.lines(), &["keep draft"]);
                assert_eq!(state.editor.cursor(), cursor);
                assert_eq!(state.entries.len(), 1);

                state.copy_confirmation = None;
                assert_eq!(snapshot(&mut state, columns, rows).0, before);
            }
        }
    }
}

#[test]
fn double_escape_hint_tracks_composer_without_changing_the_underlying_status() {
    for draft in ["", "draft"] {
        let mut state = State::new("workspace".into(), "model".into(), false);
        state.phase = Phase::Ready;
        state.status = "Ready".into();
        state.editor.insert_str(draft);
        state.confirm_copy(5);
        state.escape_confirmation = Some(Instant::now());
        let (text, _) = snapshot(&mut state, 100, 30);
        let hint = if draft.is_empty() {
            "Press Esc again to rewind conversation"
        } else {
            "Press Esc again to clear draft"
        };
        assert!(text.contains(hint), "{text}");
        assert!(!text.contains("copied"), "{text}");
        assert_eq!(state.status, "Ready");
        state.escape_confirmation = None;
        let (text, _) = snapshot(&mut state, 100, 30);
        assert!(!text.contains(hint));
        assert!(text.contains("copied 5 chars to clipboard"));
    }
}

#[test]
fn exit_confirmation_is_visible_over_panels_without_replacing_task_or_draft() {
    for (columns, rows) in [(24, 6), (48, 12), (80, 24), (120, 36)] {
        for overlay in [None, Some(Overlay::Help), Some(Overlay::Queue)] {
            for phase in [
                Phase::Connecting,
                Phase::Preparing,
                Phase::Ready,
                Phase::Busy,
                Phase::Cancelling,
            ] {
                let mut state = State::new("workspace".into(), "model".into(), false);
                state.phase = phase;
                state.status = "Underlying task status".into();
                state.editor.insert_str("keep draft");
                let cursor = state.editor.cursor();
                state.overlay = overlay;
                state.confirm_copy(5);
                state.exit_confirmation = Some(Instant::now());
                let (text, _) = snapshot(&mut state, columns, rows);
                let expected = if columns == 24 {
                    "Ctrl+C again to exit"
                } else {
                    "Press Ctrl+C again within 2s to exit"
                };
                assert!(
                    text.contains(expected),
                    "{columns}x{rows}, {overlay:?}, {phase:?}\n{text}"
                );
                assert!(!text.contains("copied"), "{text}");
                assert!(!text.to_lowercase().contains("ctrl+c to stop"));
                assert_eq!(state.status, "Underlying task status");
                assert_eq!(state.editor.lines(), &["keep draft"]);
                assert_eq!(state.editor.cursor(), cursor);
                state.exit_confirmation = None;
                let (text, _) = snapshot(&mut state, columns, rows);
                assert!(!text.contains(expected));
                assert!(text.contains("copied"));
            }
        }
    }
}

#[test]
fn task_and_help_hints_use_escape_to_stop_and_double_ctrl_c_to_exit() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.hud.config.layout = crate::hud::Layout::Compact;
    state.phase = Phase::Busy;
    state.active_turn_id = Some("turn-1".into());
    state.status = "Waiting for model".into();
    state.started = Some(Instant::now() - Duration::from_secs(5));
    let (text, _) = snapshot(&mut state, 100, 30);
    assert!(text.contains("[Esc] Stop"));
    assert!(text.contains("● Thinking · 5s"));
    assert!(!text.to_lowercase().contains("ctrl+c to stop"));
    for (columns, expected_action, expected_elapsed) in [
        (24, "Esc", "5s"),
        (36, "Esc stop", "5s"),
        (42, "Esc stop", "5s"),
        (80, "[Esc] Stop", "5s"),
    ] {
        let (text, _) = snapshot(&mut state, columns, 30);
        let activity = text
            .lines()
            .find(|line| line.contains("Thinking"))
            .unwrap_or_default();
        assert!(
            activity.contains(expected_action),
            "{columns} columns:\n{text}"
        );
        assert!(
            activity.contains(expected_elapsed),
            "{columns} columns:\n{text}"
        );
    }
    state.active_turn_id = None;
    state.status = "Applying session settings…".into();
    assert!(!snapshot(&mut state, 100, 30).0.contains("[Esc] Stop"));
    state.open(Overlay::Help);
    let (text, _) = snapshot(&mut state, 120, 50);
    assert!(text.contains("Shift+Tab"));
    assert!(text.contains("Ctrl+C twice"));
    assert!(text.contains("Exit within 2s with no text selected"));
    assert!(text.contains("Stop a task / close an open panel"));
    assert!(text.contains("Recall a waiting message"));
    assert!(!text.contains("clear draft"));
}

#[test]
fn command_surfaces_do_not_offer_removed_monitor_controls() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.open(Overlay::Commands);
    for query in ["dev", "perf"] {
        state.query = query.into();
        let (text, hits) = snapshot(&mut state, 120, 36);
        assert!(hits.choice_rows.is_empty());
        assert!(!text.contains(&format!("/{query}")));
    }
    state.query = "tasks".into();
    assert!(snapshot(&mut state, 120, 36).0.contains("/tasks"));
    state.open(Overlay::Help);
    let (text, _) = snapshot(&mut state, 120, 100);
    assert!(text.contains("/tasks"));
    assert!(text.contains("/permissions"));
    assert!(!text.contains("/dev"));
    assert!(!text.contains("/perf"));
}

#[test]
fn background_preparation_keeps_welcome_and_draft_quiet() {
    for phase in [Phase::Connecting, Phase::Preparing] {
        for (columns, rows) in [(24, 6), (48, 12), (80, 24), (120, 36)] {
            let mut state = State::new("workspace".into(), "model".into(), false);
            state.phase = phase;
            state.status = "INITIALIZATION_SENTINEL".into();
            let (empty, hits) = snapshot(&mut state, columns, rows);
            assert!(!empty.contains("INITIALIZATION_SENTINEL"));
            assert!(!empty.contains("Esc to stop"));
            assert!(hits.cursor.is_some());
            if columns >= 80 {
                assert!(empty.contains(">_ Aster"));
            }
            state.editor.insert_str("draft 中文");
            state.editor.move_cursor(tui_textarea::CursorMove::Back);
            let cursor = state.editor.cursor();
            let (text, hits) = snapshot(&mut state, columns, rows);
            assert!(text.contains("draft 中文"));
            assert!(!text.contains("INITIALIZATION_SENTINEL"));
            assert!(!text.contains("Esc to stop"));
            assert_eq!(state.editor.lines(), &["draft 中文"]);
            assert_eq!(state.editor.cursor(), cursor);
            assert!(hits.cursor.is_some());
        }
    }
}

#[test]
fn background_preparation_only_shows_waiting_messages_and_keeps_pauses_visible() {
    for phase in [Phase::Connecting, Phase::Preparing] {
        for (columns, rows) in [(24, 6), (48, 12), (80, 24), (120, 36)] {
            let mut state = State::new("workspace".into(), "model".into(), false);
            state.phase = phase;
            state.queued.push_back("waiting message".into());
            state.editor.insert_str("another draft");
            let (text, _) = snapshot(&mut state, columns, rows);
            assert!(
                text.contains("Starting") || text.contains("Connecting"),
                "{columns}x{rows}\n{text}"
            );
            if columns >= 70 {
                assert!(text.contains("[Esc] Edit"), "{columns}x{rows}\n{text}");
            } else {
                assert!(text.contains("Esc edit"), "{columns}x{rows}\n{text}");
            }
            assert!(!text.contains("Esc to stop"));
            state.queue_paused = true;
            let (paused, _) = snapshot(&mut state, columns, rows);
            assert!(
                paused.to_lowercase().contains("paused"),
                "{columns}x{rows}\n{paused}"
            );
            assert_eq!(state.editor.lines(), &["another draft"]);
        }
    }
}

#[test]
fn responsive_workspace_preserves_draft_and_editor_cursor() {
    for (columns, rows) in [(48, 12), (80, 24), (120, 36)] {
        let mut state = State::new("E:/工作区/project".into(), "local-model".into(), false);
        state.phase = Phase::Ready;
        state.status = "Ready".into();
        state.editor.insert_str("检查中文路径\nkeep this draft");
        let cursor = state.editor.cursor();
        let (text, hits) = snapshot(&mut state, columns, rows);
        assert!(text.contains("E:/工作区/project"));
        assert!(text.contains("local-model"));
        assert!(text.contains("检查中文路径"));
        assert!(text.contains("keep this draft"));
        assert_eq!(state.editor.cursor(), cursor);
        assert!(hits.composer.height >= 3);
        assert_eq!(hits.sidebar.width, 0);
        state.show_sidebar = true;
        assert_eq!(
            snapshot(&mut state, columns, rows).1.sidebar.width > 0,
            columns >= 104
        );
    }
}

#[test]
fn tool_diff_is_collapsed_then_visible_and_scroll_reaches_all_output() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.entries.push(Entry::Tool(tool()));
    let (collapsed, hits) = snapshot(&mut state, 80, 24);
    assert!(!collapsed.contains("+new_title"));
    assert!(!hits.tool_rows.is_empty());
    if let Entry::Tool(tool) = &mut state.entries[0] {
        tool.expanded = true;
    }
    let (expanded, _) = snapshot(&mut state, 80, 24);
    assert!(expanded.contains("+new_title"));
    for i in 0..80 {
        state
            .entries
            .push(Entry::Assistant(format!("message-{i:03}")));
    }
    let (latest, _) = snapshot(&mut state, 48, 12);
    assert!(latest.contains("message-079"));
    state.scroll = usize::MAX;
    let (oldest, _) = snapshot(&mut state, 48, 12);
    assert!(oldest.contains(">_ Aster"), "{oldest}");
    assert!(state.scroll < usize::MAX);
    state.focus_entry = Some(0);
    let (first_tool, _) = snapshot(&mut state, 48, 12);
    assert!(first_tool.contains("Update welcome screen"), "{first_tool}");
}

#[test]
fn inspectors_show_complete_diff_and_filtered_tool_details() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.entries.push(Entry::Tool(tool()));
    state.open(Overlay::Changes);
    state.conversation_changes = true;
    let (changes, _) = snapshot(&mut state, 80, 24);
    assert!(changes.contains("-old_title"));
    assert!(changes.contains("+new_title"));
    state.open(Overlay::Tools);
    state.query = "welcome".into();
    let (details, _) = snapshot(&mut state, 120, 36);
    assert!(details.contains("Applied patch successfully"));
    assert!(details.contains("+new_title"));
    state.query = "missing".into();
    assert!(snapshot(&mut state, 48, 12).0.contains("No matches"));
}

#[test]
fn git_changes_show_separate_stages_search_and_safe_narrow_layout() {
    use crate::workspace_changes::{ChangeStage, ChangedFile, WorkspaceChanges};
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.editor.insert_str("draft to keep");
    state.workspace_changes = Some(WorkspaceChanges {
        root: "workspace".into(),
        files: vec![
            ChangedFile {
                path: "src/中文.rs".into(),
                original_path: None,
                status: "Modified".into(),
                stage: ChangeStage::Staged,
                patch: "--- a/src/中文.rs\n+++ b/src/中文.rs\n@@ -1 +1 @@\n-old\n+staged".into(),
            },
            ChangedFile {
                path: "src/中文.rs".into(),
                original_path: None,
                status: "Modified".into(),
                stage: ChangeStage::Unstaged,
                patch: "--- a/src/中文.rs\n+++ b/src/中文.rs\n@@ -1 +1 @@\n-staged\n+working"
                    .into(),
            },
            ChangedFile {
                path: "new file.md".into(),
                original_path: None,
                status: "Added".into(),
                stage: ChangeStage::Untracked,
                patch: "@@ -0,0 +1 @@\n+new".into(),
            },
        ],
        notice: Some("Preview is limited".into()),
    });
    state.open(Overlay::Changes);
    let (wide, hits) = snapshot(&mut state, 120, 36);
    assert!(wide.contains("[Git workspace]"));
    assert!(wide.contains("Staged"));
    assert!(wide.contains("Unstaged"));
    assert!(wide.contains("+staged"));
    assert!(wide.contains("Preview is limited"));
    assert!(hits.query.is_some());
    state.query = "untracked".into();
    let (filtered, _) = snapshot(&mut state, 80, 24);
    assert!(filtered.contains("new file.md"));
    assert!(filtered.contains("+new"));
    state.detail_scroll = 100;
    assert!(snapshot(&mut state, 80, 12).0.contains("+new"));
    for (columns, rows) in [(48, 18), (32, 10), (12, 6), (4, 3)] {
        let (_, hits) = snapshot(&mut state, columns, rows);
        assert!(hits
            .choice_rows
            .iter()
            .all(|(rect, _)| rect.right() <= columns && rect.bottom() <= rows));
        if let Some(rect) = hits.query {
            assert!(rect.right() <= columns && rect.bottom() <= rows);
        }
    }
    assert_eq!(state.editor.lines(), &["draft to keep"]);
    state.changes_error = Some("Not inside a Git repository".into());
    state.workspace_changes = None;
    state.query.clear();
    assert!(snapshot(&mut state, 80, 24)
        .0
        .contains("Not inside a Git repository"));
}

#[test]
fn monochrome_renderer_uses_terminal_default_colors() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.monochrome = true;
    state.confirm_copy(5);
    state.entries.push(Entry::Tool(tool()));
    let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
    terminal
        .draw(|frame| {
            draw(frame, &mut state);
        })
        .unwrap();
    assert!(terminal
        .backend()
        .buffer()
        .content
        .iter()
        .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset));
}

#[test]
fn new_output_keeps_scrolled_conversation_at_the_same_rows() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    for i in 0..30 {
        state
            .entries
            .push(Entry::Assistant(format!("message-{i:03}")));
    }
    snapshot(&mut state, 80, 24);
    state.scroll = 25;
    let (before, _) = snapshot(&mut state, 80, 24);
    state
        .entries
        .push(Entry::Assistant("new output arrives".into()));
    let (after, _) = snapshot(&mut state, 80, 24);
    let shown = |text: &str| {
        text.lines()
            .filter(|line| line.contains("message-"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(shown(&before), shown(&after));
}

#[test]
fn search_jump_reaches_the_match_deep_in_a_long_message_and_preserves_draft() {
    use crate::controller::Controller;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.entries.push(Entry::Assistant(format!(
        "{}\n检索目标\n{}",
        "before\n".repeat(150),
        "after\n".repeat(150)
    )));
    state.editor.insert_str("keep my draft 中文");
    let cursor = state.editor.cursor();
    let mut controller = Controller::new(state, None, false);
    controller.key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL));
    controller.paste("  检索目标  ".into());
    let (results, hits) = snapshot(&mut controller.state, 48, 12);
    assert!(results.contains("检索目标"));
    assert!(!hits.choice_rows.is_empty());
    controller.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    let (jumped, _) = snapshot(&mut controller.state, 48, 12);
    assert!(jumped.contains("检索目标"));
    assert!(controller.state.scroll > 0);
    assert_eq!(controller.state.editor.cursor(), cursor);
    assert_eq!(controller.state.editor.lines(), &["keep my draft 中文"]);
    assert!(controller.state.focus_entry.is_none());
}

#[test]
fn search_visible_markdown_phrase_jumps_and_highlights_across_styles() {
    use crate::controller::Controller;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.monochrome = false;
    state.phase = Phase::Ready;
    state.entries.push(Entry::Assistant(format!(
        "{}\nPlease inspect **src/main.rs** before continuing.\n{}",
        "before\n".repeat(100),
        "after\n".repeat(100)
    )));
    state.editor.insert_str("keep this draft 中文");
    let cursor = state.editor.cursor();
    let mut controller = Controller::new(state, None, false);
    controller.key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL));
    controller.paste("inspect src/main.rs".into());
    assert_eq!(controller.state.choices().len(), 1);
    controller.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
    terminal
        .draw(|frame| {
            draw(frame, &mut controller.state);
        })
        .unwrap();
    let highlighted: String = terminal
        .backend()
        .buffer()
        .content
        .iter()
        .filter(|cell| cell.bg == Palette::new(false).amber)
        .map(|cell| cell.symbol())
        .collect();
    assert_eq!(highlighted, "inspect src/main.rs");
    assert!(controller.state.scroll > 0);
    assert_eq!(controller.state.editor.lines(), &["keep this draft 中文"]);
    assert_eq!(controller.state.editor.cursor(), cursor);
}

#[test]
fn sent_images_are_visible_without_expanding_an_empty_message() {
    let image = image_attachment_state().attachments.remove(0);
    for caption in ["", "  \n\t", "看看这张图片"] {
        for count in [1, 2] {
            for columns in [48, 80, 120] {
                let draft = crate::drafts::MessageDraft {
                    text: caption.into(),
                    attachments: vec![image.clone(); count],
                };
                let mut state = State::new("workspace".into(), "model".into(), false);
                state.phase = Phase::Ready;
                state.entries.push(Entry::user(&draft));
                let rows = transcript_rows(&mut state, columns, Palette::new(false));
                let first = rows[0].line.to_string();
                assert!(first.contains("[Image]"), "{caption:?}: {first:?}");
                assert!(first.contains(image.name()), "{first}");
                assert!(first.contains("PNG"), "{first}");
                assert!(!rows.iter().any(|row| row.toggle.is_some()));
                if !caption.trim().is_empty() {
                    assert!(rows
                        .iter()
                        .any(|row| row.line.to_string().contains(caption)));
                }
            }
        }
    }
}

#[test]
fn long_user_messages_fold_by_visual_rows_and_expand_on_search_or_click() {
    use crate::controller::Controller;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.monochrome = false;
    state.entries.push(Entry::User(format!(
        "{}\n隐藏目标\n{}",
        "中文长段落".repeat(40),
        "after\n".repeat(15)
    )));
    let p = Palette::new(false);
    let rows = transcript_rows(&mut state, 40, p);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[2].toggle, Some(0));
    assert_eq!(rows[2].entry, None);
    let (screen, hits) = snapshot(&mut state, 48, 12);
    assert!(!screen.contains("隐藏目标"));
    assert!(!hits.detail_rows.is_empty());
    let mut controller = Controller::new(state, None, false);
    controller.toggle_entry(0);
    assert!(controller.state.expanded_entries.contains(&0));
    let rows = transcript_rows(&mut controller.state, 40, p);
    assert!(rows.len() > 3);
    assert!(rows.iter().any(|row| row
        .line
        .spans
        .iter()
        .any(|s| s.content.contains("隐藏目标"))));
    controller.toggle_entry(0);
    controller.input("/search 隐藏目标".into());
    controller.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(snapshot(&mut controller.state, 48, 12)
        .0
        .contains("隐藏目标"));
    controller.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(snapshot(&mut controller.state, 48, 12)
        .0
        .contains("隐藏目标"));
}

#[test]
fn expanded_tools_preview_head_and_tail_but_search_reveals_the_middle() {
    use crate::controller::Controller;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    let mut item = tool();
    item.expanded = true;
    item.diff.clear();
    item.content = (0..30)
        .map(|i| format!("output-{i:02}"))
        .collect::<Vec<_>>()
        .join("\n");
    state.entries.push(Entry::Tool(item));
    let rows = transcript_rows(&mut state, 80, Palette::new(false));
    let text: String = rows
        .iter()
        .flat_map(|row| &row.line.spans)
        .map(|s| s.content.as_ref())
        .collect();
    assert!(text.contains("output-00") && text.contains("output-29"));
    assert!(!text.contains("output-15"));
    assert!(text.contains("25 more lines"));
    assert_eq!(rows.iter().filter(|row| row.toggle == Some(0)).count(), 1);
    let mut controller = Controller::new(state, None, false);
    controller.input("/search output-15".into());
    controller.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(snapshot(&mut controller.state, 80, 24)
        .0
        .contains("output-15"));
    controller.state.open(Overlay::Tools);
    assert_eq!(
        controller
            .state
            .selected_tool()
            .unwrap()
            .content
            .lines()
            .count(),
        30
    );
    controller.state.overlay = None;
    if let Entry::Tool(item) = &mut controller.state.entries[0] {
        item.diff = "+diff-only-needle".into();
    }
    controller.input("/search diff-only-needle".into());
    controller.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(snapshot(&mut controller.state, 48, 12)
        .0
        .contains("diff-only-needle"));
}

#[test]
fn composer_wraps_long_drafts_without_changing_the_message() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    let text = "输入中文与代码路径 src/main.rs，长消息自动折行。".repeat(3);
    state.editor.insert_str(&text);
    let cursor = state.editor.cursor();
    let (_, hits) = snapshot(&mut state, 48, 20);
    assert!(hits.composer.height > 3);
    assert!(hits.composer.height <= 10);
    assert_eq!(state.editor.lines(), &[text]);
    assert_eq!(state.editor.cursor(), cursor);
    assert!(state.editor.undo());
    assert_eq!(state.editor.lines(), &[""]);
}

#[test]
fn search_expands_and_jumps_into_hidden_tool_output() {
    use crate::controller::Controller;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    let mut tool = tool();
    tool.content = format!(
        "{}\nneedle123\n{}",
        "before\n".repeat(100),
        "after\n".repeat(100)
    );
    state.entries.push(Entry::Tool(tool));
    let mut controller = Controller::new(state, None, false);
    controller.input("/search needle123".into());
    controller.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(matches!(&controller.state.entries[0], Entry::Tool(t) if t.expanded));
    assert!(snapshot(&mut controller.state, 80, 24)
        .0
        .contains("needle123"));
}

#[test]
fn short_codex_layout_keeps_queue_count_and_pause_state_visible() {
    for phase in [Phase::Busy, Phase::Ready] {
        for paused in [false, true] {
            let mut state = State::new("workspace".into(), "model".into(), false);
            state.hud.config.layout = crate::hud::Layout::Codex;
            state.phase = phase;
            if phase == Phase::Busy {
                state.active_turn_id = Some("active".into());
            }
            state.status = "A very long task description that must leave room for the queue".into();
            state.queued.push_back("next task".into());
            state.queue_paused = paused;
            for (columns, rows) in [(32, 8), (48, 10), (80, 10)] {
                let (screen, _) = snapshot(&mut state, columns, rows);
                assert!(
                    screen.contains("1 queued"),
                    "{phase:?}, {columns}x{rows}:\n{screen}"
                );
                assert_eq!(screen.contains("(paused)"), paused, "{screen}");
                if phase == Phase::Busy && columns == 80 {
                    assert!(screen.contains("esc to interrupt"), "{screen}");
                }
            }
        }
    }
}

#[test]
fn queue_remains_visible_on_narrow_screens_and_panel_keeps_multiline_draft() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Busy;
    state.queued.push_back("检查中文路径".into());
    state.queue_paused = true;
    state.editor.insert_str("unsent draft\nsecond line");
    for (columns, rows) in [(48, 12), (80, 24), (120, 36)] {
        state.overlay = None;
        let (screen, hits) = snapshot(&mut state, columns, rows);
        assert!(screen.contains("1 queued"));
        assert!(screen.contains("检查中文路径"));
        assert!(screen.contains("unsent draft"));
        assert!(hits.transcript.bottom() < hits.composer.y);
        state.open(Overlay::Queue);
        let (panel, hits) = snapshot(&mut state, columns, rows);
        assert!(panel.contains("检查中文路径"));
        assert!(panel.contains("paused"));
        assert!(panel.contains("Clear the draft"));
        assert_eq!(hits.choice_rows.len(), 1);
        assert_eq!(state.editor.lines(), &["unsent draft", "second line"]);
    }
}

#[test]
fn command_palette_shows_draft_warning_and_keeps_builtin_commands_available() {
    use crate::controller::Controller;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.editor.insert_str("keep this draft 中文");
    let cursor = state.editor.cursor();
    let mut controller = Controller::new(state, None, false);
    controller.key(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL));
    controller.paste("resume".into());
    controller.key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
    let (screen, _) = snapshot(&mut controller.state, 120, 36);
    assert!(screen.contains("Clear the draft to insert a command with arguments."));
    assert_eq!(controller.state.editor.lines(), &["keep this draft 中文"]);
    assert_eq!(controller.state.editor.cursor(), cursor);
    controller.state.query = "help".into();
    controller.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(controller.state.overlay, Some(Overlay::Help));
    assert_eq!(controller.state.editor.lines(), &["keep this draft 中文"]);
}

#[test]
fn multiline_notices_are_separate_rows_and_scroll_hint_has_no_tool_hit() {
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = Phase::Ready;
    state.notice("Workspace: example\nModel: local", false);
    let text = snapshot(&mut state, 80, 24).0;
    assert!(text
        .lines()
        .any(|s| s.contains("Workspace: example") && !s.contains("Model:")));
    let mut tool = tool();
    tool.expanded = true;
    tool.content = "line\n".repeat(100);
    state.entries.push(Entry::Tool(tool));
    // Show the complete output, so the test requires scrolling regardless
    // of whether the activity row is visible.
    state.expanded_entries.insert(state.entries.len() - 1);
    state.scroll = 10;
    let (text, hits) = snapshot(&mut state, 80, 24);
    assert!(state.scroll > 0);
    assert!(text.contains("rows above latest"));
    assert!(!hits.tool_rows.is_empty());
    assert!(hits
        .tool_rows
        .iter()
        .all(|(rect, _)| rect.y != hits.transcript.bottom() - 1));
}

#[test]
fn search_highlights_all_matches_across_soft_wrapped_rows() {
    let p = Palette::new(false);
    let mut rows = vec![
        Row {
            copy: None,
            line: Line::styled("before 中", p.text()),
            tool: None,
            entry: Some(0),
            gutter: None,
            toggle: None,
        },
        Row {
            copy: None,
            line: Line::styled("文 after 中文", p.text()),
            tool: None,
            entry: Some(0),
            gutter: None,
            toggle: None,
        },
    ];
    highlight_rows(&mut rows, "中文", p);
    let highlighted: String = rows
        .iter()
        .flat_map(|row| &row.line.spans)
        .filter(|span| span.style.bg == Some(p.amber))
        .map(|span| span.content.as_ref())
        .collect();
    assert_eq!(highlighted, "中文中文");
    let preview = search_preview(
        &format!("{}检索目标后文", "前文".repeat(30)),
        "检索目标",
        38,
    );
    assert!(preview.contains("检索目标"));
    assert!(width(&preview) <= 38);
}

#[test]
fn search_highlights_match_fragments_at_viewport_edges() {
    let p = Palette::new(false);
    let rows = || {
        vec![
            Row {
                copy: None,
                line: Line::styled("abc", p.text()),
                tool: None,
                entry: Some(0),
                gutter: None,
                toggle: None,
            },
            Row {
                copy: None,
                line: Line::styled("def", p.text()),
                tool: None,
                entry: Some(0),
                gutter: None,
                toggle: None,
            },
        ]
    };
    for (visible_start, visible_end, expected) in [(0, 1, "abc"), (1, 2, "def")] {
        let mut visible = rows();
        highlight_visible_rows(&mut visible, visible_start, visible_end, "abcdef", p);
        let highlighted: String = visible[visible_start..visible_end]
            .iter()
            .flat_map(|row| &row.line.spans)
            .filter(|span| span.style.bg == Some(p.amber))
            .map(|span| span.content.as_ref())
            .collect();
        assert_eq!(highlighted, expected);
    }
}

#[test]
fn inline_command_footer_matches_the_selected_action() {
    use crate::state::Command;

    for (draft, expected) in [
        ("/mc", "Enter:run"),
        ("/mcp", "Enter:run"),
        ("/rev", "Enter:complete"),
        ("/rep", "Enter:complete"),
    ] {
        let mut state = State::new("workspace".into(), "model".into(), false);
        state.phase = Phase::Ready;
        state.commands_received = true;
        state.commands.extend([
            Command {
                name: "/review".into(),
                is_skill: true,
                ..Command::default()
            },
            Command {
                name: "/report".into(),
                argument_hint: "[format]".into(),
                ..Command::default()
            },
        ]);
        state.editor.insert_str(draft);
        let (text, hits) = snapshot(&mut state, 80, 24);
        assert!(!hits.slash_rows.is_empty(), "{draft}: {text}");
        let footer = text.lines().last().unwrap();
        assert!(footer.contains(expected), "{draft}: {footer}");
    }
}

#[test]
fn inline_command_highlight_does_not_inherit_dimmed_welcome_text() {
    for monochrome in [false, true] {
        for columns in [48, 80, 120] {
            let mut state = State::new("workspace".into(), "model".into(), false);
            state.phase = Phase::Ready;
            state.monochrome = monochrome;
            state.editor.insert_str("/hud");
            let mut terminal = Terminal::new(TestBackend::new(columns, 16)).unwrap();
            let mut hits = HitAreas::default();
            terminal
                .draw(|frame| hits = draw(frame, &mut state))
                .unwrap();
            assert!(!hits.slash_rows.is_empty());
            let buffer = terminal.backend().buffer();
            for (area, _) in hits.slash_rows {
                for x in area.x..area.right() {
                    let modifiers = buffer[(x, area.y)].modifier;
                    assert!(modifiers.contains(Modifier::REVERSED));
                    assert!(
                        !modifiers.contains(Modifier::DIM),
                        "{columns} columns, monochrome={monochrome} at {x},{}",
                        area.y
                    );
                }
            }
        }
    }
}

#[test]
fn slash_commands_use_the_command_color_in_the_composer() {
    for (draft, expected) in [
        ("/help", Color::Rgb(99, 168, 248)),
        ("ordinary message", Color::Rgb(238, 238, 238)),
    ] {
        let mut state = State::new("workspace".into(), "model".into(), false);
        state.phase = Phase::Ready;
        state.monochrome = false;
        state.editor.insert_str(draft);
        let mut terminal = Terminal::new(TestBackend::new(80, 16)).unwrap();
        let hits = render(&mut terminal, &mut state).unwrap();
        assert_eq!(
            terminal.backend().buffer()[(hits.composer_text.x, hits.composer_text.y)].fg,
            expected
        );
    }
}

#[test]
fn inline_commands_keep_the_composer_and_hide_covered_hit_targets() {
    use crate::controller::Controller;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    for (columns, height) in [(32, 12), (48, 12), (80, 24), (120, 36)] {
        let mut state = State::new("workspace".into(), "model".into(), false);
        state.phase = Phase::Ready;
        state.entries.push(Entry::Tool(tool()));
        state.editor.insert_str("/");
        state.slash_selected = state.commands.len() - 1;
        let (_, hits) = snapshot(&mut state, columns, height);
        assert!(!hits.slash_rows.is_empty());
        assert!(hits
            .slash_rows
            .iter()
            .any(|(_, index)| *index == state.slash_selected));
        assert!(hits
            .slash_rows
            .iter()
            .all(|(rect, _)| rect.bottom() < hits.composer.y));
        assert!(hits.tool_rows.iter().all(|(rect, _)| !hits
            .slash_rows
            .iter()
            .any(|(menu, _)| rect.intersects(*menu))));
        assert!(state.overlay.is_none());
        assert_eq!(state.editor.lines(), &["/"]);
        let mut controller = Controller::new(state, None, false);
        controller.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(snapshot(&mut controller.state, columns, height)
            .1
            .slash_rows
            .is_empty());
        assert_eq!(controller.state.editor.lines(), &["/"]);
    }
}

#[test]
fn resizing_keeps_controls_inside_the_terminal_and_search_cursor_visible() {
    for (columns, height) in [(4, 3), (20, 6), (32, 8), (48, 12), (80, 24), (160, 40)] {
        for overlay in [
            None,
            Some(Overlay::Search),
            Some(Overlay::Queue),
            Some(Overlay::Tools),
        ] {
            let mut state = State::new("workspace".into(), "model".into(), false);
            state.phase = Phase::Ready;
            state.editor.insert_str("保留草稿");
            state.entries.push(Entry::Tool(tool()));
            state.overlay = overlay;
            state.query = "中文".repeat(100);
            let mut terminal = Terminal::new(TestBackend::new(columns, height)).unwrap();
            let hits = render(&mut terminal, &mut state).unwrap();
            assert!(hits.composer.right() <= columns && hits.composer.bottom() <= height);
            assert!(hits
                .choice_rows
                .iter()
                .all(|(rect, _)| rect.right() <= columns && rect.bottom() <= height));
            assert_eq!(state.editor.lines(), &["保留草稿"]);
            if columns >= 48 && overlay == Some(Overlay::Search) {
                let cursor = terminal.get_cursor_position().unwrap();
                assert!(cursor.x < columns - 1 && cursor.y < height - 1);
                assert!(cursor.y < hits.composer.y);
            }
            if columns == 48 && overlay.is_none() {
                assert!(hits.transcript.height >= 4);
            }
            if columns == 160 {
                assert_eq!(hits.composer.width, columns);
            }
        }
    }
}
