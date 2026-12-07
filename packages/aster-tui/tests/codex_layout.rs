// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Optional Codex presentation and key contracts, referenced against Codex CLI 0.174.0.

use aster_tui::{
    controller::{Action, Controller},
    drafts::{DraftSnapshot, LoadedDraft},
    hud::Layout,
    state::{Entry, Overlay, Phase, State},
    ui,
};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::{
    backend::TestBackend,
    buffer::Buffer,
    style::{Color, Modifier},
    Terminal,
};
use serde_json::json;
use std::time::{Duration, Instant};
use unicode_width::UnicodeWidthStr;

fn state() -> State {
    let mut state = State::new("E:/project".into(), "test-model".into(), false);
    state.app_version = "1.2.3".into();
    state.phase = Phase::Ready;
    state.monochrome = false;
    state.hud.config.layout = Layout::Codex;
    state
}

fn render(state: &mut State, columns: u16) -> (Buffer, ui::HitAreas) {
    let mut terminal = Terminal::new(TestBackend::new(columns, 24)).unwrap();
    let mut hits = ui::HitAreas::default();
    terminal
        .draw(|frame| hits = ui::draw(frame, state))
        .unwrap();
    (terminal.backend().buffer().clone(), hits)
}

fn line(buffer: &Buffer, y: u16) -> String {
    let mut text = String::new();
    let mut x = 0;
    while x < buffer.area.width {
        let symbol = buffer[(x, y)].symbol();
        text.push_str(symbol);
        x += symbol.width().max(1) as u16;
    }
    text
}

#[test]
fn welcome_screen_shows_a_task_hint_and_available_commands() {
    let mut state = state();
    let (buffer, hits) = render(&mut state, 100);
    let text = (0..hits.transcript.bottom())
        .map(|y| line(&buffer, y))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("To get started, describe a task"), "{text}");
    for command in ["/status", "/permissions", "/model", "/sessions", "/help"] {
        assert!(text.contains(command), "missing {command}:\n{text}");
    }
    state.entries.push(Entry::User("first task".into()));
    let (buffer, _) = render(&mut state, 100);
    assert!((0..24).all(|y| !line(&buffer, y).contains("To get started")));
}

#[test]
fn composer_is_shaded_across_the_prompt_text_and_padding() {
    for (monochrome, background, foreground) in [
        (false, Color::Rgb(41, 41, 41), Color::Rgb(238, 238, 238)),
        (true, Color::Reset, Color::Reset),
    ] {
        for draft in ["", "中文 draft\nsecond line"] {
            let mut state = state();
            state.monochrome = monochrome;
            state.editor.insert_str(draft);
            let (buffer, hits) = render(&mut state, 100);
            assert_eq!(hits.composer.height, if draft.is_empty() { 3 } else { 4 });
            assert_eq!(hits.composer_text.y, hits.composer.y + 1);
            assert_eq!(hits.composer_text.bottom(), hits.composer.bottom() - 1);
            assert!(line(&buffer, hits.composer.y).trim().is_empty());
            assert!(line(&buffer, hits.composer.bottom() - 1).trim().is_empty());
            for y in hits.composer.y..hits.composer.bottom() {
                let mut x = hits.composer.x;
                while x < hits.composer.right() {
                    assert_eq!(buffer[(x, y)].bg, background, "{draft:?} at {x},{y}");
                    assert_eq!(buffer[(x, y)].fg, foreground, "{draft:?} at {x},{y}");
                    // Ratatui resets the stored continuation cells covered by wide glyphs.
                    x += buffer[(x, y)].symbol().width().max(1) as u16;
                }
            }
            assert_eq!(buffer[(0, hits.composer.y - 1)].bg, Color::Reset);
            assert_eq!(buffer[(0, hits.composer.bottom())].bg, Color::Reset);
        }
    }
}

#[test]
fn composer_selection_keeps_readable_text_in_color_and_monochrome() {
    for monochrome in [false, true] {
        let mut state = state();
        state.monochrome = monochrome;
        state.editor.insert_str("selected draft");
        state.editor.select_all();
        let (buffer, hits) = render(&mut state, 80);
        let selected = &buffer[(hits.composer_text.x, hits.composer_text.y)];
        assert_eq!(selected.symbol(), "s");
        if monochrome {
            assert_eq!(selected.fg, Color::Reset);
            assert!(selected.modifier.contains(Modifier::REVERSED));
        } else {
            assert_eq!(selected.fg, Color::Rgb(238, 238, 238));
            assert_eq!(selected.bg, Color::Rgb(56, 82, 116));
        }
    }
}

#[test]
fn codex_hud_shows_configuration_errors_and_links_to_details() {
    let mut state = state();
    state.hud.problem = Some("Invalid HUD configuration".into());
    for columns in [24, 80] {
        for budget in [1, 3] {
            let rows = aster_tui::hud::rows(&state, columns, budget);
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].command, "/hud info");
            assert!(rows[0].line.to_string().starts_with("HUD: Invalid"));
            assert!(rows[0].line.width() <= columns);
        }
    }
    let (buffer, hits) = render(&mut state, 80);
    assert!(line(&buffer, hits.hud_rows[0].0.y).contains("Invalid HUD configuration"));
    assert_eq!(hits.hud_rows[0].1, "/hud info");
    state.hud.configure("reset").unwrap();
    let rows = aster_tui::hud::rows(&state, 80, 1);
    assert_eq!(rows[0].command, "/status");
    assert!(rows[0].line.to_string().contains("test-model"));
}

#[test]
fn codex_frame_uses_the_terminal_palette_full_width_prompt_and_compact_status() {
    for columns in [24, 48, 80, 120] {
        let mut state = state();
        state.hud.telemetry.environment.effort = "high".into();
        state.context_ratio = Some(0.28);
        let (buffer, hits) = render(&mut state, columns);
        assert_eq!(state.hud.config.layout, Layout::Codex);
        assert!(line(&buffer, 1).starts_with("  >_ Aster (v1.2.3)"));
        assert!(line(&buffer, 2).starts_with("     E:/project"));
        assert_eq!(hits.composer.width, columns);
        assert_eq!(hits.composer_text.x, 2);
        assert_eq!(buffer[(0, hits.composer_text.y)].symbol(), "›");
        assert_eq!(buffer[(2, hits.composer_text.y)].symbol(), "A");
        assert_eq!(hits.hud_rows.len(), 1);
        let status_y = hits.hud_rows[0].0.y;
        assert!(line(&buffer, status_y).contains("test-model high"));
        assert_eq!(buffer[(2, status_y)].fg, Color::Rgb(246, 226, 183));
        assert!(!buffer[(2, status_y)].modifier.contains(Modifier::DIM));
        assert!(line(&buffer, 23).contains("? for shortcuts"));
        if columns >= 48 {
            assert_eq!(
                line(&buffer, status_y).trim(),
                "test-model high · E:/project"
            );
            assert!(line(&buffer, 23).trim_end().ends_with("72% context left"));
            let directory_x = line(&buffer, status_y).find("E:/project").unwrap() as u16;
            assert_eq!(
                buffer[(directory_x, status_y)].fg,
                Color::Rgb(171, 223, 167)
            );
        }
        for y in 0..buffer.area.height {
            if !(hits.composer.y..hits.composer.bottom()).contains(&y) {
                assert!((0..columns).all(|x| buffer[(x, y)].bg == Color::Reset));
            }
        }
        assert!(hits.welcome_rows.is_empty());
    }
}

#[test]
fn status_colors_follow_hud_overrides_and_monochrome() {
    let mut state = state();
    state
        .hud
        .config
        .colors
        .insert("model".into(), "#123456".into());
    let (buffer, hits) = render(&mut state, 80);
    assert_eq!(buffer[(2, hits.hud_rows[0].0.y)].fg, Color::Rgb(18, 52, 86));
    state.monochrome = true;
    let (buffer, hits) = render(&mut state, 80);
    assert_eq!(buffer[(2, hits.hud_rows[0].0.y)].fg, Color::Reset);
}

#[test]
fn context_footer_does_not_invent_usage_and_clamps_known_values() {
    let mut state = state();
    for ratio in [None, Some(f64::NAN), Some(f64::INFINITY)] {
        state.context_ratio = ratio;
        let (buffer, _) = render(&mut state, 80);
        assert!(!line(&buffer, 23).contains("context left"));
    }
    for (ratio, expected) in [(0.0, "100%"), (0.999, "0%"), (-1.0, "100%"), (2.0, "0%")] {
        state.context_ratio = Some(ratio);
        let (buffer, _) = render(&mut state, 80);
        assert!(line(&buffer, 23).contains(&format!("{expected} context left")));
    }
}

#[test]
fn customizing_hud_elements_selects_the_configurable_layout_and_can_be_undone() {
    let mut state = state();
    state.hud.configure("show cost").unwrap();
    assert_eq!(state.hud.config.layout, Layout::Compact);
    assert!(state.hud.config.elements.iter().any(|key| key == "cost"));
    state.hud.configure("undo").unwrap();
    assert_eq!(state.hud.config.layout, Layout::Codex);
    state.hud.configure("hide project").unwrap();
    assert_eq!(state.hud.config.layout, Layout::Compact);
    assert!(!state.hud.config.elements.iter().any(|key| key == "project"));
}

#[test]
fn setting_hud_elements_renders_the_requested_rows_and_can_be_undone() {
    let mut state = state();
    state
        .hud
        .configure("set custom_text CUSTOM_MARKER")
        .unwrap();
    state.hud.configure(r#"set elements ["custom"]"#).unwrap();
    assert_eq!(state.hud.config.layout, Layout::Compact);
    let rows = aster_tui::hud::rows(&state, 80, 3);
    assert_eq!(rows.len(), 1);
    assert!(rows[0].line.to_string().contains("CUSTOM_MARKER"));
    state.hud.configure("undo").unwrap();
    assert_eq!(state.hud.config.layout, Layout::Codex);
    for layout in [Layout::Expanded, Layout::Hidden] {
        state.hud.config.layout = layout;
        state.hud.configure(r#"set elements ["custom"]"#).unwrap();
        assert_eq!(state.hud.config.layout, layout);
    }
}

#[test]
fn shortcuts_toggle_without_inserting_question_marks_and_typing_returns_to_the_draft() {
    let mut controller = Controller::new(state(), None, false);
    let question = KeyEvent::new(KeyCode::Char('?'), KeyModifiers::NONE);
    assert!(controller.key(question).is_empty());
    assert_eq!(controller.state.overlay, Some(Overlay::Shortcuts));
    assert_eq!(controller.state.editor.lines(), &[""]);
    let (buffer, hits) = render(&mut controller.state, 80);
    let area = hits.overlay_area.unwrap();
    assert!(area.bottom() <= hits.composer.y);
    assert!((area.y..area.bottom()).any(|y| line(&buffer, y).contains("queue a message")));
    controller.key(question);
    assert_eq!(controller.state.overlay, None);
    controller.key(question);
    controller.key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::NONE));
    assert_eq!(controller.state.overlay, None);
    assert_eq!(controller.state.editor.lines(), &["w"]);
    controller.key(question);
    assert_eq!(controller.state.editor.lines(), &["w?"]);
    assert!(controller
        .key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::CONTROL))
        .is_empty());
    assert_eq!(controller.state.editor.lines(), &["w?", ""]);
    assert!(controller.state.queued.is_empty());
}

#[test]
fn pasting_from_shortcuts_closes_the_guide_and_keeps_multiline_text() {
    for clipboard in [false, true] {
        let mut controller = Controller::new(state(), None, false);
        controller.key(KeyEvent::new(KeyCode::Char('?'), KeyModifiers::NONE));
        if clipboard {
            assert!(matches!(
                controller
                    .key(KeyEvent::new(KeyCode::Char('v'), KeyModifiers::CONTROL))
                    .as_slice(),
                [Action::PasteClipboard]
            ));
        }
        controller.paste("  中文\r\nsecond line  \n".into());
        assert_eq!(controller.state.overlay, None);
        assert_eq!(
            controller.state.editor.lines(),
            &["  中文", "second line  ", ""]
        );
        assert!(controller.state.queued.is_empty());
        assert!(controller.state.entries.is_empty());
    }
}

#[test]
fn file_picker_keeps_filenames_visible_and_attaches_the_selected_path() {
    let paths = [
        "packages/aster-tui/src/terminal_input/windows.rs",
        "packages/aster-tui/src/terminal_input/linux.rs",
    ];
    for columns in [48, 80, 120] {
        for selected in 0..paths.len() {
            let mut state = state();
            state.file_candidates = paths.map(str::to_owned).into();
            state.open(Overlay::Files);
            state.selected = selected;
            let (buffer, hits) = render(&mut state, columns);
            for (index, path) in paths.iter().enumerate() {
                let text = hits
                    .choice_rows
                    .iter()
                    .filter(|(_, choice)| *choice == index)
                    .flat_map(|(area, _)| area.y..area.bottom())
                    .map(|y| line(&buffer, y).trim().to_owned())
                    .collect::<String>();
                assert!(text.contains(path), "{columns} columns: {text}");
            }
            let mut controller = Controller::new(state, None, false);
            assert!(matches!(
                controller.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)).as_slice(),
                [Action::AttachFile { path, .. }] if path == paths[selected]
            ));
        }
    }
}

#[test]
fn command_suggestions_use_a_reversed_row_above_the_composer() {
    let mut state = state();
    state.editor.insert_str("/");
    let (buffer, hits) = render(&mut state, 80);
    assert!(!hits.slash_rows.is_empty());
    let (selected, _) = hits.slash_rows[0];
    assert!(selected.bottom() <= hits.composer.y);
    assert_eq!(buffer[(selected.x, selected.y)].symbol(), "›");
    assert!(buffer[(selected.x, selected.y)]
        .modifier
        .contains(Modifier::REVERSED));
    assert_eq!(state.editor.lines(), &["/"]);
}

#[test]
fn saved_input_keeps_the_codex_footer_through_a_conversation() {
    let mut state = state();
    state.saved_drafts.push(LoadedDraft {
        session_id: Some("previous-session".into()),
        revision: 1,
        snapshot: DraftSnapshot {
            composer: "recover me".into(),
            ..Default::default()
        },
        warning: None,
    });
    let (buffer, _) = render(&mut state, 80);
    assert!(line(&buffer, 23).contains("? for shortcuts"));
    assert!(line(&buffer, 23).contains("/drafts recover saved input"));
    state.entries.push(Entry::User("hi".into()));
    for phase in [Phase::Busy, Phase::Ready] {
        state.phase = phase;
        let (buffer, _) = render(&mut state, 80);
        assert!(line(&buffer, 23).contains("? for shortcuts"));
        assert!(!line(&buffer, 23).contains("Enter:send"));
    }
    state.phase = Phase::Busy;
    state.active_turn_id = Some("active".into());
    state.editor.insert_str("next");
    let (buffer, _) = render(&mut state, 80);
    assert!(line(&buffer, 23).contains("tab to queue message"));
    assert_eq!(state.saved_drafts[0].snapshot.composer, "recover me");
}

#[test]
fn completion_time_stays_with_its_answer_when_another_turn_starts() {
    let mut state = state();
    state.session_id = Some("session".into());
    let mut controller = Controller::new(state, None, false);
    for (id, seconds, expected) in [(1, 65, "1m 5s"), (2, 0, "<1s")] {
        let actions = controller.input(format!("question {id}"));
        let Action::Request { pending, .. } = actions.into_iter().next().unwrap() else {
            panic!("expected prompt");
        };
        controller.registered(id, pending);
        controller.state.started = Some(Instant::now() - Duration::from_secs(seconds));
        controller.message(json!({
            "method": "session/update",
            "params": {"sessionId": "session", "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": format!("answer {id}")}
            }}
        }));
        controller.message(json!({"id": id, "result": {"stopReason": "end_turn"}}));
        let (buffer, hits) = render(&mut controller.state, 80);
        let answer_y = (0..24)
            .find(|&y| line(&buffer, y).contains(&format!("answer {id}")))
            .unwrap();
        let elapsed_y = (0..24)
            .find(|&y| line(&buffer, y).contains(&format!("Worked for {expected}")))
            .unwrap();
        assert!(elapsed_y > answer_y && elapsed_y < hits.composer.y - 2);
        assert!(line(&buffer, elapsed_y).starts_with("  Worked for"));
        assert!(buffer[(2, elapsed_y)].modifier.contains(Modifier::DIM));
        assert!(!line(&buffer, elapsed_y).contains('─'));
        assert!(!line(&buffer, hits.composer.y - 1).contains("Worked for"));
    }
    let (buffer, _) = render(&mut controller.state, 80);
    assert!((0..24).any(|y| line(&buffer, y).contains("Worked for 1m 5s")));
}

#[test]
fn running_indicator_keeps_the_interrupt_hint_even_when_the_title_is_long() {
    for columns in [32, 80] {
        let mut state = state();
        state.phase = Phase::Busy;
        state.active_turn_id = Some("active".into());
        state.status = "Working on a very long task description that must fit".into();
        state.started = Some(Instant::now() - Duration::from_secs(12));
        let (buffer, hits) = render(&mut state, columns);
        let status = line(&buffer, hits.composer.y - 1);
        assert!(status.starts_with("• "));
        assert!(status.contains("12s • esc to interrupt"), "{status}");
    }
}

#[test]
fn settings_pickers_use_numbered_reversed_choices_and_plain_titles() {
    for overlay in [Overlay::Models, Overlay::Reasoning, Overlay::Permissions] {
        let mut state = state();
        state.runtime = json!({
            "models": [{"id": "test-model"}, {"id": "other"}],
            "reasoningLevels": ["low", "high"],
            "reasoningLevel": "low", "permissionMode": "manual"
        });
        state.open(overlay);
        let (buffer, hits) = render(&mut state, 80);
        let (selected, _) = hits
            .choice_rows
            .iter()
            .find(|(_, index)| *index == state.selected)
            .unwrap();
        assert!(line(&buffer, selected.y).starts_with("› "));
        assert!(line(&buffer, selected.y).contains(&format!("{}. ", state.selected + 1)));
        assert!(buffer[(0, selected.y)]
            .modifier
            .contains(Modifier::REVERSED));
        assert_eq!(buffer[(0, selected.y)].bg, Color::Reset);
        let panel = hits.overlay_area.unwrap();
        assert!((panel.y..panel.bottom()).all(|y| !line(&buffer, y).contains('─')));
        assert!(!line(&buffer, panel.y).contains("· /"));
    }
}

#[test]
fn cancelled_or_failed_turns_do_not_show_a_successful_completion() {
    for reason in ["cancelled", "max_tokens"] {
        let mut state = state();
        state.session_id = Some("session".into());
        let mut controller = Controller::new(state, None, false);
        let actions = controller.input("question".into());
        let Action::Request { pending, .. } = actions.into_iter().next().unwrap() else {
            panic!("expected prompt");
        };
        controller.registered(1, pending);
        controller.message(json!({"id": 1, "result": {"stopReason": reason}}));
        assert!(!controller
            .state
            .entries
            .iter()
            .any(|entry| matches!(entry, Entry::TurnComplete { .. })));
        let (buffer, _) = render(&mut controller.state, 80);
        assert!((0..24).all(|y| !line(&buffer, y).contains("Worked for")));
    }
}

#[test]
fn numbered_settings_choices_apply_the_displayed_option() {
    for (overlay, digit, field, expected) in [
        (Overlay::Models, '2', "model", "other"),
        (Overlay::Reasoning, '2', "reasoningLevel", "low"),
        (Overlay::Modes, '2', "mode", "plan"),
        (Overlay::Permissions, '3', "permissionMode", "accept_edits"),
        (Overlay::Sandbox, '2', "executionBackend", "sandbox"),
    ] {
        let mut state = state();
        state.session_id = Some("session".into());
        state.runtime_supported = true;
        state.runtime = json!({
            "models": [{"id": "test-model"}, {"id": "other"}],
            "reasoningLevels": ["low", "high"],
            "modes": [{"id": "code"}, {"id": "plan"}],
            "permissionMode": "manual",
            "executionBackends": ["native", "sandbox"]
        });
        state.open(overlay);
        let mut controller = Controller::new(state, None, false);
        let actions = controller.key(KeyEvent::new(KeyCode::Char(digit), KeyModifiers::NONE));
        assert!(
            matches!(actions.as_slice(), [Action::Request { method: "_aster/session/configure", params, .. }] if params[field] == expected),
            "{overlay:?}: {actions:?}"
        );
    }
}
