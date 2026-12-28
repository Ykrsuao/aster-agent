// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aster_tui::{
    controller::Controller,
    hud::{self, Layout},
    state::{Entry, Overlay, Phase, State, Tool},
    ui,
};
use ratatui::{backend::TestBackend, style::Color, Terminal};
use serde_json::json;

fn state() -> State {
    let mut state = State::new("E:/aster-agent".into(), "global:test-model".into(), false);
    state.phase = Phase::Ready;
    state.runtime_supported = true;
    state.runtime = json!({"reasoningLevel":"high", "permissionMode":"manual"});
    state.hud.configure("band").unwrap();
    state.hud.details_open = false;
    state
}

fn measured_state() -> State {
    let mut state = state();
    let now = chrono::Local::now().timestamp() as f64;
    state.hud.ingest(&json!({
        "streamId":"a".repeat(32), "sequence":1, "calls":2, "startedAt":now-60.0,
        "tokens":{"input":12000,"output":2400,"cacheRead":8000,"cacheWrite":0,"reasoning":300},
        "latest":{"respondedAt":now,"speed":48.5},
        "environment":{"skills":["coding"],"availableSkills":3,"mcpServers":["docs"]}
    }));
    state.context_ratio = Some(0.18);
    state.cost = "$0.1234".into();
    state.hud.host.daily_cost = Some(1.5);
    state.hud.host.weekly_cost = Some(4.0);
    state.hud.host.memory = Some((4 << 30, 16 << 30));
    state
}

fn text(state: &State, columns: usize) -> String {
    hud::rows(state, columns, 16)
        .into_iter()
        .map(|row| row.line.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn new_workspaces_and_reset_use_the_complete_band_with_open_details() {
    let mut state = State::new("E:/aster-agent".into(), "test-model".into(), false);
    let defaults = hud::config::load(&[]).unwrap();
    assert_eq!(state.hud.config, defaults);
    assert_eq!(defaults.layout, Layout::Band);
    assert!(state.hud.details_open);
    assert_eq!(defaults.elements, hud::config::ELEMENTS);
    assert_eq!(defaults.context_value, "tokens");
    assert_eq!(defaults.path_levels, 0);
    assert_eq!(defaults.max_rows, 16);
    assert!(defaults.daily_cost && defaults.weekly_cost && defaults.git_details);
    state.hud.configure("details").unwrap();
    state.hud.configure("reset").unwrap();
    assert_eq!(state.hud.config, defaults);
    assert!(state.hud.details_open);
    state.hud.configure("off").unwrap();
    state.hud.configure("on").unwrap();
    assert_eq!(state.hud.config, defaults);
    assert!(state.hud.details_open);
}

#[test]
fn hud_menu_has_controls_without_layout_presets() {
    let mut state = State::new("E:/aster-agent".into(), "test-model".into(), false);
    state.phase = Phase::Ready;
    let mut controller = Controller::new(state, None, false);
    assert!(controller.input("/hud".into()).is_empty());
    assert_eq!(controller.state.overlay, Some(Overlay::Hud));
    let choices = controller.state.choices();
    for preset in ["band", "codex", "compact", "expanded", "full"] {
        assert!(
            !choices.iter().any(|choice| choice.value == preset),
            "{preset}"
        );
    }
    for command in ["details", "info", "off", "reset", "reload", "hide tokens"] {
        assert!(
            choices.iter().any(|choice| choice.value == command),
            "{command}"
        );
    }
    assert!(choices.iter().any(|choice| choice.label == "Hide details"));
    controller.state.hud.configure("details").unwrap();
    assert!(controller
        .state
        .choices()
        .iter()
        .any(|choice| choice.label == "Show details"));
    controller.state.hud.configure("off").unwrap();
    assert!(controller
        .state
        .choices()
        .iter()
        .any(|choice| choice.value == "on"));
}

#[test]
fn band_preset_shows_full_names_after_loading_a_short_name_configuration() {
    let mut state = state();
    state.hud.config.model_format = "short".into();
    state.hud.config.path_levels = 1;
    state.hud.config.context_value = "percent".into();
    state.context_ratio = Some(0.18);
    state.context_snapshot = Some(aster_tui::context::ContextSnapshot::from_usage_update(
        &json!({"used": 18000, "size": 100000}),
    ));
    state.hud.configure("band").unwrap();
    assert_eq!(state.hud.config.model_format, "full");
    assert_eq!(state.hud.config.path_levels, 0);
    assert_eq!(state.hud.config.context_value, "tokens");
    assert!(state.hud.details_open);
    let rendered = text(&state, 160);
    assert!(rendered.contains(&state.model) && rendered.contains(&state.workspace));
    assert!(rendered.contains("18.0k / 100.0k"), "{rendered}");
}

#[test]
fn saved_band_opens_details_on_startup_in_the_actual_screen() {
    let workspace = tempfile::tempdir().unwrap();
    let mut state = measured_state();
    hud::config::save(
        &workspace.path().join(".aster/tui-hud.json"),
        &state.hud.config,
    )
    .unwrap();
    state.hud.attach(workspace.path());
    assert!(state.hud.problem.is_none());
    let mut terminal = Terminal::new(TestBackend::new(120, 44)).unwrap();
    terminal
        .draw(|frame| {
            ui::draw(frame, &mut state);
        })
        .unwrap();
    let screen = terminal
        .backend()
        .buffer()
        .content()
        .chunks(120)
        .map(|row| row.iter().map(|cell| cell.symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    for detail in ["Cache (session)", "Host RAM", "Skills 1/3"] {
        assert!(screen.contains(detail), "{detail}: {screen}");
    }
    assert!(!screen.contains("Details"), "{screen}");
    assert!(!screen.contains("/hud details"), "{screen}");
}

#[test]
fn band_shows_model_default_when_startup_reports_no_explicit_effort() {
    let mut state = state();
    state.runtime = json!({});
    assert!(!text(&state, 120).contains("Reasoning"));

    state.hud.telemetry.environment.effort = "low".into();
    state.runtime = json!({"reasoningLevel": null, "reasoningLevels": ["low", "high", "max"]});
    assert!(text(&state, 120).contains("Reasoning model default"));
    state.runtime["reasoningLevel"] = json!("high");
    assert!(text(&state, 120).contains("Reasoning high"));

    state.hud.configure("hide project").unwrap();
    state.runtime["reasoningLevel"] = serde_json::Value::Null;
    assert!(text(&state, 120).contains("Reasoning model default"));
    state.hud.configure("hide reasoning").unwrap();
    assert!(!text(&state, 120).contains("Reasoning"));
}

#[test]
fn band_keeps_the_permission_mode_when_model_default_needs_another_row() {
    let mut state = state();
    state.runtime["reasoningLevel"] = serde_json::Value::Null;
    for columns in [24, 32] {
        let narrow: Vec<_> = hud::rows(&state, columns, 3)
            .iter()
            .map(|row| row.line.to_string())
            .collect();
        assert!(
            narrow
                .iter()
                .any(|line| line.contains("Permissions: Manual")),
            "{narrow:?}"
        );
        assert!(
            narrow.iter().all(|line| !line.contains("model default")),
            "{narrow:?}"
        );
        assert!(text(&state, columns).contains("Reasoning model default"));
    }
}

#[test]
fn band_groups_real_values_and_expands_complete_details() {
    let mut state = measured_state();
    let collapsed = text(&state, 160);
    for value in [
        "[global:test-model]",
        "Reasoning high",
        "Permissions: Manual",
        "E:/aster-agent",
        "▓▓░░░░░░░░",
        "18% used",
        "$0.1234",
        "48.5 tok/s",
        "Tokens in 12.0k",
        "Cache hit 66.7%",
        "Today $1.5000",
        "week $4.0000",
    ] {
        assert!(collapsed.contains(value), "{value}: {collapsed}");
    }
    assert!(!collapsed.contains("Host RAM"));
    assert!(!collapsed.contains("Details"), "{collapsed}");
    assert!(hud::rows(&state, 160, 16)
        .iter()
        .all(|row| row.command != "/hud details"));
    state.hud.configure("details").unwrap();
    let expanded = text(&state, 160);
    for value in [
        "Tokens in 12.0k",
        "out 2400",
        "hit 66.7%",
        "$1.5000",
        "$4.0000",
    ] {
        assert_eq!(expanded.matches(value).count(), 1, "{value}: {expanded}");
    }
    for value in [
        "reasoning 300",
        "Cache (session) read 8000",
        "write 0",
        "Host RAM 4.0/16.0 GiB",
        "Skills 1/3",
        "Session 1m",
    ] {
        assert!(expanded.contains(value), "{value}: {expanded}");
    }
    assert!(
        !expanded.contains("n/a") && !expanded.contains('—'),
        "{expanded}"
    );
    assert!(!expanded.contains("Details"), "{expanded}");
    assert!(hud::rows(&state, 160, 16)
        .iter()
        .all(|row| row.command != "/hud details"));
    state.hud.configure("details").unwrap();
    assert_eq!(text(&state, 160), collapsed);
}

#[test]
fn band_hides_missing_fields_but_preserves_measured_zeroes() {
    let mut state = state();
    state.cost = "cost n/a".into();
    state.usage = "context n/a".into();
    state.hud.details_open = true;
    let empty = text(&state, 160);
    assert_eq!(empty.lines().count(), 2, "{empty}");
    for missing in [
        "Tokens", "Cache", "Cost", "Skills", "Limits", "Session", "Host RAM", "Details", "n/a", "—",
    ] {
        assert!(!empty.contains(missing), "{missing}: {empty}");
    }
    state.hud.telemetry.tokens.input = Some(0);
    state.hud.telemetry.tokens.cache_write = Some(0);
    state.hud.host.daily_cost = Some(0.0);
    let zeroes = text(&state, 160);
    for value in ["Tokens in 0", "today $0.0000", "write 0"] {
        assert_eq!(zeroes.matches(value).count(), 1, "{value}: {zeroes}");
    }
    assert!(!zeroes.contains("out n/a") && !zeroes.contains("week n/a"));
}

#[test]
fn band_hides_partial_data_placeholders_and_keeps_available_metadata() {
    let mut state = state();
    state.hud.details_open = true;
    state.hud.host.git = Some(aster_tui::workspace_changes::GitSummary {
        branch: "main".into(),
        modified: 1,
        ..Default::default()
    });
    state.hud.host.instruction_files = vec!["AGENTS.md".into()];
    state.hud.telemetry.latest.responded_at = Some(chrono::Local::now().timestamp() as f64);
    let rendered = text(&state, 160);
    for value in ["main", "~1", "1 AGENTS.md", "last reply"] {
        assert!(rendered.contains(value), "{value}: {rendered}");
    }
    assert!(
        !rendered.contains("n/a") && !rendered.contains('—'),
        "{rendered}"
    );
    state.hud.host.git.as_mut().unwrap().line_counts_available = true;
    assert!(text(&state, 160).contains("(+0 -0)"));
}

#[test]
fn long_model_path_and_branch_wrap_without_losing_text_or_colors() {
    let mut state = state();
    state.monochrome = false;
    state.model = "global:research-team/deepseek-v4.1-flash-long-context-preview".into();
    state.workspace = "E:/工作区/agent-platform/projects/aster-agent".into();
    let branch = "codex/preserve-original-hud-and-improve-terminal-layout";
    state.hud.host.git = Some(aster_tui::workspace_changes::GitSummary {
        branch: branch.into(),
        dirty: true,
        ..Default::default()
    });
    for columns in [24, 40, 80, 120] {
        let rows = hud::rows(&state, columns, 16);
        let combined = rows
            .iter()
            .map(|row| row.line.to_string())
            .collect::<String>();
        for value in [&state.model, &state.workspace, branch] {
            assert!(combined.contains(value), "{columns}, {value}: {combined}");
        }
        assert!(rows.iter().all(|row| row.line.width() <= columns));
        assert!(!combined.contains('…'));
        assert!(rows
            .iter()
            .flat_map(|row| &row.line.spans)
            .any(|span| span.style.fg == Some(Color::Rgb(177, 185, 249))));
    }
    state.monochrome = true;
    assert!(hud::rows(&state, 40, 16)
        .iter()
        .flat_map(|row| &row.line.spans)
        .all(|span| span.style.fg.is_none()));
}

#[test]
fn details_toggle_preserves_busy_status_draft_and_saved_configuration() {
    let temp = tempfile::tempdir().unwrap();
    let mut state = measured_state();
    let path = temp.path().join("tui-hud.json");
    hud::config::save(&path, &state.hud.config).unwrap();
    state.hud.config_path = Some(path.clone());
    state.phase = Phase::Busy;
    state.status = "Running checks".into();
    state.editor.insert_str("draft 中文");
    let cursor = state.editor.cursor();
    let config = std::fs::read(&path).unwrap();
    let mut controller = Controller::new(state, None, false);
    assert!(controller.input("/hud details".into()).is_empty());
    assert!(controller.state.hud.details_open);
    assert_eq!(controller.state.status, "Running checks");
    assert_eq!(controller.state.editor.lines(), &["draft 中文"]);
    assert_eq!(controller.state.editor.cursor(), cursor);
    assert_eq!(std::fs::read(&path).unwrap(), config);
    assert!(!path.with_extension("previous.json").exists());
    assert!(controller.input("/hud details".into()).is_empty());
    assert!(!controller.state.hud.details_open);
    assert_eq!(controller.state.hud.config.layout, Layout::Band);
    controller
        .state
        .hud
        .configure("set context_value percent")
        .unwrap();
    assert!(!controller.state.hud.details_open);
}

#[test]
fn band_respects_hidden_elements_and_reports_short_window_overflow() {
    let mut state = measured_state();
    state.hud.configure("hide tokens").unwrap();
    state.hud.configure("hide cache").unwrap();
    state.hud.configure("hide cost").unwrap();
    state.hud.configure("hide reasoning").unwrap();
    let rendered = text(&state, 160);
    for hidden in ["Tokens", "Cache hit", "Today", "Reasoning", "$0.1234"] {
        assert!(!rendered.contains(hidden), "{rendered}");
    }
    state.hud.configure("band").unwrap();
    state.hud.details_open = true;
    let short = hud::rows(&state, 80, 4);
    assert_eq!(short.len(), 4);
    assert_eq!(short.last().unwrap().command, "/hud info");
    state.hud.problem = Some("cannot read settings".into());
    let error = hud::rows(&state, 80, 1);
    assert_eq!(error.len(), 1);
    assert!(error[0].line.to_string().contains("cannot read settings"));
}

#[test]
fn band_controls_and_selection_fit_with_long_drafts_in_short_windows() {
    let mut state = measured_state();
    state.phase = Phase::Busy;
    state.hud.details_open = true;
    state.entries.push(Entry::Tool(Tool {
        id: "running".into(),
        title: "Run checks".into(),
        status: "in_progress".into(),
        content: String::new(),
        diff: String::new(),
        expanded: false,
        started: None,
        elapsed: Some(2.0),
    }));
    state.tasks = json!({"currentTask":"Check layout", "steps":[{"status":"in_progress"}], "jobs":[{"title":"Review", "status":"running"}]});
    state.editor.insert_str("long draft 中文\n".repeat(10));
    let draft = state.editor.lines().to_vec();
    for columns in [24, 48, 120] {
        for height in [6, 12, 24, 40] {
            let mut terminal = Terminal::new(TestBackend::new(columns, height)).unwrap();
            terminal
                .draw(|frame| {
                    let hits = ui::draw(frame, &mut state);
                    assert!(hits.composer.bottom() <= height);
                    assert!(hits.hud_rows.iter().all(
                        |(area, _)| area.y >= hits.composer.bottom() && area.bottom() < height
                    ));
                    let mut ids = std::collections::HashSet::new();
                    assert!(hits.text_regions.iter().all(|region| ids.insert(region.id)));
                })
                .unwrap();
            assert_eq!(state.editor.lines(), draft);
        }
    }
}

#[test]
fn single_row_band_preserves_context_and_cost_while_composing() {
    for columns in [24, 48, 80] {
        for cost in ["$0.1234", "cost ≥$0.1234"] {
            let mut state = state();
            state.context_ratio = Some(0.18);
            state.context_snapshot = Some(aster_tui::context::ContextSnapshot::from_usage_update(
                &json!({"used": 18000, "size": 100000}),
            ));
            state.cost = cost.into();
            state
                .entries
                .push(Entry::Assistant("Previous answer".into()));
            state.editor.insert_str("one\ntwo\nthree\nfour\nfive\nsix");
            let mut terminal = Terminal::new(TestBackend::new(columns, 12)).unwrap();
            terminal
                .draw(|frame| {
                    let hits = ui::draw(frame, &mut state);
                    assert_eq!(hits.hud_rows.len(), 1);
                    let area = hits.hud_rows[0].0;
                    let rendered: String = (area.x..area.right())
                        .map(|x| frame.buffer_mut()[(x, area.y)].symbol().to_owned())
                        .collect();
                    assert!(
                        rendered.contains("ctx") || rendered.contains("context"),
                        "{columns}: {rendered}"
                    );
                    assert!(rendered.contains(cost), "{columns}: {rendered}");
                })
                .unwrap();
        }
    }
}

#[test]
fn band_shows_fresh_cache_expiry_without_read_or_write_counts() {
    let now = chrono::Local::now().timestamp() as f64;
    for external in [false, true] {
        for (observed, expiry, expected) in [
            (Some(now), now + 3600.0, Some("until ")),
            (Some(now), now - 60.0, Some("expired")),
            (Some(now - 3600.0), now + 3600.0, None),
            (None, now + 3600.0, None),
            (Some(now), -1.0, None),
            (Some(now), f64::NAN, None),
        ] {
            let mut state = state();
            state.hud.config.elements = vec!["cache".into()];
            state.hud.details_open = true;
            if external {
                state.hud.config.external_usage_path = "usage.json".into();
                state.hud.host.usage_updated_at = observed;
                state.hud.host.cache_expires_at = Some(expiry);
            } else {
                state.hud.telemetry.latest.responded_at = observed;
                state.hud.telemetry.latest.cache_expires_at = Some(expiry);
            }
            let rendered = text(&state, 120);
            if let Some(expected) = expected {
                assert!(
                    rendered.contains(expected),
                    "external={external}: {rendered:?}"
                );
                assert!(!rendered.contains("n/a"), "{rendered}");
            } else {
                assert!(rendered.is_empty(), "external={external}: {rendered}");
            }
        }
    }
}
