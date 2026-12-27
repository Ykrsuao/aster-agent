// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::state::Tool;
use ratatui::{backend::TestBackend, Terminal};
use std::time::{Duration, Instant};

#[test]
fn cached_replies_follow_text_width_theme_and_highlight_changes() {
    let p = Palette::new(false);
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.monochrome = false;
    state
        .entries
        .push(Entry::Assistant("Read **original** response.".into()));
    let mut rows = transcript_rows(&mut state, 80, p);
    highlight_rows(&mut rows, "original", p);
    assert!(rows
        .iter()
        .flat_map(|row| &row.line.spans)
        .any(|s| s.style.bg == Some(p.amber)));
    let rows = transcript_rows(&mut state, 80, p);
    assert!(rows
        .iter()
        .flat_map(|row| &row.line.spans)
        .all(|s| s.style.bg != Some(p.amber)));

    state.entries[0] =
        Entry::Assistant("Updated **中文 response** with a different body and length.".into());
    let wide = transcript_rows(&mut state, 80, p);
    let narrow = transcript_rows(&mut state, 16, p);
    let text = |rows: &[Row]| {
        rows.iter()
            .flat_map(|row| &row.line.spans)
            .map(|span| span.content.as_ref())
            .collect::<String>()
    };
    assert_eq!(
        text(&wide),
        "Updated 中文 response with a different body and length."
    );
    assert_eq!(text(&narrow), text(&wide));
    assert!(narrow.len() > wide.len());

    state.monochrome = true;
    let mono = transcript_rows(&mut state, 16, Palette::new(true));
    assert!(mono
        .iter()
        .flat_map(|row| &row.line.spans)
        .all(|span| span.style.fg == Some(Color::Reset) && span.style.bg == Some(Color::Reset)));
    state.entries.clear();
    assert!(transcript_rows(&mut state, 16, Palette::new(true)).is_empty());
    state
        .entries
        .push(Entry::Assistant("Different conversation".into()));
    assert_eq!(
        text(&transcript_rows(&mut state, 16, Palette::new(true))),
        "Different conversation"
    );
}

#[test]
fn user_and_code_backgrounds_fill_rows_without_changing_search_text() {
    let p = Palette::new(false);
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.monochrome = false;
    let user = "保留中文和缩进，跨行查找仍能命中";
    state.entries = vec![
        Entry::User(user.into()),
        Entry::Assistant("```rust\nlet value = 1;\n```".into()),
    ];
    let rows = transcript_rows(&mut state, 20, p);
    let pure: String = rows
        .iter()
        .filter(|row| row.entry == Some(0))
        .flat_map(|row| &row.line.spans)
        .map(|span| span.content.as_ref())
        .collect();
    assert_eq!(pure, user);
    assert!(search_row(&rows, 0, "跨行查找").is_some());
    let code_row = rows
        .iter()
        .position(|row| {
            row.line
                .spans
                .iter()
                .map(|span| span.content.as_ref())
                .collect::<String>()
                .contains("let value")
        })
        .unwrap();
    let mut terminal = Terminal::new(TestBackend::new(20, 12)).unwrap();
    terminal
        .draw(|frame| {
            render_rows(
                frame,
                Rect::new(0, 0, 20, 12),
                &rows,
                0,
                &mut Vec::new(),
                &mut Vec::new(),
            )
        })
        .unwrap();
    let buffer = terminal.backend().buffer();
    assert_eq!(buffer[(19, 0)].bg, Color::Reset);
    assert_eq!(buffer[(19, code_row as u16)].bg, p.panel);
    assert_eq!(buffer[(0, 0)].symbol(), "›");
}

#[test]
fn completed_tools_form_a_compact_group_and_cancelled_tools_do_not_look_active() {
    let p = Palette::new(false);
    let mut state = State::new("workspace".into(), "model".into(), false);
    for (id, status) in [("read", "completed"), ("test", "cancelled")] {
        state.entries.push(Entry::Tool(Tool {
            id: id.into(),
            title: id.into(),
            status: status.into(),
            content: "old output".into(),
            diff: String::new(),
            expanded: false,
            started: Some(Instant::now() - Duration::from_secs(65)),
            elapsed: None,
        }));
    }
    let rows = transcript_rows(&mut state, 80, p);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].gutter.as_ref().unwrap().content, "• ");
    assert_eq!(rows[0].gutter.as_ref().unwrap().style.fg, Some(p.muted));
    let cancelled: String = rows[1]
        .line
        .spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect();
    assert!(cancelled.contains("cancelled"));
    assert!(!cancelled.contains("1m"));
    assert!(!cancelled.contains("◌"));
    let mut terminal = Terminal::new(TestBackend::new(80, 5)).unwrap();
    let mut hits = Vec::new();
    terminal
        .draw(|frame| {
            render_rows(
                frame,
                Rect::new(0, 0, 80, 5),
                &rows,
                0,
                &mut hits,
                &mut Vec::new(),
            )
        })
        .unwrap();
    assert_eq!(
        hits.iter().map(|(_, id)| id.as_str()).collect::<Vec<_>>(),
        ["read", "test"]
    );
}

#[test]
fn literal_box_drawing_text_does_not_become_a_code_panel() {
    for monochrome in [false, true] {
        let mut state = State::new("workspace".into(), "model".into(), false);
        state.monochrome = monochrome;
        state.entries.push(Entry::Assistant(
            "┌─ literal text\nordinary words\n└─".into(),
        ));
        let rows = transcript_rows(&mut state, 80, Palette::new(monochrome));
        let plain: Vec<String> = rows
            .iter()
            .map(|row| {
                row.line
                    .spans
                    .iter()
                    .map(|span| span.content.as_ref())
                    .collect()
            })
            .collect();
        assert_eq!(plain, ["┌─ literal text", "ordinary words", "└─"]);
        assert!(rows.iter().all(|row| row
            .gutter
            .as_ref()
            .is_some_and(|gutter| matches!(gutter.content.as_ref(), "• " | "  "))));
    }
}

#[test]
fn tool_heading_emphasizes_verb_and_expanded_output_stays_on_canvas() {
    let p = Palette::new(false);
    let mut state = State::new("workspace".into(), "model".into(), false);
    state.entries.push(Entry::Tool(Tool {
        id: "read".into(),
        title: "Read src/main.rs".into(),
        status: "completed".into(),
        content: "loaded source".into(),
        diff: "+changed".into(),
        expanded: true,
        started: Some(Instant::now()),
        elapsed: Some(0.3),
    }));
    let rows = transcript_rows(&mut state, 80, p);
    assert_eq!(rows[0].line.spans[0].content, "Read");
    assert!(rows[0].line.spans[0]
        .style
        .add_modifier
        .contains(Modifier::BOLD));
    assert_eq!(rows[0].line.spans[1].content, " src/main.rs");
    assert_eq!(rows[0].line.spans[1].style.fg, Some(p.muted));
    assert_eq!(rows[1].line.style.bg, Some(p.bg));
    assert_eq!(rows[2].line.style.bg, Some(p.bg));
    assert!(rows.iter().all(|row| row.tool.as_deref() == Some("read")));
}

#[test]
fn only_running_terminal_commands_preview_the_last_nonempty_line_when_collapsed() {
    let p = Palette::new(false);
    let mut tool = Tool {
        id: "tool".into(),
        title: "Inspect WebPublisher API.".into(),
        status: "in_progress".into(),
        content: "# Inspect WebPublisher API.\nprint(r.stdout[:1000])".into(),
        diff: String::new(),
        expanded: false,
        started: None,
        elapsed: None,
    };
    assert_eq!(render_tool_rows(&tool, 80, p, 0, false).len(), 1);
    tool.expanded = true;
    let rows = render_tool_rows(&tool, 80, p, 0, false);
    assert_eq!(search_row(&rows, 0, "r.stdout"), Some(2));
    assert_eq!(row_source(&rows[2]).text.as_ref(), "print(r.stdout[:1000])");

    tool.expanded = false;
    tool.title = "$ cargo test".into();
    tool.content = "Compiling\nRunning tests\n  \n".into();
    let rows = render_tool_rows(&tool, 80, p, 0, false);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[1].line.to_string(), "Running tests");
    tool.status = "completed".into();
    assert_eq!(render_tool_rows(&tool, 80, p, 0, false).len(), 1);
}

#[test]
fn terminal_status_does_not_repeat_outcome_already_in_tool_title() {
    for monochrome in [false, true] {
        for expanded in [false, true] {
            for (title, status, expected) in [
                ("Python failed", "failed", "Python failed"),
                (
                    "Failed: Inspect WebPublisher API.",
                    "failed",
                    "Failed: Inspect WebPublisher API.",
                ),
                ("Python interrupted", "failed", "Python interrupted"),
                ("Cancelled", "failed", "Cancelled"),
                ("Cancelled", "cancelled", "Cancelled"),
                ("Canceled", "canceled", "Canceled"),
                ("Unfinished", "failed", "Unfinished"),
                ("Running Python", "in_progress", "Running Python · running"),
                ("$ echo failed", "failed", "$ echo failed · failed"),
                ("$ echo Failed: x", "failed", "$ echo Failed: x · failed"),
                ("Read failed.log", "failed", "Read failed.log · failed"),
                (
                    "$ echo Cancelled",
                    "cancelled",
                    "$ echo Cancelled · cancelled",
                ),
                ("Python failed", "pending", "Python failed · pending"),
            ] {
                let p = Palette::new(monochrome);
                let mut state = State::new("workspace".into(), "model".into(), false);
                state.monochrome = monochrome;
                state.entries.push(Entry::Tool(Tool {
                    id: "tool".into(),
                    title: title.into(),
                    status: status.into(),
                    content: "output".into(),
                    diff: String::new(),
                    expanded,
                    started: None,
                    elapsed: Some(0.01),
                }));
                let rows = transcript_rows(&mut state, 80, p);
                let mut terminal = Terminal::new(TestBackend::new(80, 5)).unwrap();
                terminal
                    .draw(|frame| {
                        render_rows(
                            frame,
                            Rect::new(0, 0, 80, 5),
                            &rows,
                            0,
                            &mut Vec::new(),
                            &mut Vec::new(),
                        )
                    })
                    .unwrap();
                let buffer = terminal.backend().buffer();
                let heading: String = (0..80).map(|x| buffer[(x, 0)].symbol()).collect();
                assert_eq!(heading.trim_end(), format!("• {expected}  0.01s"));
                if status == "failed" {
                    assert_eq!(buffer[(0, 0)].fg, p.red);
                }
            }
        }
    }
}

#[test]
fn oversized_tables_reflow_links_and_chinese_text_across_streaming_and_resize() {
    use crate::controller::Controller;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    let mut state = State::new("workspace".into(), "model".into(), false);
    state.phase = crate::state::Phase::Ready;
    let p = Palette::new(false);
    let url = "https://example.org/search?q=%E9%A9%AC%E6%96%AF%E5%85%8B";
    let source =
        format!("| # | 来源 | 内容 |\n|---|---|---|\n| 1 | [百科]({url}) | 马斯克及其公司 |");
    state.entries.push(Entry::Assistant(source.clone()));
    let rows = transcript_rows(&mut state, 48, p);
    assert!(rows.iter().all(|r| r.line.width() <= 45));
    let text: String = rows.iter().map(|r| r.line.to_string()).collect();
    assert!(text.contains("百科") && text.contains("马斯克及其公司"));
    assert!(text.contains("Show links · Ctrl+O") && !text.contains(url));
    state.entries[0] = Entry::Assistant(format!("{source}\n\nAfter"));
    let committed = transcript_rows(&mut state, 48, p);
    for (before, after) in rows.iter().zip(&committed) {
        assert_eq!(before.line, after.line);
    }
    let mut controller = Controller::new(state, None, false);
    let toggle = KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL);
    controller.key(toggle);
    let opened = transcript_rows(&mut controller.state, 48, p);
    let text: String = opened.iter().map(|r| r.line.to_string()).collect();
    assert!(text.contains(url));
    assert!(search_row(&opened, 0, "%E9%A9%AC%E6%96%AF%E5%85%8B").unwrap() > 0);
    controller.key(toggle);
    assert!(controller.state.expanded_entries.is_empty());
    controller.input("/search %E9%A9%AC".into());
    controller.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(controller.state.expanded_entries.contains(&0));
    let wide = transcript_rows(&mut controller.state, 140, p);
    assert!(wide[0].line.to_string().contains('│'));
    assert!(wide[1].line.to_string().contains('┼'));
    assert_eq!(wide[0].line.width(), wide[2].line.width());
}

#[test]
fn streaming_assistant_reuses_cached_arc_rows_for_committed_lines() {
    let mut state = State::new("C:/workspace".into(), "model".into(), false);
    state.entries.push(Entry::Assistant(
        "First paragraph\n```rust\nfn a() {}\n".into(),
    ));
    let p = Palette::new(false);
    let first = transcript_rows_shared(&mut state, 80, p, false);
    assert!(first.len() >= 2);
    let committed_first = Arc::clone(&first[0]);
    let committed_code = Arc::clone(&first[1]);

    if let Entry::Assistant(text) = &mut state.entries[0] {
        text.push_str("fn b() {}\n```\nTail");
    }
    let second = transcript_rows_shared(&mut state, 80, p, false);
    assert!(second.len() > first.len());
    assert!(Arc::ptr_eq(&committed_first, &second[0]));
    assert!(Arc::ptr_eq(&committed_code, &second[1]));
}
