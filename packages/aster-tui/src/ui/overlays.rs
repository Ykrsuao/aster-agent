// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use ratatui::{
    layout::{Alignment, Position, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Borders, Clear},
    Frame,
};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::state::{clean, Choice, Entry, Overlay, State, Tool};
use crate::terminal_image::PreviewState;
use crate::text_selection::{self, ScrollTarget};

use super::transcript::{
    diff_lines, highlight, render_rows, search_preview, tool_color, tool_icon,
};
use super::{
    append, append_with_gutter, elapsed, fit, inset, line_at, pair, text_region, width, wrap,
    HitAreas, Palette, Row,
};

pub(super) fn sidebar(
    frame: &mut Frame,
    area: Rect,
    state: &State,
    p: Palette,
    hits: &mut HitAreas,
) {
    if area.width == 0 {
        return;
    }
    frame.render_widget(
        Block::default()
            .borders(Borders::LEFT)
            .border_style(p.text().fg(p.faint)),
        area,
    );
    let inner = Rect::new(
        area.x + 2,
        area.y,
        area.width.saturating_sub(3),
        area.height,
    );
    pair(frame, inner, "Conversations", "Ctrl+R", p.bold(), p.muted());
    let session_slots = (inner.height / 3).clamp(2, 8) as usize;
    let mut y = inner.y + 2;
    if state.sessions.is_empty() {
        line_at(
            frame,
            Rect::new(inner.x, y, inner.width, 1),
            Line::styled("No saved conversations", p.muted()),
        );
        y += 1;
    }
    for session in state.sessions.iter().take(session_slots) {
        if y + 1 >= area.bottom() {
            break;
        }
        let current = state.session_id.as_deref() == Some(&session.id);
        let marker = if current { "● " } else { "  " };
        let title = if session.title.is_empty() {
            "Untitled conversation"
        } else {
            &session.title
        };
        let rect = Rect::new(inner.x, y, inner.width, 1);
        line_at(
            frame,
            rect,
            Line::styled(
                fit(&format!("{marker}{title}"), inner.width as usize),
                if current { p.accent() } else { p.text() },
            ),
        );
        hits.session_rows.push((rect, session.id.clone()));
        y += 2;
    }
    y += 1;
    if y + 3 < area.bottom() {
        line_at(
            frame,
            Rect::new(inner.x, y, inner.width, 1),
            Line::styled("Activity", p.bold()),
        );
        y += 2;
        let tools: Vec<&Tool> = state
            .entries
            .iter()
            .rev()
            .filter_map(|e| {
                if let Entry::Tool(t) = e {
                    Some(t)
                } else {
                    None
                }
            })
            .take(5)
            .collect();
        if tools.is_empty() {
            line_at(
                frame,
                Rect::new(inner.x, y, inner.width, 1),
                Line::styled(
                    fit("Tools appear here as you work.", inner.width as usize),
                    p.muted(),
                ),
            );
        }
        for tool in tools {
            if y >= area.bottom().saturating_sub(3) {
                break;
            }
            let rect = Rect::new(inner.x, y, inner.width, 1);
            line_at(
                frame,
                rect,
                Line::styled(
                    fit(
                        &format!("{} {}", tool_icon(tool), tool.title),
                        inner.width as usize,
                    ),
                    p.text().fg(tool_color(tool, p)),
                ),
            );
            hits.tool_rows.push((rect, tool.id.clone()));
            y += 2;
        }
    }
    if inner.height > 5 {
        line_at(
            frame,
            Rect::new(inner.x, area.bottom() - 2, inner.width, 1),
            Line::styled("Alt+B hide sidebar", p.muted()),
        );
    }
}

pub(super) fn approval_overlay(
    frame: &mut Frame,
    state: &mut State,
    p: Palette,
    hits: &mut HitAreas,
) {
    state.approval_page_rows = 1;
    let Some(approval) = state.approvals.front() else {
        return;
    };
    let screen = frame.area();
    let panel_width = screen.width;
    let columns = panel_width.saturating_sub(4) as usize;
    if columns == 0 {
        return;
    }
    let panel = p.text().bg(p.panel);
    let muted = p.muted().bg(p.panel);
    let mut header = Vec::new();
    let title = approval
        .preview
        .as_ref()
        .map(|preview| format!("{}?", preview.summary))
        .unwrap_or_else(|| "Would you like to run the following code?".into());
    append(
        &mut header,
        Line::styled(title, panel.add_modifier(Modifier::BOLD)),
        columns,
        None,
    );
    append(
        &mut header,
        Line::styled(
            if state.sandbox {
                "Python sandbox · shell/file tools on host"
            } else {
                "Native execution · this computer"
            },
            panel.fg(p.amber),
        ),
        columns,
        None,
    );
    append(
        &mut header,
        Line::styled("Allow once approves the entire Python cell.", muted),
        columns,
        None,
    );
    let can_summarize = approval
        .preview
        .as_ref()
        .is_some_and(|preview| preview.complete);
    let show_code = approval.show_code || !can_summarize;
    let mut details = Vec::new();
    if show_code {
        append(
            &mut details,
            Line::styled(
                if can_summarize {
                    "Full Python code"
                } else {
                    "Full code · preview unavailable or incomplete"
                },
                muted,
            ),
            columns,
            None,
        );
        for line in approval.code.lines() {
            append(
                &mut details,
                Line::styled(line.to_owned(), panel),
                columns,
                None,
            );
        }
    } else if let Some(preview) = &approval.preview {
        for detail in &preview.details {
            for line in detail.lines() {
                append(
                    &mut details,
                    Line::styled(line.to_owned(), panel),
                    columns,
                    None,
                );
            }
        }
    }
    state.selected = state.selected.min(approval.options.len().saturating_sub(1));
    let mut options = Vec::new();
    let mut option_ranges = Vec::new();
    for (index, option) in approval.options.iter().enumerate() {
        let selected = index == state.selected;
        let style = if selected {
            panel.add_modifier(Modifier::BOLD | Modifier::REVERSED)
        } else {
            panel
        };
        let start = options.len();
        append(
            &mut options,
            Line::styled(
                format!(
                    "{} {}. {}",
                    if selected { "›" } else { " " },
                    index + 1,
                    option.name
                ),
                style,
            ),
            columns,
            None,
        );
        option_ranges.push((start, options.len(), index));
    }
    let mut footer = Vec::new();
    let toggle = if !can_summarize {
        ""
    } else if show_code {
        " · Tab summary"
    } else {
        " · Tab full code"
    };
    append(
        &mut footer,
        Line::styled(
            format!("Press enter to confirm or esc to cancel{toggle} · PgUp/PgDn scroll"),
            muted,
        ),
        columns,
        None,
    );
    let max_height = screen.height.saturating_sub(if screen.height >= 24 {
        4
    } else if screen.height >= 16 {
        2
    } else {
        0
    });
    let desired = header.len()
        + details.len().min(12)
        + options.len()
        + footer.len()
        + 5
        + usize::from(details.len() > 12);
    let panel_height = desired.min(u16::MAX as usize) as u16;
    let panel_height = panel_height.max(8).min(max_height);
    let detail_rows = details.len().clamp(1, 3);
    let available_rows = panel_height.saturating_sub(2) as usize;
    let compact = header.len() + options.len() + footer.len() + detail_rows > available_rows;
    if compact {
        header.clear();
        append(
            &mut header,
            Line::styled("Entire Python cell", muted),
            columns,
            None,
        );
        if header.len() + options.len() + footer.len() + detail_rows > available_rows {
            footer.clear();
            append(
                &mut footer,
                Line::styled(
                    format!("↑↓/↵{} PgUp/PgDn", if can_summarize { " Tab" } else { "" }),
                    muted,
                ),
                columns,
                None,
            );
        }
    }
    let area = Rect::new(
        screen.x + (screen.width - panel_width) / 2,
        screen.bottom() - panel_height,
        panel_width,
        panel_height,
    );
    hits.overlay_area = Some(area);
    for cell in &mut frame.buffer_mut().content {
        let dimmed = match cell.fg {
            Color::Rgb(r, g, b) => Color::Rgb(r / 2, g / 2, b / 2),
            Color::Reset => Color::Reset,
            _ => p.muted,
        };
        cell.set_style(
            Style::default()
                .fg(dimmed)
                .bg(p.bg)
                .add_modifier(Modifier::DIM)
                .remove_modifier(Modifier::BOLD | Modifier::REVERSED),
        );
    }
    frame.render_widget(Clear, area);
    let block = Block::default().style(panel).title_top(Span::styled(
        if compact {
            if state.sandbox {
                " Python sandbox "
            } else {
                " Native execution "
            }
        } else {
            ""
        },
        panel.fg(p.amber),
    ));
    let content = Rect::new(
        area.x,
        area.y + 1,
        area.width,
        area.height.saturating_sub(2),
    );
    frame.render_widget(block, area);
    if content.height == 0 || content.width == 0 {
        return;
    }
    // Spend scarce rows on the operation being approved, before decorative gaps.
    let fixed_rows = header.len() + options.len() + footer.len();
    let gaps = (content.height as usize)
        .saturating_sub(fixed_rows + detail_rows)
        .min(3);
    let header_gap = u16::from(gaps >= 1);
    let options_gap = u16::from(gaps >= 2);
    let footer_gap = u16::from(gaps >= 3);
    let header_height = header.len().min(content.height.saturating_sub(2) as usize) as u16;
    let footer_height = footer
        .len()
        .min(content.height.saturating_sub(header_height + 2) as usize)
        as u16;
    let footer_area = Rect::new(
        content.x + 2,
        content.bottom() - footer_height,
        content.width.saturating_sub(4),
        footer_height,
    );
    render_rows(
        frame,
        footer_area,
        &footer,
        0,
        &mut Vec::new(),
        &mut Vec::new(),
    );
    hits.text_regions
        .push(text_region(state, 3, footer_area, &footer, 0, 0, None));
    let options_bottom = footer_area.y.saturating_sub(footer_gap).max(content.y);
    let options_height = options.len().min(
        options_bottom.saturating_sub(content.y + header_height + header_gap + options_gap + 1)
            as usize,
    ) as u16;
    let options_area = Rect::new(
        content.x,
        options_bottom - options_height,
        content.width,
        options_height,
    );
    let selected_end = option_ranges
        .get(state.selected)
        .map(|range| range.1)
        .unwrap_or(0);
    let options_start = selected_end.saturating_sub(options_height as usize);
    for &(start, end, index) in &option_ranges {
        let visible_start = start.max(options_start);
        let visible_end = end.min(options_start + options_height as usize);
        if visible_end > visible_start {
            let rect = Rect::new(
                content.x,
                options_area.y + (visible_start - options_start) as u16,
                content.width,
                (visible_end - visible_start) as u16,
            );
            if index == state.selected {
                frame.render_widget(
                    Block::default().style(panel.add_modifier(Modifier::BOLD | Modifier::REVERSED)),
                    rect,
                );
            }
            hits.choice_rows.push((rect, index));
        }
    }
    render_rows(
        frame,
        options_area,
        &options,
        options_start,
        &mut Vec::new(),
        &mut Vec::new(),
    );
    hits.text_regions.push(text_region(
        state,
        4,
        options_area,
        &options,
        options_start,
        0,
        None,
    ));
    render_rows(
        frame,
        Rect::new(
            content.x + 2,
            content.y,
            content.width.saturating_sub(4),
            header_height,
        ),
        &header,
        0,
        &mut Vec::new(),
        &mut Vec::new(),
    );
    hits.text_regions.push(text_region(
        state,
        5,
        Rect::new(
            content.x + 2,
            content.y,
            content.width.saturating_sub(4),
            header_height,
        ),
        &header,
        0,
        0,
        None,
    ));
    let details_y = (content.y + header_height + header_gap).min(options_area.y);
    let details_height = options_area.y.saturating_sub(details_y + options_gap);
    let viewport = render_detail(
        frame,
        state,
        Rect::new(
            content.x + 2,
            details_y,
            content.width.saturating_sub(4),
            details_height,
        ),
        details,
        p,
        hits,
    );
    state.approval_page_rows = viewport.height.max(1);
}

pub(super) fn context_viewport(
    state: &mut State,
    p: Palette,
    columns: u16,
    rows: u16,
) -> crate::context::Viewport {
    let pixels = (!state.monochrome && state.context_view.is_none())
        .then(|| state.terminal_graphics.sixel_cell_pixels())
        .flatten();
    let mut viewport = crate::context::Viewport::new(
        columns,
        rows.saturating_sub(6),
        state.context_snapshot.as_ref(),
        pixels,
    );
    if let (Some(layout), Some(pixels), Some(snapshot)) =
        (viewport.native, pixels, state.context_snapshot.as_ref())
    {
        let background = match p.panel {
            Color::Rgb(r, g, b) => [r, g, b],
            _ => [32; 3],
        };
        let preview = match state.context_grid.get(
            snapshot,
            layout,
            p.text().bg(p.panel),
            p.muted().bg(p.panel),
            background,
        ) {
            Ok(source) => state.terminal_image.get_or_request(
                source,
                layout.columns,
                layout.rows,
                pixels,
                background,
            ),
            Err(error) => Err(error),
        };
        if matches!(preview, Ok(PreviewState::Pending | PreviewState::Ready(_))) {
            return viewport;
        }
    }
    state.terminal_image.hide();
    viewport.native = None;
    viewport
}

pub(super) fn picker_rows(
    state: &State,
    choices: &[Choice],
    columns: usize,
    p: Palette,
) -> Vec<Row> {
    let query = if state.overlay == Some(Overlay::Search) {
        state.query.trim()
    } else {
        ""
    };
    let label_width = choices
        .iter()
        .enumerate()
        .map(|(index, choice)| width(&format!("{}. {}", index + 1, choice.label)))
        .max()
        .unwrap_or(0);
    let inline = columns >= 60 && label_width <= columns.saturating_sub(2) / 2;
    let mut rows = Vec::new();
    for (index, choice) in choices.iter().enumerate() {
        let start = rows.len();
        let selected = index == state.selected;
        let style = if selected {
            p.bold().add_modifier(Modifier::REVERSED)
        } else {
            p.text()
        };
        let detail_style = if selected { style } else { p.muted() };
        let label = format!("{}. {}", index + 1, choice.label);
        let prefix = Span::styled(if selected { "› " } else { "  " }, style);
        let detail_width = columns.saturating_sub(if inline { label_width + 5 } else { 6 });
        let mut detail = Line::styled(
            if !query.is_empty() {
                search_preview(&choice.detail, query, detail_width)
            } else if inline || selected {
                choice.detail.clone()
            } else {
                fit(&choice.detail, detail_width)
            },
            detail_style,
        );
        if !query.is_empty() {
            highlight(&mut detail, query, p);
        }
        if inline && !choice.detail.is_empty() {
            let label = fit(&label, label_width);
            let padding = " ".repeat(label_width.saturating_sub(width(&label)) + 2);
            let details = wrap(detail, detail_width);
            for (offset, detail) in details.into_iter().enumerate() {
                let mut spans = vec![Span::styled(
                    if offset == 0 {
                        format!("{label}{padding}")
                    } else {
                        " ".repeat(label_width + 2)
                    },
                    style,
                )];
                spans.extend(detail.spans);
                append_with_gutter(
                    &mut rows,
                    Line::from(spans).style(style),
                    columns,
                    if offset == 0 {
                        prefix.clone()
                    } else {
                        Span::styled("  ", style)
                    },
                    Span::styled("  ", style),
                    None,
                );
            }
        } else {
            append_with_gutter(
                &mut rows,
                Line::styled(label, style),
                columns,
                prefix,
                Span::styled("  ", style),
                None,
            );
            if !choice.detail.is_empty() {
                append_with_gutter(
                    &mut rows,
                    detail,
                    columns,
                    Span::styled("     ", style),
                    Span::styled("     ", style),
                    None,
                );
            }
        }
        for row in &mut rows[start..] {
            row.entry = Some(index);
        }
    }
    rows
}

pub(super) fn render_picker(
    frame: &mut Frame,
    state: &mut State,
    area: Rect,
    choices: &[Choice],
    p: Palette,
    hits: &mut HitAreas,
) {
    let rows = picker_rows(state, choices, area.width as usize, p);
    let selected_start = rows
        .iter()
        .position(|row| row.entry == Some(state.selected))
        .unwrap_or(0);
    let selected_end = rows
        .iter()
        .rposition(|row| row.entry == Some(state.selected))
        .map_or(0, |i| i + 1);
    let start = selected_end
        .saturating_sub(area.height as usize)
        .min(selected_start);
    for (offset, row) in rows
        .iter()
        .skip(start)
        .take(area.height as usize)
        .enumerate()
    {
        let Some(index) = row.entry else { continue };
        let rect = Rect::new(area.x, area.y + offset as u16, area.width, 1);
        if index == state.selected {
            frame.render_widget(
                Block::default().style(p.bold().add_modifier(Modifier::REVERSED)),
                rect,
            );
        }
        if let Some((last, _)) = hits
            .choice_rows
            .last_mut()
            .filter(|(_, previous)| *previous == index)
        {
            last.height += 1;
        } else {
            hits.choice_rows.push((rect, index));
        }
    }
    render_rows(frame, area, &rows, start, &mut Vec::new(), &mut Vec::new());
    hits.text_regions
        .push(text_region(state, 4, area, &rows, start, 0, None));
}

pub(super) fn overlay(frame: &mut Frame, state: &mut State, p: Palette, hits: &mut HitAreas) {
    let Some(kind) = state.overlay else {
        return;
    };
    if kind == Overlay::Approval {
        approval_overlay(frame, state, p, hits);
        return;
    }
    if kind == Overlay::Shortcuts {
        let shortcuts = [
            ("enter", "send message / steer a running task"),
            ("tab", "queue a message while working"),
            ("ctrl+j", "insert a new line"),
            ("/", "commands"),
            ("@", "mention a file"),
            ("esc", "interrupt / press twice to edit previous"),
            ("ctrl+c", "copy selection / press twice to quit"),
            ("F1", "all keyboard shortcuts"),
        ];
        let height = (shortcuts.len() as u16).min(hits.composer.y);
        let area = Rect::new(
            hits.composer.x,
            hits.composer.y - height,
            hits.composer.width,
            height,
        );
        frame.render_widget(Clear, area);
        frame.render_widget(Block::default().style(p.text()), area);
        for (offset, (key, explanation)) in shortcuts.iter().take(height as usize).enumerate() {
            line_at(
                frame,
                Rect::new(
                    area.x + 2,
                    area.y + offset as u16,
                    area.width.saturating_sub(2),
                    1,
                ),
                Line::from(vec![
                    Span::styled(format!("{key:10}"), p.text()),
                    Span::styled(*explanation, p.muted()),
                ]),
            );
        }
        hits.overlay_area = Some(area);
        return;
    }
    let screen = frame.area();
    let searchable = state.overlay_searchable();
    let compact = matches!(
        kind,
        Overlay::Commands
            | Overlay::Sessions
            | Overlay::Drafts
            | Overlay::Search
            | Overlay::Queue
            | Overlay::Rewind
            | Overlay::Tree
            | Overlay::Files
            | Overlay::Models
            | Overlay::Reasoning
            | Overlay::Modes
            | Overlay::Permissions
            | Overlay::Sandbox
            | Overlay::Hud
    ) || (kind == Overlay::Skills && state.skills.detail.is_none());
    let mut choices = state.choices();
    let current = match kind {
        Overlay::Models => Some(state.model.as_str()),
        Overlay::Reasoning => Some(state.runtime["reasoningSelection"].as_str().unwrap_or("")),
        Overlay::Permissions => Some(state.permission_mode()),
        Overlay::Modes => Some(state.mode.as_str()),
        Overlay::Sandbox => state.runtime["executionBackend"].as_str(),
        _ => None,
    };
    for choice in &mut choices {
        if current == Some(choice.value.as_str()) {
            choice.label.push_str(" (current)");
        }
    }
    if (kind != Overlay::Skills
        || (!state.skills.loading && state.skills.error.is_none() && state.skills.detail.is_none()))
        && (kind != Overlay::Mcp || (!state.mcp.loading && state.mcp.error.is_none()))
    {
        state.selected = state.selected.min(choices.len().saturating_sub(1));
    }
    let selected_image = state
        .selected_attachment()
        .is_some_and(crate::attachments::Attachment::is_image);
    let draft_warning = matches!(kind, Overlay::Queue | Overlay::Commands | Overlay::Rewind)
        && !state.editor.lines().join("\n").is_empty();
    let show_query = searchable
        && (!compact || screen.height >= 10 || !state.query.is_empty())
        && (!compact
            || !state.query.is_empty()
            || matches!(
                kind,
                Overlay::Sessions
                    | Overlay::Drafts
                    | Overlay::Search
                    | Overlay::Queue
                    | Overlay::Rewind
                    | Overlay::Tree
                    | Overlay::Files
                    | Overlay::Commands
                    | Overlay::Skills
                    | Overlay::Hud
            ));
    let horizontal_margin = if compact {
        0
    } else if screen.width >= 80 {
        4
    } else {
        1
    };
    let max_height = screen.height.saturating_sub(if compact {
        0
    } else if screen.height >= 24 {
        4
    } else if screen.height >= 16 {
        2
    } else {
        0
    });
    let panel_width = screen
        .width
        .saturating_sub(horizontal_margin * 2)
        .min(if compact {
            screen.width
        } else if kind == Overlay::Context {
            84
        } else {
            112
        });
    let metadata_rows = if kind == Overlay::Skills {
        1 + u16::from(state.skills.truncated)
    } else if kind == Overlay::Rewind {
        2
    } else if kind == Overlay::Models && !state.model.is_empty() {
        1
    } else if kind == Overlay::Sandbox {
        wrap(
            Line::from(crate::state::PYTHON_SANDBOX_SCOPE),
            panel_width.saturating_sub(4) as usize,
        )
        .len() as u16
    } else {
        u16::from(matches!(
            kind,
            Overlay::Search | Overlay::Queue | Overlay::Tree
        ))
    };
    let context_viewport = if kind == Overlay::Context {
        Some(context_viewport(
            state,
            p,
            panel_width.saturating_sub(4),
            max_height,
        ))
    } else {
        None
    };
    let desired_height = if (kind == Overlay::Skills && state.skills.error.is_some())
        || (kind == Overlay::Context && state.context_view.is_some())
    {
        max_height
    } else if kind == Overlay::Context {
        let mut rows = Vec::new();
        for line in crate::context::lines(
            state.context_snapshot.as_ref(),
            &state.model,
            crate::context::Browser {
                expanded: state.context_expanded,
                selected: state.selected,
            },
            context_viewport.expect("context viewport was prepared"),
            state.monochrome,
            p.text().bg(p.panel),
            p.muted().bg(p.panel),
        )
        .lines
        {
            append(
                &mut rows,
                line,
                panel_width.saturating_sub(4) as usize,
                None,
            );
        }
        rows.len().saturating_add(2).min(u16::MAX as usize) as u16
    } else if compact {
        6 + metadata_rows
            + 2 * u16::from(show_query)
            + u16::from(draft_warning)
            + if kind == Overlay::Tree {
                choices.len().clamp(4, 18) as u16
            } else {
                picker_rows(state, &choices, panel_width as usize, p)
                    .len()
                    .clamp(4, 18) as u16
            }
    } else {
        max_height
    };
    let panel_height = desired_height.max(8).min(max_height);
    let area = Rect::new(
        screen.x + (screen.width - panel_width) / 2,
        if compact {
            screen.bottom() - panel_height
        } else {
            screen.y + (screen.height - panel_height) / 2
        },
        panel_width,
        panel_height,
    );
    hits.overlay_area = Some(area);
    // Keep the conversation visible behind a focused, consistently colored panel.
    for cell in &mut frame.buffer_mut().content {
        let dimmed = match cell.fg {
            Color::Rgb(r, g, b) => Color::Rgb(r / 2, g / 2, b / 2),
            Color::Reset => Color::Reset,
            _ => p.muted,
        };
        cell.set_style(
            Style::default()
                .fg(dimmed)
                .bg(p.bg)
                .add_modifier(Modifier::DIM)
                .remove_modifier(Modifier::BOLD | Modifier::REVERSED),
        );
    }
    frame.render_widget(Clear, area);
    let panel = p.text().bg(p.panel);
    let muted = p.muted().bg(p.panel);
    let title = match kind {
        Overlay::Commands => " Commands ",
        Overlay::Sessions => " Conversations ",
        Overlay::Drafts => " Saved drafts · newest first ",
        Overlay::Tools => " Tool inspector ",
        Overlay::Changes => " Changes ",
        Overlay::Help => " Keyboard shortcuts ",
        Overlay::Shortcuts => unreachable!(),
        Overlay::Diagnostics => " Diagnostics ",
        Overlay::Hud => " HUD settings ",
        Overlay::HudInfo => " HUD metrics and data sources ",
        Overlay::Context => " Context usage ",
        Overlay::Search => " Search conversation ",
        Overlay::Queue => " Message queue ",
        Overlay::Rewind => " Rewind conversation ",
        Overlay::Tree => " Conversation tree ",
        Overlay::Files => " Attach workspace files ",
        Overlay::Attachments => " Attached context ",
        Overlay::Models => " Select Model and Effort ",
        Overlay::Reasoning => " Select Reasoning Effort ",
        Overlay::Modes => " Session mode ",
        Overlay::Permissions => " Permissions · this session ",
        Overlay::Sandbox => " Python sandbox ",
        Overlay::Approval => " Review execution ",
        Overlay::Tasks => " Task progress ",
        Overlay::Skills => " Skills ",
        Overlay::Mcp => " MCP servers · /mcp ",
        Overlay::Rollback => " Choose rollback scope ",
        Overlay::RollbackConfirm => " Review file rollback ",
        Overlay::UndoConfirm => " Undo file rollback ",
    };
    let title = if kind == Overlay::Permissions && panel_width < 32 {
        " Permissions ".to_owned()
    } else if kind == Overlay::Context {
        state.context_view.as_ref().map_or_else(
            || title.to_owned(),
            |view| {
                format!(
                    " {} ",
                    fit(&view.target.label(), panel_width.saturating_sub(4) as usize)
                )
            },
        )
    } else {
        title.to_owned()
    };
    let block = Block::default()
        .style(panel)
        .borders(if compact { Borders::NONE } else { Borders::ALL })
        .border_type(BorderType::Rounded)
        .border_style(muted.fg(p.faint))
        .title(Span::styled(
            if compact {
                String::new()
            } else {
                title.clone()
            },
            panel.add_modifier(Modifier::BOLD),
        ))
        .title_bottom(
            Line::styled(
                if compact {
                    ""
                } else if kind == Overlay::Skills && state.skills.detail.is_some() {
                    " Esc back "
                } else if kind == Overlay::Context
                    && state.context_view.is_some()
                    && panel_width >= 66
                {
                    " Drag select · release to copy · PgUp/PgDn scroll · Esc back "
                } else if kind == Overlay::Context
                    && state.context_view.is_some()
                    && panel_width >= 28
                {
                    " Select to copy · Esc back "
                } else if kind == Overlay::Context && state.context_view.is_some() {
                    " Esc back "
                } else if kind == Overlay::Context && !choices.is_empty() && panel_width >= 56 {
                    " ↑↓ choose · Enter view · Tab details · Esc close "
                } else if kind == Overlay::Context && !choices.is_empty() && panel_width >= 26 {
                    " Enter view · Esc close "
                } else if kind == Overlay::Context && panel_width >= 56 {
                    " Tab details · PgUp/PgDn scroll · Esc close "
                } else if kind == Overlay::Context && panel_width >= 26 {
                    " Tab details · Esc close "
                } else {
                    " Esc close "
                },
                muted,
            )
            .alignment(Alignment::Right),
        );
    let block = if compact {
        Block::default().style(panel)
    } else {
        block
    };
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let mut content = if compact { inner } else { inset(inner, 1, 0) };
    if compact {
        let header = if area.height >= 16 {
            3
        } else if area.height >= 10 {
            2
        } else {
            1
        };
        line_at(
            frame,
            Rect::new(
                content.x + 2,
                content.y + u16::from(header == 3),
                content.width.saturating_sub(4),
                1,
            ),
            Line::styled(title.trim().to_owned(), p.bold()),
        );
        let header = header.min(content.height);
        content.y += header;
        content.height -= header;
        content.height = content.height.saturating_sub(u16::from(area.height >= 10));
    }
    if content.width == 0 || content.height == 0 {
        return;
    }
    if kind == Overlay::Changes {
        let tab = if state.conversation_changes {
            "Git workspace  ·  [Conversation]  ·  Tab switch"
        } else {
            "[Git workspace]  ·  Conversation  ·  Tab switch"
        };
        line_at(
            frame,
            content,
            Line::styled(fit(tab, content.width as usize), panel),
        );
        content.y += 1;
        content.height = content.height.saturating_sub(1);
        if content.height == 0 {
            return;
        }
    }
    if show_query {
        hits.query = Some(Rect::new(content.x, content.y, content.width, 1));
        let query_width = content.width.saturating_sub(4) as usize;
        let mut query = state.query.clone();
        if width(&query) > query_width {
            let mut used = 1;
            query = state
                .query
                .chars()
                .rev()
                .take_while(|c| {
                    used += c.width().unwrap_or(0);
                    used <= query_width
                })
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            query.insert(0, '…');
        }
        let placeholder = match kind {
            Overlay::Search => "Find in messages and tool output…",
            Overlay::Sessions => "Find a conversation…",
            Overlay::Drafts => "Find saved input…",
            Overlay::Queue => "Filter queued messages…",
            Overlay::Rewind => "Find a message to edit…",
            Overlay::Tree if state.tree_search_supported => "Search complete messages…",
            Overlay::Tree => "Search previews only…",
            Overlay::Tools => "Find a tool call…",
            Overlay::Changes => "Filter files or staged / unstaged / untracked…",
            Overlay::Files => "Find a file by path…",
            Overlay::Attachments => "Filter attached files and images…",
            Overlay::Models => "Choose a configured model…",
            Overlay::Reasoning => "Choose a declared reasoning level…",
            Overlay::Sandbox => "Choose Python execution…",
            Overlay::Hud => "Find a HUD setting…",
            Overlay::Tasks => "Find a plan step or background job…",
            Overlay::Skills => "Find a skill by name or description…",
            Overlay::Mcp => "Find an MCP server by name, source or state…",
            _ => "What would you like to do?",
        };
        line_at(
            frame,
            content,
            Line::from(vec![
                Span::styled("› ", p.accent().bg(p.panel)),
                Span::styled(
                    if query.is_empty() {
                        fit(placeholder, query_width)
                    } else {
                        query.clone()
                    },
                    if query.is_empty() { muted } else { panel },
                ),
            ])
            .style(panel),
        );
        if content.width > 2 {
            hits.cursor = Some(Position::new(
                content.x + 2 + width(&query).min(query_width) as u16,
                content.y,
            ));
        }
        if content.height > 1 && !compact {
            line_at(
                frame,
                Rect::new(content.x, content.y + 1, content.width, 1),
                Line::styled("─".repeat(content.width as usize), muted.fg(p.faint)),
            );
        }
        content.y += 2.min(content.height);
        content.height = content.height.saturating_sub(2);
    }
    if content.height == 0 {
        return;
    }
    if kind == Overlay::Context {
        if state.context_view.is_some() {
            render_context_content(frame, state, content, p, hits);
            return;
        }
        let context_viewport = context_viewport.expect("context viewport was prepared");
        let mut rows = Vec::new();
        let context_rows = crate::context::lines(
            state.context_snapshot.as_ref(),
            &state.model,
            crate::context::Browser {
                expanded: state.context_expanded,
                selected: state.selected,
            },
            context_viewport,
            state.monochrome,
            panel,
            muted,
        );
        let mut target_rows = Vec::new();
        for (index, line) in context_rows.lines.into_iter().enumerate() {
            let start = rows.len();
            append(&mut rows, line, content.width as usize, None);
            if let Some((_, target)) = context_rows.targets.iter().find(|(row, _)| *row == index) {
                target_rows.extend((start..rows.len()).map(|row| (row, *target)));
            }
        }
        if state.context_reveal_selection {
            let height = usize::from(content.height)
                .saturating_sub(usize::from(rows.len() > usize::from(content.height)));
            if let Some((row, _)) = target_rows
                .iter()
                .find(|(_, target)| *target == state.selected)
            {
                let start = usize::from(state.detail_scroll);
                if *row < start {
                    state.detail_scroll = (*row).min(u16::MAX as usize) as u16;
                } else if *row >= start + height {
                    state.detail_scroll = row
                        .saturating_sub(height.saturating_sub(1))
                        .min(u16::MAX as usize) as u16;
                }
            }
            state.context_reveal_selection = false;
        }
        let viewport = render_detail(frame, state, content, rows, p, hits);
        let start = usize::from(state.detail_scroll);
        for (row, target) in target_rows {
            if row >= start && row - start < usize::from(viewport.height) {
                hits.choice_rows.push((
                    Rect::new(
                        viewport.x,
                        viewport.y + (row - start) as u16,
                        viewport.width,
                        1,
                    ),
                    target,
                ));
            }
        }
        if let (Some(grid), Some(first_row)) =
            (context_viewport.native, context_viewport.first_grid_row())
        {
            let start = usize::from(state.detail_scroll);
            if first_row >= start
                && first_row - start + usize::from(grid.rows) <= usize::from(viewport.height)
                && grid.columns <= viewport.width
            {
                if let Some(image) = state.terminal_image.ready() {
                    let area = Rect::new(
                        viewport.x,
                        viewport.y + (first_row - start) as u16,
                        grid.columns,
                        grid.rows,
                    );
                    image.render(area, frame.buffer_mut());
                    hits.context_grid = Some(area);
                }
            }
        }
        return;
    }
    let footer = Rect::new(
        content.x + if compact { 2 } else { 0 },
        content.bottom().saturating_sub(1),
        content.width.saturating_sub(if compact { 4 } else { 0 }),
        1,
    );
    let footer_text = match kind {
        Overlay::Queue => "Enter edit · Del remove · Ctrl+S continue",
        Overlay::Search => "↑↓ choose · Enter jump",
        Overlay::Commands => "↑↓ choose · Enter run",
        Overlay::Sessions => "↑↓ choose · Enter resume",
        Overlay::Drafts => "↑↓ choose · Enter restore for review",
        Overlay::Rewind => "↑↓ choose · Enter: edit from here",
        Overlay::Tree => {
            let selected = choices
                .get(state.selected)
                .and_then(|choice| state.session_tree.node(&choice.value));
            if state.tree_search_pending() {
                "Searching messages…"
            } else if state.tree_search_error.is_some() {
                "Edit query to search again"
            } else if selected.is_none() {
                "No message selected"
            } else if selected.is_some_and(|node| !node.navigable) {
                "History only · no restore point"
            } else if selected.is_some_and(|node| node.role == crate::session_tree::TreeRole::User)
            {
                if content.width < 30 {
                    "↑↓ · Enter edit"
                } else {
                    "↑↓ choose · Enter edit from here"
                }
            } else if content.width < 30 {
                "↑↓ · Enter resume"
            } else {
                "↑↓ choose · Enter continue here"
            }
        }
        Overlay::Files => "↑↓ choose · Enter attach snapshot",
        Overlay::Attachments if selected_image && content.width < 30 => {
            "Enter original · Del remove"
        }
        Overlay::Attachments if selected_image => "Enter open original · Del remove · ↑↓ choose",
        Overlay::Attachments => "↑↓ choose · Del remove attachment",
        Overlay::Models if !state.model.is_empty() && content.width < 30 => "↑↓ · ←→ · Enter",
        Overlay::Models if !state.model.is_empty() && content.width < 38 => {
            "↑↓ model · ←→ effort · Enter"
        }
        Overlay::Models if !state.model.is_empty() => "↑↓ model · ←→ effort · Enter apply",
        Overlay::Models => "↑↓ choose · Enter switch · Esc close",
        Overlay::Reasoning if content.width < 30 => "↑↓ · enter · esc",
        Overlay::Reasoning => "Press enter to confirm or esc to cancel",
        Overlay::Modes | Overlay::Permissions | Overlay::Sandbox if content.width < 38 => {
            "↑↓ · Enter apply"
        }
        Overlay::Modes | Overlay::Permissions | Overlay::Sandbox => {
            "↑↓ choose · Enter apply to this session"
        }
        Overlay::Approval => "↑↓ choose · Enter confirm · Esc reject · PgDn code",
        Overlay::Tasks => "↑↓ select · Ctrl+X stop job · Ctrl+R refresh",
        Overlay::Skills if state.skills.detail.is_some() => "PgUp/PgDn scroll · Esc back",
        Overlay::Skills if content.width < 52 => "↑↓ · Enter view · Ctrl+R refresh",
        Overlay::Skills => "↑↓ choose · Enter view details · Ctrl+R refresh",
        Overlay::Mcp if content.width < 48 => "Ctrl+K retry · Ctrl+R refresh",
        Overlay::Mcp => "↑↓ choose · Ctrl+K retry · Ctrl+R refresh · PgDn scroll",
        Overlay::Hud => "↑↓ choose · Enter apply · Esc close",
        Overlay::Rollback => "↑↓ scope · Enter preview · Esc cancel",
        Overlay::RollbackConfirm | Overlay::UndoConfirm => {
            "↑↓ choose · Enter confirm · PgDn preview · Esc cancel"
        }
        Overlay::Tools => "↑↓ choose · PgUp/PgDn scroll",
        Overlay::Changes if !state.conversation_changes => {
            "↑↓ file · Ctrl+U rollback · Ctrl+R refresh · PgDn scroll"
        }
        _ => "PgUp/PgDn scroll",
    };
    let count = if searchable
        && !compact
        && !choices.is_empty()
        && (kind != Overlay::Models || content.width >= 38)
        && (kind != Overlay::Skills || content.width >= 64)
        && (kind != Overlay::Mcp || content.width >= 72)
        && (!matches!(
            kind,
            Overlay::Modes | Overlay::Permissions | Overlay::Sandbox
        ) || content.width >= 30)
        && (!matches!(kind, Overlay::Queue | Overlay::Rewind | Overlay::Tree)
            || content.width >= 64)
    {
        format!("{} / {}", state.selected + 1, choices.len())
    } else {
        String::new()
    };
    pair(frame, footer, footer_text, &count, muted, muted);
    if selected_image {
        let action_width = if content.width < 30 {
            width("Enter original")
        } else {
            width("Enter open original")
        };
        hits.attachment_original.push(Rect::new(
            footer.x,
            footer.y,
            (action_width as u16).min(footer.width),
            1,
        ));
    }
    content.height = content
        .height
        .saturating_sub(if compact && area.height >= 10 { 2 } else { 1 });
    if content.height == 0 {
        return;
    }
    if kind == Overlay::Mcp
        && (state.mcp.loading || state.mcp.error.is_some() || choices.is_empty())
    {
        let text = if let Some(error) = state.mcp.error.as_deref() {
            format!(
                "{}\nCtrl+R refreshes status; Esc closes this panel.",
                clean(error)
            )
        } else if state.mcp.loading {
            "Loading MCP status…".to_owned()
        } else if !state.mcp.servers.is_empty() {
            "No MCP servers match this search. Clear or change the search.".to_owned()
        } else {
            let user = crate::hud::config::user_directory()
                .map(|path| clean(&path.join(".mcp.json").to_string_lossy()))
                .unwrap_or_else(|| "~/.config/aster/.mcp.json".into());
            let project = clean(
                &std::path::Path::new(&state.workspace)
                    .join(".mcp.json")
                    .to_string_lossy(),
            );
            format!(
                "No MCP servers configured for this session.\n\nUser: {user}\nProject: {project}\n\nAdd entries under mcpServers, then start a new session. Project configuration requires workspace trust."
            )
        };
        let mut rows = Vec::new();
        for warning in &state.mcp.warnings {
            append(
                &mut rows,
                Line::styled(format!("Warning: {}", clean(warning)), panel.fg(p.amber)),
                content.width as usize,
                None,
            );
        }
        for line in text.lines() {
            append(
                &mut rows,
                Line::styled(line.to_owned(), panel),
                content.width as usize,
                None,
            );
        }
        render_detail(frame, state, content, rows, p, hits);
        return;
    }
    if kind == Overlay::Skills {
        if let Some(skill) = state.skills.detail.as_ref() {
            let mut rows = Vec::new();
            append(
                &mut rows,
                Line::styled(
                    clean(skill["name"].as_str().unwrap_or("Skill details")),
                    panel.add_modifier(Modifier::BOLD),
                ),
                content.width as usize,
                None,
            );
            if !state.skills.loading && state.skills.error.is_none() {
                let status = format!(
                    "{} · {} · {} · Read-only",
                    if skill["active"] == true {
                        "Active"
                    } else {
                        "Inactive"
                    },
                    if skill["loaded"] == true {
                        "Loaded"
                    } else {
                        "Not loaded"
                    },
                    clean(skill["kind"].as_str().unwrap_or("skill"))
                );
                append(
                    &mut rows,
                    Line::styled(status, muted),
                    content.width as usize,
                    None,
                );
            }
            append(&mut rows, Line::from(""), content.width as usize, None);
            let text = if let Some(error) = state.skills.error.as_deref() {
                format!("{}\nCtrl+R retries; Esc returns to the list.", clean(error))
            } else if state.skills.loading {
                "Loading skill details…".to_owned()
            } else {
                let text = skill["text"].as_str().unwrap_or("");
                if text.trim().is_empty() {
                    "No documentation is available for this skill.".to_owned()
                } else {
                    clean(text)
                }
            };
            for line in text.lines() {
                append(
                    &mut rows,
                    Line::styled(line.to_owned(), panel),
                    content.width as usize,
                    None,
                );
            }
            if skill["truncated"] == true {
                append(
                    &mut rows,
                    Line::styled("Documentation truncated at the display limit.", muted),
                    content.width as usize,
                    None,
                );
            }
            render_detail(frame, state, content, rows, p, hits);
            return;
        }
        let active = state
            .skills
            .items
            .iter()
            .filter(|skill| skill["active"] == true)
            .count();
        line_at(
            frame,
            content,
            Line::styled(
                fit(
                    &format!("{active} active · {} total · Read-only", state.skills.total),
                    content.width as usize,
                ),
                muted,
            ),
        );
        content.y += 1;
        content.height = content.height.saturating_sub(1);
        if state.skills.truncated && content.height > 0 {
            line_at(
                frame,
                content,
                Line::styled(
                    fit(
                        "List limited; some skills are not shown.",
                        content.width as usize,
                    ),
                    panel.fg(p.amber),
                ),
            );
            content.y += 1;
            content.height -= 1;
        }
        if state.skills.loading || state.skills.error.is_some() {
            let text = if let Some(error) = state.skills.error.as_deref() {
                format!("{}\nCtrl+R retries; Esc closes the browser.", clean(error))
            } else {
                "Loading skills…".to_owned()
            };
            let mut rows = Vec::new();
            for line in text.lines() {
                append(
                    &mut rows,
                    Line::styled(line.to_owned(), muted),
                    content.width as usize,
                    None,
                );
            }
            render_detail(frame, state, content, rows, p, hits);
            return;
        }
        if content.height == 0 {
            return;
        }
    }
    if kind == Overlay::Sandbox {
        let lines = wrap(
            Line::styled(crate::state::PYTHON_SANDBOX_SCOPE, muted),
            content.width as usize,
        );
        let available = content.height.saturating_sub(2) as usize;
        for line in lines.into_iter().take(available) {
            line_at(frame, content, line);
            content.y += 1;
            content.height -= 1;
        }
    }
    if kind == Overlay::Models && !state.model.is_empty() && content.height >= 4 {
        if let Some(model) = choices.get(state.selected) {
            let (levels, selected) = state.model_effort_choices(&model.value);
            if let Some(level) = levels.get(selected) {
                let label = if levels.len() == 1 && level.detail.contains("unknown") {
                    "Levels unknown".to_owned()
                } else if levels.len() == 1 && level.detail.contains("does not support") {
                    "Effort unsupported".to_owned()
                } else {
                    format!("Effort: {}", level.label.replace("Model default", "auto"))
                };
                let area = Rect::new(
                    content.x + 2,
                    content.bottom() - 1,
                    content.width.saturating_sub(4),
                    1,
                );
                line_at(
                    frame,
                    area,
                    Line::styled(fit(&label, area.width as usize), muted),
                );
                content.height = content.height.saturating_sub(2);
            }
        }
    }
    if kind == Overlay::Attachments {
        if let Some((message, error)) = &state.original_image_notice {
            let mut rows = Vec::new();
            append(
                &mut rows,
                Line::styled(clean(message), if *error { panel.fg(p.red) } else { muted }),
                content.width as usize,
                None,
            );
            let height = rows.len().min(content.height.saturating_sub(1) as usize) as u16;
            render_rows(
                frame,
                Rect::new(content.x, content.y, content.width, height),
                &rows,
                0,
                &mut Vec::new(),
                &mut Vec::new(),
            );
            content.y += height;
            content.height -= height;
        }
    }
    match kind {
        Overlay::Rollback | Overlay::RollbackConfirm | Overlay::UndoConfirm => {
            let (path, summary, preview) = match kind {
                Overlay::Rollback => (
                    state
                        .rollback
                        .file
                        .as_ref()
                        .map(|file| clean(&file.path))
                        .unwrap_or_default(),
                    "Choose all hunks or one hunk, then review the proposed changes.".to_owned(),
                    state
                        .rollback
                        .file
                        .as_ref()
                        .map(|file| clean(&file.patch))
                        .unwrap_or_default(),
                ),
                Overlay::RollbackConfirm => (
                    state
                        .rollback
                        .plan
                        .as_ref()
                        .map(|plan| clean(&plan.path))
                        .unwrap_or_default(),
                    state
                        .rollback
                        .plan
                        .as_ref()
                        .map(|plan| {
                            format!(
                                "{} · backup saved before writing · /undo restores it",
                                plan.scope
                            )
                        })
                        .unwrap_or_else(|| "Checking the selected file and Git index…".into()),
                    state
                        .rollback
                        .plan
                        .as_ref()
                        .map(|plan| clean(&plan.preview))
                        .unwrap_or_default(),
                ),
                _ => (
                    state
                        .rollback
                        .receipt
                        .as_ref()
                        .map(|receipt| clean(&receipt.path))
                        .unwrap_or_default(),
                    state
                        .rollback
                        .receipt
                        .as_ref()
                        .map(|receipt| {
                            format!(
                                "{} · restore saved content · later edits block undo",
                                clean(&receipt.scope)
                            )
                        })
                        .unwrap_or_else(|| "Reading the last rollback backup…".into()),
                    state
                        .rollback
                        .receipt
                        .as_ref()
                        .map(|receipt| {
                            format!(
                                "{}Saved backup:\n{}\n\n{}",
                                receipt
                                    .warning
                                    .as_ref()
                                    .map(|warning| format!("{}\n\n", clean(warning)))
                                    .unwrap_or_default(),
                                clean(&receipt.backup_path.to_string_lossy()),
                                clean(&receipt.preview)
                            )
                        })
                        .unwrap_or_default(),
                ),
            };
            for line in [path, summary] {
                if content.height == 0 {
                    break;
                }
                line_at(
                    frame,
                    content,
                    Line::styled(fit(&line, content.width as usize), panel),
                );
                content.y += 1;
                content.height = content.height.saturating_sub(1);
            }
            if state.rollback.loading {
                if content.height > 0 {
                    line_at(frame, content, Line::styled("Working…", panel.fg(p.amber)));
                }
                content.y += u16::from(content.height > 0);
                content.height = content.height.saturating_sub(1);
            } else {
                let visible = choices
                    .len()
                    .min(5)
                    .min(content.height.saturating_sub(3).max(1) as usize);
                let start = state.selected.saturating_sub(visible.saturating_sub(1));
                for (index, choice) in choices.iter().enumerate().skip(start).take(visible) {
                    if content.height == 0 {
                        break;
                    }
                    let style = if index == state.selected {
                        panel.fg(p.accent).bg(p.faint).add_modifier(Modifier::BOLD)
                    } else {
                        panel
                    };
                    let rect = Rect::new(content.x, content.y, content.width, 1);
                    frame.render_widget(Block::default().style(style), rect);
                    line_at(
                        frame,
                        rect,
                        Line::styled(
                            fit(
                                &format!(
                                    "{} {}",
                                    if index == state.selected { "›" } else { " " },
                                    choice.label
                                ),
                                content.width as usize,
                            ),
                            style,
                        ),
                    );
                    hits.choice_rows.push((rect, index));
                    content.y += 1;
                    content.height -= 1;
                }
            }
            if content.height > 1 {
                content.y += 1;
                content.height -= 1;
                let mut rows = Vec::new();
                for line in diff_lines(&preview, p) {
                    append(&mut rows, line, content.width as usize, None);
                }
                render_detail(frame, state, content, rows, p, hits);
            }
        }
        Overlay::Commands
        | Overlay::Sessions
        | Overlay::Drafts
        | Overlay::Tools
        | Overlay::Search
        | Overlay::Queue
        | Overlay::Rewind
        | Overlay::Tree
        | Overlay::Files
        | Overlay::Attachments
        | Overlay::Models
        | Overlay::Reasoning
        | Overlay::Modes
        | Overlay::Permissions
        | Overlay::Sandbox
        | Overlay::Tasks
        | Overlay::Skills
        | Overlay::Mcp
        | Overlay::Hud
        | Overlay::Changes
            if searchable || kind == Overlay::Reasoning =>
        {
            if kind == Overlay::Changes && content.height >= 8 {
                let label = if state.changes_loading {
                    "Reading Git workspace…".to_owned()
                } else {
                    format!(
                        "{} files · {}",
                        choices.len(),
                        state
                            .workspace_changes
                            .as_ref()
                            .map(|s| clean(&s.root.to_string_lossy()))
                            .unwrap_or_default()
                    )
                };
                line_at(
                    frame,
                    content,
                    Line::styled(fit(&label, content.width as usize), muted),
                );
                content.y += 1;
                content.height = content.height.saturating_sub(1);
                if content.height == 0 {
                    return;
                }
            }
            if kind == Overlay::Rewind {
                for label in [
                    "Files unchanged · Conversation only",
                    "Original conversation kept",
                ] {
                    if content.height == 0 {
                        return;
                    }
                    line_at(
                        frame,
                        content,
                        Line::styled(fit(label, content.width as usize), muted),
                    );
                    content.y += 1;
                    content.height = content.height.saturating_sub(1);
                }
            }
            if kind == Overlay::Tree && content.height > 1 {
                line_at(
                    frame,
                    content,
                    Line::styled(
                        fit(
                            if state.tree_search_supported {
                                "● current · full-text search · branches kept"
                            } else {
                                "● current · search previews only · branches kept"
                            },
                            content.width as usize,
                        ),
                        muted,
                    ),
                );
                content.y += 1;
                content.height -= 1;
            }
            if matches!(kind, Overlay::Search | Overlay::Queue) {
                let label = if kind == Overlay::Search {
                    format!("{} matching messages", choices.len())
                } else {
                    format!(
                        "{} queued · {}",
                        choices.len(),
                        if state.queue_paused {
                            "paused"
                        } else {
                            "sending in order"
                        }
                    )
                };
                line_at(
                    frame,
                    content,
                    Line::styled(fit(&label, content.width as usize), muted),
                );
                content.y += 1;
                content.height = content.height.saturating_sub(1);
            }
            if draft_warning && content.height > 0 {
                let warning = if kind == Overlay::Commands {
                    "Clear the draft to insert a command with arguments."
                } else {
                    "Clear the draft first to edit a message."
                };
                line_at(
                    frame,
                    content,
                    Line::styled(fit(warning, content.width as usize), panel.fg(p.amber)),
                );
                content.y += 1;
                content.height = content.height.saturating_sub(1);
            }
            if content.height == 0 {
                return;
            }
            if choices.is_empty() {
                let text = if kind == Overlay::Changes {
                    if state.changes_loading {
                        "Reading Git workspace…"
                    } else if let Some(error) = state.changes_error.as_deref() {
                        error
                    } else if !state.query.is_empty() {
                        "No matching files."
                    } else if let Some(notice) = state
                        .workspace_changes
                        .as_ref()
                        .and_then(|s| s.notice.as_deref())
                    {
                        notice
                    } else if state.workspace_changes.is_none() {
                        "Press Ctrl+R to read Git workspace changes."
                    } else {
                        "Working tree clean. No staged, unstaged or untracked files."
                    }
                } else if kind == Overlay::Queue && state.query.is_empty() {
                    "No queued messages. Send a message while the agent works to add one."
                } else if kind == Overlay::Drafts && state.query.is_empty() {
                    "No saved drafts to recover. New input is saved as you type."
                } else if kind == Overlay::Rewind && state.rewind_loading {
                    "Loading rewind points…"
                } else if kind == Overlay::Tree && state.tree_loading {
                    "Loading conversation tree…"
                } else if kind == Overlay::Tree && state.tree_search_error.is_some() {
                    state.tree_search_error.as_deref().unwrap_or_default()
                } else if kind == Overlay::Tree && state.tree_search_pending() {
                    "Searching complete messages…"
                } else if kind == Overlay::Tree && state.query.is_empty() {
                    "No messages in this conversation tree yet. Send a message to begin."
                } else if kind == Overlay::Rewind && state.query.is_empty() {
                    "No saved rewind points. Older messages without a checkpoint cannot be restored; new messages will appear here."
                } else if kind == Overlay::Models {
                    if state.model_selection.loading
                        || (!state.model.is_empty() && state.runtime["models"].is_null())
                    {
                        "Loading configured models…"
                    } else if state.model.is_empty() && !state.model_selection.error.is_empty() {
                        &state.model_selection.error
                    } else if !state.query.is_empty() {
                        "No configured models match this search."
                    } else {
                        "No models configured. Add a model to llm_config.yaml, then restart Aster."
                    }
                } else if kind == Overlay::Reasoning {
                    if !state.query.is_empty() {
                        "No declared reasoning levels match this search."
                    } else if state.runtime.is_null() {
                        "Waiting for the session's reasoning settings…"
                    } else {
                        "This backend does not expose reasoning controls. Update aster-acp."
                    }
                } else if kind == Overlay::Sandbox {
                    if state.runtime["executionBackends"].as_array().is_none() {
                        "Python sandbox switching is unavailable. Update aster-acp."
                    } else {
                        "No execution environments match this search."
                    }
                } else if matches!(kind, Overlay::Modes | Overlay::Permissions) {
                    "Waiting for the session's available settings…"
                } else if kind == Overlay::Tasks {
                    "No plan steps or background jobs have been reported yet."
                } else if kind == Overlay::Skills && state.query.is_empty() {
                    "No skills were discovered. Ctrl+R refreshes the list."
                } else if kind == Overlay::Skills {
                    "No skills match this search. Clear or change the search."
                } else if kind == Overlay::Files {
                    if state.files_loading {
                        "Searching workspace files…"
                    } else if !state.files_notice.is_empty() {
                        &state.files_notice
                    } else {
                        "No matching files. Use /attach with a full path to attach a file directly."
                    }
                } else if kind == Overlay::Attachments {
                    "No attachments. Type @ or use Alt+A to select a file; Ctrl+V pastes an image."
                } else if kind == Overlay::Search && state.query.is_empty() {
                    "Search this conversation. Your draft will stay intact."
                } else if state.query.is_empty() {
                    "Nothing here yet."
                } else {
                    "No matches. Try another search."
                };
                let mut rows = Vec::new();
                append(
                    &mut rows,
                    Line::styled(text.to_owned(), muted),
                    content.width as usize,
                    None,
                );
                render_rows(frame, content, &rows, 0, &mut Vec::new(), &mut Vec::new());
                return;
            }
            if compact && kind != Overlay::Tree {
                render_picker(frame, state, content, &choices, p, hits);
                return;
            }
            let tools = matches!(
                kind,
                Overlay::Tools
                    | Overlay::Changes
                    | Overlay::Tasks
                    | Overlay::Attachments
                    | Overlay::Mcp
            );
            if kind == Overlay::Changes && content.height < 4 {
                line_at(
                    frame,
                    content,
                    Line::styled(
                        fit(
                            "Increase window height to view changes.",
                            content.width as usize,
                        ),
                        muted,
                    ),
                );
                return;
            }
            let side_by_side = tools && content.width >= 82;
            let list_area = if side_by_side {
                Rect::new(content.x, content.y, 30, content.height)
            } else if tools {
                Rect::new(
                    content.x,
                    content.y,
                    content.width,
                    if kind == Overlay::Changes {
                        content
                            .height
                            .saturating_sub(5)
                            .clamp(1, 3)
                            .min(choices.len() as u16)
                    } else {
                        content.height.min(4)
                    },
                )
            } else {
                content
            };
            let stride = if tools || kind == Overlay::Tree { 1 } else { 2 };
            let visible = (list_area.height as usize / stride).max(1);
            let start = state.selected.saturating_sub(visible.saturating_sub(1));
            for (index, choice) in choices.iter().enumerate().skip(start).take(visible) {
                let y = list_area.y + ((index - start) * stride) as u16;
                let selected = index == state.selected;
                let background = if selected && !compact {
                    p.faint
                } else {
                    p.panel
                };
                let style = if selected && compact {
                    panel.add_modifier(Modifier::BOLD | Modifier::REVERSED)
                } else if selected {
                    panel
                        .fg(p.accent)
                        .bg(background)
                        .add_modifier(Modifier::BOLD)
                } else {
                    panel
                };
                let item_rect = Rect::new(
                    list_area.x,
                    y,
                    list_area.width,
                    (stride as u16).min(list_area.bottom().saturating_sub(y)),
                );
                hits.choice_rows.push((item_rect, index));
                frame.render_widget(
                    Block::default().style(if selected && compact {
                        style
                    } else {
                        panel.bg(background)
                    }),
                    item_rect,
                );
                let label = if kind == Overlay::Tree && list_area.width < 30 {
                    state
                        .session_tree
                        .compact_label(&choice.value)
                        .unwrap_or_else(|| choice.label.clone())
                } else {
                    choice.label.clone()
                };
                line_at(
                    frame,
                    item_rect,
                    Line::styled(
                        fit(
                            &format!(
                                "{} {}{}",
                                if selected { "›" } else { " " },
                                if kind == Overlay::Changes {
                                    format!(
                                        "[{}] ",
                                        choice.detail.split(" · ").next().unwrap_or("")
                                    )
                                } else {
                                    String::new()
                                },
                                label
                            ),
                            list_area.width as usize,
                        ),
                        style,
                    ),
                );
                if stride == 2 && item_rect.height > 1 {
                    let columns = list_area.width.saturating_sub(2) as usize;
                    let detail = if kind == Overlay::Search {
                        search_preview(&choice.detail, state.query.trim(), columns)
                    } else {
                        fit(&choice.detail, columns)
                    };
                    let mut line = Line::styled(detail, muted.bg(background));
                    if kind == Overlay::Search {
                        highlight(&mut line, state.query.trim(), p);
                    }
                    line_at(
                        frame,
                        Rect::new(list_area.x + 2, y + 1, list_area.width.saturating_sub(2), 1),
                        line,
                    );
                }
            }
            if tools {
                let detail = if side_by_side {
                    frame.render_widget(
                        Block::default()
                            .borders(Borders::LEFT)
                            .border_style(muted.fg(p.faint)),
                        Rect::new(content.x + 31, content.y, 1, content.height),
                    );
                    Rect::new(
                        content.x + 33,
                        content.y,
                        content.width.saturating_sub(33),
                        content.height,
                    )
                } else {
                    Rect::new(
                        content.x,
                        content.y + list_area.height + 1,
                        content.width,
                        content.height.saturating_sub(list_area.height + 1),
                    )
                };
                let mut rows = Vec::new();
                let mut original_rows = Vec::new();
                let mut native_image = None;
                if kind == Overlay::Changes {
                    if let Some(file) = state.selected_change() {
                        if side_by_side {
                            append(
                                &mut rows,
                                Line::styled(clean(&file.path), panel.add_modifier(Modifier::BOLD)),
                                detail.width as usize,
                                None,
                            );
                            append(
                                &mut rows,
                                Line::styled(
                                    format!("{} · {}", file.stage.label(), clean(&file.status)),
                                    muted,
                                ),
                                detail.width as usize,
                                None,
                            );
                            if let Some(original) = &file.original_path {
                                append(
                                    &mut rows,
                                    Line::styled(format!("From {}", clean(original)), muted),
                                    detail.width as usize,
                                    None,
                                );
                            }
                            append(
                                &mut rows,
                                Line::styled("", panel),
                                detail.width as usize,
                                None,
                            );
                        }
                        if let Some(notice) = state
                            .workspace_changes
                            .as_ref()
                            .and_then(|s| s.notice.as_ref())
                        {
                            append(
                                &mut rows,
                                Line::styled(clean(notice), panel.fg(p.amber)),
                                detail.width as usize,
                                None,
                            );
                        }
                        for line in diff_lines(&clean(&file.patch), p) {
                            append(&mut rows, line, detail.width as usize, None);
                        }
                    }
                } else if kind == Overlay::Attachments {
                    if let Some(attachment) = choices
                        .get(state.selected)
                        .and_then(|choice| choice.value.parse::<usize>().ok())
                        .and_then(|index| state.attachments.get(index))
                    {
                        let native_pixels = (!state.monochrome)
                            .then(|| state.terminal_graphics.sixel_cell_pixels())
                            .flatten();
                        let native_png =
                            native_pixels.is_some() && attachment.mime_type() == "image/png";
                        let name = clean(attachment.name());
                        append(
                            &mut rows,
                            Line::styled(
                                if native_png {
                                    fit(&name, detail.width as usize)
                                } else {
                                    name
                                },
                                panel.add_modifier(Modifier::BOLD),
                            ),
                            detail.width as usize,
                            None,
                        );
                        append(
                            &mut rows,
                            Line::styled(
                                format!(
                                    "{} · {} bytes · saved snapshot",
                                    attachment.mime_type(),
                                    attachment.byte_len()
                                ),
                                muted,
                            ),
                            detail.width as usize,
                            None,
                        );
                        match attachment {
                            crate::attachments::Attachment::Text { text, .. } => {
                                for line in clean(text).lines() {
                                    append(
                                        &mut rows,
                                        Line::styled(line.to_owned(), panel),
                                        detail.width as usize,
                                        None,
                                    );
                                }
                            }
                            crate::attachments::Attachment::Image { .. } => {
                                let action_start = rows.len();
                                append(
                                    &mut rows,
                                    Line::styled(
                                        "Open original · Enter",
                                        panel.fg(p.accent).add_modifier(Modifier::UNDERLINED),
                                    ),
                                    detail.width as usize,
                                    None,
                                );
                                original_rows.extend(
                                    (action_start..rows.len())
                                        .map(|index| (index, rows[index].line.width() as u16)),
                                );
                                if !state.monochrome {
                                    let background = match p.panel {
                                        Color::Rgb(r, g, b) => [r, g, b],
                                        _ => [32, 32, 32],
                                    };
                                    let available =
                                        (detail.height as usize).saturating_sub(rows.len());
                                    let preview = if let Some(cell_pixels) = native_pixels {
                                        state.terminal_image.get_or_request(
                                            attachment,
                                            detail.width,
                                            available as u16,
                                            cell_pixels,
                                            background,
                                        )
                                    } else {
                                        Ok(PreviewState::Unsupported)
                                    };
                                    match preview {
                                        Ok(PreviewState::Ready(image)) => {
                                            native_image =
                                                Some((rows.len(), image.columns, image.rows));
                                            for _ in 0..image.rows {
                                                append(
                                                    &mut rows,
                                                    Line::styled("", panel),
                                                    detail.width as usize,
                                                    None,
                                                );
                                            }
                                        }
                                        Ok(PreviewState::Pending) => {
                                            append(
                                                &mut rows,
                                                Line::styled("Rendering image…", muted),
                                                detail.width as usize,
                                                None,
                                            );
                                            while rows.len() < detail.height as usize {
                                                append(
                                                    &mut rows,
                                                    Line::styled("", panel),
                                                    detail.width as usize,
                                                    None,
                                                );
                                            }
                                        }
                                        Ok(PreviewState::Unsupported) => {
                                            state.terminal_image.hide();
                                            match state.image_preview.preview(
                                                attachment,
                                                detail.width as usize,
                                                available,
                                                background,
                                            ) {
                                                Ok(Some(thumbnail)) => {
                                                    for y in (0..thumbnail.height).step_by(2) {
                                                        let mut pixels =
                                                            Vec::with_capacity(thumbnail.width);
                                                        for x in 0..thumbnail.width {
                                                            let [r, g, b] = thumbnail.pixels
                                                                [y * thumbnail.width + x];
                                                            let [br, bg, bb] = if y + 1
                                                                < thumbnail.height
                                                            {
                                                                thumbnail.pixels
                                                                    [(y + 1) * thumbnail.width + x]
                                                            } else {
                                                                background
                                                            };
                                                            pixels.push(Span::styled(
                                                                "▀",
                                                                Style::default()
                                                                    .fg(Color::Rgb(r, g, b))
                                                                    .bg(Color::Rgb(br, bg, bb)),
                                                            ));
                                                        }
                                                        append(
                                                            &mut rows,
                                                            Line::from(pixels),
                                                            detail.width as usize,
                                                            None,
                                                        );
                                                        original_rows.push((
                                                            rows.len() - 1,
                                                            thumbnail.width as u16,
                                                        ));
                                                    }
                                                }
                                                Ok(None) => {}
                                                Err(error) => append(
                                                    &mut rows,
                                                    Line::styled(error, panel.fg(p.amber)),
                                                    detail.width as usize,
                                                    None,
                                                ),
                                            }
                                        }
                                        Err(error) => append(
                                            &mut rows,
                                            Line::styled(error, panel.fg(p.amber)),
                                            detail.width as usize,
                                            None,
                                        ),
                                    }
                                }
                            }
                        }
                    }
                } else if kind == Overlay::Mcp {
                    if let Some(choice) = choices.get(state.selected) {
                        for text in [
                            choice.label.clone(),
                            choice.detail.clone(),
                            "ready = tools loaded at last discovery.".into(),
                        ] {
                            append(
                                &mut rows,
                                Line::styled(text, panel),
                                detail.width as usize,
                                None,
                            );
                        }
                        if let Some(error) = state
                            .mcp
                            .servers
                            .iter()
                            .find(|server| server["name"] == choice.value)
                            .and_then(|server| server["error"].as_str())
                        {
                            append(
                                &mut rows,
                                Line::styled(clean(error), panel.fg(p.amber)),
                                detail.width as usize,
                                None,
                            );
                        }
                    }
                    for warning in &state.mcp.warnings {
                        append(
                            &mut rows,
                            Line::styled(format!("Warning: {}", clean(warning)), panel.fg(p.amber)),
                            detail.width as usize,
                            None,
                        );
                    }
                } else if kind == Overlay::Tasks {
                    if let Some(choice) = choices.get(state.selected) {
                        let (collection, id) = choice.value.split_once(':').unwrap_or(("", ""));
                        let field = if collection == "job" { "jobs" } else { "steps" };
                        if let Some(task) = state.tasks[field]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .find(|task| task["id"] == id)
                        {
                            for text in [
                                choice.label.clone(),
                                format!(
                                    "{} · ID: {id}",
                                    task["status"].as_str().unwrap_or("unknown")
                                ),
                                clean(task["description"].as_str().unwrap_or("")),
                                clean(state.activity_label(
                                    state.tasks["waitReason"].as_str().unwrap_or(""),
                                )),
                            ] {
                                append(
                                    &mut rows,
                                    Line::styled(text, panel),
                                    detail.width as usize,
                                    None,
                                );
                            }
                            if let Some(blocked) = task["blockedBy"]
                                .as_array()
                                .filter(|items| !items.is_empty())
                            {
                                append(
                                    &mut rows,
                                    Line::styled(
                                        format!(
                                            "Waiting on: {}",
                                            blocked
                                                .iter()
                                                .filter_map(serde_json::Value::as_str)
                                                .collect::<Vec<_>>()
                                                .join(", ")
                                        ),
                                        panel.fg(p.amber),
                                    ),
                                    detail.width as usize,
                                    None,
                                );
                            }
                            for comment in task["comments"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(serde_json::Value::as_str)
                            {
                                append(
                                    &mut rows,
                                    Line::styled(clean(comment), muted),
                                    detail.width as usize,
                                    None,
                                );
                            }
                            let output =
                                task["output"]
                                    .as_str()
                                    .map(str::to_owned)
                                    .unwrap_or_else(|| {
                                        if task["output"].is_null() {
                                            String::new()
                                        } else {
                                            task["output"].to_string()
                                        }
                                    });
                            for line in clean(&output).lines() {
                                append(
                                    &mut rows,
                                    Line::styled(line.to_owned(), panel),
                                    detail.width as usize,
                                    None,
                                );
                            }
                        }
                    }
                } else if let Some(tool) = state.selected_tool() {
                    append(
                        &mut rows,
                        Line::styled(tool.title.clone(), panel.add_modifier(Modifier::BOLD)),
                        detail.width as usize,
                        None,
                    );
                    append(
                        &mut rows,
                        Line::styled(
                            format!(
                                "{} {}{}",
                                tool_icon(tool),
                                tool.status,
                                tool.elapsed_seconds()
                                    .map(|seconds| format!(" · {}", elapsed(seconds)))
                                    .unwrap_or_default()
                            ),
                            panel.fg(tool_color(tool, p)),
                        ),
                        detail.width as usize,
                        None,
                    );
                    append(
                        &mut rows,
                        Line::styled("", panel),
                        detail.width as usize,
                        None,
                    );
                    for line in tool.content.lines() {
                        append(
                            &mut rows,
                            Line::styled(line.to_owned(), panel),
                            detail.width as usize,
                            None,
                        );
                    }
                    for line in diff_lines(&tool.diff, p) {
                        append(&mut rows, line, detail.width as usize, None);
                    }
                }
                let viewport = render_detail(frame, state, detail, rows, p, hits);
                let start = state.detail_scroll as usize;
                if let Some((first_row, columns, image_rows)) = native_image {
                    // Never draw a partial Sixel across the filter, list, footer,
                    // or a detail-scroll indicator. The fitted image normally
                    // occupies a fixed, unscrolled area below its metadata.
                    if first_row >= start
                        && first_row - start + usize::from(image_rows)
                            <= usize::from(viewport.height)
                        && columns <= viewport.width
                    {
                        let area = Rect::new(
                            viewport.x,
                            viewport.y + (first_row - start) as u16,
                            columns,
                            image_rows,
                        );
                        if let Some(image) = state.terminal_image.ready() {
                            image.render(area, frame.buffer_mut());
                            hits.attachment_original.push(area);
                            hits.image_areas.push(area);
                        }
                    }
                }
                for (index, width) in original_rows {
                    if index >= start
                        && index - start < viewport.height as usize
                        && viewport.width > 0
                    {
                        hits.attachment_original.push(Rect::new(
                            viewport.x,
                            viewport.y + (index - start) as u16,
                            width.min(viewport.width),
                            1,
                        ));
                    }
                }
            }
        }
        Overlay::Changes => {
            let mut rows = Vec::new();
            for entry in &state.entries {
                if let Entry::Tool(tool) = entry {
                    if tool.diff.is_empty() {
                        continue;
                    }
                    append(
                        &mut rows,
                        Line::styled(tool.title.clone(), panel.add_modifier(Modifier::BOLD)),
                        content.width as usize,
                        None,
                    );
                    for line in diff_lines(&tool.diff, p) {
                        append(&mut rows, line, content.width as usize, None);
                    }
                    append(
                        &mut rows,
                        Line::styled("", panel),
                        content.width as usize,
                        None,
                    );
                }
            }
            if rows.is_empty() {
                append(
                    &mut rows,
                    Line::styled("No file changes reported in this conversation.", muted),
                    content.width as usize,
                    None,
                );
            }
            render_detail(frame, state, content, rows, p, hits);
        }
        Overlay::HudInfo => {
            let mut rows = Vec::new();
            for line in state.hud.diagnostics().lines() {
                append(
                    &mut rows,
                    Line::styled(clean(line), muted),
                    content.width as usize,
                    None,
                );
            }
            render_detail(frame, state, content, rows, p, hits);
        }
        Overlay::Diagnostics => {
            let mut rows = Vec::new();
            for message in &state.diagnostics {
                for line in message.lines() {
                    append(
                        &mut rows,
                        Line::styled(line.to_owned(), muted),
                        content.width as usize,
                        None,
                    );
                }
            }
            if rows.is_empty() {
                append(
                    &mut rows,
                    Line::styled("No backend diagnostics.", muted),
                    content.width as usize,
                    None,
                );
            }
            render_detail(frame, state, content, rows, p, hits);
        }
        Overlay::Help => {
            let help = [
                ("WRITING", ""),
                ("Enter", "Send / steer the running task when supported"),
                ("Tab while working", "Queue a message for the next turn"),
                ("? (empty input)", "Show keyboard shortcuts"),
                (
                    "Alt+S / /steer",
                    "Correct the running task at its next step",
                ),
                ("@ / Alt+A", "Find and attach a file snapshot"),
                ("/attachments", "Review or remove attached context"),
                ("Click attachment", "Preview the selected file or image"),
                (
                    "Enter (image panel)",
                    "Open the original image in your viewer",
                ),
                ("Click ×", "Remove that attachment"),
                ("Alt+Backspace", "Remove the last attachment"),
                (
                    "Backspace (empty)",
                    "Remove the last attachment with an empty draft",
                ),
                ("/reconnect", "Reconnect; recovered work stays paused"),
                ("/retry", "Restore interrupted input for review"),
                ("/drafts", "Choose saved input to restore"),
                ("Alt+P /model", "Choose model (↑↓) and effort (←→)"),
                (
                    "/effort [level]",
                    "Adjust effort; auto restores model defaults",
                ),
                (
                    "/effort status",
                    "Inspect the backend's current effort setting",
                ),
                ("/mode", "Choose the session work mode"),
                (
                    "/hud [info]",
                    "Configure status rows or inspect live metrics",
                ),
                (
                    "/context [all]",
                    "Inspect context cells and token categories",
                ),
                ("/permissions", "Choose Auto, Manual, Accept edits or Plan"),
                ("/skills", "Browse skills and read their documentation"),
                ("Shift+Tab", "Cycle permissions, including during a task"),
                (
                    "/sandbox [on|off]",
                    "Choose Python sandbox for this session",
                ),
                ("Alt+T /tasks", "Inspect plan steps and background jobs"),
                ("Ctrl+J / Alt+Enter", "Insert a new line"),
                ("Ctrl+V / right click", "Paste clipboard text or an image"),
                ("Click in input", "Place the cursor"),
                ("Drag visible text", "Select text; release to copy"),
                ("Ctrl+C", "Copy selected text anywhere"),
                ("Ctrl+X", "Cut selected input with no panel open"),
                ("Ctrl+Z", "Undo text or the last attachment removal"),
                ("↑ / ↓ at edge", "Recall input / return to draft"),
                ("Esc", "Stop a task / close an open panel"),
                ("Esc while preparing", "Recall a waiting message"),
                ("Esc twice (draft)", "Clear draft; Ctrl+Z / Ctrl+U undo"),
                ("Esc twice (empty)", "Choose a message to edit and rewind"),
                ("/rewind", "Restore conversation; keep files unchanged"),
                ("/tree", "Browse branches and continue from a message"),
                ("Ctrl+C twice", "Exit within 2s with no text selected"),
                ("", ""),
                ("WORKSPACE", ""),
                ("/", "Suggest commands above the draft"),
                ("Tab", "Complete the selected command"),
                ("Ctrl+K", "Open command palette"),
                ("Ctrl+R", "Find saved conversations"),
                ("Ctrl+F", "Search this conversation"),
                ("Ctrl+E", "Manage queued messages"),
                ("Ctrl+S", "Continue a paused queue"),
                ("Ctrl+O", "Expand / collapse all details"),
                ("Alt+B", "Toggle the sidebar"),
                ("Ctrl+T", "Browse tool output"),
                ("Ctrl+G", "Inspect file changes"),
                ("Ctrl+P / Ctrl+N", "Previous / next input"),
                ("Ctrl+End", "Jump to newest message"),
                ("Ctrl+Q", "Save and exit"),
                ("PgUp / PgDn", "Scroll conversation or inspector"),
                ("Mouse wheel", "Scroll conversation"),
                ("Click a tool", "Expand / collapse its output"),
                ("", ""),
                ("PANELS", ""),
                ("↑ / ↓", "Choose an item"),
                ("Enter", "Run command / resume session"),
                ("Esc", "Close panel and keep draft"),
                ("Ctrl+X / F1", "Help from composer (Ctrl+X: no selection)"),
            ];
            let mut rows = Vec::new();
            for (key, explanation) in help {
                append(
                    &mut rows,
                    Line::from(vec![
                        Span::styled(
                            format!("{key:18}"),
                            if explanation.is_empty() {
                                muted
                            } else {
                                panel.fg(p.accent)
                            },
                        ),
                        Span::styled(explanation, panel),
                    ])
                    .style(panel),
                    content.width as usize,
                    None,
                );
            }
            render_detail(frame, state, content, rows, p, hits);
        }
        _ => {}
    }
}

pub(super) fn render_detail(
    frame: &mut Frame,
    state: &mut State,
    area: Rect,
    rows: Vec<Row>,
    p: Palette,
    hits: &mut HitAreas,
) -> Rect {
    if area.width == 0 || area.height == 0 {
        return Rect::new(area.x, area.y, 0, 0);
    }
    let has_scroll = rows.len() > area.height as usize;
    let visible_height = area
        .height
        .saturating_sub(u16::from(has_scroll && area.height > 1));
    let max = rows.len().saturating_sub(visible_height as usize);
    state.detail_scroll = (state.detail_scroll as usize)
        .min(max)
        .min(u16::MAX as usize) as u16;
    let viewport = Rect::new(area.x, area.y, area.width, visible_height);
    render_rows(
        frame,
        viewport,
        &rows,
        state.detail_scroll as usize,
        &mut Vec::new(),
        &mut Vec::new(),
    );
    hits.text_regions.push(text_region(
        state,
        2,
        viewport,
        &rows,
        usize::from(state.detail_scroll),
        max,
        Some(ScrollTarget::Detail),
    ));
    if has_scroll && area.height > 1 {
        let label = format!(
            "{}–{} of {} lines",
            state.detail_scroll as usize + 1,
            (state.detail_scroll as usize + visible_height as usize).min(rows.len()),
            rows.len()
        );
        line_at(
            frame,
            Rect::new(area.x, area.bottom() - 1, area.width, 1),
            Line::styled(fit(&label, area.width as usize), p.muted().bg(p.panel)),
        );
    }
    viewport
}

pub(super) fn render_context_content(
    frame: &mut Frame,
    state: &mut State,
    area: Rect,
    p: Palette,
    hits: &mut HitAreas,
) {
    let Some(view) = state.context_view.as_mut() else {
        return;
    };
    let panel = p.text().bg(p.panel);
    let muted = p.muted().bg(p.panel);
    let total = view.rows(usize::from(area.width), panel, muted).len();
    let has_scroll = total > usize::from(area.height);
    let height = area
        .height
        .saturating_sub(u16::from(has_scroll && area.height > 1));
    hits.context_content = Some(Rect::new(area.x, area.y, area.width, height));
    view.scroll = view.scroll.min(total.saturating_sub(usize::from(height)));
    let start = view.scroll;
    let selected = p.selection();
    for index in 0..usize::from(height).min(total.saturating_sub(start)) {
        line_at(
            frame,
            Rect::new(area.x, area.y + index as u16, area.width, 1),
            view.painted_row(start + index, selected)
                .expect("visible content row"),
        );
    }
    if has_scroll && area.height > 1 {
        let label = format!(
            "{}–{} of {total} lines",
            start + 1,
            (start + usize::from(height)).min(total)
        );
        line_at(
            frame,
            Rect::new(area.x, area.bottom() - 1, area.width, 1),
            Line::styled(fit(&label, usize::from(area.width)), muted),
        );
    }
}

pub(super) fn shortcuts(frame: &mut Frame, area: Rect, items: &[(&str, &str)], p: Palette) {
    let mut spans = Vec::new();
    let mut used = 0;
    for (key, action) in items {
        let separator = if spans.is_empty() { "" } else { "   " };
        let needed = width(separator) + width(key) + width(action) + 1;
        if used + needed > area.width as usize {
            continue;
        }
        spans.push(Span::styled(separator, p.muted()));
        spans.push(Span::styled(*key, p.bold().fg(p.accent)));
        spans.push(Span::styled(format!(":{action}"), p.muted()));
        used += needed;
    }
    line_at(frame, area, Line::from(spans));
}

pub(super) fn attachment_name(name: &str, cells: usize) -> String {
    let name = clean(name).replace(['\r', '\n', '\t'], " ");
    if name.width() <= cells {
        return name;
    }
    let mut result = String::new();
    let mut used = 0;
    for grapheme in name.graphemes(true) {
        let next = grapheme.width();
        if used + next >= cells {
            break;
        }
        result.push_str(grapheme);
        used += next;
    }
    result.push('…');
    result
}

pub(super) fn attachment_row(
    frame: &mut Frame,
    state: &State,
    mut area: Rect,
    p: Palette,
    hits: &mut HitAreas,
) {
    if area.is_empty() {
        return;
    }
    let can_undo = state.can_undo_attachment();
    if can_undo {
        let label = if area.width >= 4 { "Undo" } else { "↶" };
        let undo_width = label.width() as u16;
        let undo = Rect::new(area.right() - undo_width, area.y, undo_width, 1);
        line_at(
            frame,
            undo,
            Line::styled(label, p.bold().add_modifier(Modifier::UNDERLINED)),
        );
        if state.overlay.is_none() {
            hits.attachment_undo = Some(undo);
        }
        area.width = area
            .width
            .saturating_sub(undo_width + u16::from(area.width >= undo_width + 2));
        if area.is_empty() {
            return;
        }
    }
    if state.attachments.is_empty() {
        let label = if state.attachment_loading {
            "Reading attachment…"
        } else if state.recovery.is_some() {
            "Interrupted input saved · /retry to review"
        } else if can_undo {
            "Attachment removed"
        } else {
            ""
        };
        line_at(
            frame,
            area,
            Line::styled(fit(label, area.width as usize), p.accent()),
        );
        return;
    }
    let hints: &[&str] = match (state.attachment_loading, state.recovery.is_some()) {
        (true, true) => &["Reading attachment… · /retry", "Reading… · /retry"],
        (true, false) => &["Reading attachment…", "Reading…"],
        (false, true) => &[
            "Click preview · Alt+Backspace remove last · /retry",
            "/retry",
        ],
        (false, false) => &[
            "Click preview · Alt+Backspace remove last",
            "Click preview · × remove",
        ],
    };
    let chip_minimum = if state.attachment_loading || state.recovery.is_some() {
        8
    } else {
        14
    };
    let hint = hints
        .iter()
        .copied()
        .find(|hint| area.width as usize >= hint.width() + chip_minimum + 2)
        .unwrap_or("");
    let hint_width = hint.width() as u16;
    let budget = area
        .width
        .saturating_sub(hint_width + u16::from(hint_width > 0) * 2);
    if budget == 0 {
        return;
    }
    let last = state.attachments.len() - 1;
    if budget < 5 {
        line_at(frame, area, Line::styled("×", p.bold()));
        if state.overlay.is_none() {
            hits.attachment_remove
                .push((Rect::new(area.x, area.y, 1, 1), last));
        }
        return;
    }
    let prefix_width = format!("+{last} ").width();
    let show_hidden = last > 0 && budget as usize >= prefix_width + 5;
    let name_width = (budget as usize - 4 - if show_hidden { prefix_width } else { 0 }).min(24);
    let names: Vec<_> = state
        .attachments
        .iter()
        .map(|item| attachment_name(item.name(), name_width))
        .collect();
    let mut first = last;
    let mut used = names[last].width() + 4;
    for index in (0..last).rev() {
        let needed = used + names[index].width() + 5;
        let prefix = if index > 0 && show_hidden {
            format!("+{index} ").width()
        } else {
            0
        };
        if needed + prefix > budget as usize {
            break;
        }
        first = index;
        used = needed;
    }
    let mut x = area.x;
    if first > 0 && show_hidden {
        let prefix = format!("+{first} ");
        line_at(
            frame,
            Rect::new(x, area.y, prefix.width() as u16, 1),
            Line::styled(prefix.clone(), p.muted()),
        );
        if state.overlay.is_none() {
            hits.attachment_overflow = Some(Rect::new(x, area.y, prefix.width() as u16 - 1, 1));
        }
        x += prefix.width() as u16;
    }
    for (index, name) in names.iter().enumerate().skip(first) {
        let name_width = name.width() as u16;
        let style = p.accent().bg(p.panel);
        line_at(
            frame,
            Rect::new(x, area.y, name_width + 4, 1),
            Line::from(vec![
                Span::styled(format!("[{name} "), style),
                Span::styled("×", style.add_modifier(Modifier::BOLD)),
                Span::styled("]", style),
            ]),
        );
        if state.overlay.is_none() {
            if name_width > 0 {
                hits.attachment_preview
                    .push((Rect::new(x + 1, area.y, name_width, 1), index));
            }
            hits.attachment_remove
                .push((Rect::new(x + name_width + 2, area.y, 1, 1), index));
        }
        x = x.saturating_add(name_width + 5);
    }
    if hint_width > 0 {
        line_at(
            frame,
            Rect::new(area.right() - hint_width, area.y, hint_width, 1),
            Line::styled(hint, p.muted()),
        );
    }
}

/// Suggestions stay in the conversation surface; the composer keeps keyboard focus.
pub(super) fn slash_menu(
    frame: &mut Frame,
    state: &State,
    body: Rect,
    p: Palette,
    hits: &mut HitAreas,
) {
    let choices = state.slash_choices();
    if choices.is_empty() || body.height < 3 || body.width < 8 {
        return;
    }
    let selected = state.slash_selected.min(choices.len() - 1);
    let label_width = choices
        .iter()
        .map(|choice| width(&choice.label))
        .max()
        .unwrap_or(0)
        .min(40)
        .min(body.width.saturating_sub(6) as usize / 2);
    let detail_width = (body.width as usize).saturating_sub(label_width + 6).max(1);
    let mut lines = Vec::new();
    let mut starts = Vec::new();
    for (index, choice) in choices.iter().enumerate() {
        starts.push(lines.len());
        let selected_row = index == selected;
        let style = if selected_row {
            p.text().add_modifier(Modifier::REVERSED)
        } else {
            p.text()
        };
        let detail = wrap(
            Line::styled(
                choice.detail.clone(),
                if selected_row { style } else { p.muted() },
            ),
            detail_width,
        );
        for (row, detail) in detail.into_iter().enumerate() {
            let label = if row == 0 {
                fit(&choice.label, label_width)
            } else {
                String::new()
            };
            let mut spans = vec![
                Span::styled(
                    if row == 0 && selected_row {
                        "› "
                    } else {
                        "  "
                    },
                    style,
                ),
                Span::styled(
                    label.clone(),
                    if selected_row {
                        style.add_modifier(Modifier::BOLD)
                    } else {
                        style
                    },
                ),
                Span::styled(
                    " ".repeat(label_width.saturating_sub(width(&label)) + 2),
                    style,
                ),
            ];
            spans.extend(detail.spans);
            lines.push((Line::from(spans).style(style), index));
        }
    }
    let visible = lines.len().min(8).min(body.height as usize);
    let start = starts[selected]
        .saturating_sub(visible / 2)
        .min(lines.len().saturating_sub(visible));
    let area = Rect::new(
        body.x,
        body.bottom() - visible as u16,
        body.width,
        visible as u16,
    );
    frame.render_widget(Clear, area);
    frame.render_widget(Block::default().style(p.text()), area);
    hits.tool_rows.retain(|(rect, _)| !rect.intersects(area));
    hits.detail_rows.retain(|(rect, _)| !rect.intersects(area));
    hits.welcome_rows.retain(|(rect, _)| !rect.intersects(area));
    for region in &mut hits.text_regions {
        if region.id == text_selection::TRANSCRIPT {
            region.excluded.push(area);
        }
    }
    for (offset, (line, index)) in lines.iter().skip(start).take(visible).enumerate() {
        let rect = Rect::new(area.x, area.y + offset as u16, area.width, 1);
        frame.render_widget(Block::default().style(line.style), rect);
        line_at(frame, rect, line.clone());
        hits.slash_rows.push((rect, *index));
    }
    if lines.len() > visible {
        let thumb = (visible * visible / lines.len()).max(1);
        let offset = start * (visible - thumb) / (lines.len() - visible);
        for row in 0..visible {
            line_at(
                frame,
                Rect::new(area.right() - 1, area.y + row as u16, 1, 1),
                Line::styled(
                    if (offset..offset + thumb).contains(&row) {
                        "█"
                    } else {
                        "│"
                    },
                    p.muted(),
                ),
            );
        }
    }
}
