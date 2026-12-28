// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use std::{borrow::Borrow, sync::Arc};

use ratatui::{
    layout::Rect,
    style::{Color, Modifier},
    text::{Line, Span},
    widgets::Block,
    Frame,
};
use unicode_width::UnicodeWidthChar;

use crate::state::{Entry, State, Tool};

use super::{
    append_with_gutter, elapsed, fit, line_at, whole_duration, width, Palette, Row, RowMut,
};

struct CachedAssistant {
    entry_index: usize,
    expanded: bool,
    stream: crate::markdown::IncrementalTranscript,
    emitted_lines: usize,
    committed_rows: Vec<Arc<Row>>,
    tail_rows: Vec<Arc<Row>>,
}

enum CachedEntry {
    Assistant(CachedAssistant),
    User {
        entry_index: usize,
        source: String,
        expanded: bool,
        rows: Vec<Arc<Row>>,
    },
    Notice {
        entry_index: usize,
        text: String,
        error: bool,
        heading: Option<String>,
        rows: Vec<Arc<Row>>,
    },
    TurnComplete {
        entry_index: usize,
        elapsed_bits: u64,
        rows: Vec<Arc<Row>>,
    },
    Tool {
        entry_index: usize,
        id: String,
        title: String,
        status: String,
        content: String,
        diff: String,
        expanded: bool,
        detail_expanded: bool,
        elapsed_bits: Option<u64>,
        rows: Vec<Arc<Row>>,
    },
}

/// Completed and streaming replies cache wrapped `Arc<Row>` slices so redraws
/// never re-parse history or deep-clone unchanged rows.
#[derive(Default)]
pub(crate) struct TranscriptCache {
    layout: Option<(usize, bool)>,
    entries: Vec<Option<CachedEntry>>,
}

fn markdown_theme(p: Palette, columns: usize, expanded: bool) -> crate::markdown::Theme {
    crate::markdown::Theme {
        // The reply gutter and the right margin occupy three terminal cells.
        columns: columns.saturating_sub(3).max(1),
        expanded,
        text: p.text(),
        muted: p.muted(),
        accent: p.accent(),
        code: p.text().bg(p.panel),
        added: p.text().fg(p.green).bg(p.panel),
        removed: p.text().fg(p.red).bg(p.panel),
        syntax: !p.monochrome,
    }
}

pub(super) fn tool_color(tool: &Tool, p: Palette) -> Color {
    match tool.status.as_str() {
        "completed" => p.green,
        "failed" => p.red,
        "cancelled" | "canceled" => p.muted,
        _ => p.amber,
    }
}

pub(super) fn tool_icon(tool: &Tool) -> &'static str {
    match tool.status.as_str() {
        "completed" => "✓",
        "failed" => "×",
        "cancelled" | "canceled" => "−",
        _ => "◌",
    }
}

pub(super) fn tool_status_suffix(tool: &Tool) -> &'static str {
    // Match only the backend's outcome titles. Commands and paths containing
    // words such as "failed" still need their independent status indicator.
    let title = tool.title.trim();
    match tool.status.as_str() {
        "failed" if title.starts_with("Failed: ") => "",
        "failed" => {
            if matches!(
                title,
                "Python failed" | "Python interrupted" | "Cancelled" | "Canceled" | "Unfinished"
            ) {
                ""
            } else {
                " · failed"
            }
        }
        "cancelled" | "canceled" => {
            if matches!(title, "Cancelled" | "Canceled") {
                ""
            } else {
                " · cancelled"
            }
        }
        "pending" => " · pending",
        "in_progress" => " · running",
        _ => "",
    }
}

pub(super) fn diff_lines(text: &str, p: Palette) -> Vec<Line<'static>> {
    fn raw(text: &str, p: Palette) -> Vec<Line<'static>> {
        text.lines()
            .map(|line| {
                let color = if line.starts_with("+++") || line.starts_with("---") {
                    p.muted
                } else if line.starts_with('+') {
                    p.green
                } else if line.starts_with('-') {
                    p.red
                } else if line.starts_with("@@") {
                    p.accent
                } else {
                    p.fg
                };
                Line::styled(line.to_owned(), p.text().fg(color))
            })
            .collect()
    }
    fn range(text: &str, prefix: char) -> Option<(usize, usize)> {
        let text = text.strip_prefix(prefix)?;
        let (start, count) = text.split_once(',').unwrap_or((text, "1"));
        Some((start.parse().ok()?, count.parse().ok()?))
    }
    fn hunk(line: &str) -> Option<(usize, usize, usize, usize, &str)> {
        let (ranges, label) = line.strip_prefix("@@ ")?.split_once(" @@")?;
        let mut parts = ranges.split_whitespace();
        let (old, old_count) = range(parts.next()?, '-')?;
        let (new, new_count) = range(parts.next()?, '+')?;
        if parts.next().is_some() {
            return None;
        }
        Some((old, new, old_count, new_count, label.trim()))
    }
    let lines: Vec<_> = text.lines().collect();
    if !lines.iter().any(|line| hunk(line).is_some()) {
        return raw(text, p);
    }
    let mut rows = Vec::new();
    let (mut old, mut new, mut old_left, mut new_left) = (0usize, 0usize, 0usize, 0usize);
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index];
        if line.starts_with("\\ No newline") {
            rows.push(Line::styled(format!("       {line}"), p.muted()));
        } else if old_left > 0 || new_left > 0 {
            let (number, color, background) = match line.as_bytes().first() {
                Some(b'-') if old_left > 0 => {
                    let number = old;
                    old = old.saturating_add(1);
                    old_left -= 1;
                    (number, p.red, Color::Rgb(48, 28, 28))
                }
                Some(b'+') if new_left > 0 => {
                    let number = new;
                    new = new.saturating_add(1);
                    new_left -= 1;
                    (number, p.green, Color::Rgb(24, 44, 29))
                }
                Some(b' ') if old_left > 0 && new_left > 0 => {
                    let number = new;
                    old = old.saturating_add(1);
                    old_left -= 1;
                    new = new.saturating_add(1);
                    new_left -= 1;
                    (number, p.fg, p.bg)
                }
                _ => return raw(text, p),
            };
            let background = if p.monochrome {
                Color::Reset
            } else {
                background
            };
            let style = p.text().fg(color).bg(background);
            rows.push(
                Line::from(vec![
                    Span::styled(format!("{number:>4} │ "), p.muted().bg(background)),
                    Span::styled(line.to_owned(), style),
                ])
                .style(style),
            );
        } else if line.starts_with("--- ")
            && lines
                .get(index + 1)
                .is_some_and(|line| line.starts_with("+++ "))
        {
            let old_path = line[4..].split('\t').next().unwrap_or("");
            index += 1;
            let new_path = lines[index][4..].split('\t').next().unwrap_or("");
            let path = if new_path == "/dev/null" {
                old_path
            } else {
                new_path
            };
            let path = path
                .strip_prefix("a/")
                .or_else(|| path.strip_prefix("b/"))
                .unwrap_or(path);
            rows.push(Line::styled(path.to_owned(), p.bold()));
        } else if let Some((old_start, new_start, old_count, new_count, label)) = hunk(line) {
            old = old_start;
            new = new_start;
            old_left = old_count;
            new_left = new_count;
            let digits = old.max(new).to_string().len();
            let gutter_width = digits.max(4);
            let marker_column = gutter_width - digits + (digits - 1) / 2;
            let marker = format!("{}⋯", " ".repeat(marker_column));
            rows.push(Line::styled(
                format!(
                    "{marker:<label_column$}lines {old} → {new}{}",
                    if label.is_empty() {
                        String::new()
                    } else {
                        format!(" · {label}")
                    },
                    label_column = gutter_width + 2,
                ),
                p.muted(),
            ));
        } else if line.starts_with("@@") {
            return raw(text, p);
        } else {
            rows.extend(raw(line, p));
        }
        index += 1;
    }
    if old_left > 0 || new_left > 0 {
        return raw(text, p);
    }
    rows
}

pub(super) fn showing_waiting_messages(state: &State) -> bool {
    !state.queued.is_empty()
        && state
            .entries
            .iter()
            .all(|entry| matches!(entry, Entry::Notice { .. }))
}

pub(super) fn finish_entry_rows(mut rows: Vec<Row>, entry: Option<usize>) -> Vec<Arc<Row>> {
    if let Some(index) = entry {
        for row in &mut rows {
            if row.toggle.is_none() {
                row.entry = Some(index);
            }
        }
    }
    rows.into_iter().map(Arc::new).collect()
}

pub(super) fn wrap_assistant_lines(
    lines: Vec<Line<'static>>,
    columns: usize,
    p: Palette,
    entry_index: usize,
    first_line_index: usize,
) -> Vec<Arc<Row>> {
    let mut rendered = Vec::new();
    for (offset, line) in lines.into_iter().enumerate() {
        append_with_gutter(
            &mut rendered,
            line,
            columns,
            Span::styled(
                if first_line_index + offset == 0 {
                    "• "
                } else {
                    "  "
                },
                p.text(),
            ),
            Span::styled("  ", p.text()),
            None,
        );
    }
    finish_entry_rows(rendered, Some(entry_index))
}

pub(super) fn render_user_rows(
    text: &str,
    columns: usize,
    p: Palette,
    monochrome: bool,
    pending: bool,
    index: usize,
    expanded: bool,
) -> Vec<Arc<Row>> {
    let mut rows = Vec::new();
    let background = p.bg;
    let style = if monochrome { p.bold() } else { p.text() }.bg(background);
    let mut first = true;
    for line in text.lines() {
        append_with_gutter(
            &mut rows,
            Line::styled(line.to_owned(), style),
            columns,
            Span::styled(if first { "› " } else { "  " }, p.accent().bg(background)),
            Span::styled("  ", style),
            None,
        );
        first = false;
    }
    if first {
        append_with_gutter(
            &mut rows,
            Line::styled("", style),
            columns,
            Span::styled("› ", p.accent().bg(background)),
            Span::styled("  ", style),
            None,
        );
    }
    let total = rows.len();
    if total > 3 && !pending {
        if !expanded {
            rows.truncate(2);
        }
        let label = if expanded {
            "Show less · click or Ctrl+O".to_owned()
        } else {
            format!("… {} more lines · click to expand", total - 2)
        };
        rows.push(Row {
            copy: None,
            line: Line::styled(
                fit(&label, columns.saturating_sub(3)),
                p.muted().bg(background),
            ),
            tool: None,
            entry: None,
            gutter: Some(Span::styled("  ", style)),
            toggle: Some(index),
        });
    }
    finish_entry_rows(rows, (!pending).then_some(index))
}

pub(super) fn render_tool_rows(
    tool: &Tool,
    columns: usize,
    p: Palette,
    index: usize,
    detail_expanded: bool,
) -> Vec<Arc<Row>> {
    let mut rows = Vec::new();
    let active = matches!(tool.status.as_str(), "pending" | "in_progress");
    let terminal = tool_status_suffix(tool);
    let duration = tool.elapsed_seconds();
    let verb_end = tool
        .title
        .find(char::is_whitespace)
        .unwrap_or(tool.title.len());
    let mut spans = vec![
        Span::styled(tool.title[..verb_end].to_owned(), p.bold()),
        Span::styled(tool.title[verb_end..].to_owned(), p.muted()),
    ];
    if !tool.diff.is_empty() {
        let added = tool
            .diff
            .lines()
            .filter(|line| line.starts_with('+') && !line.starts_with("+++"))
            .count();
        let removed = tool
            .diff
            .lines()
            .filter(|line| line.starts_with('-') && !line.starts_with("---"))
            .count();
        spans.push(Span::styled(format!("  +{added}"), p.text().fg(p.green)));
        spans.push(Span::styled(format!(" −{removed}"), p.text().fg(p.red)));
    }
    spans.push(Span::styled(terminal, p.text().fg(tool_color(tool, p))));
    if let Some(seconds) = duration {
        spans.push(Span::styled(format!("  {}", elapsed(seconds)), p.muted()));
    }
    append_with_gutter(
        &mut rows,
        Line::from(spans),
        columns,
        Span::styled(
            "• ",
            p.text().fg(if tool.status == "completed" {
                p.muted
            } else {
                tool_color(tool, p)
            }),
        ),
        Span::styled("  ", p.text()),
        Some(&tool.id),
    );
    if tool.expanded {
        let output_start = rows.len();
        for (line_index, line) in tool.content.lines().enumerate() {
            append_with_gutter(
                &mut rows,
                Line::styled(line.to_owned(), p.muted()),
                columns,
                Span::styled(if line_index == 0 { "  └ " } else { "    " }, p.muted()),
                Span::styled("    ", p.muted()),
                Some(&tool.id),
            );
        }
        let output_rows = rows.len() - output_start;
        if output_rows > 8 && !detail_expanded {
            let tail = rows.split_off(rows.len() - 3);
            rows.truncate(output_start + 2);
            rows.push(Row {
                copy: None,
                line: Line::styled(
                    fit(
                        &format!("… {} more lines · click to expand", output_rows - 5),
                        columns.saturating_sub(5),
                    ),
                    p.muted(),
                ),
                tool: None,
                entry: None,
                gutter: Some(Span::styled("    ", p.muted())),
                toggle: Some(index),
            });
            rows.extend(tail);
        }
        for line in diff_lines(&tool.diff, p) {
            append_with_gutter(
                &mut rows,
                line,
                columns,
                Span::styled("    ", p.muted()),
                Span::styled("    ", p.muted()),
                Some(&tool.id),
            );
        }
        if output_rows > 8 && detail_expanded {
            rows.push(Row {
                copy: None,
                line: Line::styled("Show less · click or Ctrl+O", p.muted()),
                tool: None,
                entry: None,
                gutter: Some(Span::styled("    ", p.muted())),
                toggle: Some(index),
            });
        }
    } else if active && tool.title.starts_with("$ ") {
        // ACP sends live output for shell commands, but source code for Python cells.
        if let Some(last) = tool
            .content
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
        {
            append_with_gutter(
                &mut rows,
                Line::styled(fit(last, columns.saturating_sub(5)), p.muted()),
                columns,
                Span::styled("    ", p.text()),
                Span::styled("    ", p.text()),
                Some(&tool.id),
            );
        }
    }
    finish_entry_rows(rows, Some(index))
}

pub(super) fn transcript_rows_shared(
    state: &mut State,
    columns: usize,
    p: Palette,
    duration_in_activity: bool,
) -> Vec<Arc<Row>> {
    // Show first submissions immediately without committing unsent drafts to history.
    let waiting: Vec<_> = if showing_waiting_messages(state) {
        state.queued.iter().map(Entry::user).collect()
    } else {
        Vec::new()
    };
    let cache = &mut state.transcript_cache;
    if cache.layout != Some((columns, state.monochrome)) {
        cache.entries.clear();
        cache.layout = Some((columns, state.monochrome));
    }
    cache.entries.resize_with(state.entries.len(), || None);
    let blank_row = Arc::new(Row {
        copy: None,
        line: Line::default(),
        tool: None,
        entry: None,
        gutter: None,
        toggle: None,
    });
    let mut rows: Vec<Arc<Row>> = Vec::new();
    // Keep the duration in history once the ready row moves to another turn.
    let entries = match state.entries.as_slice() {
        [prior @ .., Entry::TurnComplete { elapsed }]
            if duration_in_activity && Some(*elapsed) == state.last_elapsed =>
        {
            prior
        }
        all => all,
    };
    // Keep subsequent initialization errors below the submitted messages and in view.
    let mut previous_collapsed_tool = false;
    for (position, entry) in waiting.iter().chain(entries).enumerate() {
        let pending = position < waiting.len();
        let index = position.saturating_sub(waiting.len());
        if !matches!(entry, Entry::Superseded) {
            let consecutive_tools = previous_collapsed_tool && matches!(entry, Entry::Tool(_));
            if !rows.is_empty() && !consecutive_tools {
                rows.push(Arc::clone(&blank_row));
            }
            previous_collapsed_tool = matches!(entry, Entry::Tool(tool) if !tool.expanded);
        }
        match entry {
            Entry::Superseded => cache.entries[index] = None,
            Entry::User(text) => {
                if pending {
                    rows.extend(render_user_rows(
                        text,
                        columns,
                        p,
                        state.monochrome,
                        true,
                        index,
                        false,
                    ));
                } else {
                    let expanded = state.expanded_entries.contains(&index);
                    let slot = &mut cache.entries[index];
                    let hit = matches!(
                        slot,
                        Some(CachedEntry::User {
                            entry_index,
                            source,
                            expanded: cached_expanded,
                            ..
                        }) if *entry_index == index && source == text && *cached_expanded == expanded
                    );
                    if !hit {
                        let rendered = render_user_rows(
                            text,
                            columns,
                            p,
                            state.monochrome,
                            false,
                            index,
                            expanded,
                        );
                        *slot = Some(CachedEntry::User {
                            entry_index: index,
                            source: text.clone(),
                            expanded,
                            rows: rendered,
                        });
                    }
                    if let Some(CachedEntry::User { rows: cached, .. }) = slot {
                        rows.extend(cached.iter().cloned());
                    }
                }
            }
            Entry::Assistant(text) => {
                let expanded = state.expanded_entries.contains(&index);
                let slot = &mut cache.entries[index];
                let needs_new = !matches!(
                    slot,
                    Some(CachedEntry::Assistant(cached)) if cached.entry_index == index && cached.expanded == expanded
                );
                if needs_new {
                    *slot = Some(CachedEntry::Assistant(CachedAssistant {
                        entry_index: index,
                        expanded,
                        stream: crate::markdown::IncrementalTranscript::default(),
                        emitted_lines: 0,
                        committed_rows: Vec::new(),
                        tail_rows: Vec::new(),
                    }));
                }
                if let Some(CachedEntry::Assistant(cached)) = slot {
                    if cached.stream.source() != text.as_str() {
                        let update = cached
                            .stream
                            .update(text, markdown_theme(p, columns, expanded));
                        if update.reset {
                            cached.emitted_lines = 0;
                            cached.committed_rows.clear();
                        }
                        if !update.newly_committed.is_empty() {
                            let added_count = update.newly_committed.len();
                            let wrapped = wrap_assistant_lines(
                                update.newly_committed,
                                columns,
                                p,
                                index,
                                cached.emitted_lines,
                            );
                            cached.emitted_lines += added_count;
                            cached.committed_rows.extend(wrapped);
                        }
                        cached.tail_rows = wrap_assistant_lines(
                            update.tail,
                            columns,
                            p,
                            index,
                            cached.emitted_lines,
                        );
                    }
                    rows.extend(cached.committed_rows.iter().cloned());
                    rows.extend(cached.tail_rows.iter().cloned());
                }
            }
            Entry::TurnComplete { elapsed } => {
                let elapsed_bits = elapsed.to_bits();
                let slot = &mut cache.entries[index];
                let hit = matches!(
                    slot,
                    Some(CachedEntry::TurnComplete {
                        entry_index,
                        elapsed_bits: cached_bits,
                        ..
                    }) if *entry_index == index && *cached_bits == elapsed_bits
                );
                if !hit {
                    let duration = if *elapsed < 1.0 {
                        "<1s".into()
                    } else {
                        whole_duration(*elapsed)
                    };
                    let mut rendered = Vec::new();
                    append_with_gutter(
                        &mut rendered,
                        Line::styled(format!("Worked for {duration}"), p.muted()),
                        columns,
                        Span::raw("  "),
                        Span::raw("  "),
                        None,
                    );
                    *slot = Some(CachedEntry::TurnComplete {
                        entry_index: index,
                        elapsed_bits,
                        rows: finish_entry_rows(rendered, Some(index)),
                    });
                }
                if let Some(CachedEntry::TurnComplete { rows: cached, .. }) = slot {
                    rows.extend(cached.iter().cloned());
                }
            }
            Entry::Notice { text, .. } | Entry::ReasoningSummary(text) => {
                let error = matches!(entry, Entry::Notice { error: true, .. });
                let reasoning = matches!(entry, Entry::ReasoningSummary(_));
                let expanded = state.expanded_entries.contains(&index);
                let heading = reasoning.then(|| {
                    let chinese = state.hud.config.language == "zh";
                    let title = if chinese {
                        "推理摘要"
                    } else {
                        "Reasoning summary"
                    };
                    let available = columns.saturating_sub(2);
                    if expanded {
                        return fit(title, available);
                    }
                    let line_count = text.lines().count().max(1);
                    let unit = if chinese {
                        "行"
                    } else if line_count == 1 {
                        "line"
                    } else {
                        "lines"
                    };
                    let count_label = format!("{line_count} {unit}");
                    let separator = " · ";
                    let title_width =
                        available.saturating_sub(width(separator) + width(&count_label));
                    if title_width > 0 {
                        format!("{}{separator}{count_label}", fit(title, title_width))
                    } else if width(&count_label) <= available {
                        count_label
                    } else {
                        fit(&line_count.to_string(), available)
                    }
                });
                let text = if reasoning && !expanded { "" } else { text };
                let slot = &mut cache.entries[index];
                let hit = matches!(
                    slot,
                    Some(CachedEntry::Notice {
                        entry_index,
                        text: cached_text,
                        error: cached_error,
                        heading: cached_heading,
                        ..
                    }) if *entry_index == index && cached_text == text && *cached_error == error
                        && *cached_heading == heading
                );
                if !hit {
                    let mut rendered = Vec::new();
                    let summary_style = p.muted().add_modifier(Modifier::ITALIC);
                    if let Some(label) = heading.as_deref() {
                        rendered.push(Row {
                            line: Line::styled(label.to_owned(), summary_style),
                            copy: None,
                            tool: None,
                            entry: (!expanded).then_some(index),
                            gutter: Some(Span::styled(
                                if expanded { "▾ " } else { "▸ " },
                                p.muted(),
                            )),
                            toggle: Some(index),
                        });
                    }
                    let style = if reasoning {
                        summary_style
                    } else {
                        p.text().fg(if error { p.red } else { p.muted })
                    };
                    for (line_idx, line) in text.lines().enumerate() {
                        let prefix = if line_idx > 0 || reasoning {
                            "  "
                        } else if error {
                            "! "
                        } else {
                            "· "
                        };
                        append_with_gutter(
                            &mut rendered,
                            Line::styled(line.to_owned(), style),
                            columns,
                            Span::styled(prefix, style),
                            Span::styled("  ", style),
                            None,
                        );
                    }
                    *slot = Some(CachedEntry::Notice {
                        entry_index: index,
                        text: text.to_owned(),
                        error,
                        heading,
                        rows: finish_entry_rows(rendered, Some(index)),
                    });
                }
                if let Some(CachedEntry::Notice { rows: cached, .. }) = slot {
                    rows.extend(cached.iter().cloned());
                }
            }
            Entry::Tool(tool) => {
                let active = matches!(tool.status.as_str(), "pending" | "in_progress");
                let detail_expanded = state.expanded_entries.contains(&index);
                if active {
                    cache.entries[index] = None;
                    rows.extend(render_tool_rows(tool, columns, p, index, detail_expanded));
                } else {
                    let elapsed_bits = tool.elapsed.map(f64::to_bits);
                    let slot = &mut cache.entries[index];
                    let hit = matches!(
                        slot,
                        Some(CachedEntry::Tool {
                            entry_index,
                            id,
                            title,
                            status,
                            content,
                            diff,
                            expanded,
                            detail_expanded: cached_detail,
                            elapsed_bits: cached_elapsed,
                            ..
                        }) if *entry_index == index
                            && id == &tool.id
                            && title == &tool.title
                            && status == &tool.status
                            && content == &tool.content
                            && diff == &tool.diff
                            && *expanded == tool.expanded
                            && *cached_detail == detail_expanded
                            && *cached_elapsed == elapsed_bits
                    );
                    if !hit {
                        let rendered = render_tool_rows(tool, columns, p, index, detail_expanded);
                        *slot = Some(CachedEntry::Tool {
                            entry_index: index,
                            id: tool.id.clone(),
                            title: tool.title.clone(),
                            status: tool.status.clone(),
                            content: tool.content.clone(),
                            diff: tool.diff.clone(),
                            expanded: tool.expanded,
                            detail_expanded,
                            elapsed_bits,
                            rows: rendered,
                        });
                    }
                    if let Some(CachedEntry::Tool { rows: cached, .. }) = slot {
                        rows.extend(cached.iter().cloned());
                    }
                }
            }
        }
    }
    rows
}

#[cfg(test)]
pub(super) fn transcript_rows(state: &mut State, columns: usize, p: Palette) -> Vec<Row> {
    transcript_rows_shared(state, columns, p, false)
        .into_iter()
        .map(|row| (*row).clone())
        .collect()
}

pub(super) fn render_rows<R: Borrow<Row>>(
    frame: &mut Frame,
    area: Rect,
    rows: &[R],
    start: usize,
    hits: &mut Vec<(Rect, String)>,
    details: &mut Vec<(Rect, usize)>,
) {
    for (index, row) in rows
        .iter()
        .skip(start)
        .take(area.height as usize)
        .enumerate()
    {
        let row = row.borrow();
        let rect = Rect::new(area.x, area.y + index as u16, area.width, 1);
        let gutter_width = row
            .gutter
            .as_ref()
            .map_or(0, |span| width(&span.content) as u16)
            .min(rect.width);
        if let Some(gutter) = &row.gutter {
            line_at(
                frame,
                Rect::new(rect.x, rect.y, gutter_width, 1),
                Line::from(gutter.clone()),
            );
        }
        let content = Rect::new(
            rect.x + gutter_width,
            rect.y,
            rect.width.saturating_sub(gutter_width),
            1,
        );
        frame.render_widget(Block::default().style(row.line.style), content);
        line_at(frame, content, row.line.clone());
        if let Some(id) = &row.tool {
            hits.push((rect, id.clone()));
        }
        if let Some(index) = row.toggle {
            details.push((rect, index));
        }
    }
}

pub(super) fn search_row<R: Borrow<Row>>(rows: &[R], entry: usize, query: &str) -> Option<usize> {
    let start = rows
        .iter()
        .position(|row| row.borrow().entry == Some(entry))?;
    let mut text = String::new();
    let mut boundaries = Vec::new();
    for (index, row) in rows.iter().enumerate().skip(start) {
        let row = row.borrow();
        if row.entry != Some(entry) {
            break;
        }
        boundaries.push((text.len(), index));
        for span in &row.line.spans {
            text.push_str(&span.content);
        }
    }
    crate::search::match_range(&text, query)
        .and_then(|found| {
            boundaries
                .into_iter()
                .rev()
                .find(|(offset, _)| *offset <= found.start)
        })
        .map(|(_, index)| index)
        .or(Some(start))
}

pub(super) fn highlight(line: &mut Line<'static>, query: &str, p: Palette) {
    let text: String = line
        .spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect();
    let Some(found) = crate::search::match_range(&text, query) else {
        return;
    };
    highlight_range(line, found, p);
}

pub(super) fn highlight_range(line: &mut Line<'static>, found: std::ops::Range<usize>, p: Palette) {
    let mut offset = 0;
    let mut spans = Vec::new();
    for span in std::mem::take(&mut line.spans) {
        let end = offset + span.content.len();
        if offset < found.end && end > found.start {
            let left = found.start.saturating_sub(offset);
            let right = (found.end - offset).min(span.content.len());
            if left > 0 {
                spans.push(Span::styled(span.content[..left].to_owned(), span.style));
            }
            let style = if p.monochrome {
                span.style.add_modifier(Modifier::BOLD | Modifier::REVERSED)
            } else {
                span.style
                    .fg(Color::Black)
                    .bg(p.amber)
                    .add_modifier(Modifier::BOLD)
            };
            spans.push(Span::styled(span.content[left..right].to_owned(), style));
            if right < span.content.len() {
                spans.push(Span::styled(span.content[right..].to_owned(), span.style));
            }
        } else {
            spans.push(span);
        }
        offset = end;
    }
    line.spans = spans;
}

pub(super) fn highlight_rows<R: RowMut>(rows: &mut [R], query: &str, p: Palette) {
    let mut start = 0;
    while start < rows.len() {
        if rows[start].as_row().entry.is_none() {
            start += 1;
            continue;
        }
        let entry = rows[start].as_row().entry;
        let end = rows[start..]
            .iter()
            .position(|row| row.as_row().entry != entry)
            .map_or(rows.len(), |count| start + count);
        let mut text = String::new();
        let mut offsets = Vec::new();
        for row in &rows[start..end] {
            let from = text.len();
            for span in &row.as_row().line.spans {
                text.push_str(&span.content);
            }
            offsets.push(from..text.len());
        }
        let mut offset = 0;
        while let Some(found) = crate::search::match_range(&text[offset..], query) {
            let range = offset + found.start..offset + found.end;
            for (row, boundary) in rows[start..end].iter_mut().zip(&offsets) {
                if range.start < boundary.end && range.end > boundary.start {
                    highlight_range(
                        row.line_mut(),
                        range.start.saturating_sub(boundary.start)
                            ..range.end.min(boundary.end) - boundary.start,
                        p,
                    );
                }
            }
            offset = range.end;
        }
        start = end;
    }
}

/// Include enough neighboring text to recognize matches clipped by the viewport.
pub(super) fn highlight_visible_rows<R: RowMut>(
    rows: &mut [R],
    visible_start: usize,
    visible_end: usize,
    query: &str,
    p: Palette,
) {
    if visible_start >= visible_end || visible_start >= rows.len() || query.is_empty() {
        return;
    }
    let visible_end = visible_end.min(rows.len());
    let context_bytes = query.chars().count().saturating_mul(4);
    let row_bytes = |row: &Row| {
        row.line
            .spans
            .iter()
            .map(|span| span.content.len())
            .sum::<usize>()
            .max(1)
    };
    let mut start = visible_start;
    let mut bytes = 0;
    while start > 0
        && bytes < context_bytes
        && rows[start - 1].as_row().entry == rows[visible_start].as_row().entry
    {
        start -= 1;
        bytes = bytes.saturating_add(row_bytes(rows[start].as_row()));
    }
    let mut end = visible_end;
    bytes = 0;
    while end < rows.len()
        && bytes < context_bytes
        && rows[end].as_row().entry == rows[visible_end - 1].as_row().entry
    {
        bytes = bytes.saturating_add(row_bytes(rows[end].as_row()));
        end += 1;
    }
    highlight_rows(&mut rows[start..end], query, p);
}

pub(super) fn search_preview(text: &str, query: &str, columns: usize) -> String {
    let Some(found) = crate::search::match_range(text, query) else {
        return fit(text, columns);
    };
    let mut start = found.start;
    let mut used = 0;
    for (index, c) in text[..found.start].char_indices().rev() {
        used += c.width().unwrap_or(0);
        if used > columns / 3 {
            break;
        }
        start = index;
    }
    fit(
        &format!("{}{}", if start > 0 { "…" } else { "" }, &text[start..]),
        columns,
    )
}
