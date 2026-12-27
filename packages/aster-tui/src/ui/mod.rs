// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Terminal-native workspace rendering. Scroll positions are measured in wrapped rows.

use std::{
    borrow::Borrow,
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
};

use ratatui::{
    backend::Backend,
    layout::{Position, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Clear, Paragraph},
    Frame, Terminal,
};
use unicode_width::UnicodeWidthChar;

mod motion;
mod overlays;
mod transcript;

use crate::state::{clean, Entry, Overlay, Phase, State};
use crate::text_selection::{self, Document, Region, RowSource, ScrollTarget};
use overlays::*;
pub(crate) use transcript::TranscriptCache;
use transcript::*;

#[derive(Default)]
pub struct HitAreas {
    /// Timer redraws are requested only while an animation is visible.
    pub animation_interval: Option<std::time::Duration>,
    /// Desired hardware cursor, applied by `render` after the frame is written.
    pub cursor: Option<Position>,
    pub transcript: Rect,
    pub composer: Rect,
    /// Exact text viewport, excluding the composer border and prompt gutter.
    pub composer_text: Rect,
    pub query: Option<Rect>,
    pub sidebar: Rect,
    pub tool_rows: Vec<(Rect, String)>,
    pub detail_rows: Vec<(Rect, usize)>,
    pub session_rows: Vec<(Rect, String)>,
    pub choice_rows: Vec<(Rect, usize)>,
    pub attachment_preview: Vec<(Rect, usize)>,
    /// Visible original-image actions and thumbnail cells in the attachment panel.
    pub attachment_original: Vec<Rect>,
    /// Complete native context grid, excluding its notes and category legend.
    pub context_grid: Option<Rect>,
    /// Read-only context text viewport, excluding borders and the scroll indicator.
    pub context_content: Option<Rect>,
    /// Source-mapped text viewports, ordered from the screen fallback to the active reader.
    pub text_regions: Vec<Region>,
    pub overlay_area: Option<Rect>,
    /// Native graphics must remain outside text hit testing and highlighting.
    pub image_areas: Vec<Rect>,
    pub attachment_remove: Vec<(Rect, usize)>,
    pub attachment_overflow: Option<Rect>,
    pub attachment_undo: Option<Rect>,
    pub slash_rows: Vec<(Rect, usize)>,
    pub welcome_rows: Vec<(Rect, &'static str)>,
    pub hud_rows: Vec<(Rect, &'static str)>,
}

#[derive(Clone, Copy)]
struct Palette {
    monochrome: bool,
    bg: Color,
    panel: Color,
    fg: Color,
    muted: Color,
    faint: Color,
    accent: Color,
    suggestion: Color,
    green: Color,
    amber: Color,
    red: Color,
}

impl Palette {
    fn new(monochrome: bool) -> Self {
        if monochrome {
            return Self {
                monochrome,
                bg: Color::Reset,
                panel: Color::Reset,
                fg: Color::Reset,
                muted: Color::Reset,
                faint: Color::Reset,
                accent: Color::Reset,
                suggestion: Color::Reset,
                green: Color::Reset,
                amber: Color::Reset,
                red: Color::Reset,
            };
        }
        Self {
            monochrome,
            bg: Color::Reset,
            panel: Color::Reset,
            fg: Color::Reset,
            muted: Color::Reset,
            faint: Color::DarkGray,
            accent: Color::Reset,
            suggestion: Color::Rgb(99, 168, 248),
            green: Color::Rgb(147, 186, 133),
            amber: Color::Rgb(220, 186, 115),
            red: Color::Rgb(224, 130, 130),
        }
    }
    fn text(self) -> Style {
        Style::default().fg(self.fg).bg(self.bg)
    }
    fn muted(self) -> Style {
        self.text().fg(self.muted).add_modifier(Modifier::DIM)
    }
    fn accent(self) -> Style {
        self.text().fg(self.accent)
    }
    fn bold(self) -> Style {
        self.text().add_modifier(Modifier::BOLD)
    }
    fn selection(self) -> Style {
        if self.monochrome {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default().fg(self.fg).bg(Color::Rgb(56, 82, 116))
        }
    }
}

#[derive(Clone)]
struct Row {
    line: Line<'static>,
    copy: Option<RowSource>,
    tool: Option<String>,
    entry: Option<usize>,
    gutter: Option<Span<'static>>,
    /// An expansion control is clickable but is not part of searchable content.
    toggle: Option<usize>,
}

trait RowMut {
    fn as_row(&self) -> &Row;
    fn line_mut(&mut self) -> &mut Line<'static>;
}

impl RowMut for Row {
    fn as_row(&self) -> &Row {
        self
    }
    fn line_mut(&mut self) -> &mut Line<'static> {
        &mut self.line
    }
}

impl RowMut for Arc<Row> {
    fn as_row(&self) -> &Row {
        self
    }
    fn line_mut(&mut self) -> &mut Line<'static> {
        &mut Arc::make_mut(self).line
    }
}

fn width(text: &str) -> usize {
    text.chars().map(|c| c.width().unwrap_or(0)).sum()
}

fn fit(text: &str, cells: usize) -> String {
    if width(text) <= cells {
        return text.to_owned();
    }
    if cells == 0 {
        return String::new();
    }
    let mut result = String::new();
    let mut used = 0;
    for c in text.chars() {
        let w = c.width().unwrap_or(0);
        if used + w > cells - 1 {
            break;
        }
        result.push(c);
        used += w;
    }
    result.push('…');
    result
}

fn elapsed(seconds: f64) -> String {
    let centiseconds = (seconds * 100.0).round() as u64;
    if centiseconds < 6_000 {
        format!("{}.{:02}s", centiseconds / 100, centiseconds % 100)
    } else {
        format!(
            "{}m {:02}.{:02}s",
            centiseconds / 6_000,
            centiseconds / 100 % 60,
            centiseconds % 100
        )
    }
}

fn whole_duration(seconds: f64) -> String {
    let seconds = seconds.max(0.0) as u64;
    if seconds >= 3600 {
        format!(
            "{}h {}m {}s",
            seconds / 3600,
            seconds / 60 % 60,
            seconds % 60
        )
    } else if seconds >= 60 {
        format!("{}m {}s", seconds / 60, seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

fn inset(area: Rect, x: u16, y: u16) -> Rect {
    let x = x.min(area.width / 2);
    let y = y.min(area.height / 2);
    Rect::new(
        area.x + x,
        area.y + y,
        area.width.saturating_sub(2 * x),
        area.height.saturating_sub(2 * y),
    )
}

fn line_at(frame: &mut Frame, area: Rect, line: Line<'_>) {
    if area.width > 0 && area.height > 0 {
        frame.render_widget(
            Paragraph::new(line),
            Rect::new(area.x, area.y, area.width, 1),
        );
    }
}

fn pair(frame: &mut Frame, area: Rect, left: &str, right: &str, style: Style, muted: Style) {
    let right_width = width(right).min((area.width / 2) as usize);
    let available = area.width as usize;
    if available < 42 || right.is_empty() {
        line_at(frame, area, Line::styled(fit(left, available), style));
        return;
    }
    let left = fit(left, available.saturating_sub(right_width + 2));
    let right = fit(right, right_width);
    let gap = available.saturating_sub(width(&left) + width(&right));
    line_at(
        frame,
        area,
        Line::from(vec![
            Span::styled(left, style),
            Span::raw(" ".repeat(gap)),
            Span::styled(right, muted),
        ]),
    );
}

fn activity_status(state: &State) -> &str {
    if state.phase != Phase::Busy || state.active_turn_id.is_none() {
        return &state.status;
    }
    // The plan already has its own row. Keep the live action visible on narrow screens.
    let status = state.tasks["currentTask"]
        .as_str()
        .and_then(|task| state.status.strip_prefix(task))
        .and_then(|rest| rest.strip_prefix(" · "))
        .unwrap_or(&state.status);
    if state.streaming_entry.is_some()
        && matches!(
            status,
            "Waiting for model"
                | "Preparing reply"
                | "Response ready"
                | "Processing response"
                | "Working…"
        )
    {
        "Streaming reply"
    } else if status.starts_with("Running command: ") {
        // The full command, including multiline arguments, belongs on its card.
        "Running command"
    } else {
        status
    }
}

const FULL_STATUS_WIDTH: u16 = 42;
const RIGHT_ACTIONS_WIDTH: u16 = 64;

fn activity_status_line(
    area: Rect,
    label: &str,
    compact_label: &str,
    elapsed: Option<&str>,
    actions: &[(&str, &str, &str, &str)],
    status_style: Style,
    muted_style: Style,
) -> Line<'static> {
    let available = area.width as usize;
    if area.width >= RIGHT_ACTIONS_WIDTH {
        let full_action_width = actions
            .iter()
            .map(|(key, label, _, _)| width(&format!("[{key}] {label}")))
            .sum::<usize>()
            + actions.len().saturating_sub(1) * 2;
        let use_compact = full_action_width > available / 2;
        let action_text = actions
            .iter()
            .map(|(_, _, compact, _)| *compact)
            .collect::<Vec<_>>()
            .join(" · ");
        let right_width = if use_compact {
            width(&action_text)
        } else {
            full_action_width
        };
        let left_width = available.saturating_sub(right_width + 2);
        let elapsed_width = elapsed.map_or(0, |text| width(text) + 3);
        let left = fit(label, left_width.saturating_sub(elapsed_width));
        let gap = available.saturating_sub(width(&left) + elapsed_width + right_width);
        let mut spans = vec![Span::styled(left, status_style)];
        if let Some(elapsed) = elapsed {
            spans.push(Span::styled(" · ", muted_style));
            spans.push(Span::styled(elapsed.to_owned(), muted_style));
        }
        if !actions.is_empty() {
            spans.push(Span::raw(" ".repeat(gap)));
        }
        if !actions.is_empty() {
            if use_compact {
                spans.push(Span::styled(action_text, status_style));
            } else {
                for (index, (key, label, _, _)) in actions.iter().enumerate() {
                    if index > 0 {
                        spans.push(Span::raw("  "));
                    }
                    spans.push(Span::styled(format!("[{key}]"), status_style));
                    spans.push(Span::raw(" "));
                    spans.push(Span::styled((*label).to_owned(), muted_style));
                }
            }
        }
        return Line::from(spans);
    }

    let label = if area.width < FULL_STATUS_WIDTH {
        compact_label
    } else {
        label
    };
    let action_text = actions
        .iter()
        .map(|(_, _, compact, small)| if available < 30 { *small } else { *compact })
        .collect::<Vec<_>>()
        .join(" · ");
    let elapsed_text = elapsed;
    let action_text = fit(&action_text, available);
    let action_width = width(&action_text);
    let min_label_width = width(label).min(4);
    let show_elapsed = elapsed_text.is_some_and(|text| {
        min_label_width
            + usize::from(!label.is_empty()) * 3
            + width(text)
            + usize::from(!action_text.is_empty()) * 3
            + action_width
            <= available
    });
    let reserved = action_width
        + usize::from(!action_text.is_empty() && !label.is_empty()) * 3
        + if show_elapsed {
            elapsed_text.map_or(0, |text| width(text) + usize::from(!label.is_empty()) * 3)
        } else {
            0
        };
    let label = fit(label, available.saturating_sub(reserved));
    let mut spans = Vec::new();
    if !label.is_empty() {
        spans.push(Span::styled(label, status_style));
    }
    if show_elapsed {
        if !spans.is_empty() {
            spans.push(Span::styled(" · ", muted_style));
        }
        spans.push(Span::styled(elapsed_text.unwrap().to_owned(), muted_style));
    }
    if !action_text.is_empty() {
        if !spans.is_empty() {
            spans.push(Span::styled(" · ", muted_style));
        }
        spans.push(Span::styled(action_text, status_style));
    }
    Line::from(spans)
}

pub(crate) fn wrap(line: Line<'static>, max_width: usize) -> Vec<Line<'static>> {
    text_selection::wrap(line, max_width)
        .into_iter()
        .map(|fragment| fragment.line)
        .collect()
}

fn append(rows: &mut Vec<Row>, line: Line<'static>, columns: usize, tool: Option<&str>) {
    rows.extend(
        text_selection::wrap(line, columns)
            .into_iter()
            .map(|fragment| Row {
                line: fragment.line,
                copy: Some(fragment.source),
                tool: tool.map(str::to_owned),
                entry: None,
                gutter: None,
                toggle: None,
            }),
    );
}

fn append_with_gutter(
    rows: &mut Vec<Row>,
    line: Line<'static>,
    columns: usize,
    gutter: Span<'static>,
    continuation: Span<'static>,
    tool: Option<&str>,
) {
    let available = columns.saturating_sub(width(&gutter.content) + 1).max(1);
    for (index, fragment) in text_selection::wrap(line, available)
        .into_iter()
        .enumerate()
    {
        rows.push(Row {
            line: fragment.line,
            copy: Some(fragment.source),
            tool: tool.map(str::to_owned),
            entry: None,
            gutter: Some(if index == 0 {
                gutter.clone()
            } else {
                continuation.clone()
            }),
            toggle: None,
        });
    }
}

fn row_source(row: &Row) -> RowSource {
    row.copy.clone().unwrap_or_else(|| {
        RowSource::whole(
            row.line
                .spans
                .iter()
                .map(|span| span.content.as_ref())
                .collect(),
        )
    })
}

fn text_region<R: Borrow<Row>>(
    state: &mut State,
    id: u16,
    area: Rect,
    rows: &[R],
    top: usize,
    max_top: usize,
    scroll: Option<ScrollTarget>,
) -> Region {
    let mut signature = DefaultHasher::new();
    area.width.hash(&mut signature);
    let mut previous: Option<&RowSource> = None;
    for row in rows {
        let row = row.borrow();
        row.gutter
            .as_ref()
            .map_or(0, |span| width(&span.content))
            .hash(&mut signature);
        if let Some(source) = row.copy.as_ref() {
            source.text[source.range.clone()].hash(&mut signature);
            source.columns.hash(&mut signature);
            previous
                .is_some_and(|previous| {
                    std::sync::Arc::ptr_eq(&previous.text, &source.text)
                        && previous.range.end == source.range.start
                        && source.range.start > 0
                })
                .hash(&mut signature);
        } else {
            for span in &row.line.spans {
                span.content.hash(&mut signature);
            }
            false.hash(&mut signature);
        }
        previous = row.copy.as_ref();
    }
    let document = state.reading_cache.get(id, signature.finish(), || {
        Document::new(
            rows.iter().map(|row| {
                let row = row.borrow();
                (
                    row_source(row),
                    row.gutter.as_ref().map_or(0, |span| width(&span.content)),
                )
            }),
            usize::from(area.width),
        )
    });
    Region {
        id,
        area,
        top,
        max_top,
        scroll,
        document,
        excluded: Vec::new(),
    }
}

fn session_header(state: &State, columns: usize, p: Palette) -> Vec<Line<'static>> {
    let directory = clean(&state.workspace);
    let prompt = if p.monochrome { p.fg } else { motion::PEACH };
    vec![
        Line::default(),
        Line::from(vec![
            Span::styled(fit("  >_", columns), p.bold().fg(prompt)),
            Span::styled(fit(" Aster", columns.saturating_sub(4)), p.bold()),
            Span::styled(
                fit(
                    &format!(" (v{})", clean(&state.app_version)),
                    columns.saturating_sub(10),
                ),
                p.muted(),
            ),
        ]),
        Line::styled(fit(&format!("     {directory}"), columns), p.muted()),
    ]
}

fn welcome_lines(state: &State, area: Rect, p: Palette) -> Vec<Line<'static>> {
    let columns = area.width as usize;
    let mut lines = session_header(state, columns, p);
    let compact = columns < 102;
    let hint = if columns >= 102 {
        "  To get started, describe a task or try a command."
    } else {
        "  To get started, describe a task."
    };
    let command_style = if p.monochrome {
        p.bold()
    } else {
        p.text().fg(motion::LILAC)
    };
    let description_style = if p.monochrome {
        p.muted()
    } else {
        p.text().fg(Color::Rgb(164, 161, 182))
    };
    if area.height >= 11 {
        lines.push(Line::default());
        lines.push(Line::styled(fit(hint, columns), p.text()));
    }
    if area.height >= 9 {
        lines.push(Line::default());
    }
    for (name, short) in [
        ("/status", "Session and workspace"),
        ("/permissions", "Approval mode"),
        ("/model", "Model and reasoning"),
        ("/sessions", "Resume a conversation"),
        ("/help", "Keyboard shortcuts"),
    ] {
        if let Some(command) = state.commands.iter().find(|command| command.name == name) {
            let description = if compact {
                short.to_owned()
            } else {
                clean(&command.description)
            };
            let prefix = fit(&format!("  {name:<14}"), columns);
            lines.push(Line::from(vec![
                Span::styled(prefix, command_style),
                Span::styled(
                    fit(&description, columns.saturating_sub(16)),
                    description_style,
                ),
            ]));
        }
    }
    lines
}

pub fn render<B: Backend>(
    terminal: &mut Terminal<B>,
    state: &mut State,
) -> Result<HitAreas, B::Error> {
    // Showing a Frame cursor before moving it during timer redraws
    // that briefly exposes the cursor at the last updated digit. Keep hardware
    // cursor ownership here, including positioning for IME candidate windows.
    terminal.hide_cursor()?;
    let mut hits = HitAreas::default();
    terminal.draw(|frame| hits = draw(frame, state))?;
    if let Some(position) = hits.cursor {
        terminal.set_cursor_position(position)?;
        terminal.show_cursor()?;
    }
    Ok(hits)
}

/// Paint cells and return layout positions; use `render` to present a live frame.
pub fn draw(frame: &mut Frame, state: &mut State) -> HitAreas {
    let p = Palette::new(state.monochrome);
    let screen = frame.area();
    let context_image = state.overlay == Some(Overlay::Context)
        && state.context_view.is_none()
        && state
            .context_snapshot
            .as_ref()
            .is_some_and(|snapshot| snapshot.used.is_some() && snapshot.window.is_some());
    if state.monochrome
        || state.terminal_graphics.sixel_cell_pixels().is_none()
        || state.overlay.is_some()
            && !(context_image
                || state.selected_attachment().is_some_and(|attachment| {
                    attachment.is_image() && attachment.mime_type() == "image/png"
                }))
        || screen.width < 4
        || screen.height < 3
    {
        state.terminal_image.hide();
    }
    frame.render_widget(Block::default().style(p.text()), screen);
    if screen.width < 4 || screen.height < 3 {
        return HitAreas::default();
    }
    let available = screen;
    let rail_width = if state.show_sidebar && screen.width >= 104 && screen.height >= 20 {
        28
    } else {
        0
    };
    let rail_space = if rail_width > 0 { rail_width + 3 } else { 0 };
    let inner = Rect::new(
        available.x,
        available.y,
        available.width.saturating_sub(rail_space),
        available.height,
    );
    let header_height = 0;
    let waiting_messages = showing_waiting_messages(state);
    let queue_height =
        u16::from(!state.preparing() && !state.queued.is_empty() && screen.height >= 12);
    let attachment_height = u16::from(
        (screen.height >= 8 && (!state.attachments.is_empty() || state.can_undo_attachment()))
            || (screen.height >= 14 && (state.attachment_loading || state.recovery.is_some())),
    );
    let steps = state.tasks["steps"].as_array();
    let jobs = state.tasks["jobs"].as_array();
    let mut plan_height = u16::from(
        screen.height >= 16
            && (steps.is_some_and(|items| !items.is_empty())
                || jobs.is_some_and(|items| !items.is_empty())),
    );
    let activity_height = u16::from(
        screen.height >= 8
            && ((state.hud.config.layout == crate::hud::Layout::Expanded
                || (state.busy() && (!state.preparing() || !state.queued.is_empty())))
                || state.phase == Phase::Failed
                || (!state.queued.is_empty() && queue_height == 0)
                || (state.hud.config.layout != crate::hud::Layout::Codex
                    && !state.preparing()
                    && state.last_elapsed.is_some())
                || state.exit_confirmation.is_some()),
    );
    let gap = u16::from(screen.height >= 12);
    let fixed_footer = 1;
    let above = queue_height + attachment_height + plan_height + activity_height + gap;
    let welcome_screen = (state.preparing() || state.phase == Phase::Ready)
        && state.entries.is_empty()
        && state.queued.is_empty();
    let hud_min = u16::from(
        screen.height >= 6
            && state.hud.config.layout != crate::hud::Layout::Hidden
            && !state.hud.config.elements.is_empty(),
    );
    let body_reserve = if welcome_screen && screen.height >= 6 {
        (if screen.height >= 24 { 6 } else { 4 }).min(
            screen
                .height
                .saturating_sub(header_height + fixed_footer + above + 1 + hud_min),
        )
    } else if screen.height >= 24 {
        6
    } else if screen.height >= 12 {
        2
    } else {
        u16::from(screen.height >= 6)
    };
    let editor_width = inner.width.saturating_sub(2);
    let composer_height =
        (crate::composer::row_count(&state.editor, editor_width as usize).min(8) as u16 + 2)
            .min(
                screen
                    .height
                    .saturating_sub(header_height + fixed_footer + above + body_reserve + hud_min),
            )
            .max(1);
    let hud_budget = screen
        .height
        .saturating_sub(header_height + fixed_footer + above + body_reserve + composer_height)
        as usize;
    // Compact conversations keep status small; expanded layouts honor the configured rows.
    let hud_budget = if !welcome_screen && state.hud.config.layout == crate::hud::Layout::Compact {
        hud_budget
            .min(3)
            .min(usize::from((screen.height / 8).max(1)))
    } else {
        hud_budget
    };
    let activity = activity_status(state);
    let status_in_activity = activity_height > 0
        && !state.preparing()
        && state.exit_confirmation.is_none()
        && steps.is_none_or(|items| items.is_empty())
        && {
            let mut fields = ["currentTask", "waitReason"]
                .into_iter()
                .filter_map(|key| state.tasks[key].as_str())
                .map(clean)
                .filter(|text| !text.is_empty());
            match (fields.next(), fields.next()) {
                (Some(text), None) if text == state.status => {
                    matches!(
                        activity,
                        "Running command" | "Waiting for model" | "Streaming reply"
                    ) || width(state.activity_label(activity)) + 32 <= inner.width as usize
                }
                (Some(text), None) if activity == "Streaming reply" => {
                    matches!(
                        text.as_str(),
                        "Waiting for model" | "Preparing reply" | "Processing response"
                    )
                }
                (Some(text), None) if state.status == "Request failed" => text == "Response failed",
                _ => false,
            }
        };
    let (hud_rows, tools_column) =
        crate::hud::rows_for_screen(state, inner.width as usize, hud_budget, status_in_activity);
    if (steps.is_none_or(|items| items.is_empty())
        || hud_rows.iter().any(|row| row.element == "tasks"))
        && (jobs.is_none_or(|items| items.is_empty())
            || hud_rows.iter().any(|row| row.element == "agents"))
    {
        plan_height = 0;
    }
    let plan_in_hud = hud_rows.iter().any(|row| row.element == "tasks");
    let jobs_in_hud = hud_rows.iter().any(|row| row.element == "agents");
    let footer_height = fixed_footer + hud_rows.len() as u16;
    let composer_y = screen
        .height
        .saturating_sub(composer_height + footer_height);
    let body = Rect::new(
        inner.x,
        header_height,
        inner.width,
        composer_y.saturating_sub(
            header_height + queue_height + activity_height + attachment_height + plan_height + gap,
        ),
    );
    let transcript = body;
    let rail = Rect::new(
        body.right() + if rail_width > 0 { 3 } else { 0 },
        body.y,
        rail_width,
        body.height,
    );
    let composer = Rect::new(inner.x, composer_y, inner.width, composer_height);
    let mut hits = HitAreas {
        transcript,
        composer,
        sidebar: rail,
        ..HitAreas::default()
    };
    let mut motion = motion::Motion::default();
    let confirming_exit = state.exit_confirmation.is_some();
    let elapsed = if confirming_exit || state.preparing() {
        None
    } else {
        state
            .started
            .map(|t| t.elapsed().as_secs_f64())
            .or(state.last_elapsed)
            .map(whole_duration)
    };
    let show_ready = activity_height > 0
        && state.phase == Phase::Ready
        && state.status == "Ready"
        && !confirming_exit
        && state.queued.is_empty()
        && state.hud.config.layout != crate::hud::Layout::Codex
        && usize::from(inner.width)
            >= width("✓ Ready") + elapsed.as_deref().map_or(0, |time| width(time) + 3);
    if state.entries.is_empty() && !waiting_messages {
        state.transcript_cache = TranscriptCache::default();
        if welcome_screen {
            let lines = welcome_lines(state, transcript, p);
            motion.welcome(transcript, &lines);
            frame.render_widget(Paragraph::new(lines), transcript);
        }
    } else {
        let mut header_rows = Vec::new();
        for line in session_header(state, transcript.width as usize, p) {
            append(&mut header_rows, line, transcript.width as usize, None);
        }
        let mut rows: Vec<Arc<Row>> = header_rows.into_iter().map(Arc::new).collect();
        rows.extend(transcript_rows_shared(
            state,
            transcript.width as usize,
            p,
            show_ready && elapsed.is_some(),
        ));
        // Keep the viewed rows steady while new output arrives below them.
        // Width changes intentionally reflow relative to the newest output.
        let selecting = state
            .reading_selection
            .pinning_transcript(&state.text_scope());
        if state.scroll > 0 || selecting {
            if let Some((previous, width)) = state.rendered_rows {
                if width == transcript.width {
                    state.scroll = state
                        .scroll
                        .saturating_add(rows.len())
                        .saturating_sub(previous);
                }
            }
        }
        state.rendered_rows = Some((rows.len(), transcript.width));
        let max = rows.len().saturating_sub(transcript.height as usize);
        state.scroll = state.scroll.min(max);
        if let Some(index) = state.focus_entry.take() {
            if let Some(target) = search_row(&rows, index, &state.search_highlight) {
                state.scroll = max.saturating_sub(target.saturating_sub(1));
            }
        }
        let start = max.saturating_sub(state.scroll);
        if !state.search_highlight.is_empty() {
            let end = (start + transcript.height as usize).min(rows.len());
            highlight_visible_rows(&mut rows, start, end, &state.search_highlight, p);
        }
        render_rows(
            frame,
            transcript,
            &rows,
            start,
            &mut hits.tool_rows,
            &mut hits.detail_rows,
        );
        if state.phase == Phase::Busy && state.scroll == 0 && !selecting {
            motion.transcript(state, transcript, &rows[start..]);
        }
        for (offset, row) in rows
            .iter()
            .skip(start)
            .take(transcript.height as usize)
            .enumerate()
        {
            if let Some(index) = row
                .entry
                .filter(|index| matches!(state.entries.get(*index), Some(Entry::User(_))))
            {
                hits.detail_rows.push((
                    Rect::new(
                        transcript.x,
                        transcript.y + offset as u16,
                        transcript.width,
                        1,
                    ),
                    index,
                ));
            }
        }
        // A newly appearing scroll indicator must not replace text under a captured drag.
        let show_indicator = transcript.height > 0
            && state
                .reading_selection
                .transcript_viewport(&state.text_scope())
                .filter(|area| area.width == transcript.width)
                .map_or(state.scroll > 0, |area| {
                    area.height == transcript.height.saturating_sub(1)
                });
        if show_indicator {
            let text = format!(
                " ↑ {} rows above latest · Ctrl+End to follow ",
                state.scroll
            );
            line_at(
                frame,
                Rect::new(transcript.x, transcript.bottom() - 1, transcript.width, 1),
                Line::styled(
                    fit(&text, transcript.width as usize),
                    p.accent().bg(p.panel),
                ),
            );
            hits.tool_rows
                .retain(|(rect, _)| rect.y != transcript.bottom() - 1);
            hits.detail_rows
                .retain(|(rect, _)| rect.y != transcript.bottom() - 1);
        }
        hits.text_regions.push(text_region(
            state,
            text_selection::TRANSCRIPT,
            Rect::new(
                transcript.x,
                transcript.y,
                transcript.width,
                transcript.height.saturating_sub(u16::from(show_indicator)),
            ),
            &rows,
            start,
            max,
            Some(ScrollTarget::Transcript),
        ));
    }
    sidebar(frame, rail, state, p, &mut hits);
    if plan_height > 0 {
        let steps = state.tasks["steps"].as_array();
        let completed = steps
            .into_iter()
            .flatten()
            .filter(|step| step["status"] == "completed")
            .count();
        let total = if plan_in_hud {
            0
        } else {
            steps.map_or(0, Vec::len)
        };
        let running = state.tasks["jobs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|job| job["status"] == "running")
            .count();
        let current = clean(state.tasks["currentTask"].as_str().unwrap_or(""));
        let label = if total > 0 {
            format!("Plan {completed}/{total} · {current}")
        } else {
            "Background work".into()
        };
        let label = if running > 0 && !jobs_in_hud {
            format!("{label} · {running} running")
        } else {
            label
        };
        pair(
            frame,
            Rect::new(
                inner.x,
                composer_y - queue_height - activity_height - attachment_height - plan_height,
                inner.width,
                1,
            ),
            &label,
            "Alt+T tasks",
            p.accent(),
            p.muted(),
        );
    }
    if attachment_height > 0 {
        attachment_row(
            frame,
            state,
            Rect::new(
                inner.x,
                composer_y - queue_height - activity_height - attachment_height,
                inner.width,
                1,
            ),
            p,
            &mut hits,
        );
    }
    if queue_height > 0 {
        let y = composer_y - queue_height - activity_height;
        let next = state
            .queued
            .front()
            .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
            .unwrap_or_default();
        let label = format!(
            "{} {} queued · {next}",
            if state.queue_paused { "Ⅱ" } else { "↳" },
            state.queued.len(),
        );
        pair(
            frame,
            Rect::new(inner.x, y, inner.width, 1),
            &label,
            if inner.width < 70 {
                ""
            } else if state.queue_paused {
                "Paused · Ctrl+E manage"
            } else {
                "Ctrl+E manage"
            },
            p.accent(),
            p.muted(),
        );
    }
    let composer_foreground = if state.monochrome {
        Color::Reset
    } else {
        Color::Rgb(238, 238, 238)
    };
    let composer_style = p.text().fg(composer_foreground).bg(if state.monochrome {
        Color::Reset
    } else if state.hud.config.layout == crate::hud::Layout::Band {
        Color::Rgb(33, 32, 43)
    } else {
        Color::Rgb(41, 41, 41)
    });
    let composer_input_style = if !state.monochrome
        && state
            .editor
            .lines()
            .first()
            .is_some_and(|line| line.trim_start().starts_with('/'))
    {
        composer_style.fg(p.suggestion)
    } else {
        composer_style
    };
    frame.render_widget(Block::default().style(composer_style), composer);
    let mut band_source = Vec::new();
    for (index, row) in hud_rows.into_iter().enumerate() {
        let area = Rect::new(inner.x, composer.bottom() + index as u16, inner.width, 1);
        if let Some(split) = tools_column.filter(|_| row.element == "tokens") {
            let tools = Rect::new(area.x + split, area.y, area.width - split, 1);
            hits.hud_rows.push((
                Rect {
                    width: split,
                    ..area
                },
                row.command,
            ));
            hits.hud_rows.push((tools, "/tools"));
        } else {
            hits.hud_rows.push((area, row.command));
        }
        let mut source = Vec::new();
        append(&mut source, row.line.clone(), area.width as usize, None);
        let region = 100
            + crate::hud::config::ELEMENTS
                .iter()
                .position(|name| *name == row.element)
                .unwrap_or(99) as u16;
        if state.hud.config.layout == crate::hud::Layout::Band {
            band_source.extend(source);
        } else {
            hits.text_regions
                .push(text_region(state, region, area, &source, 0, 0, None));
        }
        line_at(frame, area, row.line);
    }
    if !band_source.is_empty() {
        let area = Rect::new(
            inner.x,
            composer.bottom(),
            inner.width,
            band_source.len() as u16,
        );
        hits.text_regions
            .push(text_region(state, 100, area, &band_source, 0, 0, None));
    }
    state.editor.set_block(Block::default());
    state.editor.set_style(composer_input_style);
    state
        .editor
        .set_selection_style(p.selection().fg(composer_foreground));
    state.editor.set_cursor_line_style(composer_input_style);
    state
        .editor
        .set_placeholder_text(if state.started.is_some() || waiting_messages {
            "Tell Aster what to do next"
        } else {
            "Ask Aster to do anything"
        });
    state
        .editor
        .set_placeholder_style(composer_style.add_modifier(Modifier::DIM));
    let content = Rect::new(
        composer.x,
        composer.y + u16::from(composer.height > 1),
        composer.width,
        composer
            .height
            .saturating_sub(2)
            .max(1)
            .min(composer.height),
    );
    let gutter = 2.min(content.width);
    let editor_area = Rect::new(
        content.x + gutter,
        content.y,
        content.width.saturating_sub(gutter),
        content.height,
    );
    hits.composer_text = editor_area;
    if gutter > 0 {
        let prompt = if state.hud.config.layout == crate::hud::Layout::Band && !p.monochrome {
            composer_style.fg(motion::PEACH)
        } else {
            composer_style
        };
        line_at(
            frame,
            Rect::new(content.x, content.y, 1, 1),
            Line::styled("›", prompt.add_modifier(Modifier::BOLD)),
        );
    }
    hits.cursor = crate::composer::draw(
        frame,
        editor_area,
        &mut state.editor,
        &mut state.composer,
        state.overlay.is_none(),
    );
    // Ready describes whether another prompt can be sent, not the outcome of the last one.
    let (marker, color) = match (state.phase, state.status.as_str()) {
        (Phase::Failed, _) | (Phase::Ready, "Request failed") => ("!", p.red),
        (Phase::Ready, "Request stopped") => ("!", p.amber),
        (Phase::Ready, "Cancelled") => ("−", p.muted),
        (Phase::Ready, _) => ("✓", p.green),
        (Phase::Connecting | Phase::Preparing, _) => ("●", p.muted),
        (Phase::Cancelling, _) => ("●", p.amber),
        (Phase::Busy, _) => ("●", p.suggestion),
        (Phase::Closing, _) => ("●", p.accent),
    };
    let activity_status = state.activity_label(activity_status(state));
    let exit_hint = if inner.width >= 36 {
        "Press Ctrl+C again within 2s to exit"
    } else if inner.width >= 26 {
        "Ctrl+C again (2s) to exit"
    } else {
        "Ctrl+C again to exit"
    };
    let (mut status, compact_status) = if confirming_exit {
        (exit_hint.to_owned(), exit_hint.to_owned())
    } else if state.preparing() {
        let count = state.queued.len();
        if inner.width < FULL_STATUS_WIDTH {
            let label = match (state.queue_paused, count) {
                (true, 0 | 1) => "Paused".into(),
                (true, _) => format!("{count} paused"),
                (false, 0 | 1) if state.phase == Phase::Connecting => "Connecting…".into(),
                (false, 0 | 1) => "Starting".into(),
                (false, _) => format!("{count} waiting"),
            };
            (label.clone(), label)
        } else {
            let label = if state.queue_paused {
                "Sending paused"
            } else if state.phase == Phase::Connecting {
                "Connecting…"
            } else {
                "Starting conversation…"
            };
            let mut text = label.to_owned();
            if count > 1 {
                text.push_str(&format!(" · {count} messages"));
            }
            (text, label.to_owned())
        }
    } else {
        let label = format!("{marker} {activity_status}");
        let compact = match (state.phase, activity_status) {
            (Phase::Cancelling, _) => "Stopping",
            (Phase::Failed, _) | (Phase::Ready, "Request failed") => "! Failed",
            (Phase::Ready, "Request stopped") => "! Stopped",
            (Phase::Ready, "Cancelled") => "− Cancelled",
            (_, "Streaming reply") => "Streaming",
            (_, "Running command" | "Running Python") => "Running",
            _ => activity_status,
        }
        .to_owned();
        (label, compact)
    };
    let mut actions = Vec::new();
    let queue_status = if !confirming_exit
        && !state.preparing()
        && !state.queued.is_empty()
        && queue_height == 0
    {
        format!(
            " · {} queued{}",
            state.queued.len(),
            if state.queue_paused { " (paused)" } else { "" }
        )
    } else {
        String::new()
    };
    status.push_str(&queue_status);
    if !confirming_exit && state.overlay.is_none() {
        if state.preparing() {
            actions.push(("Esc", "Edit", "Esc edit", "Esc edit"));
            if inner.width >= 70 {
                actions.push(("Ctrl+E", "Queue", "Ctrl+E", "Ctrl+E"));
            }
        } else if state.phase == Phase::Cancelling {
            actions.push(("Ctrl+C", "twice to exit", "Ctrl+C x2", "Ctrl+C x2"));
        } else if state.can_cancel() {
            actions.push(("Esc", "Stop", "Esc stop", "Esc"));
        }
        if !state.preparing() && !state.queued.is_empty() && queue_height == 0 && actions.len() < 2
        {
            actions.push(("Ctrl+E", "Manage", "Ctrl+E manage", "Ctrl+E"));
        }
    }
    if activity_height > 0 {
        let status_style = p.text().fg(color).add_modifier(Modifier::BOLD);
        let area = Rect::new(inner.x, composer_y - 1, inner.width, 1);
        let line = if state.hud.config.layout == crate::hud::Layout::Codex
            && area.width >= 32
            && !state.preparing()
            && !confirming_exit
        {
            let mut detail = queue_status;
            if state.can_cancel() {
                detail.push_str(&format!(
                    " ({} • esc to interrupt)",
                    elapsed.as_deref().unwrap_or("0s")
                ));
            }
            let label = format!("• {}", activity_status.trim_end_matches('…'));
            let label = fit(&label, (area.width as usize).saturating_sub(width(&detail)));
            Line::from(vec![
                Span::styled(label, p.text()),
                Span::styled(detail, p.muted()),
            ])
        } else if show_ready {
            motion.ready(area, elapsed.as_deref(), p)
        } else {
            activity_status_line(
                area,
                &status,
                &compact_status,
                elapsed.as_deref(),
                &actions,
                status_style,
                p.muted(),
            )
        };
        if state.busy() && !(state.preparing() && state.queue_paused) {
            motion.activity(area, &line, state.hud.config.layout);
        }
        line_at(frame, area, line);
    }
    let choices = state.slash_choices();
    if !choices.is_empty() {
        slash_menu(frame, state, body, p, &mut hits);
    }
    let footer = Rect::new(inner.x, screen.height - 1, inner.width, 1);
    if state
        .reading_selection
        .selected_text(&state.text_scope())
        .is_some()
    {
        shortcuts(
            frame,
            footer,
            &[
                ("Ctrl+C", "copy again"),
                ("Drag", "select & copy"),
                ("F1", "help"),
            ],
            p,
        );
    } else if !choices.is_empty() {
        shortcuts(
            frame,
            footer,
            &[
                ("↑↓", "select"),
                ("Tab", "complete"),
                (
                    "Enter",
                    if state.slash_choice_fills_draft(
                        &choices[state.slash_selected.min(choices.len() - 1)],
                    ) {
                        "complete"
                    } else {
                        "run"
                    },
                ),
                ("Esc", "close"),
            ],
            p,
        );
    } else if state.overlay == Some(Overlay::Context) && state.context_view.is_some() {
        shortcuts(
            frame,
            footer,
            &[
                ("Drag", "select & copy"),
                ("Ctrl+C", "copy again"),
                ("Esc", "back"),
            ],
            p,
        );
    } else if state.overlay.is_some() {
        shortcuts(
            frame,
            footer,
            &[
                (
                    "Esc",
                    if state.overlay == Some(Overlay::Approval) {
                        "reject execution"
                    } else {
                        "close panel"
                    },
                ),
                ("Drag", "select & copy"),
                ("Ctrl+C twice", "exit"),
            ],
            p,
        );
    } else if state
        .editor
        .selection_range()
        .is_some_and(|(start, end)| start != end)
    {
        let mut items = vec![("Ctrl+C", "copy"), ("Ctrl+X", "cut")];
        if state.can_undo_attachment() {
            items.push(("Ctrl+Z", "undo attachment"));
        }
        items.push(("F1", "help"));
        shortcuts(frame, footer, &items, p);
    } else if state.hud.config.layout == crate::hud::Layout::Codex
        && state.attachments.is_empty()
        && !state.can_undo_attachment()
    {
        let mut hint = if state.editor.lines() == [""]
            && state.entries.is_empty()
            && state.queued.is_empty()
            && !state.saved_drafts.is_empty()
        {
            "/drafts recover saved input · ? for shortcuts".to_owned()
        } else if state.editor.lines() == [""] {
            "? for shortcuts".to_owned()
        } else if state.busy() && state.active_turn_id.is_some() {
            "tab to queue message".to_owned()
        } else {
            String::new()
        };
        if state.mode == "plan" {
            if !hint.is_empty() {
                hint.push_str(" · ");
            }
            hint.push_str("Plan mode (⇧tab to cycle)");
        }
        let context = state
            .context_ratio
            .filter(|ratio| ratio.is_finite())
            .map(|ratio| {
                format!(
                    "{}% context left",
                    ((1.0 - ratio.clamp(0.0, 1.0)) * 100.0).round() as u32
                )
            })
            .unwrap_or_default();
        pair(
            frame,
            inset(footer, 2, 0),
            &hint,
            &context,
            p.muted(),
            p.muted(),
        );
    } else if state.entries.is_empty()
        && state.editor.lines() == [""]
        && (state.runtime.get("permissionMode").is_none() || !state.saved_drafts.is_empty())
        && state.active_turn_id.is_none()
        && state.queued.is_empty()
        && state.attachments.is_empty()
        && !state.can_undo_attachment()
    {
        pair(
            frame,
            footer,
            if state.saved_drafts.is_empty() {
                "@ attach · Ctrl+V paste · / commands"
            } else {
                "/drafts recover saved input · /sessions history"
            },
            &format!("Aster {}", state.app_version),
            p.muted(),
            p.muted(),
        );
    } else {
        let mut items = Vec::new();
        if state.can_undo_attachment() {
            items.push(("Ctrl+Z", "undo attachment"));
        }
        items.push((
            "Enter",
            if state.preparing() {
                if state.queue_paused && !state.queued.is_empty() {
                    "hold message"
                } else {
                    "send when ready"
                }
            } else if state.busy() {
                if state.active_turn_id.is_some()
                    && state.steering_supported
                    && state.attachments.is_empty()
                {
                    "steer"
                } else if state.active_turn_id.is_some() {
                    "queue"
                } else {
                    "wait"
                }
            } else {
                "send"
            },
        ));
        if state.runtime_supported && state.runtime.get("permissionMode").is_some() {
            items.push(("Shift+Tab", "Permissions"));
        }
        items.push(("F1", "help"));
        if state.steering_supported && state.phase == Phase::Busy && state.active_turn_id.is_some()
        {
            items.push(("Tab", "queue"));
        }
        if !state.attachments.is_empty() {
            items.extend([
                ("Click", "preview"),
                ("×", "remove"),
                ("Alt+Backspace", "remove last"),
            ]);
        } else {
            items.push(("Alt+Enter", "newline"));
        }
        items.push(("/", "commands"));
        shortcuts(frame, footer, &items, p);
    }
    overlay(frame, state, p, &mut hits);
    if state.preparing()
        && !state.queued.is_empty()
        && activity_height == 0
        && state.overlay.is_none()
    {
        frame.render_widget(Clear, footer);
        frame.render_widget(Block::default().style(p.text()), footer);
        line_at(
            frame,
            footer,
            activity_status_line(
                footer,
                &status,
                &compact_status,
                None,
                &actions,
                p.muted().add_modifier(Modifier::BOLD),
                p.muted(),
            ),
        );
    }
    if confirming_exit && (activity_height == 0 || state.overlay.is_some()) {
        // Confirmation remains visible over panels and in terminals too short
        // for the activity row, without replacing the underlying task status.
        frame.render_widget(Clear, footer);
        frame.render_widget(Block::default().style(p.text()), footer);
        line_at(
            frame,
            footer,
            Line::styled(fit(exit_hint, footer.width as usize), p.accent()),
        );
    }
    if state.escape_confirmation.is_some() && state.overlay.is_none() && !confirming_exit {
        let hint = if state.editor.lines().join("\n").is_empty() {
            "Press Esc again to rewind conversation"
        } else {
            "Press Esc again to clear draft · Ctrl+Z undoes"
        };
        frame.render_widget(Clear, footer);
        frame.render_widget(Block::default().style(p.text()), footer);
        line_at(
            frame,
            footer,
            Line::styled(fit(hint, footer.width as usize), p.muted()),
        );
    }
    if state.overlay.is_some() {
        hits.hud_rows.clear();
        hits.text_regions
            .retain(|region| region.id != text_selection::TRANSCRIPT && region.id < 100);
    }
    let fallback_area = hits.overlay_area.unwrap_or(screen);
    let mut signature = DefaultHasher::new();
    fallback_area.width.hash(&mut signature);
    fallback_area.height.hash(&mut signature);
    for y in fallback_area.y..fallback_area.bottom() {
        for x in fallback_area.x..fallback_area.right() {
            let cell = &frame.buffer_mut()[(x, y)];
            cell.symbol().hash(&mut signature);
            cell.diff_option.hash(&mut signature);
        }
    }
    let document = state
        .reading_cache
        .get(text_selection::SCREEN, signature.finish(), || {
            Document::from_buffer(frame.buffer_mut(), fallback_area)
        });
    let show_motion = state.overlay.is_none() && !confirming_exit && choices.is_empty();
    if state.overlay.is_none() {
        if show_motion && !state.reduce_motion {
            if let Some(area) = motion.prepare_planet(state) {
                hits.image_areas.push(area);
            }
        } else {
            state.terminal_image.hide();
        }
    }
    // Paint after capturing the selectable document, but before excluding the
    // native graphics from hit testing and selection highlighting.
    if show_motion {
        hits.animation_interval = motion.paint(frame.buffer_mut(), state, p, &mut hits.image_areas);
    }
    let mut excluded = hits.image_areas.clone();
    excluded.extend(hits.context_grid);
    excluded.extend(hits.context_content);
    for region in &mut hits.text_regions {
        region.excluded.extend(excluded.iter().copied());
    }
    if state.overlay.is_none() {
        excluded.push(hits.composer_text);
    }
    hits.text_regions.insert(
        0,
        Region {
            id: text_selection::SCREEN,
            area: fallback_area,
            top: 0,
            max_top: 0,
            scroll: None,
            document,
            excluded,
        },
    );
    let scope = state.text_scope();
    state.reading_selection.sync(&scope, &hits.text_regions);
    let selected = p.selection();
    state
        .reading_selection
        .paint(&hits.text_regions, frame.buffer_mut(), selected);
    // Feedback floats over the frame without reflowing the selected source rows.
    if !confirming_exit && (state.escape_confirmation.is_none() || state.overlay.is_some()) {
        if let Some(confirmation) = state.copy_confirmation {
            let hint = fit(
                &format!("copied {} chars to clipboard", confirmation.characters),
                composer.width as usize,
            );
            let hint_width = (width(&hint) as u16).saturating_add(1).min(composer.width);
            let area = Rect::new(
                composer.right().saturating_sub(hint_width),
                composer.y.saturating_sub(1),
                hint_width,
                1,
            );
            frame.render_widget(Clear, area);
            frame.render_widget(Block::default().style(p.text()), area);
            line_at(
                frame,
                area,
                Line::styled(hint, p.text().fg(p.suggestion)).right_aligned(),
            );
        }
    }
    hits
}

#[cfg(test)]
mod diff_tests;

#[cfg(test)]
mod transcript_tests;

#[cfg(test)]
#[path = "../render_tests.rs"]
mod render_tests;

#[cfg(test)]
mod tests;
