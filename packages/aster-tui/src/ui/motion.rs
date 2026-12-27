// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Paint transient marks over the finished layout, without changing text or wrapping.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use ratatui::{
    buffer::Buffer,
    layout::{Position, Rect},
    style::{Color, Modifier},
    text::{Line, Span},
};

use super::{Entry, Palette, Phase, Row, State};

mod planet;
mod trail;

pub(super) const LILAC: Color = Color::Rgb(192, 175, 249);
pub(super) const PEACH: Color = Color::Rgb(255, 186, 146);
const CREAM: Color = Color::Rgb(255, 236, 201);
const MIST: Color = Color::Rgb(119, 110, 158);
const MINT: Color = Color::Rgb(136, 221, 201);

#[derive(Default)]
pub(super) struct Motion {
    title: Rect,
    orbit: Rect,
    label: Rect,
    trail: Rect,
    ready_divider: Option<Rect>,
    tools: Vec<Position>,
    tail: Option<Rect>,
}

impl Motion {
    pub fn welcome(&mut self, area: Rect, lines: &[Line<'_>]) {
        if area.height < 2 {
            return;
        }
        self.title = Rect::new(
            area.x + 2,
            area.y + 1,
            8.min(area.width.saturating_sub(2)),
            1,
        );
        // Use the space beside the commands first, then below them on tall screens.
        // Keep both header rows clear for long paths and versions.
        let text = lines.iter().skip(3).map(Line::width).max().unwrap_or(0) as u16;
        let space = area.width.saturating_sub(text + 4);
        let below = area.height.saturating_sub(lines.len() as u16);
        let (left, top, width, height) = if space >= 20 && area.height >= 8 {
            (area.right() - space - 2, area.y + 3, space, area.height - 3)
        } else if below >= 5 && area.width >= 22 {
            (
                area.x + 1,
                area.y + lines.len() as u16,
                area.width - 2,
                below,
            )
        } else {
            let end = lines[1].width() + 2;
            if end + 9 <= area.width as usize {
                self.orbit = Rect::new(area.x + end as u16, area.y + 1, 9, 1);
            }
            return;
        };
        let h = height.min(13).min(width.div_ceil(4));
        let w = width.min(h * 4);
        self.orbit = Rect::new(left + (width - w) / 2, top, w, h);
    }

    pub fn transcript(&mut self, state: &State, area: Rect, rows: &[Arc<Row>]) {
        for (offset, row) in rows.iter().take(area.height as usize).enumerate() {
            let Some(index) = row.entry else { continue };
            let y = area.y + offset as u16;
            if state.streaming_entry == Some(index) {
                let gutter = row.gutter.as_ref().map_or(0, |s| s.width());
                let width = row.line.width();
                self.tail = (gutter + width < area.width as usize)
                    .then(|| Rect::new(area.x + gutter as u16, y, width as u16, 1));
            } else if let Entry::Tool(tool) = &state.entries[index] {
                if matches!(tool.status.as_str(), "pending" | "in_progress")
                    && row.gutter.as_ref().is_some_and(|s| s.content == "• ")
                {
                    self.tools.push(Position::new(area.x, y));
                }
            }
        }
    }

    pub fn ready(&mut self, area: Rect, elapsed: Option<&str>, p: Palette) -> Line<'static> {
        let (check, label, timer) = if p.monochrome {
            (p.bold(), p.bold(), p.muted())
        } else {
            (
                p.bold().fg(MINT),
                p.bold().fg(Color::Rgb(227, 223, 239)),
                p.text().fg(Color::Rgb(167, 162, 188)),
            )
        };
        let mut line = Line::from(vec![
            Span::styled("✓ ", check),
            Span::styled("Ready", label),
        ]);
        let Some(time) = elapsed else { return line };
        let time = Span::styled(time.to_owned(), timer);
        let gap = usize::from(area.width).saturating_sub(line.width() + time.width());
        // Keep two spaces on each end and at least seven cells per side of the star.
        if gap >= 19 && !p.monochrome {
            let start = area.x + line.width() as u16 + 2;
            self.ready_divider = Some(Rect::new(start, area.y, gap as u16 - 4, 1));
            line.push_span(" ".repeat(gap));
        } else {
            line.push_span(Span::styled(" · ", p.muted()));
        }
        line.push_span(time);
        line
    }

    pub fn activity(&mut self, area: Rect, line: &Line<'_>, layout: crate::hud::Layout) {
        let Some(label) = line.spans.first() else {
            return;
        };
        self.label = Rect::new(area.x, area.y, area.width.min(label.width() as u16), 1);
        // Wide layouts reserve a gap before the right-aligned shortcuts. Compact
        // layouts and Codex put all controls inline, leaving space at the end.
        let mut free = area;
        for span in &line.spans {
            let width = free.width.min(span.width() as u16);
            if width >= 4 && span.content.trim().is_empty() {
                free.width = width;
                break;
            }
            free.x += width;
            free.width -= width;
        }
        // Reserve a stable start for the common labels, timer and any inline
        // shortcut. Let a longer timer use one space before moving the wave.
        if free.width >= 8 {
            let anchor = match layout {
                crate::hud::Layout::Codex => 49, // includes "esc to interrupt"
                _ if area.width >= super::RIGHT_ACTIONS_WIDTH => 30,
                _ if area.width >= super::FULL_STATUS_WIDTH => 37, // includes "Esc stop"
                _ => 27,
            };
            let end = free.right() - 2;
            let x = area.x.saturating_add(anchor).clamp(free.x + 1, end - 5);
            self.trail = Rect::new(x, free.y, (end - x).min(24), 1);
        }
    }

    pub fn prepare_planet(&self, state: &mut State) -> Option<Rect> {
        if !state.monochrome && self.orbit.height >= 5 && state.attachments.is_empty() {
            if let Some(cells) = state.terminal_graphics.sixel_cell_pixels() {
                let area = planet::canvas(self.orbit);
                if let Ok(crate::terminal_image::PreviewState::Ready(_)) = state
                    .terminal_image
                    .welcome(area, cells, planet::NIGHT, planet::raster)
                {
                    return Some(area);
                }
                return None;
            }
        }
        state.terminal_image.hide();
        None
    }

    pub fn paint(
        &self,
        buf: &mut Buffer,
        state: &mut State,
        p: Palette,
        images: &mut Vec<Rect>,
    ) -> Option<Duration> {
        let active = self.label.width > 0 || self.tail.is_some() || !self.tools.is_empty();
        if self.title.width == 0 && !active {
            state.motion_started = None;
            let area = self.ready_divider?;
            let completed = state.turn_completed_at.filter(|_| !state.reduce_motion);
            return ready_divider(buf, area, completed);
        }
        if state.reduce_motion {
            return None;
        }
        let t = state
            .motion_started
            .get_or_insert_with(Instant::now)
            .elapsed()
            .as_secs_f32();
        if self.title.width > 0 {
            let idle = t.min(3.0) + (t - 3.0).max(0.0) * 0.5;
            shimmer(buf, self.title, idle, PEACH, p.monochrome);
            if self.orbit.height > 1 {
                planet::paint(buf, self.orbit, idle, state);
            } else if self.orbit.height == 1 {
                trail::paint(buf, self.orbit, idle, PEACH, state, images);
            }
        }
        if active {
            self.paint_activity(buf, state, p, t, images);
        }
        // The main loop samples every 60 ms. Slow the idle orbit after its entrance.
        Some(Duration::from_millis(if active || t < 3.0 {
            40
        } else {
            100
        }))
    }

    fn paint_activity(
        &self,
        buf: &mut Buffer,
        state: &State,
        p: Palette,
        t: f32,
        images: &mut Vec<Rect>,
    ) {
        // A status change may recolor the wave, but it shares one clock
        // across waiting, tool use, streaming and cancellation.
        let accent = if matches!(state.phase, Phase::Cancelling | Phase::Closing) {
            p.amber
        } else if state.streaming_entry.is_some() {
            MINT
        } else if !self.tools.is_empty() {
            PEACH
        } else {
            LILAC
        };
        shimmer(buf, self.label, t, accent, p.monochrome);
        trail::paint(buf, self.trail, t, accent, state, images);
        for &pos in &self.tools {
            let cell = &mut buf[pos];
            cell.set_char(['◐', '◓', '◑', '◒'][(t * 5.0) as usize % 4]);
            if !p.monochrome {
                cell.set_fg(PEACH);
            }
        }
        if let Some(line) = self.tail {
            let cursor = &mut buf[(line.right(), line.y)];
            let breath = 0.5 + 0.5 * (t * 4.0).sin();
            cursor.set_char(if p.monochrome && breath < 0.5 {
                '▏'
            } else {
                '▎'
            });
            if !p.monochrome {
                cursor.set_fg(blend(MIST, CREAM, breath));
                // Tint the newest plain text, preserving syntax and search colors.
                for x in line.right().saturating_sub(5).max(line.x)..line.right() {
                    let cell = &mut buf[(x, line.y)];
                    if cell.fg == Color::Reset && cell.bg == Color::Reset && cell.symbol() != " " {
                        cell.set_fg(blend(accent, CREAM, (line.right() - x) as f32 / 5.0));
                    }
                }
            }
        }
    }
}

/// The star stays centered. Only its light fades after a successful turn.
fn ready_divider(buf: &mut Buffer, area: Rect, completed: Option<Instant>) -> Option<Duration> {
    let glow = completed.map_or(0.0, |at| (1.0 - at.elapsed().as_secs_f32() / 0.6).max(0.0));
    let center = area.x + area.width / 2;
    let halo = blend(Color::Rgb(188, 150, 178), PEACH, glow);
    for x in area.left()..area.right() {
        let distance = x.abs_diff(center);
        let symbol = match distance {
            0 => '✦',
            1 if x < center => '╴',
            1 => '╶',
            _ => '─',
        };
        let color = if distance == 0 {
            blend(PEACH, CREAM, glow)
        } else {
            let light = (1.0 - f32::from(distance) / (11.0 + 9.0 * glow)).max(0.0);
            blend(Color::Rgb(53, 49, 70), halo, light * light)
        };
        buf[(x, area.y)].set_char(symbol).set_fg(color);
    }
    (glow > 0.0).then_some(Duration::from_millis(40))
}

fn blend(base: Color, glow: Color, amount: f32) -> Color {
    let (Color::Rgb(r, g, b), Color::Rgb(rr, gg, bb)) = (base, glow) else {
        return base;
    };
    let mix = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * amount) as u8;
    Color::Rgb(mix(r, rr), mix(g, gg), mix(b, bb))
}

fn shimmer(buf: &mut Buffer, area: Rect, t: f32, base: Color, mono: bool) {
    let peak = (t / 2.8).rem_euclid(1.0) * (area.width as f32 + 12.0) - 6.0;
    for i in 0..area.width {
        let light = (1.0 - (i as f32 - peak).abs() / 6.0).max(0.0);
        let cell = &mut buf[(area.x + i, area.y)];
        if mono {
            cell.modifier.set(Modifier::BOLD, light > 0.4);
        } else {
            cell.set_fg(blend(base, CREAM, light));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activity_changes_color_without_restarting_or_reversing_the_wave() {
        let mut state = State::new("workspace".into(), "model".into(), false);
        state.phase = Phase::Busy;
        state.monochrome = false;
        let mut motion = Motion {
            trail: Rect::new(0, 0, 24, 1),
            ..Default::default()
        };
        let frame = |motion: &Motion, state: &State| {
            let mut buf = Buffer::empty(Rect::new(0, 0, 24, 2));
            motion.paint_activity(&mut buf, state, Palette::new(false), 6.0, &mut Vec::new());
            let wave: String = (0..24).map(|x| buf[(x, 0)].symbol()).collect();
            (wave, buf[(12, 0)].fg)
        };
        let (waiting, color) = frame(&motion, &state);
        motion.tools.push(Position::new(0, 1));
        let (working, tool_color) = frame(&motion, &state);
        assert_eq!(working, waiting);
        assert_ne!(tool_color, color);
        motion.tools.clear();
        state.streaming_entry = Some(0);
        assert_eq!(frame(&motion, &state).0, waiting);
        state.phase = Phase::Cancelling;
        assert_eq!(frame(&motion, &state).0, waiting);
    }
}
