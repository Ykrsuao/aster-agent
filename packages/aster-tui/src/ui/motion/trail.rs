// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Keep the original Braille wave and move a four-point star along it.

use std::f32::consts::{PI, TAU};

use super::{blend, Buffer, Color, Modifier, Rect, State, CREAM, MIST};
use crate::terminal_image::{CellPixels, SixelImage};

const PASS_SECONDS: f32 = 3.5;
const GAP_SECONDS: f32 = 0.9;
// The wave moves 0.7 wavelengths during a pass, so the star still
// climbs and descends as it crosses the 1.45 wavelengths on screen.
const WAVE_SECONDS: f32 = 5.0;

struct Wave {
    phase: f32,
    peak: f32,
    columns: u16,
    accent: Color,
}

impl Wave {
    fn new(elapsed: f32, columns: u16, accent: Color) -> Self {
        let cycle = elapsed.rem_euclid(PASS_SECONDS + GAP_SECONDS);
        Self {
            phase: TAU * elapsed.rem_euclid(WAVE_SECONDS) / WAVE_SECONDS,
            peak: (cycle - GAP_SECONDS / 2.0) / PASS_SECONDS,
            columns,
            accent,
        }
    }

    fn star_x(&self) -> Option<f32> {
        // Test visibility before snapping to a column, even on a five-cell wave.
        (0.0..=1.0)
            .contains(&self.peak)
            .then_some(self.peak * f32::from(self.columns - 1))
    }

    fn x(&self, col: u16) -> f32 {
        f32::from(col) / f32::from(self.columns - 1)
    }

    // Both halves of a Braille character share the original column envelope.
    // Keep the fractional row for the star and round only the character dots.
    fn dot_row(&self, dot: u16) -> f32 {
        let x = self.x(dot / 2);
        let envelope = (PI * x).sin().max(0.0);
        let sample = x + f32::from(dot % 2) * 0.5 / f32::from(self.columns);
        1.5 + 1.45 * envelope * (sample * TAU * 1.45 - self.phase).sin()
    }

    fn dots(&self, col: u16) -> [usize; 2] {
        [2 * col, 2 * col + 1].map(|dot| self.dot_row(dot).round() as usize)
    }

    fn color(&self, col: u16) -> Color {
        let x = self.x(col);
        let base = blend(MIST, self.accent, 0.65 * (PI * x).sin().max(0.0));
        // Fade the halo completely before the clock wraps to the other edge.
        let outside = (self.peak - self.peak.clamp(0.0, 1.0)).abs();
        let distance = (x - self.peak).abs() + outside;
        blend(base, CREAM, (1.0 - distance * 5.0).max(0.0))
    }

    fn characters(&self, buf: &mut Buffer, area: Rect, mono: bool, star: Option<f32>) {
        let bits = [[1, 2, 4, 64], [8, 16, 32, 128]];
        let center = star.map(|x| {
            let dot = ((x * 2.0 + 0.5).round() as u16).clamp(1, self.columns * 2 - 2);
            (dot, self.dot_row(dot).round() as usize)
        });
        for col in 0..area.width {
            let mut mask = 0;
            let mut lit = false;
            for (side, row) in self.dots(col).into_iter().enumerate() {
                let dots = bits[side];
                let x = col * 2 + side as u16;
                if let Some((cx, cy)) = center.filter(|(cx, _)| x.abs_diff(*cx) <= 1) {
                    lit = true;
                    mask |= dots[cy];
                    if x == cx {
                        mask |= dots[cy.saturating_sub(1)] | dots[(cy + 1).min(3)];
                    }
                } else {
                    mask |= dots[row];
                }
            }
            let cell = &mut buf[(area.x + col, area.y)];
            cell.set_char(char::from_u32(0x2800 + mask).unwrap());
            if lit {
                cell.modifier.insert(Modifier::BOLD);
            }
            if !mono {
                cell.set_fg(if lit { CREAM } else { self.color(col) });
            }
        }
    }

    // A font always draws ✦ on the same baseline. Replace only the star and
    // its immediate neighbors, preserving the terminal's own dots everywhere else.
    fn star_image(&self, x: f32, left: u16, cells: CellPixels) -> Option<SixelImage> {
        if !(6..=24).contains(&cells.width) || !(12..=48).contains(&cells.height) {
            return None;
        }
        let width = 3 * usize::from(cells.width);
        let height = usize::from(cells.height);
        let mut pixels = vec![u8::MAX; width * height];
        let cell = f32::from(cells.width);
        let mid = (height - 1) as f32 * 0.5;
        let y_at = |row: f32| mid + (row - 1.5) * height as f32 / 5.0;
        let radius = (height as f32 * 0.30).min(cell * 0.60).round();
        let star_x = ((x - f32::from(left) + 0.5) * cell - 0.5)
            .round()
            .clamp(radius, width as f32 - 1.0 - radius);
        // Map the actual pixel center back to the two surrounding Braille
        // samples. Their centers sit at 1/4 and 3/4 of each cell.
        let dot_x = (f32::from(left) + (star_x + 0.5) / cell) * 2.0 - 0.5;
        let first = dot_x.floor() as u16;
        let row = self.dot_row(first);
        let star_y = y_at(row + (self.dot_row(first + 1) - row) * dot_x.fract()).round();
        let dot = cell * 0.15;

        // Four edge shades preserve the fine, rounded tips at typical 9×17 cells.
        let mut palette = Vec::with_capacity(28);
        let mut paint = |cx: f32, cy: f32, r: f32, color: Color, star: bool| {
            let index = palette.len() as u8;
            for alpha in [0.25, 0.5, 0.75, 1.0] {
                let Color::Rgb(r, g, b) = blend(Color::Rgb(12, 12, 12), color, alpha) else {
                    unreachable!()
                };
                palette.push([r, g, b]);
            }
            let bounds = |center: f32, limit: usize| {
                let start = (center - r - 0.5).ceil() as usize;
                let end = ((center + r + 0.5).ceil() as usize).min(limit);
                start..end
            };
            for y in bounds(cy, height) {
                for x in bounds(cx, width) {
                    let dx = (x as f32 - cx).abs();
                    let dy = (y as f32 - cy).abs();
                    let coverage = if star {
                        // Shorten only the tip that would leave the row at a crest or trough.
                        let space = if (y as f32) < cy {
                            cy
                        } else {
                            height as f32 - 1.0 - cy
                        };
                        let dy = dy * r / r.min(space);
                        let along = dx.max(dy);
                        r * (r - along) / (r + 1.6 * along) + 0.65 - dx.min(dy)
                    } else {
                        r + 0.5 - dx.hypot(dy)
                    };
                    let shade = (coverage.clamp(0.0, 1.0) * 4.0).round() as u8;
                    if shade > 0 {
                        pixels[y * width + x] = index + shade - 1;
                    }
                }
            }
        };
        for offset in 0..3 {
            let col = left + offset;
            for (side, row) in self.dots(col).into_iter().enumerate() {
                let cx = (f32::from(offset) + 0.25 + side as f32 * 0.5) * cell - 0.5;
                if (cx - star_x).abs() > radius + dot + 0.5 {
                    paint(cx, y_at(row as f32), dot, self.color(col), false);
                }
            }
        }
        paint(star_x, star_y, radius, CREAM, true);
        SixelImage::indexed_row(3, cells, &pixels, &palette)
    }
}

pub(super) fn paint(
    buf: &mut Buffer,
    area: Rect,
    t: f32,
    accent: Color,
    state: &State,
    images: &mut Vec<Rect>,
) {
    if area.width < 5 {
        return;
    }
    let wave = Wave::new(t, area.width, accent);
    let star = wave.star_x();
    if !state.monochrome && state.attachments.is_empty() && state.copy_confirmation.is_none() {
        if let (Some(x), Some(cells)) = (star, state.terminal_graphics.sixel_cell_pixels()) {
            let left = (x.round() as u16).saturating_sub(1).min(area.width - 3);
            if let Some(image) = wave.star_image(x, left, cells) {
                wave.characters(buf, area, false, None);
                let patch = Rect::new(area.x + left, area.y, 3, 1);
                image.render(patch, buf);
                images.push(patch);
                return;
            }
        }
    }
    wave.characters(buf, area, state.monochrome, star);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{terminal_image::tests::raster, ui::motion::LILAC};

    #[test]
    fn original_braille_wave_survives_between_star_passes() {
        let area = Rect::new(0, 0, 24, 1);
        let mut buf = Buffer::empty(area);
        let wave = Wave::new(0.28 * WAVE_SECONDS / TAU, area.width, LILAC);
        wave.characters(&mut buf, area, false, None);
        let line: String = buf.content.iter().map(|cell| cell.symbol()).collect();
        assert_eq!(line, "⠤⠤⠤⠤⠤⠤⠤⠤⠤⠒⠒⠉⠉⠉⠉⠒⠒⠤⠤⠤⠤⠤⠤⠤");
    }

    #[test]
    fn pass_takes_three_and_a_half_seconds_even_on_short_waves() {
        for columns in [5, 9, 24] {
            let x = |time| Wave::new(time, columns, LILAC).star_x();
            let last = f32::from(columns - 1);
            assert_eq!(x(0.44), None);
            assert_eq!(x(0.45), Some(0.0));
            assert_eq!(x(2.2), Some(last / 2.0));
            assert_eq!(x(3.95), Some(last));
            assert_eq!(x(3.96), None);
            assert_eq!(x(4.84), None);
            assert!(x(4.86).is_some());
        }
    }

    #[test]
    fn narrow_wave_samples_the_dot_and_pixel_actually_under_the_star() {
        // Five cells remain on a 44-column status line. Here the star
        // snaps to dot 4 (bottom row), just past a steep descent from dot 3.
        let area = Rect::new(0, 0, 5, 1);
        let wave = Wave {
            phase: 8.075 * 2.8,
            peak: 0.37864584,
            columns: area.width,
            accent: LILAC,
        };
        let mut buf = Buffer::empty(area);
        wave.characters(&mut buf, area, false, wave.star_x());
        assert_eq!(buf[(2, 0)].symbol(), "⣄");

        let cells = CellPixels::new(9, 17).unwrap();
        let image = wave.star_image(wave.star_x().unwrap(), 1, cells).unwrap();
        let (width, _, pixels) = raster(&image);
        // The pixel center at x=9 lies 11/18 of the way from dot 3 to 4.
        assert!((5..=13).all(|x| pixels[9 * width + x][0] == 255));
    }

    #[test]
    fn star_tracks_a_trough_and_a_crest_at_the_same_horizontal_position() {
        let area = Rect::new(0, 0, 24, 1);
        let cells = CellPixels::new(9, 17).unwrap();
        // The wave and the star have different periods. On these two passes
        // the same column is first at the bottom and then at the top.
        for (time, y, text_row) in [(2.23, 13, 3), (19.83, 3, 0)] {
            let wave = Wave::new(time, area.width, LILAC);
            let image = wave.star_image(wave.star_x().unwrap(), 11, cells).unwrap();
            let (width, height, pixels) = raster(&image);
            assert_eq!((width, height), (27, 17));
            let brightest = pixels
                .chunks_exact(width)
                .map(|row| row.iter().filter(|rgb| rgb[0] == 255).count())
                .collect::<Vec<_>>();
            assert_eq!(brightest.iter().position(|n| *n >= 8), Some(y));
            assert_eq!(pixels[y * width + 10][0], 255);

            let mut buf = Buffer::empty(area);
            wave.characters(&mut buf, area, false, wave.star_x());
            let star = &buf[(12, 0)];
            assert_eq!(star.fg, CREAM);
            let mask = star.symbol().chars().next().unwrap() as u32 - 0x2800;
            assert_ne!(mask & [8, 16, 32, 128][text_row], 0);
        }
    }

    #[test]
    fn shortest_wave_fits_extreme_cell_shapes_in_both_directions() {
        for (w, h) in [(6, 48), (24, 12)] {
            let cells = CellPixels::new(w, h).unwrap();
            for (time, left) in [(3.95, 2), (0.45, 0), (2.2, 1)] {
                let wave = Wave::new(time, 5, LILAC);
                let image = wave
                    .star_image(wave.star_x().unwrap(), left, cells)
                    .unwrap();
                assert_eq!((image.columns, image.rows), (3, 1));
                let (width, height, pixels) = raster(&image);
                let center = &pixels[height / 2 * width..(height / 2 + 1) * width];
                if left != 1 {
                    let radius = (f32::from(h) * 0.30).min(f32::from(w) * 0.60).round() as usize;
                    let bright = center.iter().filter(|rgb| rgb[0] == 255).count();
                    assert_eq!(bright, 2 * radius - 1);
                }
            }
        }
    }
}
