// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Pixel art for the welcome screen, shared by graphical and character terminals.
//! Coordinates are in planet radii, with the equator tilted towards the viewer.

use super::{blend, Buffer, Color, Rect, State, CREAM, LILAC, PEACH};
use crate::image_preview::Thumbnail;

pub(super) const NIGHT: [u8; 3] = [12; 3];
const SPACE: Color = Color::Rgb(12, 12, 12);
const SHADOW: Color = Color::Rgb(47, 39, 93);
const VIOLET: Color = Color::Rgb(125, 97, 202);
const ROSE: Color = Color::Rgb(241, 139, 163);
const BRIGHT: Color = Color::Rgb(255, 223, 175);

pub(super) fn canvas(area: Rect) -> Rect {
    let margin = area.width / 16;
    Rect::new(
        area.x + margin,
        area.y,
        area.width - 2 * margin,
        area.height,
    )
}

fn local(x: f32, y: f32) -> (f32, f32) {
    let (sin, cos) = 0.37_f32.sin_cos();
    (x * cos - y * sin, x * sin + y * cos)
}

// A short ramp keeps distinct banks of cloud and shadow at sprite scale.
const SKY: [Color; 12] = [
    Color::Rgb(41, 33, 80),
    Color::Rgb(57, 45, 111),
    Color::Rgb(81, 60, 153),
    Color::Rgb(109, 77, 184),
    Color::Rgb(142, 96, 203),
    Color::Rgb(173, 113, 206),
    Color::Rgb(212, 129, 192),
    Color::Rgb(243, 144, 163),
    Color::Rgb(255, 168, 139),
    Color::Rgb(255, 192, 148),
    BRIGHT,
    CREAM,
];

fn surface(x: f32, y: f32, z: f32, t: f32, checker: bool) -> Color {
    // Wind the bands around the visible hemisphere. Leave gaps in the bright
    // streaks, and put a small oval storm between the two equatorial belts.
    let drift = (6.0 * x + 4.0 * y + t).sin();
    let lat = y - z * (0.26 + 0.044 * drift + 0.018 * (15.0 * x - 6.0 * y).cos());
    let stripe = match lat {
        -0.80..-0.74 | -0.45..-0.35 | 0.19..0.27 | 0.66..0.71 => 1.4,
        -0.62..-0.54 | -0.22..-0.13 | 0.05..0.11 | 0.53..0.64 => -1.2,
        -0.52..-0.49 | -0.09..-0.04 | 0.31..0.35 if drift > -0.4 => 1.9,
        _ => 0.0,
    };
    let storm = ((x - 0.32) / 0.18).powi(2) + ((lat + 0.40) / 0.077).powi(2);
    let clouds = match storm {
        0.0..0.32 => -1.1,
        0.32..1.0 => 2.1,
        _ => stripe,
    };
    let light = 4.3 - 4.3 * x - 5.6 * y + 1.55 * z;
    // Alternate two adjacent palette entries at the terminator.
    let dither = if checker && (2.0..7.0).contains(&light) {
        0.42
    } else {
        0.0
    };
    let index = (light + clouds + dither)
        .round()
        .clamp(0.0, (SKY.len() - 1) as f32);
    SKY[index as usize]
}

fn ring(u: f32, v: f32, pixel: f32) -> Option<Color> {
    let orbit = u.hypot(v * 3.65);
    // One pixel spans more orbital radii at the foreshortened front and back
    // than at either tip. Keep the outer filament connected around the bend.
    let half_line = 0.56 * pixel * u.hypot(v * 3.65 * 3.65) / orbit.max(0.01);
    let band = if (orbit - 2.0).abs() <= half_line {
        2
    } else {
        match orbit {
            1.29..1.40 | 1.81..1.88 => 0,
            1.43..1.51 | 1.69..1.76 => 3,
            1.51..1.69 => 2,
            _ => return None,
        }
    };
    let tones = if u < -0.52 {
        [
            Color::Rgb(107, 69, 99),
            Color::Rgb(174, 107, 129),
            PEACH,
            CREAM,
        ]
    } else if u < 0.58 {
        [
            Color::Rgb(93, 61, 126),
            Color::Rgb(161, 103, 163),
            Color::Rgb(255, 185, 192),
            BRIGHT,
        ]
    } else {
        [
            Color::Rgb(64, 49, 109),
            VIOLET,
            LILAC,
            Color::Rgb(243, 221, 255),
        ]
    };
    let dim = usize::from(v < -0.04) + usize::from(v < -0.20 && u > 0.0 && u < 1.06);
    Some(tones[usize::saturating_sub(band, dim)])
}

fn asteroid(x: f32, y: f32) -> Color {
    let rock = [
        Color::Rgb(47, 38, 77),
        Color::Rgb(79, 63, 115),
        Color::Rgb(121, 94, 150),
        Color::Rgb(167, 130, 171),
        Color::Rgb(209, 161, 174),
        Color::Rgb(245, 201, 173),
        CREAM,
    ];
    let angle = y.atan2(x);
    let edge = 0.95 + 0.055 * (angle * 5.0).sin() + 0.045 * (angle * 9.0).cos();
    if x * x + y * y > edge * edge {
        return SPACE;
    }
    let x = (x * 11.0).round() / 11.0;
    let y = (y * 11.0).round() / 11.0;
    let mut light = 2.55 - 2.4 * x - 2.5 * y + 0.36 * (15.0 * x + 9.0 * y).sin();
    for (cx, cy, size) in [
        (-0.32, -0.27, 0.33),
        (0.33, 0.16, 0.25),
        (0.25, -0.58, 0.14),
        (-0.37, 0.45, 0.16),
    ] {
        let dx = (x - cx) / size;
        let dy = (y - cy) / size;
        let d = dx * dx + dy * dy;
        // Concave floors catch the light opposite their raised lips.
        if d < 1.0 {
            light += 1.8 * (dx + dy) - 1.65;
        } else if d < 1.65 {
            light -= dx + dy;
        }
    }
    rock[light.round().clamp(0.0, (rock.len() - 1) as f32) as usize]
}

// Every sample selects a single ink. Only the character fallback averages
// colors, since one text cell has room for just two inks.
fn sample(x: f32, y: f32, pixel: f32, t: f32, checker: bool) -> Color {
    if (x - 1.52).abs() < 0.26 && (y - 0.62).abs() < 0.24 {
        return asteroid((x - 1.52) / 0.24, (y - 0.62) / 0.215);
    }
    let (u, v) = local(x, y);
    let distance = x.hypot(y);
    if distance > 1.0 {
        return ring(u, v, pixel).unwrap_or(SPACE);
    }
    if v >= 0.0 {
        if let Some(ink) = ring(u, v, pixel) {
            return ink;
        }
    }
    if distance > 1.0 - pixel {
        return match x + y {
            ..-0.35 => CREAM,
            -0.35..0.22 => ROSE,
            0.22..0.96 => LILAC,
            _ => VIOLET,
        };
    }
    let z = (1.0 - distance * distance).sqrt();
    if v > 0.0 && (1.43..1.78).contains(&u.hypot((v - 0.10 * z) * 3.65)) {
        return if u < -0.25 { SKY[4] } else { SHADOW };
    }
    surface(u, v, z, t, checker)
}

fn filtered(x: f32, y: f32, size: f32, samples: usize, t: f32) -> Color {
    let mut rgb = [0usize; 3];
    for i in 0..samples {
        for j in 0..samples {
            let offset = |k: usize| ((k as f32 + 0.5) / samples as f32 - 0.5) * size;
            let ink = sample(x + offset(i), y + offset(j), size.min(0.045), t, false);
            if let Color::Rgb(r, g, b) = ink {
                for (sum, channel) in rgb.iter_mut().zip([r, g, b]) {
                    *sum += channel as usize;
                }
            }
        }
    }
    let [r, g, b] = rgb.map(|sum| (sum / (samples * samples)) as u8);
    Color::Rgb(r, g, b)
}

fn radius(width: f32, height: f32) -> f32 {
    (width / 4.12).min(height / 2.25)
}

/// Draw on one square pixel grid and expand by an integer factor. Leftover
/// physical pixels form margins, so odd cell sizes never stretch a column.
pub(super) fn raster(width: usize, height: usize) -> Thumbnail {
    let scale = (radius(width as f32, height as f32) / 52.0).ceil().max(1.0) as usize;
    let cols = width / scale;
    let rows = height / scale;
    let left = (width - cols * scale) / 2;
    let top = (height - rows * scale) / 2;
    let r = (radius(cols as f32, rows as f32) - 0.30).floor() + 0.30;
    let mut pixels = vec![NIGHT; width * height];
    for row in 0..rows {
        for col in 0..cols {
            let x = col as f32 - (cols / 2) as f32;
            let y = row as f32 - (rows / 2) as f32;
            let checker = (row + col) % 2 == 0;
            let mut ink = sample(x / r, y / r, 1.0 / r, 0.0, checker);
            if ink == SPACE {
                for (sx, sy, size) in [
                    (-1.28, -0.69, 0.095),
                    (-1.63, -0.18, 0.036),
                    (1.79, 0.18, 0.065),
                    (0.98, 0.83, 0.032),
                ] {
                    let dx = (x - (sx * r).round()).abs();
                    let dy = (y - (sy * r).round()).abs();
                    let arm = (size * r).round().max(1.0);
                    if dx + dy + dx * dy <= arm {
                        ink = if dx + dy <= 1.0 { CREAM } else { PEACH };
                        break;
                    }
                }
            }
            let Color::Rgb(red, green, blue) = ink else {
                unreachable!()
            };
            let start = (top + row * scale) * width + left + col * scale;
            for line in 0..scale {
                let offset = start + line * width;
                pixels[offset..offset + scale].fill([red, green, blue]);
            }
        }
    }
    Thumbnail {
        width,
        height,
        pixels,
    }
}

#[test]
fn native_planet_has_square_pixels_and_a_limited_palette() {
    for (width, height, scale) in [(450, 260, 3), (221, 121, 2), (131, 65, 1)] {
        let image = raster(width, height);
        let palette: std::collections::HashSet<_> = image.pixels.iter().copied().collect();
        assert!(
            (12..=32).contains(&palette.len()),
            "{} colors",
            palette.len()
        );
        let left = width % scale / 2;
        let top = height % scale / 2;
        for y in (top..=height - scale).step_by(scale) {
            for x in (left..=width - scale).step_by(scale) {
                let ink = image.pixels[y * width + x];
                for row in y..y + scale {
                    let start = row * width + x;
                    assert!(image.pixels[start..start + scale].iter().all(|&p| p == ink));
                }
            }
        }
    }
}

/// Fit two colors to a 2 × 4 grid of square subpixels. Quarter-height blocks
/// round the poles, and quadrant blocks follow the diagonals of the rings.
fn block(pixels: [[u8; 3]; 8]) -> (char, Color, Color) {
    // Row-major bits, starting at the top left. A glyph and its complement
    // describe the same split once foreground and background can swap.
    let splits = [
        ('▀', 0b00001111),
        ('▂', 0b11000000),
        ('▆', 0b11111100),
        ('▌', 0b01010101),
        ('▘', 0b00000101),
        ('▝', 0b00001010),
        ('▖', 0b01010000),
        ('▗', 0b10100000),
    ];
    let mut best = (' ', SPACE, SPACE);
    let mut min_error = u32::MAX;
    for (glyph, mask) in splits {
        let mut sums = [[0u16; 3]; 2];
        let mut counts = [0u16; 2];
        for (i, pixel) in pixels.iter().enumerate() {
            let part = (mask >> i) & 1;
            counts[part] += 1;
            for (sum, value) in sums[part].iter_mut().zip(pixel) {
                *sum += u16::from(*value);
            }
        }
        let bg = sums[0].map(|sum| (sum / counts[0]) as u8);
        let fg = sums[1].map(|sum| (sum / counts[1]) as u8);
        let mut error = 0;
        for (i, pixel) in pixels.iter().enumerate() {
            let mean = if mask & (1 << i) == 0 { bg } else { fg };
            for (value, channel) in pixel.iter().zip(mean) {
                error += u32::from(value.abs_diff(channel)).pow(2);
            }
        }
        if error < min_error {
            let rgb = |[r, g, b]: [u8; 3]| Color::Rgb(r, g, b);
            best = (glyph, rgb(fg), rgb(bg));
            min_error = error;
        }
    }
    best
}

fn characters(buf: &mut Buffer, area: Rect, t: f32, state: &State) {
    let cx = area.width as f32 * 0.5;
    let cy = area.height as f32;
    let r = radius(area.width as f32, cy * 2.0);
    let dots = [[1u8, 2, 4, 64], [8, 16, 32, 128]];
    let transparent = state.hud.config.layout == crate::hud::Layout::Codex;
    let (hy, hx) = (t * 0.85 + 0.4).sin_cos();
    for row in 0..area.height {
        for col in 0..area.width {
            let x = col as f32 + 0.5 - cx;
            let y = row as f32 * 2.0 + 1.0 - cy;
            let cell = &mut buf[(area.x + col, area.y + row)];
            if !state.monochrome && !transparent {
                let pixels = std::array::from_fn(|i| {
                    let px = (x + (i % 2) as f32 * 0.5 - 0.25) / r;
                    let py = (y + (i / 2) as f32 * 0.5 - 0.75) / r;
                    let mut color = filtered(px, py, 0.5 / r, 3, t);
                    let (u, v) = local(px, py);
                    if v > 0.0 || u * u + v * v > 1.0 {
                        let near = (u - 2.02 * hx).hypot(v - 2.02 * hy / 3.65);
                        color = blend(color, CREAM, (1.0 - near * 6.0).max(0.0));
                    }
                    let Color::Rgb(red, green, blue) = color else {
                        unreachable!()
                    };
                    [red, green, blue]
                });
                if pixels != [NIGHT; 8] {
                    let (glyph, ink, paper) = block(pixels);
                    cell.set_char(glyph).set_fg(ink).set_bg(paper);
                }
                continue;
            }
            // Transparent and monochrome terminals draw both the rim and cloud
            // bands on the braille grid, at twice the horizontal resolution.
            let mut mask = 0;
            let mut glow = 0.0_f32;
            for (a, column) in dots.iter().enumerate() {
                for (b, bit) in column.iter().enumerate() {
                    let (u, v) = local(
                        (x + a as f32 * 0.5 - 0.25) / r,
                        (y + b as f32 * 0.5 - 0.75) / r,
                    );
                    let d = (u * u + v * v).sqrt();
                    let orbit = (u * u + (v * 3.65).powi(2)).sqrt();
                    let near = (u - 2.02 * hx).hypot(v - 2.02 * hy / 3.65);
                    let visible_ring = d > 1.0 || v > 0.0;
                    let body = d <= 1.0
                        && ((d - 1.0).abs() * r < 0.8
                            || (v - 0.2 * (1.0 - d * d).sqrt()).abs() < 0.08);
                    if body
                        || visible_ring
                            && ((1.38..1.77).contains(&orbit)
                                || (orbit - 2.02).abs() < 0.075
                                || near < 0.14)
                    {
                        mask |= bit;
                        glow = glow.max((1.0 - near * 1.8).max(0.0));
                    }
                }
            }
            if mask != 0 {
                cell.set_char(char::from_u32(0x2800 + mask as u32).unwrap());
                if !state.monochrome {
                    let tint = blend(LILAC, PEACH, (0.50 - x * 0.35 / r).clamp(0.0, 1.0));
                    cell.set_fg(blend(tint, CREAM, glow));
                }
            }
        }
    }
}

pub(super) fn paint(buf: &mut Buffer, area: Rect, t: f32, state: &State) {
    let image = canvas(area);
    let native = state.terminal_image.ready();
    if let Some(planet) = native {
        planet.render(image, buf);
    } else {
        characters(buf, image, t, state);
    }
    for (i, &(x, y)) in [
        (0.025, 0.16),
        (0.019, 0.46),
        (0.04, 0.82),
        (0.965, 0.25),
        (0.98, 0.62),
        (0.97, 0.90),
        (0.22, 0.18),
        (0.8, 0.82),
        (0.71, 0.10),
        (0.14, 0.92),
    ]
    .iter()
    .enumerate()
    {
        let pos = (
            area.x + (x * area.width as f32) as u16,
            area.y + (y * area.height as f32) as u16,
        );
        if native.is_some() && image.contains(pos.into()) || buf[pos].symbol() != " " {
            continue;
        }
        let light = 0.5 + 0.5 * (t * 2.5 + i as f32 * 2.3).sin();
        let symbol = if light < 0.40 {
            '·'
        } else if light < 0.85 {
            '✧'
        } else {
            '✦'
        };
        buf[pos].set_char(symbol);
        if !state.monochrome {
            buf[pos].set_fg(blend(VIOLET, if i % 2 == 0 { PEACH } else { LILAC }, light));
        }
    }
}
