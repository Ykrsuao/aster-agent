// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Pure, width-bounded status rows, with real data shared by the screen and previews.

use chrono::{Local, TimeZone};
use ratatui::{
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::{Config, Layout};
use crate::state::{clean, Entry, State};

pub struct Row {
    pub line: Line<'static>,
    pub command: &'static str,
    pub element: &'static str,
}

struct Theme<'a> {
    config: &'a Config,
    monochrome: bool,
    columns: usize,
}

impl Theme<'_> {
    fn style(&self, role: &str) -> Style {
        if self.monochrome {
            return Style::default();
        }
        let default = match role {
            "model" if self.config.layout == Layout::Codex => Color::Rgb(246, 226, 183),
            "project" if self.config.layout == Layout::Codex => Color::Rgb(171, 223, 167),
            "model" => Color::Rgb(177, 185, 249),
            "project" => Color::Rgb(190, 190, 190),
            "text" => Color::Rgb(225, 225, 225),
            "context" => Color::Rgb(147, 186, 133),
            "warning" => Color::Rgb(220, 186, 115),
            "critical" => Color::Rgb(224, 130, 130),
            _ => Color::Rgb(128, 128, 128),
        };
        let color = self
            .config
            .colors
            .get(role)
            .and_then(|text| {
                if text == "reset" {
                    Some(Color::Reset)
                } else if let Ok(index) = text.parse::<u8>() {
                    Some(Color::Indexed(index))
                } else {
                    u32::from_str_radix(text.strip_prefix('#')?, 16)
                        .ok()
                        .map(|rgb| Color::Rgb((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8))
                }
            })
            .unwrap_or(default);
        Style::default().fg(color)
    }
    fn usage(&self, ratio: f64) -> Style {
        self.style(
            if ratio * 100.0 >= f64::from(self.config.critical_percent) {
                "critical"
            } else if ratio * 100.0 >= f64::from(self.config.warning_percent) {
                "warning"
            } else {
                "context"
            },
        )
    }
    fn label<'a>(&self, en: &'a str, zh: &'a str) -> &'a str {
        if self.config.language == "zh" {
            zh
        } else {
            en
        }
    }

    fn token_label(&self) -> &'static str {
        if self.config.token_scope == "request" {
            self.label("Tokens (last)", "Token（本次）")
        } else {
            self.label("Tokens", "Token")
        }
    }

    fn label_width(&self) -> usize {
        if self.config.layout != Layout::Expanded || self.columns < 60 {
            return 0;
        }
        let width = self.label("Reasoning", "思考强度").width();
        if self.config.elements.iter().any(|name| name == "tokens") {
            width.max(self.token_label().width())
        } else {
            width
        }
    }

    fn metric_label(&self, label: &str) -> Span<'static> {
        if self.config.layout == Layout::Band {
            return Span::styled(format!("{label} "), self.style("muted"));
        }
        let padding = self.label_width().saturating_sub(label.width());
        Span::styled(
            format!("{label}{} │ ", " ".repeat(padding)),
            self.style("muted"),
        )
    }

    fn value(&self, value: impl Into<String>) -> Span<'static> {
        let value = value.into();
        let style = self.style(if matches!(value.as_str(), "n/a" | "—") {
            "muted"
        } else {
            "text"
        });
        Span::styled(value, style)
    }

    fn separate(&self, spans: &mut Vec<Span<'static>>) {
        if !spans.is_empty() {
            spans.push(Span::styled(" · ", self.style("muted")));
        }
    }

    fn field(&self, spans: &mut Vec<Span<'static>>, label: &str, value: impl Into<String>) {
        let value = value.into();
        if self.config.layout == Layout::Band && matches!(value.as_str(), "n/a" | "—") {
            return;
        }
        self.separate(spans);
        spans.push(Span::styled(format!("{label} "), self.style("muted")));
        spans.push(self.value(value));
    }
}

fn fit(text: &str, columns: usize) -> String {
    let text = clean(text).replace(['\n', '\r', '\t'], " ");
    if text.width() <= columns {
        return text;
    }
    if columns == 0 {
        return String::new();
    }
    let mut result = String::new();
    for glyph in text.graphemes(true) {
        if result.width() + glyph.width() >= columns {
            break;
        }
        result.push_str(glyph);
    }
    result.push('…');
    result
}

fn clip(line: Line<'static>, columns: usize) -> Line<'static> {
    let style = line.style;
    let mut remaining = columns;
    let mut spans = Vec::new();
    for span in line.spans {
        if remaining == 0 {
            break;
        }
        let text = fit(&span.content, remaining);
        remaining = remaining.saturating_sub(text.width());
        spans.push(Span::styled(text, span.style));
    }
    Line::from(spans).style(style)
}

fn metric_row(
    element: &'static str,
    command: &'static str,
    label: &str,
    details: Vec<Span<'static>>,
    theme: &Theme<'_>,
) -> Row {
    let mut spans = vec![theme.metric_label(label)];
    spans.extend(details);
    Row {
        element,
        command,
        line: Line::from(spans),
    }
}

fn count(value: Option<u64>) -> String {
    value.map_or("n/a".into(), |value| {
        if value >= 1_000_000 {
            format!("{:.1}m", value as f64 / 1_000_000.0)
        } else if value >= 10_000 {
            format!("{:.1}k", value as f64 / 1000.0)
        } else {
            value.to_string()
        }
    })
}

fn count_k(value: Option<u64>) -> String {
    match value {
        None => "n/a".into(),
        Some(0) => "0k".into(),
        Some(value) => format!("{:.1}k", value as f64 / 1000.0),
    }
}

fn money(value: Option<f64>, partial: bool) -> String {
    value
        .filter(|value| value.is_finite() && *value >= 0.0)
        .map_or("n/a".into(), |value| {
            format!("{}${value:.4}", if partial { "≥" } else { "" })
        })
}

fn elapsed(seconds: f64) -> String {
    let seconds = seconds.max(0.0) as u64;
    if seconds >= 3600 {
        format!("{}h {}m", seconds / 3600, seconds / 60 % 60)
    } else if seconds >= 60 {
        format!("{}m {}s", seconds / 60, seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

fn path_name(path: &str, levels: usize) -> String {
    if levels == 0 {
        return clean(path);
    }
    let path = std::path::Path::new(path);
    let components: Vec<_> = path.components().collect();
    components[components.len().saturating_sub(levels)..]
        .iter()
        .collect::<std::path::PathBuf>()
        .display()
        .to_string()
}

fn project_model(state: &State) -> &str {
    let cfg = &state.hud.config;
    let model = if cfg.model_override.is_empty() {
        &state.model
    } else {
        &cfg.model_override
    };
    if cfg.model_format == "short" {
        model.rsplit(':').next().unwrap_or(model)
    } else {
        model
    }
}

fn project_controls(
    state: &State,
    columns: usize,
    theme: &Theme<'_>,
    inline_effort: bool,
) -> Line<'static> {
    let mut spans = Vec::new();
    if state.runtime_supported {
        spans.push(Span::styled(
            format!(
                " · {}{}",
                if columns >= 60 { "Permissions: " } else { "" },
                clean(state.permission_label())
            ),
            theme.style("muted"),
        ));
    }
    if inline_effort {
        if let Some(effort) = reasoning_level(state) {
            spans.push(Span::styled(" · ", theme.style("muted")));
            spans.push(Span::styled(
                clean(effort),
                theme.style("model").add_modifier(Modifier::BOLD),
            ));
        }
    }
    Line::from(spans)
}

fn project(state: &State, columns: usize, theme: &Theme<'_>, inline_effort: bool) -> Row {
    let controls = project_controls(state, columns, theme, inline_effort);
    let model = fit(
        project_model(state),
        columns.saturating_sub(controls.width() + 2),
    );
    let mut spans = vec![
        Span::styled("[", theme.style("muted")),
        Span::styled(model, theme.style("model").add_modifier(Modifier::BOLD)),
        Span::styled("]", theme.style("muted")),
    ];
    spans.extend(controls.spans);
    let details = project_details(state, theme);
    let remaining = columns.saturating_sub(spans.iter().map(Span::width).sum::<usize>());
    if remaining > 3 {
        spans.push(Span::styled(" │ ", theme.style("muted")));
        spans.extend(clip(Line::from(details), remaining - 3).spans);
    }
    Row {
        element: "project",
        command: "/status",
        line: Line::from(spans),
    }
}

fn project_details(state: &State, theme: &Theme<'_>) -> Vec<Span<'static>> {
    let cfg = &state.hud.config;
    let mut details = vec![Span::styled(
        clean(&path_name(&state.workspace, cfg.path_levels)),
        theme.style("project").add_modifier(Modifier::BOLD),
    )];
    if let Some(git) = state.hud.host.git.as_ref().filter(|_| cfg.git) {
        let mut label = format!(
            "  {}{}",
            clean(&git.branch),
            if git.dirty { "*" } else { "" }
        );
        if git.ahead > 0 {
            label.push_str(&format!(" ↑{}", git.ahead));
        }
        if git.behind > 0 {
            label.push_str(&format!(" ↓{}", git.behind));
        }
        if git.worktree {
            label.push_str(" · worktree");
        }
        if cfg.git_details {
            label.push_str(&format!(
                " · ~{} +{} -{} ?{}",
                git.modified, git.added, git.deleted, git.untracked,
            ));
            if git.line_counts_available || cfg.layout != Layout::Band {
                label.push_str(&format!(
                    " (+{} -{})",
                    count(git.line_counts_available.then_some(git.lines_added)),
                    count(git.line_counts_available.then_some(git.lines_deleted))
                ));
            }
        }
        if git.conflicts > 0 {
            label.push_str(&format!(" · {} conflicts", git.conflicts));
        }
        details.push(Span::styled(
            label,
            theme.style(if git.conflicts > 0 {
                "critical"
            } else {
                "muted"
            }),
        ));
    }
    let provider = if cfg.provider.is_empty() {
        &state.hud.telemetry.environment.provider
    } else {
        &cfg.provider
    };
    if !provider.is_empty() {
        details.push(Span::styled(
            format!(" · {}", clean(provider)),
            theme.style("muted"),
        ));
    }
    if state.sandbox {
        details.push(Span::styled(" · Python sandbox", theme.style("muted")));
    }
    details
}

fn reasoning_level(state: &State) -> Option<&str> {
    match state.runtime.get("reasoningLevel") {
        Some(level) => level.as_str().filter(|level| !level.trim().is_empty()),
        None => {
            let level = &state.hud.telemetry.environment.effort;
            (!level.trim().is_empty()).then_some(level.as_str())
        }
    }
}

fn reasoning_value(level: Option<&str>, theme: &Theme<'_>) -> Span<'static> {
    Span::styled(
        clean(level.unwrap_or(theme.label("model default", "模型默认"))),
        if level.is_some() {
            theme.style("model").add_modifier(Modifier::BOLD)
        } else {
            theme.style("muted")
        },
    )
}

fn usage(state: &State, columns: usize, theme: &Theme<'_>, single_row: bool) -> Row {
    let label = theme.label(if columns < 60 { "ctx" } else { "context" }, "上下文");
    let label = if theme.label_width() > 0 {
        theme.metric_label(label)
    } else {
        Span::styled(format!("{label} "), theme.style("muted"))
    };
    let cost = if state.cost.is_empty() {
        "cost —"
    } else {
        &state.cost
    };
    let band = state.hud.config.layout == Layout::Band;
    let show_cost =
        !band || (state.hud.config.elements.iter().any(|name| name == "cost") && known_cost(cost));
    let context_width = if band && (!single_row || !show_cost) {
        columns
    } else {
        let cost_width = if single_row {
            cost.width()
        } else {
            cost.width().min(columns / 2)
        };
        columns.saturating_sub(cost_width + 3)
    };
    let mut spans = Vec::new();
    let ratio = state.context_ratio.filter(|ratio| ratio.is_finite());
    let pending_window = state
        .context_window
        .filter(|_| ratio.is_none() && state.usage.is_empty());
    // A known capacity can show an empty track while usage is pending. Keep
    // this placeholder local to rendering; the measured ratio stays unknown.
    if let Some(ratio) = ratio.or(pending_window.map(|_| 0.0)) {
        let snapshot = state.context_snapshot.as_ref();
        let value =
            pending_window
                .map(|window| format!("0k / {}", count(Some(window))))
                .or_else(|| match state.hud.config.context_value.as_str() {
                    "tokens" => snapshot.map(|value| {
                        format!(
                            "{:.0}% used · {} / {}",
                            ratio * 100.0,
                            count_k(value.used),
                            count(value.window)
                        )
                    }),
                    "remaining" => snapshot.and_then(|value| value.used.zip(value.window)).map(
                        |(used, total)| format!("{} left", count(Some(total.saturating_sub(used)))),
                    ),
                    "both" => snapshot.map(|value| {
                        format!(
                            "{:.0}% used · {} / {}",
                            ratio * 100.0,
                            count_k(value.used),
                            count(value.window)
                        )
                    }),
                    _ => None,
                })
                .unwrap_or_else(|| format!("{:.0}% used", ratio * 100.0));
        let bar_width = 10;
        let label_width = label.width();
        spans.push(label);
        if state.hud.config.context_bar
            && columns >= 40
            && label_width + bar_width + value.width() < context_width
        {
            let filled = (ratio.clamp(0.0, 1.0) * bar_width as f64).round() as usize;
            let filled = if ratio > 0.0 { filled.max(1) } else { filled };
            spans.push(Span::styled("▓".repeat(filled), theme.usage(ratio)));
            spans.push(Span::styled(
                "░".repeat(bar_width - filled),
                theme.style("muted"),
            ));
            spans.push(Span::raw(" "));
        }
        spans.push(Span::styled(
            value,
            if pending_window.is_some() {
                theme.style("muted")
            } else {
                theme.usage(ratio).add_modifier(Modifier::BOLD)
            },
        ));
    } else if !band || !(state.usage.is_empty() || state.usage == "context n/a") {
        if state.usage.is_empty() || state.usage == "context n/a" {
            spans.push(label);
            spans.push(theme.value(if state.usage.is_empty() { "—" } else { "n/a" }));
        } else {
            spans.push(Span::styled(
                state
                    .usage
                    .replace(" tokens", if columns < 60 { " tok" } else { " tokens" }),
                theme.style("muted"),
            ));
        }
    }
    let mut line = if band && !single_row {
        Line::from(spans)
    } else {
        clip(Line::from(spans), context_width)
    };
    if show_cost {
        if !line.spans.is_empty() {
            line.spans.push(Span::styled(" │ ", theme.style("muted")));
        }
        if let Some(value) = cost.strip_prefix("cost ") {
            line.spans.push(Span::styled("cost ", theme.style("muted")));
            line.spans
                .push(Span::styled(value.to_owned(), theme.style("project")));
        } else {
            line.spans.push(theme.value(cost));
        }
    }
    if let Some(speed) = state
        .hud
        .telemetry
        .latest
        .speed
        .filter(|value| value.is_finite() && *value >= 0.0)
    {
        theme.separate(&mut line.spans);
        line.spans
            .push(Span::styled(format!("{speed:.1}"), theme.style("project")));
        line.spans
            .push(Span::styled(" tok/s", theme.style("muted")));
    }
    Row {
        element: "usage",
        command: "/context",
        line,
    }
}

fn element(
    state: &State,
    name: &str,
    columns: usize,
    theme: &Theme<'_>,
    now: f64,
    reserve_expanded_rows: bool,
) -> Option<Row> {
    let hud = &state.hud;
    let metrics = &hud.telemetry;
    let fresh = |updated: Option<f64>| {
        updated.is_some_and(|time| {
            time.is_finite()
                && time <= now + 60.0
                && now - time <= hud.config.external_usage_ttl_seconds as f64
        })
    };
    let tokens = if hud.config.token_scope == "request" {
        &metrics.latest.tokens
    } else {
        &metrics.tokens
    };
    if hud.config.layout == Layout::Band {
        let missing = match name {
            "tokens" => {
                tokens.input.is_none()
                    && tokens.output.is_none()
                    && tokens.reasoning.is_none()
                    && metrics.calls == 0
                    && metrics.failed_calls == 0
            }
            "cost" => {
                !(known_cost(&state.cost)
                    || hud.config.daily_cost && hud.host.daily_cost.is_some()
                    || hud.config.weekly_cost && hud.host.weekly_cost.is_some())
            }
            "skills" => {
                metrics.stream_id.is_empty()
                    && metrics.environment.skills.is_empty()
                    && metrics.environment.available_skills == 0
                    && metrics.environment.mcp_servers.is_empty()
                    && hud.host.instruction_files.is_empty()
            }
            "memory" => hud.host.memory.is_none(),
            "session" => metrics.started_at.is_none() && metrics.latest.responded_at.is_none(),
            _ => false,
        };
        if missing {
            return None;
        }
    }
    let row = match name {
        "project" => project(state, columns, theme, false),
        "usage" => usage(state, columns, theme, false),
        "reasoning" => metric_row(
            "reasoning",
            "/effort",
            theme.label("Reasoning", "思考强度"),
            vec![reasoning_value(reasoning_level(state), theme)],
            theme,
        ),
        "tokens" => {
            let mut details = Vec::new();
            theme.field(&mut details, "in", count(tokens.input));
            theme.field(&mut details, "out", count(tokens.output));
            theme.field(&mut details, "reasoning", count(tokens.reasoning));
            if hud.config.token_scope != "request" {
                theme.separate(&mut details);
                details.push(theme.value(metrics.calls.to_string()));
                details.push(Span::styled(
                    if metrics.failed_calls > 0 {
                        " completed"
                    } else {
                        " calls"
                    },
                    theme.style("muted"),
                ));
                if metrics.failed_calls > 0 {
                    theme.separate(&mut details);
                    details.push(Span::styled(
                        format!("{} failed", metrics.failed_calls),
                        theme.style("critical"),
                    ));
                }
            }
            metric_row("tokens", "/hud info", theme.token_label(), details, theme)
        }
        "cache" => {
            let hit = tokens
                .cache_read
                .zip(tokens.input)
                .filter(|(cached, input)| *input > 0 && cached <= input)
                .map_or("n/a".into(), |(cached, input)| {
                    format!("{:.1}%", cached as f64 / input as f64 * 100.0)
                });
            let expiry = hud
                .host
                .cache_expires_at
                .filter(|_| {
                    !hud.config.external_usage_path.is_empty() && fresh(hud.host.usage_updated_at)
                })
                .or_else(|| {
                    metrics
                        .latest
                        .cache_expires_at
                        .filter(|_| fresh(metrics.latest.responded_at))
                })
                .filter(|value| value.is_finite() && *value >= 0.0)
                .map(|value| {
                    if value <= now {
                        "expired".into()
                    } else {
                        Local
                            .timestamp_opt(value as i64, 0)
                            .single()
                            .map_or(String::new(), |date| {
                                format!("until {}", date.format("%H:%M"))
                            })
                    }
                })
                .unwrap_or_default();
            if hud.config.layout == Layout::Band
                && tokens.cache_read.is_none()
                && tokens.cache_write.is_none()
                && expiry.is_empty()
            {
                return None;
            }
            let mut details = Vec::new();
            theme.field(&mut details, "read", count(tokens.cache_read));
            theme.field(&mut details, "write", count(tokens.cache_write));
            theme.field(&mut details, "hit", hit);
            if !expiry.is_empty() {
                theme.separate(&mut details);
                details.push(Span::styled(expiry, theme.style("muted")));
            }
            metric_row(
                "cache",
                "/hud info",
                theme.label(
                    if hud.config.token_scope == "request" {
                        "Cache (last)"
                    } else {
                        "Cache (session)"
                    },
                    if hud.config.token_scope == "request" {
                        "缓存（本次）"
                    } else {
                        "缓存（会话）"
                    },
                ),
                details,
                theme,
            )
        }
        "cost" => {
            let mut details = Vec::new();
            theme.field(
                &mut details,
                "session",
                if state.cost.is_empty() {
                    "—"
                } else {
                    state.cost.strip_prefix("cost ").unwrap_or(&state.cost)
                },
            );
            if hud.config.daily_cost {
                theme.field(
                    &mut details,
                    "today",
                    money(hud.host.daily_cost, hud.host.daily_cost_partial),
                );
            }
            if hud.config.weekly_cost {
                theme.field(
                    &mut details,
                    "week",
                    money(hud.host.weekly_cost, hud.host.weekly_cost_partial),
                );
            }
            metric_row(
                "cost",
                "/hud info",
                theme.label("Cost", "费用"),
                details,
                theme,
            )
        }
        "tools" => {
            let tools: Vec<_> = state
                .entries
                .iter()
                .filter_map(|entry| {
                    if let Entry::Tool(tool) = entry {
                        Some(tool)
                    } else {
                        None
                    }
                })
                .collect();
            if tools.is_empty() && !reserve_expanded_rows {
                return None;
            }
            let active: Vec<_> = tools
                .iter()
                .filter(|tool| matches!(tool.status.as_str(), "pending" | "in_progress"))
                .collect();
            let completed = tools
                .iter()
                .filter(|tool| tool.status == "completed")
                .count();
            let failed = tools
                .iter()
                .filter(|tool| matches!(tool.status.as_str(), "failed" | "cancelled"))
                .count();
            let mut details = Vec::new();
            if hud.config.layout == Layout::Band {
                // The transcript already shows each command and timer. Keep the
                // summary height independent of the length of those commands.
                if !active.is_empty() {
                    details.push(Span::styled("◐ ", theme.style("model")));
                    details.push(theme.value(active.len().to_string()));
                }
            } else {
                for tool in active.iter().take(hud.config.activity_limit) {
                    theme.separate(&mut details);
                    details.push(Span::styled("◐ ", theme.style("model")));
                    details.push(theme.value(fit(&tool.title, 32)));
                    if let Some(seconds) = tool.elapsed_seconds() {
                        details.push(Span::styled(
                            format!(" ({})", elapsed(seconds)),
                            theme.style("muted"),
                        ));
                    }
                }
            }
            theme.separate(&mut details);
            details.push(Span::styled("✓ ", theme.style("context")));
            details.push(theme.value(completed.to_string()));
            if failed > 0 {
                theme.separate(&mut details);
                details.push(Span::styled(format!("! {failed}"), theme.style("critical")));
            }
            metric_row(
                "tools",
                "/tools",
                theme.label("Tools", "工具"),
                details,
                theme,
            )
        }
        "tasks" => {
            let steps = state.tasks["steps"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_default();
            let current = state.tasks["currentTask"]
                .as_str()
                .filter(|task| !task.trim().is_empty());
            let waiting = state.tasks["waitReason"]
                .as_str()
                .filter(|reason| !reason.trim().is_empty())
                .filter(|_| {
                    state.active_turn_id.is_none() || (steps.is_empty() && current.is_none())
                });
            if steps.is_empty() && waiting.is_none() && current.is_none() && !reserve_expanded_rows
            {
                return None;
            }
            let done = steps
                .iter()
                .filter(|step| step["status"] == "completed")
                .count();
            let blocked = steps
                .iter()
                .filter(|step| {
                    step["blockedBy"]
                        .as_array()
                        .is_some_and(|items| !items.is_empty())
                })
                .count();
            let mut details = Vec::new();
            if !steps.is_empty() {
                details.push(theme.value(format!("{done}/{}", steps.len())));
            }
            if let Some(reason) = waiting {
                theme.separate(&mut details);
                details.push(Span::styled(
                    clean(state.activity_label(reason)),
                    theme.style("warning"),
                ));
            }
            if let Some(current) = current {
                theme.separate(&mut details);
                details.push(theme.value(clean(current)));
            } else if waiting.is_none() {
                theme.separate(&mut details);
                details.push(theme.value(theme.label(
                    if steps.is_empty() {
                        "idle"
                    } else if done == steps.len() {
                        "complete"
                    } else {
                        "pending"
                    },
                    if steps.is_empty() {
                        "空闲"
                    } else if done == steps.len() {
                        "已完成"
                    } else {
                        "待处理"
                    },
                )));
            }
            if blocked > 0 {
                theme.separate(&mut details);
                details.push(Span::styled(
                    format!("{blocked} blocked"),
                    theme.style("warning"),
                ));
            }
            metric_row(
                "tasks",
                "/tasks",
                if steps.is_empty() {
                    theme.label("Status", "状态")
                } else {
                    theme.label("Plan", "计划")
                },
                details,
                theme,
            )
        }
        "agents" => {
            let jobs = state.tasks["jobs"]
                .as_array()
                .filter(|jobs| !jobs.is_empty());
            let Some(jobs) = jobs else {
                if !reserve_expanded_rows {
                    return None;
                }
                return Some(metric_row(
                    "agents",
                    "/tasks",
                    theme.label("Jobs", "后台作业"),
                    vec![theme.value("0 running")],
                    theme,
                ));
            };
            let active = jobs.iter().filter(|job| job["status"] == "running").count();
            let mut details = vec![
                theme.value(format!("{active}/{}", jobs.len())),
                Span::styled(" running", theme.style("muted")),
            ];
            for job in jobs.iter().take(hud.config.activity_limit) {
                let live_elapsed = (job["status"] == "running")
                    .then(|| job["startedAt"].as_f64())
                    .flatten()
                    .filter(|started| started.is_finite() && *started >= 0.0 && *started <= now)
                    .map(|started| now - started);
                let seconds = live_elapsed
                    .or_else(|| job["elapsedSeconds"].as_f64())
                    .filter(|seconds| seconds.is_finite() && *seconds >= 0.0);
                let (marker, role) = match job["status"].as_str() {
                    Some("running") => ("◐ ", "model"),
                    Some("failed") => ("! ", "critical"),
                    Some("cancelled") => ("× ", "muted"),
                    Some("done" | "completed") => ("✓ ", "context"),
                    _ => ("? ", "muted"),
                };
                theme.separate(&mut details);
                details.push(Span::styled(marker, theme.style(role)));
                let title = job["title"].as_str().unwrap_or("job");
                details.push(theme.value(if hud.config.layout == Layout::Band {
                    clean(title)
                } else {
                    fit(title, 32)
                }));
                if let Some(seconds) = seconds {
                    details.push(Span::styled(
                        format!(" ({})", elapsed(seconds)),
                        theme.style("muted"),
                    ));
                }
            }
            metric_row(
                "agents",
                "/tasks",
                theme.label("Jobs", "后台作业"),
                details,
                theme,
            )
        }
        "skills" => {
            let environment = &metrics.environment;
            let details = if metrics.stream_id.is_empty() {
                if hud.config.layout == Layout::Band {
                    vec![theme.value(format!("{} AGENTS.md", hud.host.instruction_files.len()))]
                } else {
                    vec![theme.value("n/a")]
                }
            } else {
                let mut details = vec![
                    theme.value(format!(
                        "{}/{}",
                        environment.skills.len(),
                        environment.available_skills,
                    )),
                    Span::styled(" active", theme.style("muted")),
                ];
                theme.field(
                    &mut details,
                    "MCP",
                    environment.mcp_servers.len().to_string(),
                );
                theme.separate(&mut details);
                details.push(theme.value(hud.host.instruction_files.len().to_string()));
                details.push(Span::styled(" AGENTS.md", theme.style("muted")));
                if !environment.skills.is_empty() {
                    theme.separate(&mut details);
                    details.push(Span::styled(
                        environment
                            .skills
                            .iter()
                            .take(hud.config.activity_limit)
                            .map(|name| clean(name))
                            .collect::<Vec<_>>()
                            .join(", "),
                        theme.style("muted"),
                    ));
                    let hidden = environment
                        .skills
                        .len()
                        .saturating_sub(hud.config.activity_limit);
                    if hidden > 0 {
                        details.push(Span::styled(format!(" +{hidden}"), theme.style("muted")));
                    }
                }
                details
            };
            metric_row(
                "skills",
                "/skills",
                theme.label("Skills", "技能"),
                details,
                theme,
            )
        }
        "memory" => metric_row(
            "memory",
            "/hud info",
            theme.label("Host RAM", "主机内存"),
            hud.host.memory.map_or_else(
                || vec![theme.value("n/a")],
                |(used, total)| {
                    vec![
                        theme.value(format!(
                            "{:.1}/{:.1}",
                            used as f64 / 1073741824.0,
                            total as f64 / 1073741824.0,
                        )),
                        Span::styled(" GiB · ", theme.style("muted")),
                        theme.value(format!("{:.0}%", used as f64 / total.max(1) as f64 * 100.0)),
                    ]
                },
            ),
            theme,
        ),
        "limits" => {
            let limits = if !hud.config.external_usage_path.is_empty() {
                &hud.host.limits
            } else {
                &metrics.latest.limits
            };
            let updated = if hud.config.external_usage_path.is_empty() {
                metrics
                    .latest
                    .limits_updated_at
                    .or(metrics.latest.responded_at)
            } else {
                hud.host.usage_updated_at
            };
            let fresh = fresh(updated);
            // Gateway snapshots have their own observation clock. Retain an
            // older observation as explicitly historical, never as fresh usage.
            let last_known = metrics.latest.limits_updated_at.filter(|time| {
                hud.config.external_usage_path.is_empty()
                    && !fresh
                    && time.is_finite()
                    && *time >= 0.0
                    && *time <= now + 60.0
            });
            let parts: Vec<_> = limits
                .iter()
                .filter(|limit| {
                    (fresh || last_known.is_some())
                        && limit.percent.is_finite()
                        && (0.0..=100.0).contains(&limit.percent)
                        && limit.resets_at.is_none_or(|reset| reset > now)
                })
                .map(|limit| {
                    let percent = if limit.percent > 0.0 && limit.percent < 0.01 {
                        "<0.01%".into()
                    } else if limit.percent > 0.0 && limit.percent < 1.0 {
                        format!("{:.2}%", limit.percent)
                    } else {
                        format!("{:.0}%", limit.percent)
                    };
                    format!(
                        "{} {percent}{}",
                        clean(&limit.label),
                        limit.resets_at.map_or(String::new(), |reset| format!(
                            " · resets {}",
                            elapsed(reset - now)
                        ))
                    )
                })
                .collect();
            let details = if parts.is_empty() {
                if hud.config.layout == Layout::Band {
                    return None;
                }
                vec![theme.value("n/a")]
            } else if let Some(observed) = last_known {
                vec![Span::styled(
                    format!(
                        "{} {}{} · {}",
                        theme.label("last known", "上次数据"),
                        elapsed(now - observed),
                        theme.label(" ago", "前"),
                        parts.join(" │ ")
                    ),
                    theme.style("muted"),
                )]
            } else {
                vec![theme.value(parts.join(" │ "))]
            };
            metric_row(
                "limits",
                "/hud info",
                theme.label("Limits", "额度"),
                details,
                theme,
            )
        }
        "session" => {
            let mut details = Vec::new();
            if let Some(time) = metrics.started_at {
                details.push(theme.value(elapsed(now - time)));
            } else if hud.config.layout != Layout::Band {
                details.push(theme.value("—"));
            }
            theme.field(
                &mut details,
                if state.active_turn_id.is_some() {
                    theme.label("last model call", "上次模型调用")
                } else {
                    theme.label("last reply", "上次回复")
                },
                metrics
                    .latest
                    .responded_at
                    .map_or("—".into(), |time| format!("{} ago", elapsed(now - time))),
            );
            metric_row(
                "session",
                "/hud info",
                theme.label("Session", "会话"),
                details,
                theme,
            )
        }
        "custom" => {
            if hud.config.custom_text.is_empty() {
                if !reserve_expanded_rows {
                    return None;
                }
                return Some(metric_row(
                    "custom",
                    "/hud",
                    theme.label("Custom", "自定义"),
                    vec![theme.value("—")],
                    theme,
                ));
            }
            Row {
                element: "custom",
                command: "/hud",
                line: Line::styled(clean(&hud.config.custom_text), theme.style("muted")),
            }
        }
        _ => return None,
    };
    Some(row)
}

fn known_cost(cost: &str) -> bool {
    !matches!(cost.trim(), "" | "cost n/a" | "cost —" | "n/a" | "—")
}

fn wrap_row(row: Row, columns: usize) -> Vec<Row> {
    crate::text_selection::wrap(row.line, columns)
        .into_iter()
        .map(|fragment| Row {
            line: fragment.line,
            command: row.command,
            element: row.element,
        })
        .collect()
}

fn band_rows(
    state: &State,
    columns: usize,
    budget: usize,
    theme: &Theme<'_>,
    now: f64,
    status_in_activity: bool,
) -> (Vec<Row>, Option<u16>) {
    if budget == 0 {
        return (Vec::new(), None);
    }
    let cfg = &state.hud.config;
    let enabled = |name: &str| cfg.elements.iter().any(|element| element == name);
    let effort = reasoning_level(state);
    let show_reasoning =
        enabled("reasoning") && (effort.is_some() || state.runtime.get("reasoningLevel").is_some());
    let mut rows = Vec::new();
    let mut deferred_reasoning = false;
    if enabled("project") {
        let mut spans = vec![
            Span::styled("[", theme.style("muted")),
            Span::styled(
                clean(project_model(state)),
                theme.style("model").add_modifier(Modifier::BOLD),
            ),
            Span::styled("]", theme.style("muted")),
        ];
        let reasoning_index = spans.len();
        if state.runtime_supported {
            spans.push(Span::styled(
                format!("  {}: ", theme.label("Permissions", "权限")),
                theme.style("muted"),
            ));
            spans.push(theme.value(clean(state.permission_label())));
        }
        if show_reasoning {
            let reasoning = [
                Span::styled(
                    format!("  {} ", theme.label("Reasoning", "思考强度")),
                    theme.style("muted"),
                ),
                reasoning_value(effort, theme),
            ];
            if effort.is_some()
                || spans
                    .iter()
                    .chain(&reasoning)
                    .map(Span::width)
                    .sum::<usize>()
                    <= columns
            {
                spans.splice(reasoning_index..reasoning_index, reasoning);
            } else {
                deferred_reasoning = true;
            }
        }
        rows.extend(wrap_row(
            Row {
                element: "project",
                command: "/status",
                line: Line::from(spans),
            },
            columns,
        ));
        rows.extend(wrap_row(
            Row {
                element: "project",
                command: "/status",
                line: Line::from(project_details(state, theme)),
            },
            columns,
        ));
    } else if show_reasoning {
        if let Some(row) = element(state, "reasoning", columns, theme, now, false) {
            rows.extend(wrap_row(row, columns));
        }
    }
    if enabled("usage") {
        let row = usage(state, columns, theme, budget == 1);
        if row.line.width() > 0 {
            rows.extend(wrap_row(row, columns));
        }
    }
    let metrics = &state.hud.telemetry;
    let tokens = if cfg.token_scope == "request" {
        &metrics.latest.tokens
    } else {
        &metrics.tokens
    };
    let mut summary = Vec::new();
    if enabled("tokens") && (tokens.input.is_some() || tokens.output.is_some()) {
        let mut counts = Vec::new();
        theme.field(&mut counts, "in", count(tokens.input));
        theme.field(&mut counts, "out", count(tokens.output));
        summary.push(theme.metric_label(theme.token_label()));
        summary.extend(counts);
    }
    if enabled("tokens") && metrics.failed_calls > 0 && cfg.token_scope != "request" {
        theme.separate(&mut summary);
        summary.push(Span::styled(
            format!("{} failed", metrics.failed_calls),
            theme.style("critical"),
        ));
    }
    if enabled("cache") {
        if let Some((cached, input)) = tokens
            .cache_read
            .zip(tokens.input)
            .filter(|(cached, input)| *input > 0 && cached <= input)
        {
            theme.field(
                &mut summary,
                theme.label("Cache hit", "缓存命中"),
                format!("{:.1}%", cached as f64 / input as f64 * 100.0),
            );
        }
    }
    if enabled("cost") {
        if cfg.daily_cost {
            theme.field(
                &mut summary,
                theme.label("Today", "今日"),
                money(state.hud.host.daily_cost, state.hud.host.daily_cost_partial),
            );
        }
        if cfg.weekly_cost {
            theme.field(
                &mut summary,
                theme.label("week", "本周"),
                money(
                    state.hud.host.weekly_cost,
                    state.hud.host.weekly_cost_partial,
                ),
            );
        }
    }
    if !state.hud.details_open && !summary.is_empty() {
        rows.extend(wrap_row(
            Row {
                element: "tokens",
                command: "/hud info",
                line: Line::from(summary),
            },
            columns,
        ));
    }
    for name in ["tools", "tasks", "agents", "custom"] {
        // Drop redundant status before wrapping and budgeting the remaining rows.
        if enabled(name) && !(name == "tasks" && status_in_activity) {
            if let Some(row) = element(state, name, columns, theme, now, false) {
                rows.extend(wrap_row(row, columns));
            }
        }
    }
    if state.hud.details_open {
        rows.extend(
            cfg.elements
                .iter()
                .filter(|name| {
                    matches!(
                        name.as_str(),
                        "tokens" | "cache" | "cost" | "skills" | "memory" | "limits" | "session"
                    )
                })
                .filter_map(|name| element(state, name, columns, theme, now, false))
                .flat_map(|row| wrap_row(row, columns)),
        );
    }
    // The first tool call should not push the composer up when there is
    // already room alongside the token counts. Keep wrapped fields separate.
    let mut tools_column = None;
    if let (Some(tools), Some(tokens)) = (
        rows.iter().position(|row| row.element == "tools"),
        rows.iter().position(|row| row.element == "tokens"),
    ) {
        let column = rows[tokens].line.width() + 3;
        if column + rows[tools].line.width() <= columns
            && rows
                .iter()
                .filter(|r| r.element == "tools" || r.element == "tokens")
                .count()
                == 2
        {
            let first = tools.min(tokens);
            let last = tools.max(tokens);
            rows.swap(first, tokens);
            let summary = rows.remove(last);
            let row = &mut rows[first];
            tools_column = Some(column as u16);
            row.line
                .push_span(Span::styled(" │ ", theme.style("muted")));
            row.line.spans.extend(summary.line.spans);
        }
    }
    if deferred_reasoning && rows.len() < budget {
        if let Some(row) = element(state, "reasoning", columns, theme, now, false) {
            let reasoning = wrap_row(row, columns);
            if reasoning.len() <= budget - rows.len() {
                rows.extend(reasoning);
            }
        }
    }
    if rows.len() > budget {
        if budget == 1 {
            if let Some(index) = rows.iter().position(|row| row.element == "usage") {
                let row = rows.remove(index);
                rows.insert(0, row);
            }
            rows.truncate(1);
        } else {
            rows.truncate(budget - 1);
            rows.push(Row {
                element: "details",
                command: "/hud info",
                line: clip(
                    Line::styled(
                        theme.label("▸ More details · /hud info", "▸ 更多详情 · /hud info"),
                        theme.style("muted"),
                    ),
                    columns,
                ),
            });
        }
    }
    (rows, tools_column)
}

pub fn rows(state: &State, columns: usize, max_rows: usize) -> Vec<Row> {
    rows_for_screen(state, columns, max_rows, false).0
}

/// When tools fit on the token row, return the column where its click target splits.
pub(crate) fn rows_for_screen(
    state: &State,
    columns: usize,
    max_rows: usize,
    status_in_activity: bool,
) -> (Vec<Row>, Option<u16>) {
    let cfg = &state.hud.config;
    if cfg.layout == Layout::Hidden || max_rows == 0 {
        return (vec![], None);
    }
    let columns = columns.min(cfg.max_width);
    let budget = max_rows.min(cfg.max_rows);
    let reserve_expanded_rows = cfg.layout == Layout::Expanded;
    let theme = Theme {
        config: cfg,
        monochrome: state.monochrome,
        columns,
    };
    let problem = state.hud.problem.as_ref().map(|problem| Row {
        element: "problem",
        command: "/hud info",
        line: clip(
            Line::styled(
                format!("HUD: {problem} · /hud info"),
                theme.style("critical"),
            ),
            columns,
        ),
    });
    if cfg.layout == Layout::Codex {
        let mut label = clean(project_model(state));
        if let Some(effort) = reasoning_level(state) {
            label.push_str(&format!(" {}", clean(effort)));
        }
        return (
            vec![problem.unwrap_or(Row {
                element: "project",
                command: "/model",
                line: clip(
                    Line::from(vec![
                        Span::raw("  "),
                        Span::styled(label, theme.style("model")),
                        Span::styled(" · ", theme.style("muted")),
                        Span::styled(clean(&state.workspace), theme.style("project")),
                    ]),
                    columns,
                ),
            })],
            None,
        );
    }
    let now = Local::now().timestamp() as f64;
    if cfg.layout == Layout::Band {
        let (mut rows, tools_column) = band_rows(
            state,
            columns,
            budget.saturating_sub(usize::from(problem.is_some())),
            &theme,
            now,
            status_in_activity,
        );
        if let Some(problem) = problem {
            rows.push(problem);
        }
        return (rows, tools_column);
    }
    let mut rows: Vec<_> = cfg
        .elements
        .iter()
        .filter_map(|name| element(state, name, columns, &theme, now, reserve_expanded_rows))
        .collect();
    let reasoning_visible = |merged: bool| {
        if budget == 1 && rows.iter().any(|row| row.element == "usage") {
            return false;
        }
        let visible = rows
            .len()
            .saturating_sub(usize::from(merged))
            .min(budget)
            .saturating_sub(usize::from(state.hud.problem.is_some()));
        rows.iter()
            .filter(|row| !merged || row.element != "usage")
            .take(visible)
            .any(|row| row.element == "reasoning")
    };
    let inline_effort = !reasoning_visible(false);
    let merged_inline_effort = !reasoning_visible(true);
    if let Some(index) = rows.iter().position(|row| row.element == "project") {
        rows[index] = project(state, columns, &theme, inline_effort);
    }
    if cfg.layout == Layout::Compact {
        if let (Some(project_index), Some(usage_index)) = (
            rows.iter().position(|row| row.element == "project"),
            rows.iter().position(|row| row.element == "usage"),
        ) {
            let project_width = columns.saturating_sub(rows[usage_index].line.width() + 3);
            let permission_reserve = if state.runtime_supported {
                "Accept edits"
                    .width()
                    .saturating_sub(clean(state.permission_label()).width())
            } else {
                0
            };
            let core_width = clean(project_model(state)).width()
                + project_controls(state, project_width, &theme, merged_inline_effort).width()
                + permission_reserve
                + 2;
            if project_width >= core_width.max(18) {
                let usage_row = rows.remove(usage_index);
                let project_index = project_index - usize::from(usage_index < project_index);
                rows[project_index].line = clip(
                    project(state, project_width, &theme, merged_inline_effort).line,
                    project_width,
                );
                rows[project_index]
                    .line
                    .spans
                    .push(Span::styled(" │ ", theme.style("muted")));
                rows[project_index].line.spans.extend(usage_row.line.spans);
                rows[project_index].element = "usage";
                rows[project_index].command = "/context";
            }
        }
    }
    if budget == 1 {
        if let Some(index) = rows.iter().position(|row| row.element == "usage") {
            let usage = rows.remove(index);
            rows.insert(0, usage);
        }
    }
    rows.truncate(budget);
    if let Some(problem) = problem {
        if !rows.is_empty() {
            rows.pop();
        }
        rows.push(problem);
    }
    for row in &mut rows {
        if status_in_activity && row.element == "tasks" {
            row.line = Line::styled(
                theme.label("Status shown above", "状态见上方"),
                theme.style("muted"),
            );
        }
        row.line = clip(std::mem::take(&mut row.line), columns);
    }
    (rows, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_hud_keeps_visible_activity_rows_within_a_short_budget() {
        let mut state = State::new("workspace".into(), "model".into(), false);
        state.hud.config.layout = Layout::Expanded;
        state.hud.config.elements = super::super::config::ELEMENTS
            .iter()
            .map(|element| (*element).to_owned())
            .collect();
        state.hud.config.max_rows = 16;

        let short = rows(&state, 120, 8);
        assert_eq!(short.len(), 8);
        assert!(short.iter().any(|row| row.element == "tools"));
        assert!(short.iter().any(|row| row.element == "tasks"));
        assert!(!short.iter().any(|row| row.element == "agents"));

        let bounded = rows(&state, 120, 12);
        assert_eq!(bounded.len(), 12);
        state.tasks = serde_json::json!({
            "waitReason": "Waiting for model",
            "jobs": [{"id":"job-1", "title":"Background task", "status":"running"}]
        });
        assert_eq!(rows(&state, 120, 12).len(), bounded.len());

        let full = rows(&state, 120, state.hud.config.elements.len());
        assert_eq!(full.len(), state.hud.config.elements.len());
        for element in ["tools", "tasks", "agents", "custom"] {
            assert!(full.iter().any(|row| row.element == element));
        }
    }
}
