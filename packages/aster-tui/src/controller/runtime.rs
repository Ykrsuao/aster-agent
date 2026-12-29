// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;

impl MessageStream {
    fn write(&mut self, content: &mut String, text: &str, replace: bool) {
        if replace {
            self.filter = crate::state::TerminalTextFilter::default();
            *content = self.filter.feed(text);
            self.received = content.len();
            return;
        }
        // On a retry the previous preview may already show these bytes. Keep it
        // steady until the new stream diverges, extends it, or ends early.
        let delta = self.filter.feed(text);
        if !content[self.received..].starts_with(&delta) {
            content.truncate(self.received);
            content.push_str(&delta);
        }
        self.received += delta.len();
        if self.complete {
            content.truncate(self.received);
        }
    }
}

impl Controller {
    pub(super) fn local_id(&mut self) -> String {
        self.next_local_id = self.next_local_id.wrapping_add(1);
        format!("{}-{}", self.id_prefix, self.next_local_id)
    }

    pub(super) fn runtime_request(
        &self,
        method: &'static str,
        mut params: Value,
        operation: RuntimeRequest,
    ) -> Vec<Action> {
        let Some(session) = self.state.session_id.clone() else {
            return vec![];
        };
        params["sessionId"] = json!(session);
        vec![request(
            method,
            params,
            Pending::Runtime {
                session,
                generation: self.state.conversation_generation,
                operation,
            },
        )]
    }

    pub(super) fn open_runtime(&mut self, overlay: Overlay) -> Vec<Action> {
        if !self.state.runtime_supported {
            self.state.notice("This backend does not expose session settings. Update aster-acp to use this control.", false);
            return vec![];
        }
        self.state.open(overlay);
        self.runtime_request("_aster/session/runtime", json!({}), RuntimeRequest::Inspect)
    }

    pub(super) fn model_selection_request(
        &mut self,
        operation: ModelSelectionRequest,
        params: Value,
    ) -> Vec<Action> {
        self.state.model_selection.generation =
            self.state.model_selection.generation.wrapping_add(1);
        self.state.model_selection.loading = true;
        self.state.model_selection.error.clear();
        let method = match operation {
            ModelSelectionRequest::List => "_aster/models/list",
            ModelSelectionRequest::Select => "_aster/models/select",
        };
        vec![request(
            method,
            params,
            Pending::ModelSelection {
                generation: self.state.model_selection.generation,
                operation,
            },
        )]
    }

    pub(super) fn model_selection_response(
        &mut self,
        generation: u64,
        operation: ModelSelectionRequest,
        value: &Value,
    ) -> Vec<Action> {
        if generation != self.state.model_selection.generation {
            return vec![];
        }
        self.state.model_selection.loading = false;
        if let Some(error) = value.get("error") {
            let reason = clean(
                error["data"]["reason"]
                    .as_str()
                    .or_else(|| error["message"].as_str())
                    .unwrap_or("Model selection failed."),
            );
            self.state.model_selection.error = reason.clone();
            self.state.notice(reason, true);
            return vec![];
        }
        let result = &value["result"];
        match operation {
            ModelSelectionRequest::List => {
                self.state.runtime["models"] = result["models"].clone();
            }
            ModelSelectionRequest::Select => {
                let Some(model) = result["model"].as_str().filter(|model| !model.is_empty()) else {
                    self.state.notice("Backend returned no model.", true);
                    return vec![];
                };
                self.state.model = clean(model);
                self.state.overlay = None;
                return self.start_session();
            }
        }
        vec![]
    }

    pub(super) fn configure(&mut self, params: Value) -> Vec<Action> {
        if !self.state.runtime_supported || self.state.session_id.is_none() {
            self.state.notice("Session settings are not available until preparation finishes with a supported backend.", false);
            return vec![];
        }
        let permission_only = params
            .as_object()
            .is_some_and(|fields| fields.len() == 1 && fields.contains_key("permissionMode"));
        let live_permission = permission_only
            && self.operation == "prompt"
            && self.state.phase == Phase::Busy
            && !self.exiting;
        if self.pending.values().any(|pending| {
            matches!(pending, Pending::Runtime {
                session,
                generation,
                operation: RuntimeRequest::Permissions,
            } if self.state.session_id.as_ref() == Some(session)
                && *generation == self.state.conversation_generation)
        }) {
            self.state
                .notice("Wait for the current permission change to finish.", false);
            return vec![];
        }
        if (self.state.busy() && !live_permission) || self.state.phase == Phase::Failed {
            self.state.notice(
                "Finish or stop the active task before changing session settings.",
                false,
            );
            return vec![];
        }
        if !self.state.approvals.is_empty() {
            self.state.notice(
                "Resolve or cancel the pending approval before changing session settings.",
                false,
            );
            return vec![];
        }
        if !permission_only
            && self.state.tasks["jobs"]
                .as_array()
                .is_some_and(|jobs| jobs.iter().any(|job| job["status"] == "running"))
        {
            self.state.notice(
                "Stop or finish background jobs before changing session settings.",
                false,
            );
            return vec![];
        }
        if let Some(backend) = params.get("executionBackend") {
            let Some(backends) = self.state.runtime["executionBackends"].as_array() else {
                self.state.notice("Python sandbox controls have not been reported. Use /sandbox to inspect them or update aster-acp.", false);
                return vec![];
            };
            if !backends.contains(backend) {
                self.state.notice("This execution environment is unavailable. Refresh /sandbox or update aster-acp.", false);
                return vec![];
            }
            self.state.notice(crate::state::PYTHON_SANDBOX_SCOPE, false);
        }
        if params.get("reasoningLevel").is_some()
            && self.state.runtime.get("reasoningLevels").is_none()
        {
            self.state.notice(
                "Reasoning controls have not been reported. Use /effort to inspect them or update aster-acp.",
                false,
            );
            return vec![];
        }
        if params.get("permissionMode").is_some()
            && self.state.runtime.get("permissionMode").is_none()
        {
            self.state.notice(
                "This backend has not reported permission-mode support. Permissions are unchanged; update aster-acp to use this control.",
                false,
            );
            return vec![];
        }
        self.state.overlay = None;
        if live_permission {
            return self.runtime_request(
                "_aster/session/configure",
                params,
                RuntimeRequest::Permissions,
            );
        }
        if let Some(backend) = params.get("executionBackend") {
            self.begin(
                "sandbox",
                if backend == "sandbox" {
                    "Preparing Python sandbox… Esc cancels"
                } else {
                    "Switching to native Python… Esc cancels"
                },
            );
            self.deadline = None;
        } else {
            self.begin("configure", "Applying session settings…");
        }
        self.runtime_request(
            "_aster/session/configure",
            params,
            RuntimeRequest::Configure,
        )
    }

    pub(super) fn runtime_update(&mut self, value: &Value) {
        let picker_open = matches!(
            self.state.overlay,
            Some(
                Overlay::Models
                    | Overlay::Reasoning
                    | Overlay::Modes
                    | Overlay::Permissions
                    | Overlay::Sandbox
            )
        );
        let highlighted = if picker_open {
            self.state
                .choices()
                .get(self.state.selected)
                .map(|choice| choice.value.clone())
        } else {
            None
        };
        let current = match self.state.overlay {
            Some(Overlay::Models) => self.state.model.as_str(),
            Some(Overlay::Modes) => self.state.mode.as_str(),
            Some(Overlay::Permissions) => self.state.permission_mode(),
            Some(Overlay::Sandbox) => self.state.runtime["executionBackend"]
                .as_str()
                .unwrap_or(""),
            _ => self.state.runtime["reasoningSelection"]
                .as_str()
                .unwrap_or(""),
        };
        let focus_picker = picker_open
            && self.state.query.is_empty()
            && highlighted.as_deref().is_none_or(|value| value == current);
        if let Some(model) = value["model"].as_str() {
            let model = clean(model);
            if !model.is_empty() && model != self.state.model {
                self.state.model = model;
                self.state.usage.clear();
                self.state.context_window = None;
                self.state.context_ratio = None;
                self.state.context_snapshot = None;
                self.state.context_view = None;
                self.state.hud.telemetry.latest = crate::hud::Latest::default();
                self.state.hud.telemetry.environment.effort.clear();
                self.state.hud.telemetry.environment.provider.clear();
            }
        }
        if let Some(window) = value.get("contextWindow") {
            self.state.context_window = window.as_u64().filter(|window| *window > 0);
        }
        if let Some(mode) = value["mode"].as_str() {
            self.state.mode = clean(mode);
        }
        if let Some(approval) = value["approval"].as_str() {
            self.state.approval_policy = clean(approval);
        }
        if let Some(backend) = value["executionBackend"].as_str() {
            self.state.sandbox = backend == "sandbox";
        }
        self.state.runtime = value.clone();
        if focus_picker {
            self.state.focus_runtime_choice();
        } else if let Some(highlighted) = highlighted {
            self.state.selected = self
                .state
                .choices()
                .iter()
                .position(|choice| choice.value == highlighted)
                .unwrap_or(0);
        }
    }

    pub(super) fn runtime_response(&mut self, pending: Pending, value: &Value) -> Vec<Action> {
        let Pending::Runtime {
            session,
            generation,
            operation,
        } = pending
        else {
            return vec![];
        };
        if self.state.session_id.as_ref() != Some(&session) {
            return vec![];
        }
        if self
            .opening
            .as_deref()
            .is_some_and(|target| target != session)
        {
            // Content belongs to the visible inspector and is never replayed.
            if matches!(
                operation,
                RuntimeRequest::Context { .. }
                    | RuntimeRequest::Skills { .. }
                    | RuntimeRequest::Mcp { .. }
            ) {
                return vec![];
            }
            if let Some(backup) = self.backup.as_mut() {
                // Replay increments the visible generation while the source
                // remains open. Its requests issued just before load still
                // belong to this backup, as do source requests during replay.
                if backup.source_session.as_ref() != Some(&session)
                    || (generation != backup.source_generation
                        && generation != self.state.conversation_generation)
                {
                    return vec![];
                }
                if value.get("error").is_none() {
                    let tasks = match operation {
                        RuntimeRequest::Tasks => &value["result"],
                        RuntimeRequest::StopTask => &value["result"]["tasks"],
                        _ => &Value::Null,
                    };
                    if tasks.is_object() {
                        backup.tasks = tasks.clone();
                    }
                }
                backup.updates.push(SourceUpdate::Runtime {
                    operation,
                    response: value.clone(),
                });
                return vec![];
            }
        }
        if self.state.conversation_generation != generation {
            return vec![];
        }
        self.apply_runtime_response(operation, value)
    }

    pub(super) fn apply_runtime_response(
        &mut self,
        operation: RuntimeRequest,
        value: &Value,
    ) -> Vec<Action> {
        if let RuntimeRequest::Mcp { view, reconnect } = operation {
            self.mcp_response(view, value);
            if reconnect && self.operation == "mcp" {
                let failed = value.get("error").is_some();
                if failed && self.state.overlay != Some(Overlay::Mcp) {
                    self.state.notice(
                        "MCP retry failed. Open /mcp to inspect server status; this session is kept.",
                        true,
                    );
                }
                let mut actions = self.ready(if failed {
                    "MCP retry failed; session kept"
                } else {
                    "MCP discovery finished"
                });
                if actions.is_empty() {
                    if self.state.overlay == Some(Overlay::Mcp) && view != self.state.mcp.generation
                    {
                        actions.extend(self.request_mcp(None));
                    }
                    actions.extend(self.send_queued());
                }
                return actions;
            }
            return vec![];
        }
        if let RuntimeRequest::Skills { view } = operation {
            self.skills_response(view, value);
            return vec![];
        }
        if let RuntimeRequest::Context { view } = operation {
            if self.state.overlay != Some(Overlay::Context) {
                return vec![];
            }
            if let Some(current) = self
                .state
                .context_view
                .as_mut()
                .filter(|current| current.generation == view)
            {
                current.complete(value);
            }
            return vec![];
        }
        if let Some(error) = value.get("error") {
            let reason = clean(
                error["data"]["reason"]
                    .as_str()
                    .or_else(|| error["message"].as_str())
                    .unwrap_or("Session control request failed."),
            );
            self.state.notice(reason, true);
            return if operation == RuntimeRequest::Configure
                && matches!(self.operation, "configure" | "sandbox")
            {
                self.ready("Settings unchanged")
            } else {
                vec![]
            };
        }
        let result = &value["result"];
        match operation {
            RuntimeRequest::Inspect
            | RuntimeRequest::Configure
            | RuntimeRequest::Permissions
            | RuntimeRequest::EffortStatus => {
                self.runtime_update(result);
                if operation == RuntimeRequest::EffortStatus {
                    let level = result["reasoningLevel"].as_str().map(clean);
                    let selection = result["reasoningSelection"].as_str();
                    let description = match (selection, level) {
                        (Some(_), Some(level)) => level,
                        (None, Some(level)) => format!("auto ({level})"),
                        _ => "auto (model default is unknown)".into(),
                    };
                    let support = match result.get("reasoningLevels").and_then(Value::as_array) {
                        Some(levels) if levels.is_empty() => "selection unsupported".into(),
                        Some(levels) => format!(
                            "available: {}",
                            levels
                                .iter()
                                .filter_map(Value::as_str)
                                .map(clean)
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        None => "selectable levels unknown".into(),
                    };
                    self.state
                        .notice(format!("Effort: {description} · {support}"), false);
                }
            }
            RuntimeRequest::Tasks => self.tasks_update(result),
            RuntimeRequest::StopTask => {
                if result["tasks"].is_object() {
                    self.tasks_update(&result["tasks"]);
                }
                self.state.notice(
                    if result["stopped"] == true {
                        "Selected background job stopped."
                    } else {
                        "That background job has already finished."
                    },
                    false,
                );
            }
            RuntimeRequest::Context { .. }
            | RuntimeRequest::Skills { .. }
            | RuntimeRequest::Mcp { .. } => {
                unreachable!("inspector content is handled independently")
            }
        }
        if operation == RuntimeRequest::Configure
            && matches!(self.operation, "configure" | "sandbox")
        {
            let mut actions = self.ready("Session settings updated");
            if actions.is_empty() {
                actions.extend(self.send_queued());
            }
            actions
        } else {
            vec![]
        }
    }

    pub(super) fn tasks_update(&mut self, value: &Value) {
        self.state.tasks = value.clone();
        if self.operation == "prompt"
            && self.state.phase == Phase::Busy
            && self.state.approvals.is_empty()
        {
            let current = clean(value["currentTask"].as_str().unwrap_or(""));
            let waiting = clean(value["waitReason"].as_str().unwrap_or(""));
            if !current.is_empty() || !waiting.is_empty() {
                self.state.status = [current, waiting]
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" · ");
            }
        }
    }

    pub(super) fn request_mcp(&mut self, name: Option<String>) -> Vec<Action> {
        self.state.mcp.generation = self.state.mcp.generation.wrapping_add(1);
        self.state.mcp.error = None;
        self.state.mcp.loading = false;
        self.state.detail_scroll = 0;
        if self.state.session_id.is_none() || self.state.preparing() {
            self.state.mcp.error = Some("Session is preparing. Press Ctrl+R when ready.".into());
            return vec![];
        }
        if !self.state.mcp.supported {
            self.state.mcp.error = Some(
                "This backend does not support MCP controls. Update aster-acp and reconnect."
                    .into(),
            );
            return vec![];
        }
        if self.state.phase == Phase::Failed || self.exiting || self.opening.is_some() {
            self.state.mcp.error = Some(
                "Session is unavailable. Reconnect or finish switching conversations, then refresh."
                    .into(),
            );
            return vec![];
        }
        let reconnect = name.is_some();
        if reconnect && (self.state.busy() || self.background_running()) {
            self.state.mcp.error = Some(
                "Finish or stop foreground and background work before retrying MCP discovery. Ctrl+R can still read status."
                    .into(),
            );
            return vec![];
        }
        if reconnect {
            self.begin("mcp", "Retrying MCP discovery…");
        }
        self.state.mcp.loading = true;
        self.runtime_request(
            if reconnect {
                "_aster/session/mcp/reconnect"
            } else {
                "_aster/session/mcp/status"
            },
            name.map_or_else(|| json!({}), |name| json!({"name": name})),
            RuntimeRequest::Mcp {
                view: self.state.mcp.generation,
                reconnect,
            },
        )
    }

    pub(super) fn mcp_response(&mut self, view: u64, value: &Value) {
        if self.state.overlay != Some(Overlay::Mcp) || view != self.state.mcp.generation {
            return;
        }
        self.state.mcp.loading = false;
        if let Some(error) = value.get("error") {
            let reason = error["data"]["reason"]
                .as_str()
                .or_else(|| error["message"].as_str())
                .unwrap_or("Could not read MCP status.");
            self.state.mcp.error = Some(clean(reason));
            return;
        }
        let result = &value["result"];
        let Some(servers) = result["servers"].as_array() else {
            self.state.mcp.error = Some("Invalid MCP status. Press Ctrl+R to refresh.".into());
            return;
        };
        let selected = self
            .state
            .choices()
            .get(self.state.selected)
            .map(|choice| choice.value.clone());
        self.state.mcp.servers = servers
            .iter()
            .take(2000)
            .filter(|server| server["name"].as_str().is_some_and(|name| !name.is_empty()))
            .cloned()
            .collect();
        self.state.mcp.warnings = result["warnings"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .take(100)
            .map(clean)
            .collect();
        if servers.len() > 2000 {
            self.state
                .mcp
                .warnings
                .push("List limited to 2000 servers.".into());
        }
        self.state.selected = selected
            .and_then(|name| {
                self.state
                    .choices()
                    .iter()
                    .position(|choice| choice.value == name)
            })
            .unwrap_or(0);
    }

    pub(super) fn request_skills(&mut self, name: Option<String>) -> Vec<Action> {
        self.state.skills.generation = self.state.skills.generation.wrapping_add(1);
        self.state.skills.error = None;
        self.state.skills.loading = false;
        self.state.skills.detail = name.as_ref().map(|name| json!({"name": name}));
        self.state.detail_scroll = 0;
        if self.state.session_id.is_none() || self.state.preparing() {
            self.state.skills.error = Some("Session is preparing. Press Ctrl+R when ready.".into());
            return vec![];
        }
        if !self.state.skills.supported {
            self.state.skills.error = Some(
                "This backend does not support the skills browser. Update aster-acp and reconnect."
                    .into(),
            );
            return vec![];
        }
        if self.state.phase == Phase::Failed || self.exiting || self.opening.is_some() {
            self.state.skills.error = Some(
                "Session is unavailable. Reconnect or finish switching conversations, then retry."
                    .into(),
            );
            return vec![];
        }
        self.state.skills.loading = true;
        let params = name.map_or_else(|| json!({}), |name| json!({"name": name}));
        self.runtime_request(
            "_aster/session/skills",
            params,
            RuntimeRequest::Skills {
                view: self.state.skills.generation,
            },
        )
    }

    pub(super) fn skills_response(&mut self, view: u64, value: &Value) {
        if self.state.overlay != Some(Overlay::Skills) || view != self.state.skills.generation {
            return;
        }
        self.state.skills.loading = false;
        if let Some(error) = value.get("error") {
            let reason = error["data"]["reason"]
                .as_str()
                .or_else(|| error["message"].as_str())
                .unwrap_or("Could not read skills.");
            self.state.skills.error = Some(format!("{} · Ctrl+R retry", clean(reason)));
            return;
        }
        let result = &value["result"];
        if let Some(detail) = &self.state.skills.detail {
            let skill = &result["skill"];
            if skill["name"] == detail["name"] && skill["text"].is_string() {
                self.state.skills.detail = Some(skill.clone());
            } else {
                self.state.skills.error =
                    Some("Invalid skill detail. Ctrl+R retries; Esc returns to the list.".into());
            }
        } else if let Some(items) = result["skills"].as_array() {
            let selected = self
                .state
                .choices()
                .get(self.state.selected)
                .map(|choice| choice.value.clone());
            self.state.skills.items = items
                .iter()
                .take(2000)
                .filter(|item| item["name"].as_str().is_some_and(|name| !name.is_empty()))
                .cloned()
                .collect();
            self.state.skills.total = result["total"]
                .as_u64()
                .map_or(self.state.skills.items.len(), |total| {
                    total.min(usize::MAX as u64) as usize
                });
            self.state.skills.truncated = result["truncated"] == true || items.len() > 2000;
            self.state.selected = selected
                .and_then(|name| {
                    self.state
                        .choices()
                        .iter()
                        .position(|choice| choice.value == name)
                })
                .unwrap_or(0);
        } else {
            self.state.skills.error = Some("Invalid skills list. Press Ctrl+R to retry.".into());
        }
    }

    pub(super) fn open_tasks(&mut self) -> Vec<Action> {
        if !self.state.tasks_supported {
            self.state.notice(
                "This backend does not publish structured task progress.",
                false,
            );
            return vec![];
        }
        self.state.open(Overlay::Tasks);
        self.runtime_request("_aster/session/tasks", json!({}), RuntimeRequest::Tasks)
    }

    pub fn open_context_selection(&mut self, index: usize) -> Vec<Action> {
        if self.state.overlay != Some(Overlay::Context)
            || self.state.context_view.is_some()
            || self.state.session_id.is_none()
        {
            return vec![];
        }
        let Some(snapshot) = &self.state.context_snapshot else {
            return vec![];
        };
        let (Some(request_id), Some(target)) = (
            snapshot.request_id.clone(),
            snapshot
                .targets(self.state.context_expanded)
                .get(index)
                .cloned(),
        ) else {
            return vec![];
        };
        let params = target.params(&request_id);
        self.state.selected = index;
        self.state.context_view_generation = self.state.context_view_generation.wrapping_add(1);
        let view = self.state.context_view_generation;
        self.state.context_view = Some(crate::context_detail::View::new(
            request_id,
            target,
            view,
            self.state.detail_scroll,
        ));
        self.state.context_reveal_selection = false;
        self.state.terminal_image.hide();
        self.runtime_request(
            "_aster/session/context",
            params,
            RuntimeRequest::Context { view },
        )
    }

    pub(super) fn context_key(&mut self, key: KeyEvent) -> Vec<Action> {
        if let Some(view) = self.state.context_view.as_mut() {
            match key.code {
                KeyCode::Esc | KeyCode::Left => {
                    self.state.detail_scroll = view.return_scroll;
                    self.state.context_view = None;
                }
                KeyCode::PageUp => view.scroll = view.scroll.saturating_sub(10),
                KeyCode::PageDown => view.scroll = view.scroll.saturating_add(10),
                KeyCode::Up => view.scroll = view.scroll.saturating_sub(1),
                KeyCode::Down => view.scroll = view.scroll.saturating_add(1),
                KeyCode::Home => view.scroll = 0,
                KeyCode::End => view.scroll = usize::MAX,
                _ => {}
            }
            return vec![];
        }
        let count = self.state.choices().len();
        match key.code {
            KeyCode::Tab => {
                self.state.context_expanded = !self.state.context_expanded;
                self.state.selected = self
                    .state
                    .selected
                    .min(self.state.choices().len().saturating_sub(1));
                self.state.detail_scroll = 0;
            }
            KeyCode::Enter | KeyCode::Right if key.kind != KeyEventKind::Repeat => {
                return self.open_context_selection(self.state.selected);
            }
            KeyCode::Up | KeyCode::Down if count > 0 => {
                self.state.selected = if key.code == KeyCode::Up {
                    self.state.selected.saturating_sub(1)
                } else {
                    self.state.selected.saturating_add(1).min(count - 1)
                };
                self.state.context_reveal_selection = true;
            }
            KeyCode::Up => self.state.detail_scroll = self.state.detail_scroll.saturating_sub(1),
            KeyCode::Down => self.state.detail_scroll = self.state.detail_scroll.saturating_add(1),
            KeyCode::PageUp => {
                self.state.detail_scroll = self.state.detail_scroll.saturating_sub(10)
            }
            KeyCode::PageDown => {
                self.state.detail_scroll = self.state.detail_scroll.saturating_add(10)
            }
            KeyCode::Home => self.state.detail_scroll = 0,
            KeyCode::End => self.state.detail_scroll = u16::MAX,
            KeyCode::Esc => self.state.overlay = None,
            _ => {}
        }
        vec![]
    }

    pub(super) fn stop_task(&mut self, id: &str) -> Vec<Action> {
        if !self.state.tasks_supported {
            return vec![];
        }
        let found = self.state.tasks["jobs"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|job| job["id"] == id && job["canStop"] == true);
        if !found {
            self.state.notice(
                "Choose a running background job in /tasks before stopping it.",
                false,
            );
            return vec![];
        }
        self.runtime_request(
            "_aster/session/stop_task",
            json!({"taskId":id}),
            RuntimeRequest::StopTask,
        )
    }

    pub fn permission_request(&mut self, value: &Value) -> Vec<Action> {
        let id = value["id"].clone();
        let params = &value["params"];
        let session = params["sessionId"].as_str();
        if session != self.state.session_id.as_deref()
            || self.exiting
            || self.cancelled
            || self.state.phase == Phase::Failed
            || (self.operation != "prompt" && !self.background_running())
            || self.state.approvals.len() >= 16
        {
            return vec![Action::Reply {
                id,
                result: json!({"outcome":{"outcome":"cancelled"}}),
            }];
        }
        if self
            .state
            .approvals
            .iter()
            .any(|approval| approval.id == id)
        {
            return vec![];
        }
        let options: Vec<ApprovalOption> = params["options"]
            .as_array()
            .into_iter()
            .flatten()
            .take(16)
            .filter_map(|option| {
                let id = option["optionId"].as_str()?;
                let kind = option["kind"].as_str()?;
                if !matches!(
                    kind,
                    "allow_once" | "allow_always" | "reject_once" | "reject_always"
                ) {
                    return None;
                }
                Some(ApprovalOption {
                    id: id.into(),
                    name: clean(option["name"].as_str().unwrap_or(id)),
                    kind: kind.into(),
                })
            })
            .collect();
        if options.is_empty() {
            return vec![Action::Reply {
                id,
                result: json!({"outcome":{"outcome":"cancelled"}}),
            }];
        }
        let code = params["toolCall"]["rawInput"]["code"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| {
                params["toolCall"]["content"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(tool_content_text)
                    .collect::<Vec<_>>()
                    .join("\n")
            });
        if code.len() > 256 * 1024 {
            self.state.notice(
                "Approval request exceeded the review limit; execution was cancelled.",
                true,
            );
            return vec![Action::Reply {
                id,
                result: json!({"outcome":{"outcome":"cancelled"}}),
            }];
        }
        // The dialog shows filtered text while the backend runs the original. An
        // escape sequence can swallow the lines after it, and Python reads a lone
        // carriage return as a line break, so refuse anything the filter changes.
        let shown = clean(&code);
        if shown != code.replace("\r\n", "\n") {
            self.state.notice(
                "Approval request contained hidden control characters; execution was cancelled.",
                true,
            );
            return vec![Action::Reply {
                id,
                result: json!({"outcome":{"outcome":"cancelled"}}),
            }];
        }
        let preview = approval_preview(&params["toolCall"]["_meta"]["aster"]["approvalPreview"]);
        let show_code = !preview.as_ref().is_some_and(|preview| preview.complete);
        self.state.approvals.push_back(ApprovalRequest {
            id,
            title: clean(
                params["toolCall"]["title"]
                    .as_str()
                    .unwrap_or("Execution approval"),
            ),
            code: shown,
            preview,
            show_code,
            options,
        });
        // A queued request must not reset the review or selection in progress.
        if self.state.approvals.len() > 1 {
            return vec![];
        }
        self.state.open(Overlay::Approval);
        self.state.selected = self
            .state
            .approvals
            .front()
            .map(ApprovalRequest::default_selection)
            .unwrap_or(0);
        self.state.status = "Waiting for execution approval".into();
        vec![]
    }

    pub(super) fn decide_permission(&mut self, option: Option<String>) -> Vec<Action> {
        let Some(approval) = self.state.approvals.pop_front() else {
            return vec![];
        };
        let outcome = if let Some(option) =
            option.filter(|id| approval.options.iter().any(|item| &item.id == id))
        {
            json!({"outcome":"selected","optionId":option})
        } else {
            json!({"outcome":"cancelled"})
        };
        self.state.overlay = if self.state.approvals.is_empty() {
            None
        } else {
            Some(Overlay::Approval)
        };
        self.state.selected = self
            .state
            .approvals
            .front()
            .map(ApprovalRequest::default_selection)
            .unwrap_or(0);
        self.state.detail_scroll = 0;
        self.state.approval_page_rows = 1;
        if self.state.approvals.is_empty() && self.operation == "prompt" {
            self.state.status = "Working…".into();
        }
        vec![Action::Reply {
            id: approval.id,
            result: json!({"outcome":outcome}),
        }]
    }

    pub(super) fn background_running(&self) -> bool {
        let tasks = if self.tree_prompt.is_some() && self.opening.is_some() {
            self.backup.as_ref().map(|backup| &backup.tasks)
        } else {
            None
        }
        .unwrap_or(&self.state.tasks);
        tasks["jobs"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|job| job["status"] == "running" || job["canStop"] == true)
    }

    pub(super) fn dismiss_approvals(&mut self) -> Vec<Action> {
        let actions = self
            .state
            .approvals
            .drain(..)
            .map(|approval| Action::Reply {
                id: approval.id,
                result: json!({"outcome":{"outcome":"cancelled"}}),
            })
            .collect();
        if self.state.overlay == Some(Overlay::Approval) {
            self.state.overlay = None;
        }
        actions
    }

    pub(super) fn approval_key(&mut self, key: KeyEvent) -> Vec<Action> {
        match key.code {
            KeyCode::Esc => return self.decide_permission(None),
            KeyCode::Tab if key.modifiers == KeyModifiers::NONE => {
                if let Some(approval) = self.state.approvals.front_mut() {
                    if approval
                        .preview
                        .as_ref()
                        .is_some_and(|preview| preview.complete)
                    {
                        approval.show_code = !approval.show_code;
                        self.state.detail_scroll = 0;
                        self.state.approval_page_rows = 1;
                    }
                }
            }
            KeyCode::Up => self.state.selected = self.state.selected.saturating_sub(1),
            KeyCode::Down => {
                self.state.selected =
                    (self.state.selected + 1).min(self.state.choices().len().saturating_sub(1))
            }
            KeyCode::PageUp => {
                self.state.detail_scroll = self
                    .state
                    .detail_scroll
                    .saturating_sub(self.state.approval_page_rows.max(1))
            }
            KeyCode::PageDown => {
                self.state.detail_scroll = self
                    .state
                    .detail_scroll
                    .saturating_add(self.state.approval_page_rows.max(1))
            }
            KeyCode::Enter if key.kind == KeyEventKind::Press => {
                let option = self
                    .state
                    .choices()
                    .get(self.state.selected)
                    .map(|choice| choice.value.clone());
                return self.decide_permission(option);
            }
            KeyCode::Char(digit @ '1'..='9')
                if key.modifiers == KeyModifiers::NONE && key.kind == KeyEventKind::Press =>
            {
                let option = self
                    .state
                    .choices()
                    .get(digit as usize - '1' as usize)
                    .map(|choice| choice.value.clone());
                if option.is_some() {
                    return self.decide_permission(option);
                }
            }
            _ => {}
        }
        vec![]
    }

    /// Steering is an independent acknowledged request; it never owns the
    /// foreground prompt's deadline, cancellation state or completion.
    pub(super) fn steer(&mut self, text: String, history_text: String) -> Vec<Action> {
        if text.trim().is_empty() {
            return vec![];
        }
        if !self.state.attachments.is_empty() || self.state.attachment_loading {
            self.state.notice("Corrections accept text. Enter queues this draft with its attachments for the next turn.", false);
            return vec![];
        }
        if !self.state.steering_supported {
            self.state.notice(
                "This backend does not support steering. Enter queues a message for the next turn.",
                false,
            );
            return vec![];
        }
        if self.operation != "prompt"
            || self.state.phase != Phase::Busy
            || self.cancelled
            || self.exiting
        {
            self.state.notice(
                "Steering needs a running task. Your draft is kept; Enter sends or queues it.",
                false,
            );
            return vec![];
        }
        let (Some(session), Some(turn_id)) = (
            self.state.session_id.clone(),
            self.state.active_turn_id.clone(),
        ) else {
            return vec![];
        };
        if self.pending.values().any(|pending| {
            matches!(pending, Pending::Steer { text: pending_text, turn_id: pending_turn, .. }
                if pending_text == &text && pending_turn == &turn_id)
        }) {
            self.state.notice(
                "Waiting for the backend to acknowledge this correction.",
                false,
            );
            return vec![];
        }
        let message_id = self.local_id();
        self.steering_drafts
            .insert(message_id.clone(), self.state.editor.lines().join("\n"));
        self.steering_update(&json!({
            "messageId":message_id,"turnId":turn_id,"text":text,"state":SteeringState::Sending
        }));
        vec![request(
            "_aster/session/steer",
            json!({"sessionId":session,"turnId":turn_id,"messageId":message_id,"text":text}),
            Pending::Steer {
                session,
                generation: self.state.conversation_generation,
                turn_id,
                message_id,
                text,
                history_text,
                draft: self.state.editor.lines().join("\n"),
            },
        )]
    }

    pub(super) fn steering_update(&mut self, value: &Value) {
        let (Some(id), Some(turn_id), Some(status)) = (
            value["messageId"].as_str(),
            value["turnId"].as_str(),
            SteeringState::from_wire(&value["state"]),
        ) else {
            return;
        };
        let position = self
            .state
            .steering_messages
            .iter()
            .position(|item| item.id == id);
        let index = match position {
            Some(index) => index,
            None => {
                let Some(text) = value["text"].as_str() else {
                    return;
                };
                let entry = self.state.entries.len();
                self.state.entries.push(Entry::Notice {
                    text: String::new(),
                    error: false,
                });
                self.state.steering_messages.push(SteeringMessage {
                    id: id.into(),
                    turn_id: turn_id.into(),
                    text: text.to_owned(),
                    state: SteeringState::Sending,
                    reason: String::new(),
                    entry,
                });
                self.state.steering_messages.len() - 1
            }
        };
        let item = &mut self.state.steering_messages[index];
        if item.turn_id != turn_id {
            return;
        }
        if !item.state.can_transition_to(status) {
            return;
        }
        item.state = status;
        if let Some(reason) = value["reason"].as_str() {
            item.reason = clean(reason);
        }
        let label = status.label();
        if let Some(Entry::Notice { text, error }) = self.state.entries.get_mut(item.entry) {
            *text = format!("{label}\n{}", clean(&item.text));
            if !item.reason.is_empty() {
                text.push_str(&format!("\n{}", item.reason));
            }
            *error = status.is_error();
        }
        let raw = item.text.clone();
        if status == SteeringState::Applied {
            self.steering_drafts.remove(id);
        } else if status.is_terminal() {
            if let Some(original) = self.steering_drafts.remove(id) {
                let current = self.state.editor.lines().join("\n");
                if current.is_empty() && self.state.attachments.is_empty() {
                    self.set_draft(&raw);
                } else if current != original
                    && current != raw
                    && !self
                        .state
                        .queued
                        .iter()
                        .any(|draft| draft.text == raw && draft.attachments.is_empty())
                {
                    self.state.queued.push_back(raw.into());
                }
                self.state.queue_paused = true;
            }
        }
    }

    pub(super) fn finish_steering(&mut self, status: SteeringState) {
        let unresolved: Vec<_> = self
            .state
            .steering_messages
            .iter()
            .filter(|item| item.state.is_pending())
            .map(|item| (item.id.clone(), item.turn_id.clone()))
            .collect();
        for (id, turn) in unresolved {
            self.steering_update(&json!({"messageId":id,"turnId":turn,"state":status}));
        }
    }

    pub(super) fn steering_response(&mut self, pending: Pending, value: &Value) -> Vec<Action> {
        let Pending::Steer {
            session,
            generation,
            turn_id,
            message_id,
            text: _,
            history_text,
            draft,
        } = pending
        else {
            return vec![];
        };
        if self.state.session_id.as_ref() != Some(&session)
            || self.state.conversation_generation != generation
        {
            return vec![];
        }
        let result = &value["result"];
        let status = SteeringState::from_wire(&result["state"]);
        let accepted = value.get("error").is_none()
            && result["messageId"] == message_id
            && result["turnId"] == turn_id
            && status.is_some_and(SteeringState::is_acknowledged);
        if accepted {
            self.steering_update(&json!({"messageId":message_id,"turnId":turn_id,"state":status}));
            // Only clear the exact draft that produced this request. Typing
            // during the round trip creates a newer draft that must survive.
            let applied_or_waiting = self
                .state
                .steering_messages
                .iter()
                .any(|item| item.id == message_id && item.state.is_acknowledged());
            if applied_or_waiting
                && self.state.editor.lines().join("\n") == draft
                && !draft.is_empty()
            {
                self.state.draft_changed();
                self.state.editor = TextArea::default();
                self.history_index = None;
                self.history_draft = None;
                self.state.composer.reset_navigation();
            }
            self.record_history(&history_text);
        } else {
            let reason = value["error"]["message"]
                .as_str()
                .unwrap_or("The correction was not accepted; review it before resending.");
            self.steering_update(&json!({"messageId":message_id,"turnId":turn_id,"state":SteeringState::Rejected,"reason":reason}));
        }
        vec![]
    }

    pub fn message(&mut self, value: Value) -> Vec<Action> {
        if value["method"] == "session/update" {
            self.update(&value["params"]);
            return vec![];
        }
        let Some(id) = value["id"].as_u64() else {
            return vec![];
        };
        let Some(pending) = self.pending.remove(&id) else {
            return vec![];
        };
        if matches!(pending, Pending::Steer { .. }) {
            return self.steering_response(pending, &value);
        }
        if matches!(pending, Pending::Runtime { .. }) {
            return self.runtime_response(pending, &value);
        }
        if let Pending::ModelSelection {
            generation,
            operation,
        } = pending
        {
            return self.model_selection_response(generation, operation, &value);
        }
        if matches!(pending, Pending::TreeSearch { .. }) {
            return self.tree_search_response(pending, &value);
        }
        if let Pending::TreeCleanup { source, generation } = pending {
            if self.state.session_id != source || self.state.conversation_generation != generation {
                return vec![];
            }
            if let Some(error) = value.get("error") {
                let message = error["message"].as_str().unwrap_or("The request failed.");
                self.state.notice(
                    format!(
                        "Original conversation kept; could not close the unused branch: {message}"
                    ),
                    true,
                );
            }
            return vec![];
        }
        if let Pending::Checkpoints { source, generation }
        | Pending::Rewind { source, generation }
        | Pending::Tree { source, generation }
        | Pending::NavigateTree {
            source, generation, ..
        } = &pending
        {
            if self.state.session_id.as_ref() != Some(source)
                || self.state.conversation_generation != *generation
            {
                return vec![];
            }
        }
        if matches!(pending, Pending::LegacyInputHistory) {
            if let Some(error) = value.get("error") {
                let text = error["data"]["reason"]
                    .as_str()
                    .or_else(|| error["message"].as_str())
                    .unwrap_or("The backend request failed.");
                self.state
                    .notice(format!("Could not restore input history: {text}"), true);
            } else {
                let result = &value["result"];
                self.import_history(result);
                if self.session_listing.is_none() {
                    self.session_listing = Some(SessionListing::Recent);
                    self.state.sessions.extend(Self::listed_sessions(result));
                }
            }
            return if self.operation == "input_history" {
                self.prepared()
            } else {
                vec![]
            };
        }
        if let Some(error) = value.get("error") {
            if matches!(pending, Pending::RecentSessions) {
                if self.session_listing == Some(SessionListing::Recent) {
                    self.session_listing = Some(SessionListing::RecentFailed);
                }
                return vec![];
            }
            if matches!(pending, Pending::Checkpoints { .. }) {
                self.state.rewind_loading = false;
                self.state.overlay = None;
            }
            if matches!(pending, Pending::Tree { .. }) {
                self.state.tree_loading = false;
                self.state.overlay = None;
            }
            let text = error["data"]["reason"]
                .as_str()
                .filter(|reason| !reason.trim().is_empty())
                .or_else(|| error["message"].as_str())
                .unwrap_or("The backend request failed.");
            self.state.queue_paused = true;
            if matches!(pending, Pending::Initialize) {
                return self.failure(text);
            }
            if matches!(pending, Pending::Prompt) {
                self.clear_active_turn(false);
                self.state.recovery = self.in_flight.take();
                self.finish_steering(SteeringState::Interrupted);
            }
            if matches!(pending, Pending::NewClose) {
                self.draft_to_restore = None;
            }
            if matches!(pending, Pending::Load { .. }) {
                self.restore_load_backup();
                if (self.recovering_session || self.draft_to_restore.is_some())
                    && error["code"] == -32002
                {
                    return self.prepare_recovered_session();
                }
                self.draft_to_restore = None;
            }
            self.state.notice(text, true);
            if !matches!(pending, Pending::Load { .. }) {
                self.finish_tools("failed");
            }
            if matches!(pending, Pending::ExitClose) {
                return self.failure(format!("Could not close session: {text}"));
            }
            let mut actions = if matches!(pending, Pending::Prompt) {
                self.dismiss_approvals()
            } else {
                vec![]
            };
            actions.extend(self.ready("Request failed"));
            return actions;
        }
        let result = &value["result"];
        match pending {
            Pending::Initialize => {
                if result["protocolVersion"] != 1 {
                    return self.failure("Unsupported ACP protocol version.");
                }
                let caps = &result["agentCapabilities"];
                if caps["loadSession"] != true
                    || !caps["sessionCapabilities"]["list"].is_object()
                    || !caps["sessionCapabilities"]["close"].is_object()
                {
                    return self.failure(
                        "Backend does not support required session capabilities; update aster-acp.",
                    );
                }
                self.rewind_supported = result["_meta"]["aster"]["conversationRewind"] == true;
                self.tree_supported = result["_meta"]["aster"]["sessionTree"] == true;
                self.state.tree_search_supported =
                    self.tree_supported && result["_meta"]["aster"]["sessionTreeSearch"] == true;
                self.state.steering_supported = result["_meta"]["aster"]["userSteering"] == true;
                self.state.attachments_supported = result["_meta"]["aster"]["attachments"] == true;
                self.state.image_input_supported = caps["promptCapabilities"]["image"] == true;
                self.state.runtime_supported = result["_meta"]["aster"]["runtimeControls"] == true;
                self.state.model_selection.supported =
                    result["_meta"]["aster"]["modelSelection"] == true;
                self.state.tasks_supported = result["_meta"]["aster"]["structuredProgress"] == true;
                self.state.skills.supported = result["_meta"]["aster"]["skills"] == true;
                self.state.mcp.supported = result["_meta"]["aster"]["mcp"] == true;
                self.state.phase = Phase::Ready;
                if self.state.model.is_empty() && self.state.model_selection.supported {
                    self.operation = "";
                    self.deadline = None;
                    self.state.status = "Choose a configured model to start".into();
                    self.state.open(Overlay::Models);
                    return self.model_selection_request(ModelSelectionRequest::List, json!({}));
                }
                self.start_session()
            }
            Pending::Prepare => {
                let Some(id) = result["sessionId"].as_str() else {
                    return self.failure("Backend returned no session ID.");
                };
                self.state.session_id = Some(id.into());
                self.prepared()
            }
            Pending::Prompt => {
                let reason = result["stopReason"].as_str().unwrap_or("unknown");
                let cancelled = self.cancelled || reason == "cancelled";
                let stopped = !matches!(reason, "end_turn" | "cancelled");
                self.clear_active_turn(!cancelled && !stopped);
                if stopped {
                    self.state.recovery = self.in_flight.take();
                    self.state.queue_paused = true;
                    self.state
                        .notice(format!("Request stopped: {reason}"), true);
                } else {
                    self.in_flight = None;
                }
                let timed_turn = self.state.started.is_some();
                self.finish_tools(if cancelled { "cancelled" } else { "completed" });
                if timed_turn && !cancelled && reason == "end_turn" {
                    if let Some(elapsed) = self.state.last_elapsed {
                        self.state.entries.push(Entry::TurnComplete { elapsed });
                        self.state.turn_completed_at = Some(std::time::Instant::now());
                    }
                }
                self.finish_steering(if cancelled {
                    SteeringState::Cancelled
                } else {
                    SteeringState::TurnFinished
                });
                let mut actions = self.dismiss_approvals();
                let ready_actions = self.ready(if cancelled {
                    "Cancelled"
                } else if stopped {
                    "Request stopped"
                } else {
                    "Ready"
                });
                if ready_actions.is_empty() {
                    actions.extend(self.send_queued());
                } else {
                    actions.extend(ready_actions);
                }
                actions
            }
            Pending::List(purpose) => {
                self.import_history(result);
                self.state.sessions.extend(Self::listed_sessions(result));
                // The backend returns legacy input history only on page one.
                if let Some(cursor) = result["nextCursor"].as_str() {
                    if !self.cursors.insert(cursor.into()) {
                        self.state.queue_paused = true;
                        self.state
                            .notice("Backend repeated a session page cursor.", true);
                        return self.ready("Request failed");
                    }
                    return vec![request(
                        "session/list",
                        json!({"cwd":self.state.workspace,"cursor":cursor}),
                        Pending::List(purpose),
                    )];
                }
                if self.exiting {
                    return self.ready("Ready");
                }
                let continue_last = matches!(purpose, ListPurpose::Continue);
                let target = match purpose {
                    ListPurpose::Browse => return self.ready("Ready"),
                    ListPurpose::Continue => self.state.sessions.first().map(|s| s.id.clone()),
                    ListPurpose::Resume(prefix) => {
                        let exact = self
                            .state
                            .sessions
                            .iter()
                            .find(|s| s.id == prefix)
                            .map(|s| s.id.clone());
                        if exact.is_some() {
                            exact
                        } else {
                            let found: Vec<_> = self
                                .state
                                .sessions
                                .iter()
                                .filter(|s| s.id.starts_with(&prefix))
                                .collect();
                            if found.len() != 1 {
                                if found.is_empty() && self.recovering_session {
                                    return self.prepare_recovered_session();
                                }
                                self.state.notice(format!("{} conversations match {prefix:?}. Use /sessions to choose.", found.len()), true);
                                None
                            } else {
                                Some(found[0].id.clone())
                            }
                        }
                    }
                };
                match target {
                    Some(id) => {
                        // Startup input belongs to the requested restored session.
                        self.state.phase = Phase::Ready;
                        self.resume(id)
                    }
                    None if continue_last => self.prepare_session(),
                    None => {
                        self.state.queue_paused = true;
                        if self.starting {
                            self.state.session_id = None;
                        }
                        self.ready("Ready")
                    }
                }
            }
            Pending::Tree { .. } => {
                self.state.tree_loading = false;
                match crate::session_tree::SessionTree::from_response(result) {
                    Ok(tree) => {
                        self.state.session_tree = tree;
                        self.state.selected = self
                            .state
                            .choices()
                            .iter()
                            .position(|choice| {
                                Some(choice.value.as_str())
                                    == self.state.session_tree.current_node_id.as_deref()
                            })
                            .unwrap_or(0);
                        self.ready("Ready")
                    }
                    Err(error) => {
                        self.state.overlay = None;
                        self.state.notice(
                            format!("Could not display conversation tree: {error}"),
                            true,
                        );
                        self.ready("Request failed")
                    }
                }
            }
            Pending::NavigateTree {
                source, node_id, ..
            } => {
                if self.exiting {
                    return self.ready("Ready");
                }
                let Some(target) = result["sessionId"].as_str().filter(|id| {
                    !id.is_empty() && id.len() <= 256 && !id.chars().any(char::is_control)
                }) else {
                    self.state.notice(
                        "Backend returned no valid conversation for this branch.",
                        true,
                    );
                    return self.ready("Request failed");
                };
                let prompt = match result.get("prompt") {
                    Some(Value::Null) => None,
                    Some(Value::String(prompt)) => Some(prompt.clone()),
                    _ => {
                        self.state
                            .notice("Backend returned an invalid message for this branch.", true);
                        return self.ready("Request failed");
                    }
                };
                if !self.state.session_tree.node(&node_id).is_some_and(|node| {
                    (node.role == crate::session_tree::TreeRole::User) == prompt.is_some()
                }) {
                    self.state.notice(
                        "Backend returned an unexpected message for this branch.",
                        true,
                    );
                    return self.ready("Request failed");
                }
                if target == source {
                    if prompt.is_none()
                        && self.state.session_tree.current_node_id.as_deref()
                            == Some(node_id.as_str())
                        && self.state.session_tree.node(&node_id).is_some_and(|node| {
                            node.role == crate::session_tree::TreeRole::Assistant
                        })
                    {
                        return self.ready("Already at this conversation position");
                    }
                    self.state.notice(
                        "Backend did not restore the selected conversation branch.",
                        true,
                    );
                    return self.ready("Request failed");
                }
                if self.background_running() {
                    self.state.notice(
                        "Stop or finish background jobs before switching branches.",
                        false,
                    );
                    return self.ready("Branch switch paused; background work is still running");
                }
                // Input can change while the navigation RPC is pending. It must
                // be durable before the existing staged session switch begins.
                if self.drafts.is_some() && !self.persist_draft() {
                    return self.ready("Branch switch paused; save your draft first");
                }
                if self.queue_blocks_switch() {
                    return self.ready("Branch switch paused; review queued messages");
                }
                self.tree_prompt = Some((target.to_owned(), prompt));
                self.state.phase = Phase::Ready;
                self.resume(target.to_owned())
            }
            Pending::Checkpoints { .. } => {
                self.state.rewind_loading = false;
                let Some(points) = result["checkpoints"].as_array() else {
                    self.state.overlay = None;
                    self.state
                        .notice("Backend returned invalid rewind points.", true);
                    return self.ready("Request failed");
                };
                self.state.rewind_points = points
                    .iter()
                    .filter_map(|point| {
                        Some(RewindPoint {
                            user_message_index: usize::try_from(
                                point["userMessageIndex"].as_u64()?,
                            )
                            .ok()?,
                            prompt: point["prompt"].as_str()?.to_owned(),
                        })
                    })
                    .collect();
                self.state
                    .rewind_points
                    .sort_by_key(|point| point.user_message_index);
                self.state
                    .rewind_points
                    .dedup_by_key(|point| point.user_message_index);
                self.state.selected = 0;
                self.ready("Ready")
            }
            Pending::Rewind { source, .. } => {
                if self.exiting {
                    return self.ready("Ready");
                }
                let Some(new_id) = result["sessionId"]
                    .as_str()
                    .filter(|id| !id.is_empty() && *id != source)
                else {
                    self.state
                        .notice("Backend returned no new conversation for rewind.", true);
                    return self.ready("Request failed");
                };
                let Some(prompt) = result["prompt"].as_str() else {
                    self.state
                        .notice("Backend returned no message to edit.", true);
                    return self.ready("Request failed");
                };
                self.rewind_prompt = Some((new_id.to_owned(), prompt.to_owned()));
                self.state.phase = Phase::Ready;
                self.resume(new_id.to_owned())
            }
            Pending::RecentSessions => {
                self.import_history(result);
                if self.session_listing == Some(SessionListing::Recent) {
                    for session in Self::listed_sessions(result) {
                        if self
                            .state
                            .sessions
                            .iter()
                            .all(|known| known.id != session.id)
                        {
                            self.state.sessions.push(session);
                        }
                    }
                }
                vec![]
            }
            Pending::Load { id, previous } => {
                if self
                    .tree_prompt
                    .as_ref()
                    .is_some_and(|(target, _)| target == &id)
                {
                    if self.background_running() {
                        return self.reject_loaded_tree(
                            id,
                            "Branch switch paused; background work is still running.",
                        );
                    }
                    if self.drafts.is_some() && !self.persist_draft() {
                        return self.reject_loaded_tree(
                            id,
                            "Branch switch paused; save your draft first.",
                        );
                    }
                    if self.queue_blocks_switch() {
                        return self.reject_loaded_tree(
                            id,
                            "Branch switch paused; review queued messages.",
                        );
                    }
                }
                self.opening = None;
                self.backup = None;
                self.draft_to_restore = None;
                self.state.session_id = Some(id.clone());
                self.load_draft_scope(Some(id.clone()));
                // Replay is committed only after load succeeds. A failed switch
                // keeps the previous conversation's submitted-input history.
                let replay_history: Vec<String> = self
                    .state
                    .entries
                    .iter()
                    .filter_map(|entry| {
                        if let Entry::User(text) = entry {
                            Some(text.clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                if self.history_store.is_none() {
                    self.history = replay_history;
                    // Conversation-local recall now refers to the loaded history.
                    // Restore any draft hidden behind recall before ending it.
                    if let Some(draft) = self.history_draft.take() {
                        self.state.draft_changed();
                        self.state.editor = draft;
                        self.state.composer.reset_navigation();
                        self.state.slash_selected = 0;
                        self.state.slash_dismissed = false;
                    }
                    self.history_index = None;
                }
                // Persistent history is workspace-wide, so its navigation and
                // saved draft remain valid across a conversation switch.
                if let Some((target, prompt)) = self.rewind_prompt.take() {
                    if target == id {
                        self.state.queue_paused = true;
                        self.history_index = None;
                        self.history_draft = None;
                        if self.state.editor.lines().join("\n").is_empty() {
                            self.set_draft(&prompt);
                        } else {
                            // Typing during a restore remains meaningful. Keep
                            // that newer draft and make the recalled text
                            // explicitly paused, never an automatic prompt.
                            self.state.queued.push_back(prompt.into());
                            self.state.notice("Your new draft was kept. The selected message is paused in the queue (Ctrl+E).", false);
                        }
                        self.state.notice("Conversation restored. Edit the message and press Enter when ready. Original conversation kept; files unchanged.", false);
                    }
                }
                if let Some((target, prompt)) = self.tree_prompt.take() {
                    if target == id {
                        self.state.queue_paused = true;
                        // Tree navigation ends recall. Recover the unsent editor
                        // hidden behind workspace history before merging input.
                        if self.history_index.is_some() {
                            if let Some(draft) = self.history_draft.take() {
                                self.state.draft_changed();
                                self.state.editor = draft;
                                self.state.composer.reset_navigation();
                                self.state.slash_selected = 0;
                                self.state.slash_dismissed = false;
                            }
                        }
                        self.history_index = None;
                        self.history_draft = None;
                        if let Some(prompt) = prompt {
                            if self.state.editor.lines().join("\n").is_empty()
                                && self.state.attachments.is_empty()
                            {
                                self.set_draft(&prompt);
                            } else {
                                self.state.queued.push_back(prompt.into());
                                self.state.notice("Your draft was kept. The selected message is paused in the queue (Ctrl+E).", false);
                            }
                        }
                        self.state.notice("Conversation branch restored. Continue when ready; all branches are kept.", false);
                    }
                }
                if let Some(previous) = previous.filter(|previous| previous != &id) {
                    self.begin("close", "Closing previous conversation…");
                    vec![request(
                        "session/close",
                        json!({"sessionId":previous}),
                        Pending::OldClose(previous),
                    )]
                } else {
                    self.prepared()
                }
            }
            Pending::NewClose => {
                self.state.session_id = None;
                self.reset_conversation();
                self.finish_new_draft();
                if self.exiting {
                    self.ready("Ready")
                } else {
                    self.prepare_session()
                }
            }
            Pending::OldClose(_) => self.prepared(),
            Pending::ExitClose => vec![Action::Exit],
            Pending::Steer { .. } => unreachable!("steering responses are handled independently"),
            Pending::LegacyInputHistory => {
                unreachable!("legacy history responses are handled independently")
            }
            Pending::Runtime { .. } => unreachable!("runtime responses are handled independently"),
            Pending::ModelSelection { .. } => {
                unreachable!("model selection responses are handled independently")
            }
            Pending::TreeCleanup { .. } => unreachable!("tree cleanup is handled independently"),
            Pending::TreeSearch { .. } => unreachable!("tree searches are handled independently"),
        }
    }

    pub(super) fn finish_tools(&mut self, status: &str) {
        if let Some(start) = self.state.started.take() {
            self.state.last_elapsed = Some(start.elapsed().as_secs_f64());
        }
        for entry in &mut self.state.entries {
            if let Entry::Tool(tool) = entry {
                if matches!(tool.status.as_str(), "pending" | "in_progress") {
                    tool.status = status.into();
                    tool.elapsed = tool.started.map(|start| start.elapsed().as_secs_f64());
                }
            }
        }
    }

    fn start_message(&mut self, user: bool, status: &str) -> usize {
        let index = self.state.entries.len();
        let mut entry = if user {
            Entry::User(String::new())
        } else {
            Entry::Assistant(String::new())
        };
        // Only a new foreground reply can take over an interrupted preview.
        // Replays and late updates to known IDs must keep their own entries.
        if !user
            && status != "interrupted"
            && self.state.phase == Phase::Busy
            && self.state.active_turn_id.is_some()
        {
            if let Some(preview) = &mut self.interrupted_preview {
                let old = preview.index;
                if let Entry::Assistant(text) =
                    std::mem::replace(&mut self.state.entries[old], Entry::Superseded)
                {
                    preview.hidden_text = Some(text);
                }
                if status == "delta" {
                    entry = Entry::Assistant(preview.hidden_text.take().unwrap_or_default());
                    self.interrupted_preview = None;
                }
                if self.state.expanded_entries.remove(&old) {
                    self.state.expanded_entries.insert(index);
                }
                if self.state.focus_entry == Some(old) {
                    self.state.focus_entry = Some(index);
                }
            }
            if status == "delta" {
                self.state.streaming_entry = Some(index);
            }
        }
        self.state.entries.push(entry);
        index
    }

    fn summary_chunk(&mut self, update: &Value) {
        let meta = &update["_meta"]["aster"];
        let status = meta["summaryState"].as_str();
        if status == Some("interrupted") {
            if let Some(stream) = self.summary_stream.take() {
                if let Some(entry @ (Entry::Notice { .. } | Entry::ReasoningSummary(_))) =
                    self.state.entries.get_mut(stream.index)
                {
                    *entry = Entry::Superseded;
                    self.state.expanded_entries.remove(&stream.index);
                }
            }
            return;
        }
        if self.state.phase != Phase::Busy || self.state.active_turn_id.is_none() {
            return;
        }
        let Some(text) = update["content"]["text"].as_str() else {
            return;
        };
        // Only the bridge's explicitly public summaries belong in the transcript.
        match status {
            Some("start") => {
                let index = self.state.entries.len();
                if meta["toolPreview"].as_bool() == Some(false) {
                    self.state
                        .entries
                        .push(Entry::ReasoningSummary(String::new()));
                    self.state.expanded_entries.insert(index);
                } else {
                    // Older backends sent both kinds of progress without a type marker.
                    self.state.notice(String::new(), false);
                }
                self.summary_stream = Some(MessageStream {
                    index,
                    ..Default::default()
                });
            }
            Some("delta") => {}
            _ => return,
        }
        if let Some(stream) = &mut self.summary_stream {
            if let Some(Entry::Notice { text: content, .. } | Entry::ReasoningSummary(content)) =
                self.state.entries.get_mut(stream.index)
            {
                stream.write(content, text, false);
            }
        }
    }

    pub(super) fn message_chunk(&mut self, update: &Value) {
        let Some(text) = update["content"]["text"].as_str() else {
            return;
        };
        let user = update["sessionUpdate"] == "user_message_chunk";
        if user && self.state.title.is_empty() {
            self.state.title = clean(text)
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(80)
                .collect();
        }
        let meta = &update["_meta"]["aster"];
        let id = meta["messageId"].as_str().filter(|id| !id.is_empty());
        let status = meta["messageState"].as_str().unwrap_or("");
        let Some(id) = id.filter(|_| matches!(status, "delta" | "complete" | "interrupted")) else {
            self.state.entries.push(if user {
                Entry::User(clean(text))
            } else {
                Entry::Assistant(clean(text))
            });
            return;
        };
        let key = (user, id.to_owned());
        if !self.message_streams.contains_key(&key) {
            if status == "interrupted" && text.is_empty() {
                return;
            }
            let index = self.start_message(user, status);
            self.message_streams.insert(
                key.clone(),
                MessageStream {
                    index,
                    ..Default::default()
                },
            );
        }
        let stream = self
            .message_streams
            .get_mut(&key)
            .expect("message stream exists");
        let replace = meta["replace"].as_bool() == Some(true);
        if stream.complete && !replace {
            return;
        }
        let Some(Entry::User(content) | Entry::Assistant(content)) =
            self.state.entries.get_mut(stream.index)
        else {
            return; // A late replacement for a superseded preview.
        };
        stream.complete = matches!(status, "complete" | "interrupted");
        stream.write(content, text, replace);
        if stream.complete && self.state.streaming_entry == Some(stream.index) {
            self.state.streaming_entry = None;
            if status == "interrupted" {
                // Validation and provider retries also send an interruption.
                // Mark the text incomplete only if the turn ends without a retry.
                self.interrupted_preview = Some(InterruptedPreview {
                    index: stream.index,
                    hidden_text: None,
                });
            }
        } else if status == "interrupted" {
            self.state.notice(INTERRUPTED_REPLY, false);
        } else if status == "complete"
            && self.interrupted_preview.as_ref().map(|p| p.index) == Some(stream.index)
        {
            self.interrupted_preview = None;
        }
    }

    pub(super) fn update(&mut self, params: &Value) {
        let id = params["sessionId"].as_str().unwrap_or("");
        if self.opening.as_deref().is_some_and(|target| target != id)
            && self.state.session_id.as_deref() == Some(id)
        {
            self.state
                .hud
                .account(&params["update"]["_meta"]["aster"]["hud"]);
            // Original-session jobs may change while the target is replayed.
            // Retain their latest state for the commit guard and rollback.
            if let Some(backup) = self.backup.as_mut() {
                let tasks = &params["update"]["_meta"]["aster"]["tasks"];
                if tasks.is_object() {
                    backup.tasks = tasks.clone();
                }
                backup
                    .updates
                    .push(SourceUpdate::Notification(params.clone()));
            }
            return;
        }
        let expected = self.opening.as_ref().or(self.state.session_id.as_ref());
        if expected.is_some_and(|expected| expected != id) {
            // The source runtime can still report billable work until its close completes.
            if self
                .pending
                .values()
                .any(|pending| matches!(pending, Pending::OldClose(source) if source == id))
            {
                self.state
                    .hud
                    .account(&params["update"]["_meta"]["aster"]["hud"]);
            }
            return;
        }
        let update = &params["update"];
        if expected.is_none() && update["sessionUpdate"] == "usage_update" {
            // A closed session may send a final update while its replacement
            // is being prepared. It must not populate the new session header.
            return;
        }
        if update["_meta"]["aster"]["steering"].is_object() {
            self.steering_update(&update["_meta"]["aster"]["steering"]);
        }
        if update["_meta"]["aster"]["runtime"].is_object() {
            self.runtime_update(&update["_meta"]["aster"]["runtime"]);
        }
        if update["_meta"]["aster"]["tasks"].is_object() {
            self.tasks_update(&update["_meta"]["aster"]["tasks"]);
        }
        match update["sessionUpdate"].as_str().unwrap_or("") {
            "current_mode_update" => {
                if let Some(mode) = update["currentModeId"].as_str() {
                    self.state.mode = clean(mode);
                }
            }
            "agent_thought_chunk" => self.summary_chunk(update),
            "agent_message_chunk" | "user_message_chunk" => {
                self.message_chunk(update);
            }
            "tool_call" | "tool_call_update" => {
                let tool_id = update["toolCallId"].as_str().unwrap_or("");
                if tool_id.starts_with("aster-progress-") {
                    if self.state.busy()
                        && !self.cancelled
                        && !self.exiting
                        && self.state.approvals.is_empty()
                    {
                        if let Some(title) = update["title"].as_str() {
                            self.state.status = clean(title);
                        }
                    }
                    return;
                }
                if tool_id.is_empty() {
                    return;
                }
                let index = self
                    .state
                    .entries
                    .iter()
                    .position(|e| matches!(e, Entry::Tool(t) if t.id==tool_id));
                let index = index.unwrap_or_else(|| {
                    self.state.entries.push(Entry::Tool(Tool {
                        id: tool_id.into(),
                        title: "Tool".into(),
                        status: "pending".into(),
                        content: String::new(),
                        diff: String::new(),
                        expanded: false,
                        started: None,
                        elapsed: None,
                    }));
                    self.state.entries.len() - 1
                });
                if let Entry::Tool(tool) = &mut self.state.entries[index] {
                    if let Some(title) = update["title"].as_str() {
                        tool.title = clean(title);
                    }
                    if let Some(status) = update["status"].as_str() {
                        tool.status = status.into();
                    }
                    if let Some(content) = update["content"].as_array() {
                        // ASTER sends cumulative output snapshots, not deltas.
                        tool.content.clear();
                        tool.diff.clear();
                        for item in content {
                            if item["type"] == "content" {
                                if let Some(text) = tool_content_text(item) {
                                    if !tool.content.is_empty() {
                                        tool.content.push('\n');
                                    }
                                    tool.content.push_str(&clean(text));
                                }
                            } else if item["type"] == "diff" {
                                tool.diff.push_str(&diff(item));
                            }
                        }
                    }
                    if matches!(tool.status.as_str(), "pending" | "in_progress") {
                        tool.started.get_or_insert_with(Instant::now);
                    } else if let Some(seconds) = update["_meta"]["aster"]["elapsedSeconds"]
                        .as_f64()
                        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
                    {
                        tool.elapsed = Some(seconds);
                    } else if tool.elapsed.is_none() {
                        tool.elapsed = tool.started.map(|start| start.elapsed().as_secs_f64());
                    }
                }
            }
            "usage_update" => {
                if !self
                    .state
                    .hud
                    .ingest_if_new(&update["_meta"]["aster"]["hud"])
                {
                    return;
                }
                let snapshot = crate::context::ContextSnapshot::from_usage_update(update);
                let used = snapshot.used;
                let size = snapshot.window;
                let pending = update["_meta"]["aster"]["usagePending"] == true;
                self.state.context_window = size;
                self.state.context_ratio = used
                    .zip(size)
                    .map(|(used, size)| (used as f64 / size as f64).clamp(0.0, 1.0));
                self.state.usage = match (used, size) {
                    _ if pending => String::new(),
                    (Some(used), Some(size)) => format!("{used} / {size}"),
                    (Some(used), None) => format!("{used} tokens"),
                    (None, _) => "context n/a".into(),
                };
                self.state.context_snapshot = (!pending).then_some(snapshot);
                let amount = update["cost"]["amount"]
                    .as_f64()
                    .filter(|amount| amount.is_finite() && *amount >= 0.0);
                let currency = update["cost"]["currency"]
                    .as_str()
                    .map(clean)
                    .filter(|currency| !currency.trim().is_empty());
                let subtotal = if update["_meta"]["aster"]["hud"]["costComplete"] == false {
                    update["_meta"]["aster"]["hud"]["costSubtotal"]
                        .as_f64()
                        .filter(|amount| amount.is_finite() && *amount >= 0.0)
                } else {
                    None
                };
                self.state.cost = match (amount, currency, subtotal) {
                    (Some(amount), Some(currency), _) if currency == "USD" => {
                        format!("${amount:.4}")
                    }
                    (Some(amount), Some(currency), _) => format!("{amount:.4} {currency}"),
                    (_, _, Some(amount)) => format!("≥${amount:.4}"),
                    _ => "cost n/a".into(),
                };
            }
            "session_info_update" => {
                if update.get("title").is_some() {
                    self.state.title = clean(update["title"].as_str().unwrap_or(""));
                    if let Some(session) = self.state.sessions.iter_mut().find(|s| s.id == id) {
                        session.title = self.state.title.clone();
                    }
                }
            }
            "available_commands_update" => {
                self.state.commands = default_commands();
                self.state.commands_received = true;
                if let Some(commands) = update["availableCommands"].as_array() {
                    for command in commands {
                        if let Some(name) = command["name"].as_str() {
                            let name = format!("/{}", clean(name));
                            if !self.state.commands.iter().any(|c| c.name == name) {
                                self.state.commands.push(Command {
                                    name,
                                    is_skill: command["_meta"]["aster"]["kind"] == "skill",
                                    aliases: if command["_meta"]["aster"]["kind"] == "skill" {
                                        command["_meta"]["aster"]["aliases"]
                                            .as_array()
                                            .into_iter()
                                            .flatten()
                                            .filter_map(Value::as_str)
                                            .filter(|value| {
                                                !value.is_empty()
                                                    && !value.starts_with('/')
                                                    && !value.chars().any(|character| {
                                                        character.is_whitespace()
                                                            || character.is_control()
                                                    })
                                            })
                                            .map(|alias| format!("/{alias}"))
                                            .collect()
                                    } else {
                                        Vec::new()
                                    },
                                    description: clean(
                                        command["description"].as_str().unwrap_or(""),
                                    ),
                                    argument_hint: clean(
                                        command["input"]["hint"].as_str().unwrap_or(""),
                                    ),
                                    completions: command["_meta"]["aster"]["completions"]
                                        .as_array()
                                        .into_iter()
                                        .flatten()
                                        .filter_map(Value::as_str)
                                        .filter(|value| {
                                            !value.is_empty()
                                                && !value.chars().any(|character| {
                                                    character.is_whitespace()
                                                        || character.is_control()
                                                })
                                        })
                                        .map(str::to_owned)
                                        .collect(),
                                });
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}
