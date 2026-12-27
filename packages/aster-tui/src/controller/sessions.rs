// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;

impl Controller {
    pub(super) fn list(&mut self, purpose: ListPurpose) -> Vec<Action> {
        self.session_listing = Some(SessionListing::All);
        self.begin("sessions", "Loading conversations…");
        self.state.sessions.clear();
        self.cursors.clear();
        vec![request(
            "session/list",
            self.session_list_params(),
            Pending::List(purpose),
        )]
    }

    pub(super) fn session_list_params(&self) -> Value {
        let mut params = json!({"cwd":self.state.workspace});
        if self.history_import_needed {
            params["_meta"] = json!({"aster":{"includeInputHistory":true}});
        }
        params
    }

    pub(super) fn listed_sessions(result: &Value) -> impl Iterator<Item = Session> + '_ {
        result["sessions"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|session| {
                Some(Session {
                    id: session["sessionId"].as_str()?.into(),
                    title: clean(session["title"].as_str().unwrap_or("")),
                    updated: clean(session["updatedAt"].as_str().unwrap_or("")),
                })
            })
    }

    pub(super) fn start_session(&mut self) -> Vec<Action> {
        match self.startup.take() {
            Some(purpose) => self.list(purpose),
            None => {
                let mut actions = self.prepare_session();
                if self.history_import_needed {
                    actions.push(request(
                        "session/list",
                        self.session_list_params(),
                        Pending::LegacyInputHistory,
                    ));
                }
                actions
            }
        }
    }

    pub(super) fn importing_legacy_history(&self) -> bool {
        self.pending
            .values()
            .any(|pending| matches!(pending, Pending::LegacyInputHistory))
    }

    pub(super) fn import_history(&mut self, result: &Value) {
        if !self.history_import_needed {
            return;
        }
        let Some(entries) = result["_meta"]["aster"]["inputHistory"].as_array() else {
            return;
        };
        let imported: Vec<String> = entries
            .iter()
            .filter_map(Value::as_str)
            .filter(|text| !text.trim().is_empty())
            .map(str::to_owned)
            .collect();
        if let Some(store) = &self.history_store {
            let imported = match store.import_legacy(&imported) {
                Ok(saved) => {
                    self.history_import_needed = false;
                    saved
                }
                Err(error) => {
                    self.state.notice(
                        format!("Could not save restored input history: {error}"),
                        true,
                    );
                    imported
                }
            };
            let added = unrecorded_inputs(imported, &self.history);
            if let Some(index) = &mut self.history_index {
                *index += added.len();
                self.history_end += added.len();
            }
            self.history.splice(..0, added);
        }
    }

    pub fn resume(&mut self, id: String) -> Vec<Action> {
        if self.state.busy() {
            self.state
                .notice("Finish or cancel the current operation first.", false);
            return vec![];
        }
        if !self.starting && self.state.session_id.as_deref() == Some(&id) {
            self.state.overlay = None;
            return vec![];
        }
        if !self.starting && self.queue_blocks_switch() {
            return vec![];
        }
        self.draft_to_restore = None;
        self.persist_draft();
        self.backup = Some(Backup {
            source_session: self.state.session_id.clone(),
            source_generation: self.state.conversation_generation,
            entries: std::mem::take(&mut self.state.entries),
            expanded_entries: self.state.expanded_entries.clone(),
            title: self.state.title.clone(),
            usage: self.state.usage.clone(),
            ratio: self.state.context_ratio,
            context_window: self.state.context_window,
            context: self.state.context_snapshot.clone(),
            hud: self.state.hud.telemetry.clone(),
            cost: self.state.cost.clone(),
            commands: self.state.commands.clone(),
            commands_received: self.state.commands_received,
            scroll: self.state.scroll,
            elapsed: self.state.last_elapsed,
            runtime: self.state.runtime.clone(),
            tasks: self.state.tasks.clone(),
            model: self.state.model.clone(),
            sandbox: self.state.sandbox,
            mode: self.state.mode.clone(),
            approval: self.state.approval_policy.clone(),
            steering: self.state.steering_messages.clone(),
            message_streams: std::mem::take(&mut self.message_streams),
            updates: Vec::new(),
        });
        self.message_streams.clear();
        let queue_paused = self.state.queue_paused;
        self.reset_conversation();
        if self.starting {
            self.state.queue_paused = queue_paused;
        }
        self.state.title = self
            .state
            .sessions
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.title.clone())
            .unwrap_or_default();
        self.opening = Some(id.clone());
        self.state.overlay = None;
        self.begin("load", "Restoring conversation…");
        vec![request(
            "session/load",
            json!({"cwd":self.state.workspace,"sessionId":id,"mcpServers":[],
                "_meta":{"aster":{"prepare":true}}}),
            Pending::Load {
                id,
                previous: self.state.session_id.clone(),
            },
        )]
    }

    pub(super) fn restore_load_backup(&mut self) {
        self.rewind_prompt = None;
        self.tree_prompt = None;
        self.message_streams.clear();
        self.opening = None;
        if let Some(backup) = self.backup.take() {
            self.state.entries = backup.entries;
            self.state.expanded_entries = backup.expanded_entries;
            self.state.title = backup.title;
            self.state.usage = backup.usage;
            self.state.context_ratio = backup.ratio;
            self.state.context_window = backup.context_window;
            self.state.context_snapshot = backup.context;
            self.state.hud.telemetry = backup.hud;
            self.state.cost = backup.cost;
            self.state.commands = backup.commands;
            self.state.commands_received = backup.commands_received;
            self.state.scroll = backup.scroll;
            self.state.last_elapsed = backup.elapsed;
            self.state.runtime = backup.runtime;
            self.state.tasks = backup.tasks;
            self.state.model = backup.model;
            self.state.sandbox = backup.sandbox;
            self.state.mode = backup.mode;
            self.state.approval_policy = backup.approval;
            self.state.steering_messages = backup.steering;
            self.message_streams = backup.message_streams;
            for update in backup.updates {
                match update {
                    SourceUpdate::Notification(params) => self.update(&params),
                    SourceUpdate::Runtime {
                        operation,
                        response,
                    } => {
                        self.apply_runtime_response(operation, &response);
                    }
                }
            }
        }
        self.state.rendered_rows = None;
    }

    pub(super) fn reject_loaded_tree(
        &mut self,
        target: String,
        status: &'static str,
    ) -> Vec<Action> {
        // The original draft scope and input have not been consumed yet. Only
        // the replayed conversation display needs rolling back.
        self.restore_load_backup();
        self.draft_to_restore = None;
        self.state.queue_paused = true;
        self.state.notice(status, false);
        // Cleanup is independent: its acknowledgement must not finish a newer
        // operation, fail the source's tools, or dispatch the retained queue.
        let mut actions = self.ready(status);
        actions.push(request(
            "session/close",
            json!({"sessionId":target}),
            Pending::TreeCleanup {
                source: self.state.session_id.clone(),
                generation: self.state.conversation_generation,
            },
        ));
        actions
    }

    pub fn input(&mut self, text: String) -> Vec<Action> {
        let trimmed = text.trim();
        if trimmed.is_empty() && self.state.attachments.is_empty() {
            return vec![];
        }
        let (command, argument) = trimmed
            .split_once(char::is_whitespace)
            .unwrap_or((trimmed, ""));
        let argument = argument.trim();
        if command.starts_with('/')
            && command != "/steer"
            && (matches!(command, "/" | "/quit")
                || default_commands()
                    .iter()
                    .any(|builtin| builtin.name == command))
        {
            self.record_history(&text);
        }
        match command {
            "/model" => {
                if self.state.model.is_empty() && self.state.model_selection.supported {
                    if !argument.is_empty() {
                        return self.model_selection_request(
                            ModelSelectionRequest::Select,
                            json!({"model":argument}),
                        );
                    }
                    self.state.open(Overlay::Models);
                    return self.model_selection_request(ModelSelectionRequest::List, json!({}));
                }
                return if argument.is_empty() {
                    self.open_runtime(Overlay::Models)
                } else {
                    self.configure(json!({"model":argument}))
                };
            }
            "/effort" | "/reasoning" => {
                return if argument.is_empty() {
                    self.open_runtime(Overlay::Reasoning)
                } else if argument == "status" {
                    if !self.state.runtime_supported {
                        self.state.notice(
                            "This backend does not expose reasoning controls. Update aster-acp.",
                            false,
                        );
                        return vec![];
                    }
                    self.runtime_request(
                        "_aster/session/runtime",
                        json!({}),
                        RuntimeRequest::EffortStatus,
                    )
                } else {
                    let level = (!matches!(argument, "auto" | "default")).then_some(argument);
                    self.configure(json!({"reasoningLevel":level}))
                }
            }
            "/mode" => {
                return if argument.is_empty() {
                    self.open_runtime(Overlay::Modes)
                } else {
                    self.configure(json!({"mode":argument}))
                }
            }
            "/plan" => return self.configure(json!({"mode":"plan"})),
            "/code" => return self.configure(json!({"mode":"code"})),
            "/permissions" => {
                return if argument.is_empty() {
                    self.open_runtime(Overlay::Permissions)
                } else if matches!(argument, "ask" | "session") {
                    self.configure(json!({"approval":argument}))
                } else {
                    self.configure(json!({"permissionMode":argument}))
                }
            }
            "/sandbox" => {
                return match argument {
                    "" => self.open_runtime(Overlay::Sandbox),
                    "on" => self.configure(json!({"executionBackend":"sandbox"})),
                    "off" => self.configure(json!({"executionBackend":"native"})),
                    _ => {
                        self.state
                            .notice("Use /sandbox, /sandbox on, or /sandbox off.", false);
                        vec![]
                    }
                }
            }
            "/tasks" => return self.open_tasks(),
            "/skills" => {
                self.state.open(Overlay::Skills);
                self.state.query = argument.to_owned();
                return self.request_skills(None);
            }
            "/mcp" => {
                self.state.open(Overlay::Mcp);
                let (action, name) = argument
                    .split_once(char::is_whitespace)
                    .unwrap_or((argument, ""));
                if action == "reconnect" {
                    if name.trim().is_empty() {
                        self.state.mcp.error = Some(
                            "Use /mcp reconnect <name>, or select a server and press Ctrl+K."
                                .into(),
                        );
                        return vec![];
                    }
                    return self.request_mcp(Some(name.trim().to_owned()));
                }
                self.state.query = argument.to_owned();
                return self.request_mcp(None);
            }
            "/stop" => {
                return if argument.is_empty() {
                    self.open_tasks()
                } else {
                    self.stop_task(argument)
                }
            }
            "/attach" => {
                if argument.is_empty() {
                    return self.open_files();
                }
                return self.attach_file(argument.trim_matches('"').to_owned());
            }
            "/attachments" => {
                self.state.open(Overlay::Attachments);
                return vec![];
            }
            "/reconnect" => return self.reconnect(),
            "/retry" => return self.retry_input(),
            "/undo" => return self.open_undo(),
            "/steer" => {
                let payload = trimmed
                    .strip_prefix("/steer")
                    .unwrap_or("")
                    .trim_start_matches(char::is_whitespace);
                if payload.is_empty() {
                    self.insert_command("/steer");
                    return vec![];
                }
                return self.steer(payload.to_owned(), trimmed.to_owned());
            }
            "/exit" | "/quit" => return self.quit(),
            "/help" | "/" => {
                self.state.open(Overlay::Help);
                return vec![];
            }
            "/tools" => {
                self.state.open(Overlay::Tools);
                return vec![];
            }
            "/changes" => {
                return self.open_changes();
            }
            "/queue" => {
                self.state.open(Overlay::Queue);
                return vec![];
            }
            "/drafts" => {
                self.refresh_saved_drafts();
                self.state.open(Overlay::Drafts);
                return vec![];
            }
            "/search" => {
                self.state.open(Overlay::Search);
                self.state.query = argument.into();
                return vec![];
            }
            "/logs" => {
                self.state.open(Overlay::Diagnostics);
                return vec![];
            }
            "/context" => {
                if !argument.is_empty() && argument != "all" {
                    self.state.notice("Usage: /context [all]", false);
                    return vec![];
                }
                self.state.context_expanded = argument == "all";
                self.state.open(Overlay::Context);
                return vec![];
            }
            "/hud" => {
                match argument {
                    "" => self.state.open(Overlay::Hud),
                    "info" => self.state.open(Overlay::HudInfo),
                    _ => match self.state.hud.configure(argument) {
                        Ok(()) if argument == "details" => {}
                        Ok(()) => self.state.status = "HUD settings saved".into(),
                        Err(error) => self.state.notice(format!("HUD: {error:#}"), true),
                    },
                }
                return vec![];
            }
            "/cancel" => return self.cancel(),
            "/status" => {
                self.state.notice(
                    format!(
                        "Workspace: {}\nModel: {}\nExecution: {}\nMode: {}\nPermissions: {}\nSession: {}",
                        self.state.workspace,
                        self.state.model,
                        if self.state.sandbox {
                            "Python sandbox · shell/file tools on host"
                        } else {
                            "native"
                        },
                        self.state.mode,
                        self.state.permission_label(),
                        self.state
                            .session_id
                            .as_deref()
                            .unwrap_or("new (saved on first message)")
                    ),
                    false,
                );
                return vec![];
            }
            _ => {}
        }
        if self.state.busy() {
            if (!command.starts_with('/') || self.state.is_skill_command(command))
                && self.can_enqueue()
            {
                self.enqueue(text);
                return vec![];
            }
            self.state.notice(
                if self.state.preparing() {
                    "Still preparing. Your draft is kept; you can keep editing."
                } else if self.state.can_cancel() {
                    "Still working. Your draft is kept; Esc stops the request."
                } else {
                    "Please wait for the current operation to finish. Your draft is kept."
                },
                false,
            );
            return vec![];
        }
        if self.state.phase == Phase::Failed {
            self.state.draft_changed();
            let attachments = std::mem::take(&mut self.state.attachments);
            self.restore_message(MessageDraft { text, attachments });
            self.state.notice(
                "The backend is disconnected. Use /reconnect; your input is kept.",
                false,
            );
            return vec![];
        }
        match command {
            "/new" => {
                if self.queue_blocks_switch() {
                    return vec![];
                }
                if self.drafts.is_some() && !self.persist_draft() {
                    return vec![];
                }
                self.draft_to_restore = None;
                if let Some(id) = &self.state.session_id {
                    let action =
                        request("session/close", json!({"sessionId":id}), Pending::NewClose);
                    self.begin("close", "Saving conversation…");
                    vec![action]
                } else {
                    self.reset_conversation();
                    self.finish_new_draft();
                    self.prepare_session()
                }
            }
            "/sessions" | "/resume" if argument.is_empty() => {
                self.state.open(Overlay::Sessions);
                self.list(ListPurpose::Browse)
            }
            "/resume" => self.list(ListPurpose::Resume(argument.into())),
            "/rewind" => self.open_rewind(),
            "/tree" => self.open_tree(),
            _ if command.starts_with('/') && !self.state.is_known_command(command) => {
                self.state.notice(
                    format!("Unknown command: {command}. Use /help or Ctrl+K."),
                    true,
                );
                vec![]
            }
            _ => {
                if !self.state.queued.is_empty() {
                    if command.starts_with('/') && !self.state.is_skill_command(command) {
                        self.queue_blocks_switch();
                        return vec![];
                    }
                    self.enqueue(text);
                    return self.send_queued();
                }
                self.state.queue_paused = false;
                self.state.draft_changed();
                let draft = MessageDraft {
                    text,
                    attachments: std::mem::take(&mut self.state.attachments),
                };
                self.submit(draft)
            }
        }
    }

    pub(super) fn open_rewind(&mut self) -> Vec<Action> {
        if self.state.busy() {
            self.state
                .notice("Finish or cancel the current operation first.", false);
            return vec![];
        }
        if !self.rewind_supported {
            self.state.notice(
                "This backend does not support conversation rewind; update aster-acp.",
                true,
            );
            return vec![];
        }
        if self.queue_blocks_switch() || !self.rewind_draft_is_empty() {
            return vec![];
        }
        let Some(source) = self.state.session_id.clone() else {
            self.state
                .notice("Send a message before rewinding a conversation.", false);
            return vec![];
        };
        self.state.open(Overlay::Rewind);
        self.state.rewind_points.clear();
        self.state.rewind_loading = true;
        self.begin("checkpoints", "Loading rewind points…");
        vec![request(
            "_aster/session/checkpoints",
            json!({"sessionId":source}),
            Pending::Checkpoints {
                source,
                generation: self.state.conversation_generation,
            },
        )]
    }

    pub(super) fn open_tree(&mut self) -> Vec<Action> {
        if self.state.busy() {
            self.state
                .notice("Finish or cancel the current operation first.", false);
            return vec![];
        }
        if !self.tree_supported {
            self.state.notice(
                "This backend does not support conversation trees; update aster-acp.",
                true,
            );
            return vec![];
        }
        let Some(source) = self.state.session_id.clone() else {
            self.state
                .notice("Send a message to start a conversation tree.", false);
            return vec![];
        };
        self.state.open(Overlay::Tree);
        self.tree_view = self.tree_view.wrapping_add(1);
        self.tree_search_query.clear();
        self.tree_search_due = None;
        self.state.tree_search_error = None;
        self.state.session_tree = crate::session_tree::SessionTree::default();
        self.state.tree_loading = true;
        self.begin("tree", "Loading conversation tree…");
        vec![request(
            "_aster/session/tree",
            json!({"sessionId":source}),
            Pending::Tree {
                source,
                generation: self.state.conversation_generation,
            },
        )]
    }

    pub(super) fn navigate_tree(&mut self, node_id: String) -> Vec<Action> {
        if self.state.busy() || self.queue_blocks_switch() {
            return vec![];
        }
        if self.background_running() {
            self.state.notice(
                "Stop or finish background jobs before switching branches.",
                false,
            );
            return vec![];
        }
        let Some(node) = self.state.session_tree.node(&node_id) else {
            return vec![];
        };
        if !node.navigable {
            self.state.notice(
                "This message has no saved restore point. Choose another message.",
                false,
            );
            return vec![];
        }
        if self.drafts.is_some() && !self.persist_draft() {
            return vec![];
        }
        let Some(source) = self.state.session_id.clone() else {
            return vec![];
        };
        self.state.overlay = None;
        self.state.queue_paused = true;
        self.begin("navigate", "Restoring selected conversation branch…");
        vec![request(
            "_aster/session/navigate",
            json!({"sessionId":source,"nodeId":node_id,
                "expectedCurrentNodeId":self.state.session_tree.current_node_id}),
            Pending::NavigateTree {
                source,
                generation: self.state.conversation_generation,
                node_id,
            },
        )]
    }

    pub(super) fn tree_query_changed(&mut self) {
        self.tree_search_query = self.state.query.clone();
        self.state.tree_search_error = None;
        self.tree_search_due = None;
        if !self.state.tree_search_supported || self.state.query.trim().is_empty() {
            return;
        }
        if self.state.query.chars().count() > crate::session_tree::MAX_QUERY_CHARS {
            self.state.tree_search_error = Some("Search is limited to 4096 characters.".into());
        } else {
            self.tree_search_due = Some(Instant::now() + TREE_SEARCH_DEBOUNCE);
        }
    }

    pub(super) fn search_tree(&mut self, now: Instant) -> Vec<Action> {
        if self.state.overlay != Some(Overlay::Tree) || !self.state.tree_search_supported {
            return vec![];
        }
        if self.tree_search_query != self.state.query {
            self.tree_query_changed();
        }
        if self.state.phase != Phase::Ready
            || !self.state.tree_search_pending()
            || self.tree_search_request.is_some()
            || self.tree_search_due.is_none_or(|due| now < due)
        {
            return vec![];
        }
        let Some(source) = self.state.session_id.clone() else {
            return vec![];
        };
        let query = self.state.query.clone();
        self.tree_search_request = Some((self.tree_view, query.clone()));
        vec![request(
            "_aster/session/tree",
            json!({"sessionId":source,"query":query}),
            Pending::TreeSearch {
                source,
                generation: self.state.conversation_generation,
                view: self.tree_view,
                query,
            },
        )]
    }

    pub(super) fn tree_search_response(&mut self, pending: Pending, value: &Value) -> Vec<Action> {
        let Pending::TreeSearch {
            source,
            generation,
            view,
            query,
        } = pending
        else {
            return vec![];
        };
        if self.tree_search_request.as_ref() == Some(&(view, query.clone())) {
            self.tree_search_request = None;
        }
        if self.state.overlay != Some(Overlay::Tree)
            || self.state.session_id.as_ref() != Some(&source)
            || self.state.conversation_generation != generation
            || self.tree_view != view
            || self.state.query != query
            || self.state.tree_loading
        {
            return vec![];
        }
        if let Some(error) = value.get("error") {
            let reason = error["data"]["reason"]
                .as_str()
                .or_else(|| error["message"].as_str())
                .unwrap_or("The search request failed.");
            self.state.tree_search_error = Some(format!("Search failed: {}", clean(reason)));
            return vec![];
        }
        match crate::session_tree::SessionTree::from_response(&value["result"]) {
            Ok(tree) if tree.has_search_results(&query) => {
                self.state.session_tree = tree;
                self.state.tree_search_error = None;
                self.state.selected = 0;
            }
            Ok(_) => {
                self.state.tree_search_error =
                    Some("The backend returned results for a different search.".into());
            }
            Err(error) => {
                self.state.tree_search_error =
                    Some(format!("Could not display search results: {error}"));
            }
        }
        vec![]
    }

    pub(super) fn rewind_draft_is_empty(&mut self) -> bool {
        if self.state.editor.lines().join("\n").is_empty() && self.state.attachments.is_empty() {
            return true;
        }
        self.state.status = "Keep or clear your current draft before rewinding.".into();
        self.state.notice(self.state.status.clone(), false);
        false
    }

    pub(super) fn rewind(&mut self, user_message_index: usize) -> Vec<Action> {
        if self.state.busy() || self.queue_blocks_switch() || !self.rewind_draft_is_empty() {
            return vec![];
        }
        if !self
            .state
            .rewind_points
            .iter()
            .any(|point| point.user_message_index == user_message_index)
        {
            return vec![];
        }
        let Some(source) = self.state.session_id.clone() else {
            return vec![];
        };
        self.state.overlay = None;
        self.state.queue_paused = true;
        self.begin(
            "rewind",
            "Restoring conversation before the selected message…",
        );
        vec![request(
            "_aster/session/rewind",
            json!({"sessionId":source,"userMessageIndex":user_message_index}),
            Pending::Rewind {
                source,
                generation: self.state.conversation_generation,
            },
        )]
    }

    pub(super) fn can_enqueue(&self) -> bool {
        !self.exiting && (matches!(self.operation, "prompt" | "mcp") || self.state.preparing())
    }

    pub(super) fn enqueue(&mut self, text: String) {
        self.state.draft_changed();
        if self.state.preparing() && self.state.queued.is_empty() {
            self.state.queue_paused = false;
        }
        self.state.queued.push_back(MessageDraft {
            text,
            attachments: std::mem::take(&mut self.state.attachments),
        });
    }

    pub(super) fn queue_blocks_switch(&mut self) -> bool {
        if self.state.queued.is_empty() {
            return false;
        }
        self.state.queue_paused = true;
        self.state.status = "Send or remove queued messages before switching conversations.".into();
        self.state.notice(self.state.status.clone(), false);
        self.state.open(Overlay::Queue);
        true
    }

    pub(super) fn send_queued(&mut self) -> Vec<Action> {
        if self.exiting || self.state.phase != Phase::Ready || self.state.queue_paused {
            return vec![];
        }
        if self.state.session_id.is_none() && !self.state.queued.is_empty() {
            return self.prepare_session();
        }
        let selected_queue_index = if self.state.overlay == Some(Overlay::Queue) {
            self.state
                .choices()
                .get(self.state.selected)
                .and_then(|choice| choice.value.parse::<usize>().ok())
        } else {
            None
        };
        match self.state.queued.pop_front() {
            Some(text) => {
                let choices = self.state.choices();
                // Preserve the actual queue item across automatic dispatch, even
                // when the picker is filtered or multiple messages have equal text.
                self.state.selected = selected_queue_index
                    .and_then(|index| index.checked_sub(1))
                    .and_then(|index| {
                        choices
                            .iter()
                            .position(|choice| choice.value.parse::<usize>().ok() == Some(index))
                    })
                    .unwrap_or_else(|| self.state.selected.min(choices.len().saturating_sub(1)));
                self.submit(text)
            }
            None => vec![],
        }
    }

    pub(super) fn continue_queue(&mut self) -> Vec<Action> {
        if self.exiting || matches!(self.state.phase, Phase::Failed | Phase::Cancelling) {
            return vec![];
        }
        self.state.queue_paused = false;
        self.send_queued()
    }

    pub(super) fn submit(&mut self, draft: MessageDraft) -> Vec<Action> {
        if self.state.attachment_loading {
            self.restore_message(draft);
            self.state.queue_paused = true;
            self.state.notice(
                "Reading the selected attachment. Review the complete draft before sending it.",
                false,
            );
            return vec![];
        }
        if self.state.session_id.is_none() {
            self.state.queued.push_front(draft);
            return self.prepare_session();
        }
        if !draft.attachments.is_empty() && !self.state.attachments_supported {
            self.restore_message(draft);
            self.state.queue_paused = true;
            self.state.notice("This backend does not accept file/image attachments; update aster-acp before sending.", true);
            return vec![];
        }
        if !self.state.image_input_supported
            && draft
                .attachments
                .iter()
                .any(|item| item.mime_type().starts_with("image/"))
        {
            self.restore_message(draft);
            self.state.queue_paused = true;
            self.state.notice(
                "This backend does not accept image input. The attachment is kept for review.",
                true,
            );
            return vec![];
        }
        let prompt = match crate::attachments::prompt(&draft.text, &draft.attachments) {
            Ok(prompt) => prompt,
            Err(error) => {
                self.restore_message(draft);
                self.state.queue_paused = true;
                self.state
                    .notice(format!("Could not prepare input: {error}"), true);
                return vec![];
            }
        };
        if !self.bind_prompt_draft(&draft) {
            self.restore_message(draft);
            self.state.queue_paused = true;
            self.state.notice(
                "Message not sent: its recovery copy could not be saved. Your input is kept for review.",
                true,
            );
            return vec![];
        }
        self.state.recovery = None;
        let text = &draft.text;
        if self.state.title.is_empty() {
            self.state.title = clean(text)
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(80)
                .collect();
        }
        if let Some(id) = &self.state.session_id {
            if !self.state.sessions.iter().any(|session| &session.id == id) {
                self.state.sessions.insert(
                    0,
                    Session {
                        id: id.clone(),
                        title: self.state.title.clone(),
                        updated: String::new(),
                    },
                );
            }
        }
        self.record_history(text);
        self.state.entries.push(Entry::user(&draft));
        self.state.scroll = 0;
        self.state.focus_entry = None;
        self.state.started = Some(Instant::now());
        self.state.turn_completed_at = None;
        self.prompt(prompt)
    }

    pub(super) fn prepare_session(&mut self) -> Vec<Action> {
        self.begin("prepare", "Preparing…");
        vec![request(
            "session/new",
            json!({"cwd":self.state.workspace,"mcpServers":[],
                "_meta":{"aster":{"prepare":true}}}),
            Pending::Prepare,
        )]
    }

    pub(super) fn prepared(&mut self) -> Vec<Action> {
        // Seed the workspace history before submitting the first queued input.
        if !self.exiting && self.importing_legacy_history() {
            self.operation = "input_history";
            self.state.phase = Phase::Preparing;
            self.state.status = "Restoring input history…".into();
            return vec![];
        }
        self.recovering_session = false;
        let mut actions = self.ready("Ready");
        if actions.is_empty() {
            if self.state.runtime_supported {
                actions.extend(self.runtime_request(
                    "_aster/session/runtime",
                    json!({}),
                    RuntimeRequest::Inspect,
                ));
            }
            actions.extend(self.send_queued());
        }
        actions
    }

    pub(super) fn recall_waiting_message(&mut self) {
        self.state.queue_paused = true;
        if self.state.queued.is_empty() {
            return;
        }
        if !self.state.editor.lines().join("\n").is_empty() || !self.state.attachments.is_empty() {
            self.state.open(Overlay::Queue);
            self.state.notice(
                "Waiting messages paused. Your current draft is kept; edit the queue with Ctrl+E.",
                false,
            );
            return;
        }
        if let Some(draft) = self.state.queued.pop_front() {
            self.history_index = None;
            self.history_draft = None;
            self.set_draft(&draft.text);
            self.state.attachments = draft.attachments;
        }
    }

    pub(super) fn prompt(&mut self, prompt: Vec<Value>) -> Vec<Action> {
        self.begin("prompt", "Working…");
        let turn_id = self.local_id();
        self.state.active_turn_id = Some(turn_id.clone());
        vec![request(
            "session/prompt",
            json!({"sessionId":self.state.session_id,
            "prompt":prompt,
            "_meta":{"aster":{"turnId":turn_id}}}),
            Pending::Prompt,
        )]
    }
}
