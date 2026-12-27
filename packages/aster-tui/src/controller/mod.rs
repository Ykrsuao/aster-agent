// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Conversation transitions are independent of terminal drawing and process IO.
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crossterm::event::{
    KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::layout::Rect;
use serde_json::{json, Value};
use tui_textarea::{CursorMove, TextArea};

use crate::drafts::{
    is_provisional_scope, DraftPersistence, DraftSnapshot, DraftStore, LoadedDraft, MessageDraft,
};
use crate::input_history::{unrecorded_inputs, InputHistory};
use crate::state::{
    clean, default_commands, ApprovalOption, ApprovalPreview, ApprovalRequest, Command, Entry,
    Overlay, Phase, RemovedAttachment, RewindPoint, Session, State, SteeringMessage, SteeringState,
    Tool,
};

mod input;
mod runtime;
mod sessions;
mod workspace;

const CANCEL_TIMEOUT: Duration = Duration::from_secs(20);
const CLOSE_TIMEOUT: Duration = Duration::from_secs(20);
const EXIT_CONFIRMATION_TIMEOUT: Duration = Duration::from_secs(2);
const DOUBLE_ESCAPE_TIMEOUT: Duration = Duration::from_millis(600);
const TREE_SEARCH_DEBOUNCE: Duration = Duration::from_millis(150);
const DRAFT_CLEARED_STATUS: &str = "Draft cleared · Ctrl+Z to undo";
const INTERRUPTED_REPLY: &str = "Response interrupted; the text above is incomplete.";

#[derive(Clone, Debug)]
pub enum ListPurpose {
    Browse,
    Resume(String),
    Continue,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SessionListing {
    Recent,
    RecentFailed,
    All,
}

#[derive(Clone, Debug)]
pub enum Pending {
    Initialize,
    Prepare,
    Prompt,
    Steer {
        session: String,
        generation: u64,
        turn_id: String,
        message_id: String,
        text: String,
        history_text: String,
        draft: String,
    },
    Runtime {
        session: String,
        generation: u64,
        operation: RuntimeRequest,
    },
    ModelSelection {
        generation: u64,
        operation: ModelSelectionRequest,
    },
    List(ListPurpose),
    LegacyInputHistory,
    RecentSessions,
    Checkpoints {
        source: String,
        generation: u64,
    },
    Rewind {
        source: String,
        generation: u64,
    },
    Tree {
        source: String,
        generation: u64,
    },
    TreeSearch {
        source: String,
        generation: u64,
        view: u64,
        query: String,
    },
    NavigateTree {
        source: String,
        generation: u64,
        node_id: String,
    },
    Load {
        id: String,
        previous: Option<String>,
    },
    TreeCleanup {
        source: Option<String>,
        generation: u64,
    },
    NewClose,
    OldClose(String),
    ExitClose,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimeRequest {
    Inspect,
    EffortStatus,
    Configure,
    Permissions,
    Tasks,
    StopTask,
    Context { view: u64 },
    Skills { view: u64 },
    Mcp { view: u64, reconnect: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSelectionRequest {
    List,
    Select,
}

#[derive(Debug)]
pub enum RollbackJob {
    Prepare {
        file: crate::workspace_changes::ChangedFile,
        hunk: Option<usize>,
    },
    Apply(crate::rollback::RollbackPlan),
    FindUndo,
    Undo(crate::rollback::RollbackReceipt),
}

pub enum RollbackOutcome {
    Prepared(crate::rollback::RollbackPlan),
    Applied(crate::rollback::RollbackReceipt),
    UndoReady(Option<crate::rollback::RollbackReceipt>),
    Undone(String),
}

#[derive(Debug)]
pub enum Action {
    PasteClipboard,
    CopySelection {
        text: String,
        cut: bool,
    },
    SearchFiles {
        query: String,
        generation: u64,
    },
    AttachFile {
        path: String,
        generation: u64,
    },
    OpenOriginalImage {
        attachment: crate::attachments::Attachment,
        generation: u64,
    },
    Reconnect,
    Reply {
        id: Value,
        result: Value,
    },
    LoadWorkspaceChanges,
    Rollback {
        job: RollbackJob,
        generation: u64,
    },
    Request {
        method: &'static str,
        params: Value,
        pending: Pending,
    },
    Notify {
        method: &'static str,
        params: Value,
    },
    Exit,
}

struct Backup {
    source_session: Option<String>,
    source_generation: u64,
    entries: Vec<Entry>,
    expanded_entries: HashSet<usize>,
    title: String,
    usage: String,
    ratio: Option<f64>,
    context_window: Option<u64>,
    context: Option<crate::context::ContextSnapshot>,
    hud: crate::hud::Telemetry,
    cost: String,
    commands: Vec<Command>,
    commands_received: bool,
    scroll: usize,
    elapsed: Option<f64>,
    runtime: Value,
    tasks: Value,
    model: String,
    sandbox: bool,
    mode: String,
    approval: String,
    steering: Vec<SteeringMessage>,
    message_streams: HashMap<(bool, String), MessageStream>,
    updates: Vec<SourceUpdate>,
}

enum SourceUpdate {
    Notification(Value),
    Runtime {
        operation: RuntimeRequest,
        response: Value,
    },
}

#[derive(Default)]
struct MessageStream {
    index: usize,
    filter: crate::state::TerminalTextFilter,
    received: usize,
    complete: bool,
}

struct InterruptedPreview {
    index: usize,
    // A standalone message may just be a progress report. Keep the partial
    // reply recoverable until the turn succeeds or a new stream takes over.
    hidden_text: Option<String>,
}

pub struct Controller {
    pub state: State,
    pending: HashMap<u64, Pending>,
    startup: Option<ListPurpose>,
    starting: bool,
    opening: Option<String>,
    backup: Option<Backup>,
    operation: &'static str,
    cancelled: bool,
    cancel_timed_out: bool,
    exiting: bool,
    deadline: Option<Instant>,
    cursors: HashSet<String>,
    session_listing: Option<SessionListing>,
    history: Vec<String>,
    history_index: Option<usize>,
    history_draft: Option<TextArea<'static>>,
    history_end: usize,
    history_store: Option<InputHistory>,
    history_import_needed: bool,
    message_streams: HashMap<(bool, String), MessageStream>,
    summary_stream: Option<MessageStream>,
    /// A rejected preview can be retried with a new message ID during this turn.
    interrupted_preview: Option<InterruptedPreview>,
    rewind_supported: bool,
    /// Committed to the editor only after the fork's replay succeeds.
    rewind_prompt: Option<(String, String)>,
    tree_supported: bool,
    tree_view: u64,
    tree_search_query: String,
    tree_search_due: Option<Instant>,
    tree_search_request: Option<(u64, String)>,
    /// The selected node is committed only after its conversation replay succeeds.
    tree_prompt: Option<(String, Option<String>)>,
    id_prefix: String,
    next_local_id: u64,
    drafts: Option<DraftPersistence>,
    in_flight: Option<MessageDraft>,
    recovering_session: bool,
    draft_to_restore: Option<LoadedDraft>,
    steering_drafts: HashMap<String, String>,
    pub fatal_error: Option<String>,
}

fn request(method: &'static str, params: Value, pending: Pending) -> Action {
    Action::Request {
        method,
        params,
        pending,
    }
}

fn tool_content_text(item: &Value) -> Option<&str> {
    let text = item["content"]["text"].as_str()?;
    if item["content"]["_meta"]["aster"]["format"] != "fenced-code" {
        return Some(text);
    }
    // Strip only the envelope explicitly marked by the backend. Literal
    // terminal output and any inner backticks must remain byte-for-byte text.
    let Some((opening, rest)) = text.split_once('\n') else {
        return Some(text);
    };
    let opening = opening.strip_suffix('\r').unwrap_or(opening);
    let fence_len = opening
        .chars()
        .take_while(|character| *character == '`')
        .count();
    if fence_len < 3 {
        return Some(text);
    }
    let fence = &opening[..fence_len];
    let Some((body, closing)) = rest.rsplit_once('\n') else {
        return Some(text);
    };
    if closing.strip_suffix('\r').unwrap_or(closing) == fence {
        Some(body)
    } else {
        Some(text)
    }
}

impl Controller {
    pub fn new(state: State, resume: Option<String>, continue_last: bool) -> Self {
        Self {
            state,
            pending: HashMap::new(),
            startup: resume
                .map(ListPurpose::Resume)
                .or_else(|| continue_last.then_some(ListPurpose::Continue)),
            starting: true,
            opening: None,
            backup: None,
            operation: "initialize",
            cancelled: false,
            cancel_timed_out: false,
            exiting: false,
            deadline: Some(Instant::now() + Duration::from_secs(60)),
            cursors: HashSet::new(),
            session_listing: None,
            history: Vec::new(),
            history_index: None,
            history_draft: None,
            history_end: 0,
            history_store: None,
            history_import_needed: false,
            message_streams: HashMap::new(),
            summary_stream: None,
            interrupted_preview: None,
            rewind_supported: false,
            rewind_prompt: None,
            tree_supported: false,
            tree_view: 0,
            tree_search_query: String::new(),
            tree_search_due: None,
            tree_search_request: None,
            tree_prompt: None,
            id_prefix: format!(
                "tui-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ),
            next_local_id: 0,
            drafts: None,
            in_flight: None,
            recovering_session: false,
            draft_to_restore: None,
            steering_drafts: HashMap::new(),
            fatal_error: None,
        }
    }

    /// Input recall is workspace-local and does not resume an agent conversation.
    pub fn attach_history(&mut self, store: InputHistory) {
        match store.load_with_import_status() {
            Ok((history, import_needed)) => {
                self.history_import_needed = import_needed;
                self.history = history;
            }
            Err(error) => self
                .state
                .notice(format!("Could not load input history: {error}"), true),
        }
        self.history_store = Some(store);
    }

    pub fn initialize(&self) -> Action {
        request(
            "initialize",
            json!({"protocolVersion": 1, "clientCapabilities": {},
            "_meta":{"aster":{"messageStreaming":true,"runtimeControls":true,"structuredProgress":true}},
            "clientInfo": {"name":"aster", "version":env!("CARGO_PKG_VERSION")}}),
            Pending::Initialize,
        )
    }

    pub fn registered(&mut self, id: u64, pending: Pending) {
        self.pending.insert(id, pending);
    }

    fn reset_model_selection(&mut self) {
        self.state.model_selection = crate::state::ModelSelection {
            generation: self.state.model_selection.generation.wrapping_add(1),
            ..Default::default()
        };
        if self.state.overlay == Some(Overlay::Models) {
            self.state.overlay = None;
        }
        self.state.model_effort_drafts.clear();
    }

    pub fn failure(&mut self, message: impl Into<String>) -> Vec<Action> {
        self.reset_model_selection();
        let message = clean(&message.into());
        self.fatal_error = Some(message.clone());
        self.state.notice(&message, true);
        self.state.phase = Phase::Failed;
        self.state.queue_paused = true;
        self.state.status = "Backend disconnected · /reconnect · /retry".into();
        self.deadline = None;
        self.finish_tools("failed");
        self.clear_active_turn(false);
        self.operation = "";
        if let Some(draft) = self.in_flight.take() {
            self.state.recovery = Some(draft);
        }
        self.finish_steering(SteeringState::Interrupted);
        self.pending.clear();
        self.state.skills.generation = self.state.skills.generation.wrapping_add(1);
        self.state.skills.loading = false;
        if self.state.overlay == Some(Overlay::Skills) {
            self.state.skills.error =
                Some("Backend disconnected. Use /reconnect, then reopen /skills.".into());
        }
        self.state.mcp.generation = self.state.mcp.generation.wrapping_add(1);
        self.state.mcp.loading = false;
        if self.state.overlay == Some(Overlay::Mcp) {
            self.state.mcp.error =
                Some("Backend disconnected. Use /reconnect, then reopen /mcp.".into());
        }
        self.tree_search_request = None;
        self.tree_search_due = None;
        if self.state.overlay == Some(Overlay::Tree) {
            self.state.tree_search_error =
                Some("Backend disconnected. Reconnect to search again.".into());
        }
        self.draft_to_restore = None;
        self.state.approvals.clear();
        if self.state.overlay == Some(Overlay::Approval) {
            self.state.overlay = None;
        }
        self.persist_draft();
        if self.exiting {
            vec![Action::Exit]
        } else {
            vec![]
        }
    }

    pub fn reconnect(&mut self) -> Vec<Action> {
        if self.state.busy() && !self.state.preparing() {
            self.state
                .notice("Stop the running task before reconnecting.", false);
            return vec![];
        }
        self.reset_model_selection();
        self.state.queue_paused = true;
        self.state.phase = Phase::Connecting;
        self.state.status = "Reconnecting… recovered messages remain paused".into();
        self.deadline = None;
        self.persist_draft();
        vec![Action::Reconnect]
    }

    pub fn reconnected(&mut self) -> Vec<Action> {
        self.reset_model_selection();
        self.state.skills.supported = false;
        self.state.mcp.supported = false;
        self.pending.clear();
        self.session_listing = None;
        self.starting = true;
        self.exiting = false;
        self.cancelled = false;
        self.cancel_timed_out = false;
        self.fatal_error = None;
        let durable = self.durable_session();
        self.recovering_session = durable.is_some();
        self.startup = durable.clone().map(ListPurpose::Resume);
        self.state.session_id = durable;
        self.state.conversation_generation = self.state.conversation_generation.wrapping_add(1);
        self.state.approvals.clear();
        self.state.tasks = Value::Null;
        self.state.skills = crate::state::SkillsBrowser {
            supported: self.state.skills.supported,
            generation: self.state.skills.generation.wrapping_add(1),
            ..Default::default()
        };
        self.state.mcp = crate::state::McpBrowser {
            generation: self.state.mcp.generation.wrapping_add(1),
            ..Default::default()
        };
        self.state.runtime = Value::Null;
        self.state.approval_policy = "backend".into();
        self.operation = "initialize";
        self.state.phase = Phase::Connecting;
        self.deadline = Some(Instant::now() + Duration::from_secs(60));
        vec![self.initialize()]
    }

    pub fn diagnostic(&mut self, message: String) {
        let text = clean(&message);
        if !text.trim().is_empty() {
            self.state.diagnostics.push_back(text);
            while self.state.diagnostics.len() > 200 {
                self.state.diagnostics.pop_front();
            }
        }
    }

    pub fn tick(&mut self) -> Vec<Action> {
        let now = Instant::now();
        if self.state.exit_confirmation.is_some_and(|time| now >= time) {
            self.state.exit_confirmation = None;
        }
        if self
            .state
            .escape_confirmation
            .is_some_and(|time| now >= time)
        {
            self.state.escape_confirmation = None;
        }
        if self
            .state
            .copy_confirmation
            .is_some_and(|confirmation| now >= confirmation.expires_at)
        {
            self.state.copy_confirmation = None;
        }
        if self.deadline.is_some_and(|time| now >= time) {
            if !self.exiting && self.importing_legacy_history() {
                self.pending
                    .retain(|_, pending| !matches!(pending, Pending::LegacyInputHistory));
                self.state
                    .notice("Could not restore input history: request timed out.", true);
                if self.operation == "input_history" {
                    return self.prepared();
                }
            }
            let message = if self.exiting {
                "Closing timed out; stopping the backend.".to_owned()
            } else if self.state.preparing() {
                self.deadline = None;
                self.state.queue_paused = true;
                self.state.status = "Preparation is taking longer than expected. Your messages are kept; press Ctrl+C twice to exit.".into();
                self.state.notice(self.state.status.clone(), true);
                return vec![];
            } else if self.cancelled {
                self.deadline = None;
                self.cancel_timed_out = true;
                self.state.queue_paused = true;
                self.state.status = "The task is still stopping. You can keep waiting or press Ctrl+C twice to exit.".into();
                self.state.notice(self.state.status.clone(), false);
                return vec![];
            } else {
                "The backend operation timed out. Restart Aster to reconnect.".to_owned()
            };
            return self.failure(message);
        }
        if self.state.phase == Phase::Ready && self.state.session_id.is_some() {
            if self.state.overlay == Some(Overlay::Sessions)
                && self.session_listing != Some(SessionListing::All)
            {
                return self.list(ListPurpose::Browse);
            }
            if self.state.show_sidebar && self.session_listing.is_none() {
                self.session_listing = Some(SessionListing::Recent);
                return vec![request(
                    "session/list",
                    self.session_list_params(),
                    Pending::RecentSessions,
                )];
            }
        }
        self.search_tree(now)
    }

    fn limit_deadline(&mut self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        self.deadline = Some(
            self.deadline
                .map_or(deadline, |current| current.min(deadline)),
        );
    }

    fn begin(&mut self, operation: &'static str, status: &str) {
        self.state.escape_confirmation = None;
        self.operation = operation;
        self.state.sandbox_preparing = operation == "sandbox";
        self.state.phase = if self.starting || operation == "prepare" {
            Phase::Preparing
        } else {
            Phase::Busy
        };
        self.state.status = status.into();
        self.cancelled = false;
        self.cancel_timed_out = false;
        self.deadline = if operation == "prompt" {
            None
        } else {
            Some(Instant::now() + Duration::from_secs(60))
        };
    }

    fn ready(&mut self, status: &str) -> Vec<Action> {
        self.starting = false;
        self.operation = "";
        self.state.phase = Phase::Ready;
        self.state.status = status.into();
        self.deadline = None;
        self.cancel_timed_out = false;
        if self.exiting {
            self.close_for_exit()
        } else {
            Vec::new()
        }
    }

    fn stop_streaming(&mut self) {
        let Some(index) = self.state.streaming_entry.take() else {
            return;
        };
        // Cancellation or a disconnect can arrive without a final stream event.
        // Discard any suffix the retry has not actually sent.
        if let Some(stream) = self.message_streams.values_mut().find(|s| s.index == index) {
            stream.complete = true;
            if let Some(Entry::Assistant(text)) = self.state.entries.get_mut(index) {
                text.truncate(stream.received);
            }
            self.interrupted_preview = Some(InterruptedPreview {
                index,
                hidden_text: None,
            });
        }
    }

    fn clear_active_turn(&mut self, succeeded: bool) {
        self.stop_streaming();
        self.summary_stream = None;
        self.state.active_turn_id = None;
        if let Some(preview) = self.interrupted_preview.take() {
            if let Some(text) = preview.hidden_text {
                if succeeded {
                    return;
                }
                self.state.entries[preview.index] = Entry::Assistant(text);
            }
            self.state.notice(INTERRUPTED_REPLY, false);
        }
    }

    fn reset_conversation(&mut self) {
        self.state.reading_selection.clear();
        self.state.reading_cache.clear();
        self.state.escape_confirmation = None;
        self.state.rewind_points.clear();
        self.state.rewind_loading = false;
        self.state.session_tree = crate::session_tree::SessionTree::default();
        self.state.tree_loading = false;
        self.state.tree_search_error = None;
        self.tree_view = self.tree_view.wrapping_add(1);
        self.tree_search_query.clear();
        self.tree_search_due = None;
        self.state.streaming_entry = None;
        self.summary_stream = None;
        self.interrupted_preview = None;
        self.state.active_turn_id = None;
        self.state.sandbox_preparing = false;
        self.state.steering_messages.clear();
        self.steering_drafts.clear();
        self.state.tasks = Value::Null;
        self.state.skills = crate::state::SkillsBrowser {
            supported: self.state.skills.supported,
            generation: self.state.skills.generation.wrapping_add(1),
            ..Default::default()
        };
        self.state.mcp = crate::state::McpBrowser {
            supported: self.state.mcp.supported,
            generation: self.state.mcp.generation.wrapping_add(1),
            ..Default::default()
        };
        self.state.runtime = Value::Null;
        self.state.mode = "code".into();
        self.state.approval_policy = "backend".into();
        self.state.approvals.clear();
        if !self.starting {
            self.state.draft_changed();
            self.state.conversation_generation = self.state.conversation_generation.wrapping_add(1);
        }
        self.message_streams.clear();
        self.state.entries.clear();
        self.state.expanded_entries.clear();
        self.state.title.clear();
        self.state.usage.clear();
        self.state.hud.reset_session();
        self.state.cost.clear();
        self.state.context_window = None;
        self.state.context_ratio = None;
        self.state.context_snapshot = None;
        self.state.context_expanded = false;
        self.state.context_view = None;
        self.state.last_elapsed = None;
        self.state.turn_completed_at = None;
        self.state.started = None;
        self.state.scroll = 0;
        self.state.rendered_rows = None;
        self.state.focus_entry = None;
        self.state.search_highlight.clear();
        self.state.queue_paused = false;
        self.state.commands = default_commands();
        self.state.commands_received = false;
    }

    pub fn cancel(&mut self) -> Vec<Action> {
        if self.operation != "prompt" {
            self.state.queue_paused = true;
        }
        if self.state.preparing() {
            self.recall_waiting_message();
            return vec![];
        }
        if self.cancelled {
            return vec![];
        }
        if matches!(self.operation, "prompt" | "sandbox") {
            self.cancelled = true;
            // Wait for the terminal response before permitting another prompt.
            // The deadline shows a notice; only an explicit exit closes the UI.
            self.limit_deadline(CANCEL_TIMEOUT);
            self.state.phase = Phase::Cancelling;
            self.stop_streaming();
            self.state.status = "Cancelling…".into();
            let mut actions = self.dismiss_approvals();
            actions.push(Action::Notify {
                method: "session/cancel",
                params: json!({"sessionId":self.state.session_id}),
            });
            return actions;
        } else if !self.state.busy() {
            self.state.notice(
                if self.state.queued.is_empty() {
                    "No request is running."
                } else {
                    "Message queue paused. Ctrl+S continues; Ctrl+E edits the queue."
                },
                false,
            );
        }
        vec![]
    }

    pub fn is_exiting(&self) -> bool {
        self.exiting
    }

    /// Save at both ends of shutdown: input can change while session/close runs.
    /// A failed save cancels the exit without consuming any composer or queue.
    pub fn save_for_exit(&mut self) -> bool {
        // Controllers embedded without persistence retain their original behavior.
        // The terminal always attaches a store before accepting any input.
        if self.drafts.is_none() || self.persist_draft() {
            return true;
        }
        let snapshot = self.draft_snapshot();
        if snapshot.composer.text.is_empty()
            && snapshot.composer.attachments.is_empty()
            && snapshot.queued.is_empty()
            && snapshot.in_flight.is_none()
        {
            // Loading a corrupt or unavailable store must not trap an empty
            // terminal. Leave the original records untouched and report the
            // storage error during final shutdown.
            return true;
        }
        self.exiting = false;
        self.state.queue_paused = true;
        if self.state.phase == Phase::Closing {
            // session/close may already have succeeded. Reconnect must be available
            // instead of treating that closed session as ready to receive prompts.
            self.state.phase = Phase::Failed;
            self.operation = "";
            self.deadline = None;
        }
        let status = "Exit paused: draft save failed; input and queue are kept here.";
        if self.state.status != status {
            self.state.notice(
                "Exit paused. Resolve the draft storage error and retry exit; your input and queue remain available.",
                true,
            );
        }
        self.state.status = status.into();
        false
    }

    pub fn quit(&mut self) -> Vec<Action> {
        self.state.exit_confirmation = None;
        self.state.escape_confirmation = None;
        if self.exiting {
            return vec![];
        }
        self.state.queue_paused = true;
        if !self.save_for_exit() {
            return vec![];
        }
        self.exiting = true;
        if self.state.preparing() || self.state.phase == Phase::Failed || self.cancel_timed_out {
            return vec![Action::Exit];
        }
        if self.state.busy() {
            let actions = self.cancel();
            self.limit_deadline(CLOSE_TIMEOUT);
            self.state.status = "Saving and closing…".into();
            return actions;
        }
        self.close_for_exit()
    }

    fn close_for_exit(&mut self) -> Vec<Action> {
        self.state.phase = Phase::Closing;
        self.state.status = "Saving and closing…".into();
        self.deadline = Some(Instant::now() + CLOSE_TIMEOUT);
        match &self.state.session_id {
            Some(id) => vec![request(
                "session/close",
                json!({"sessionId":id}),
                Pending::ExitClose,
            )],
            None => vec![Action::Exit],
        }
    }
}

fn approval_preview(value: &Value) -> Option<ApprovalPreview> {
    let summary = value["summary"].as_str()?;
    let details = value["details"].as_array()?;
    let mut complete = value["complete"].as_bool()?;
    if summary.trim().is_empty()
        || summary.len() > 160
        || summary.lines().count() != 1
        || details.is_empty()
        || details.len() > 16
    {
        return None;
    }
    let mut size = 0usize;
    let details = details
        .iter()
        .map(|detail| {
            let raw = detail.as_str()?;
            size = size.saturating_add(raw.len());
            if size > 8 * 1024 || raw.trim().is_empty() {
                return None;
            }
            let visible = clean(raw);
            complete &= visible == raw;
            Some(visible)
        })
        .collect::<Option<Vec<_>>>()?;
    let visible_summary = clean(summary);
    complete &= visible_summary == summary;
    Some(ApprovalPreview {
        summary: visible_summary,
        details,
        complete,
    })
}

fn diff(item: &Value) -> String {
    let path = clean(item["path"].as_str().unwrap_or("file"));
    let old = clean(item["oldText"].as_str().unwrap_or(""));
    let new = clean(item["newText"].as_str().unwrap_or(""));
    let old_lines: Vec<_> = old.lines().collect();
    let new_lines: Vec<_> = new.lines().collect();
    let prefix = old_lines
        .iter()
        .zip(&new_lines)
        .take_while(|(a, b)| a == b)
        .count();
    let suffix = old_lines[prefix..]
        .iter()
        .rev()
        .zip(new_lines[prefix..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let mut out = format!("--- a/{path}\n+++ b/{path}\n");
    if old == new {
        out.push_str(" (no changes)\n");
        return out;
    }
    let start = prefix.saturating_sub(3);
    let old_end = (old_lines.len() - suffix + 3).min(old_lines.len());
    let new_end = (new_lines.len() - suffix + 3).min(new_lines.len());
    out.push_str(&format!(
        "@@ -{},{} +{},{} @@\n",
        if old_lines.is_empty() { 0 } else { start + 1 },
        old_end - start,
        if new_lines.is_empty() { 0 } else { start + 1 },
        new_end - start
    ));
    for line in &old_lines[start..prefix] {
        out.push_str(&format!(" {line}\n"));
    }
    for line in &old_lines[prefix..old_lines.len() - suffix] {
        out.push_str(&format!("-{line}\n"));
    }
    for line in &new_lines[prefix..new_lines.len() - suffix] {
        out.push_str(&format!("+{line}\n"));
    }
    for line in &new_lines[new_lines.len() - suffix..new_end] {
        out.push_str(&format!(" {line}\n"));
    }
    out
}

#[cfg(test)]
#[path = "../mcp_tests.rs"]
mod mcp_tests;

#[cfg(test)]
mod tests;
