// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;

impl Controller {
    pub fn refresh_changes(&mut self) -> Vec<Action> {
        if self.state.changes_loading {
            return vec![];
        }
        self.state.changes_loading = true;
        self.state.changes_error = None;
        vec![Action::LoadWorkspaceChanges]
    }

    pub(super) fn open_files(&mut self) -> Vec<Action> {
        self.state.open(Overlay::Files);
        self.search_files()
    }

    pub fn search_files(&mut self) -> Vec<Action> {
        self.state.files_loading = true;
        self.state.files_notice.clear();
        vec![Action::SearchFiles {
            query: self.state.query.clone(),
            generation: self.state.conversation_generation,
        }]
    }

    pub fn files_result(
        &mut self,
        generation: u64,
        query: &str,
        result: anyhow::Result<crate::attachments::FileSearch>,
    ) {
        if generation != self.state.conversation_generation || self.state.query != query {
            return;
        }
        self.state.files_loading = false;
        match result {
            Ok(result) => {
                self.state.file_candidates = result.files;
                self.state.files_notice = if result.truncated {
                    "Showing a bounded file list; type more of the path to narrow it.".into()
                } else {
                    String::new()
                };
            }
            Err(error) => {
                self.state.file_candidates.clear();
                self.state.files_notice = clean(&format!("Could not search files: {error}"));
            }
        }
        self.state.selected = self
            .state
            .selected
            .min(self.state.file_candidates.len().saturating_sub(1));
    }

    pub(super) fn attach_file(&mut self, path: String) -> Vec<Action> {
        if self.state.attachment_loading {
            self.state
                .notice("Another attachment is still being read.", false);
            return vec![];
        }
        self.state.attachment_loading = true;
        self.state.overlay = None;
        vec![Action::AttachFile {
            path,
            generation: self.state.conversation_generation,
        }]
    }

    pub fn attachment_result(
        &mut self,
        generation: u64,
        result: anyhow::Result<crate::attachments::Attachment>,
    ) {
        self.state.attachment_loading = false;
        self.add_attachment(generation, result);
    }

    pub fn add_attachment(
        &mut self,
        generation: u64,
        result: anyhow::Result<crate::attachments::Attachment>,
    ) {
        if generation != self.state.conversation_generation {
            self.state.notice("The conversation changed before the attachment was ready. Attach it again in this conversation.", false);
            return;
        }
        match result {
            Ok(attachment) => {
                if self.state.attachments.contains(&attachment) {
                    return;
                }
                let mut attachments = self.state.attachments.clone();
                attachments.push(attachment);
                match crate::attachments::prompt(
                    &self.state.editor.lines().join("\n"),
                    &attachments,
                ) {
                    Ok(_) => {
                        self.state.draft_changed();
                        self.state.attachments = attachments;
                    }
                    Err(error) => self
                        .state
                        .notice(format!("Could not attach file: {error}"), true),
                }
            }
            Err(error) => self
                .state
                .notice(format!("Could not attach file: {error}"), true),
        }
    }

    pub fn remove_attachment(&mut self, index: usize) -> bool {
        if index >= self.state.attachments.len() {
            return false;
        }
        self.state.draft_changed();
        self.state.removed_attachment = Some(RemovedAttachment {
            attachment: self.state.attachments.remove(index),
            index,
            generation: self.state.conversation_generation,
        });
        if self.state.overlay == Some(Overlay::Attachments) {
            self.state.selected = self
                .state
                .selected
                .min(self.state.choices().len().saturating_sub(1));
            self.state.detail_scroll = 0;
        }
        true
    }

    pub fn open_attachment(&mut self, index: usize) -> bool {
        if index >= self.state.attachments.len() {
            return false;
        }
        self.state.open(Overlay::Attachments);
        self.state.selected = index;
        true
    }

    pub fn open_original_image(&self) -> Vec<Action> {
        if self.state.overlay != Some(Overlay::Attachments) {
            return vec![];
        }
        let Some(attachment) = self
            .state
            .selected_attachment()
            .filter(|attachment| attachment.is_image())
        else {
            return vec![];
        };
        vec![Action::OpenOriginalImage {
            attachment: attachment.clone(),
            generation: self.state.conversation_generation,
        }]
    }

    pub fn undo_attachment(&mut self) -> bool {
        if !self.state.can_undo_attachment() {
            return false;
        }
        let removed = self.state.removed_attachment.take().expect("checked undo");
        let index = removed.index.min(self.state.attachments.len());
        self.state.attachments.insert(index, removed.attachment);
        if let Err(error) = crate::attachments::validate(&self.state.attachments) {
            self.state.removed_attachment = Some(RemovedAttachment {
                attachment: self.state.attachments.remove(index),
                index: removed.index,
                generation: removed.generation,
            });
            self.state
                .notice(format!("Could not restore attachment: {error}"), true);
            return false;
        }
        self.state.draft_changed();
        if self.state.overlay == Some(Overlay::Attachments) {
            if let Some(selected) = self
                .state
                .choices()
                .iter()
                .position(|choice| choice.value == index.to_string())
            {
                self.state.selected = selected;
            }
            self.state.detail_scroll = 0;
        }
        true
    }

    pub(super) fn open_changes(&mut self) -> Vec<Action> {
        self.state.open(Overlay::Changes);
        self.state.conversation_changes = false;
        self.refresh_changes()
    }

    pub fn changes_result(
        &mut self,
        result: anyhow::Result<crate::workspace_changes::WorkspaceChanges>,
    ) {
        self.state.changes_loading = false;
        match result {
            Ok(snapshot) => {
                self.state.workspace_changes = Some(snapshot);
                self.state.changes_error = None;
            }
            Err(error) => {
                self.state.workspace_changes = None;
                self.state.changes_error = Some(clean(&format!("{error:#}")));
            }
        }
        if self.state.overlay == Some(Overlay::Changes) && !self.state.conversation_changes {
            self.state.selected = self
                .state
                .selected
                .min(self.state.choices().len().saturating_sub(1));
            self.state.detail_scroll = 0;
        }
    }

    pub(super) fn rollback_available(&mut self) -> bool {
        if self.state.phase != Phase::Ready
            || self.state.rollback.loading
            || self.background_running()
        {
            self.state.notice(
                "Finish or stop foreground and background work before rolling back files.",
                false,
            );
            return false;
        }
        true
    }

    pub(super) fn open_rollback(&mut self) -> Vec<Action> {
        if !self.rollback_available() {
            return vec![];
        }
        if self.state.changes_loading || self.state.conversation_changes {
            self.state.notice(
                "Wait for the Git workspace snapshot, then choose an unstaged file.",
                false,
            );
            return vec![];
        }
        let Some(file) = self.state.selected_change().cloned() else {
            return vec![];
        };
        match crate::rollback::hunk_choices(&file) {
            Ok(hunks) => {
                self.state.rollback.file = Some(file);
                self.state.rollback.hunks = hunks;
                self.state.rollback.plan = None;
                self.state.open(Overlay::Rollback);
            }
            Err(error) => self
                .state
                .notice(format!("Cannot roll back this entry: {error}"), true),
        }
        vec![]
    }

    pub(super) fn start_rollback_job(&mut self, job: RollbackJob, status: &str) -> Vec<Action> {
        self.state.rollback.loading = true;
        self.state.queue_paused = true;
        self.begin("rollback", status);
        vec![Action::Rollback {
            job,
            generation: self.state.conversation_generation,
        }]
    }

    pub(super) fn prepare_rollback(&mut self, value: &str) -> Vec<Action> {
        if !self.rollback_available() {
            return vec![];
        }
        let Some(file) = self.state.rollback.file.clone() else {
            return vec![];
        };
        let hunk = if value == "all" {
            None
        } else {
            let Ok(index) = value.parse::<usize>() else {
                return vec![];
            };
            Some(index)
        };
        self.state.rollback.plan = None;
        self.state.open(Overlay::RollbackConfirm);
        self.start_rollback_job(
            RollbackJob::Prepare { file, hunk },
            "Preparing rollback preview…",
        )
    }

    pub(super) fn open_undo(&mut self) -> Vec<Action> {
        if !self.rollback_available() {
            return vec![];
        }
        self.state.rollback.receipt = None;
        self.state.open(Overlay::UndoConfirm);
        self.start_rollback_job(RollbackJob::FindUndo, "Reading the last rollback backup…")
    }

    pub(super) fn confirm_rollback(&mut self, undo: bool) -> Vec<Action> {
        if !self.rollback_available() {
            return vec![];
        }
        let job = if undo {
            let Some(receipt) = self.state.rollback.receipt.clone() else {
                return vec![];
            };
            RollbackJob::Undo(receipt)
        } else {
            let Some(plan) = self.state.rollback.plan.clone() else {
                return vec![];
            };
            RollbackJob::Apply(plan)
        };
        self.start_rollback_job(
            job,
            if undo {
                "Restoring the rollback backup…"
            } else {
                "Applying the reviewed rollback…"
            },
        )
    }

    pub fn rollback_result(
        &mut self,
        generation: u64,
        result: anyhow::Result<RollbackOutcome>,
    ) -> Vec<Action> {
        self.state.rollback.loading = false;
        if generation != self.state.conversation_generation {
            return vec![];
        }
        let mut refresh = false;
        match result {
            Ok(RollbackOutcome::Prepared(plan)) => self.state.rollback.plan = Some(plan),
            Ok(RollbackOutcome::UndoReady(Some(receipt))) => {
                if let Some(warning) = &receipt.warning {
                    self.state.notice(warning, true);
                }
                self.state.rollback.receipt = Some(receipt)
            }
            Ok(RollbackOutcome::UndoReady(None)) => {
                self.state.overlay = None;
                self.state.notice(
                    "No file rollback is available to undo in this workspace.",
                    false,
                );
            }
            Ok(RollbackOutcome::Applied(receipt)) => {
                if let Some(warning) = &receipt.warning {
                    self.state.notice(warning, true);
                }
                self.state.notice(
                    format!(
                        "Rolled back {}. Use /undo to restore it.\nBackup: {}",
                        receipt.path,
                        receipt.backup_path.display()
                    ),
                    false,
                );
                self.state.rollback.receipt = Some(receipt);
                self.state.rollback.plan = None;
                self.state.overlay = None;
                refresh = true;
            }
            Ok(RollbackOutcome::Undone(path)) => {
                self.state
                    .notice(format!("Restored {path} from the rollback backup."), false);
                self.state.rollback.receipt = None;
                self.state.overlay = None;
                refresh = true;
            }
            Err(error) => {
                self.state.rollback.plan = None;
                self.state.overlay = None;
                self.state.notice(format!("File operation was not completed: {error:#}. Refresh Changes and review again."), true);
                refresh = true;
            }
        }
        let mut actions = if self.operation == "rollback" {
            self.ready("Ready")
        } else {
            vec![]
        };
        if refresh && !self.exiting {
            actions.extend(self.refresh_changes());
        }
        actions
    }

    /// A plain launch owns a new draft. Saved input is loaded only on request.
    pub fn attach_drafts(&mut self, store: DraftStore) {
        let loaded = match &self.startup {
            Some(ListPurpose::Resume(id)) => store.load(Some(id)),
            _ => Ok(None),
        };
        self.drafts = Some(DraftPersistence::new(store, self.local_id()));
        match loaded {
            Ok(Some(loaded)) => {
                if !loaded.snapshot.is_empty() {
                    self.recovering_session = true;
                    self.restore_draft(loaded);
                } else {
                    if let Some(warning) = loaded.warning {
                        self.state.notice(warning, true);
                    }
                }
            }
            Ok(None) => {}
            Err(error) => self
                .state
                .notice(format!("Could not restore drafts: {error}"), true),
        }
        self.refresh_saved_drafts();
    }

    pub(super) fn start_new_draft(&mut self) {
        if let Some(drafts) = &mut self.drafts {
            drafts.start_new();
        }
    }

    pub(super) fn refresh_saved_drafts(&mut self) {
        let Some(store) = &self.drafts else {
            return;
        };
        match store.list_pending() {
            Ok(drafts) => {
                self.state.saved_drafts = drafts;
                if let Some(warning) = self
                    .state
                    .saved_drafts
                    .iter()
                    .find_map(|draft| draft.warning.clone())
                {
                    self.state.notice(warning, true);
                }
            }
            Err(error) => {
                self.state.saved_drafts.clear();
                self.state
                    .notice(format!("Could not list saved drafts: {error}"), true);
            }
        }
    }

    pub(super) fn restore_saved_draft(&mut self, index: usize) -> Vec<Action> {
        if self.state.busy() || self.queue_blocks_switch() {
            return vec![];
        }
        let Some(scope) = self
            .state
            .saved_drafts
            .get(index)
            .map(|draft| draft.session_id.clone())
        else {
            return vec![];
        };
        let loaded = self
            .drafts
            .as_ref()
            .expect("saved drafts have a store")
            .load(scope.as_deref());
        let loaded = match loaded {
            Ok(Some(loaded)) if !loaded.snapshot.is_empty() => loaded,
            Ok(_) => {
                self.refresh_saved_drafts();
                self.state
                    .notice("This draft is no longer available.", false);
                return vec![];
            }
            Err(error) => {
                self.state
                    .notice(format!("Could not restore draft: {error}"), true);
                return vec![];
            }
        };
        if !self.persist_draft() {
            return vec![];
        }
        if !is_provisional_scope(scope.as_deref()) {
            let id = scope.expect("saved session has an id");
            if self.state.session_id.as_deref() == Some(&id) {
                self.restore_draft(loaded);
                self.state.overlay = None;
                self.refresh_saved_drafts();
                return vec![];
            }
            let actions = self.resume(id);
            if !actions.is_empty() {
                self.draft_to_restore = Some(loaded);
            }
            return actions;
        }
        self.draft_to_restore = Some(loaded);
        self.state.overlay = None;
        if let Some(id) = &self.state.session_id {
            let action = request("session/close", json!({"sessionId":id}), Pending::NewClose);
            self.begin("close", "Saving conversation…");
            vec![action]
        } else {
            self.reset_conversation();
            self.finish_new_draft();
            self.prepare_session()
        }
    }

    pub(super) fn finish_new_draft(&mut self) {
        self.in_flight = None;
        self.state.recovery = None;
        if let Some(loaded) = self.draft_to_restore.take() {
            let missing_session = !is_provisional_scope(loaded.session_id.as_deref());
            self.restore_draft(loaded);
            if missing_session {
                // Only a failed explicit recovery brings a session draft here.
                // Keep its original snapshot and save recovered edits separately.
                self.start_new_draft();
                self.state.notice("The saved conversation is unavailable. Recovered input is ready in a new conversation and remains paused for review.", false);
            }
        } else {
            self.start_new_draft();
        }
        self.refresh_saved_drafts();
    }

    pub(super) fn restore_draft(&mut self, loaded: LoadedDraft) {
        if let Some(drafts) = &mut self.drafts {
            drafts.restore(&loaded);
        }
        let snapshot = loaded.snapshot;
        if self.state.editor.lines().join("\n").is_empty() && self.state.attachments.is_empty() {
            self.set_draft(&snapshot.composer.text);
            self.state.attachments = snapshot.composer.attachments;
            self.state.editor.move_cursor(CursorMove::Jump(
                snapshot.cursor.0.min(u16::MAX as usize) as u16,
                snapshot.cursor.1.min(u16::MAX as usize) as u16,
            ));
        } else if (!snapshot.composer.text.is_empty() || !snapshot.composer.attachments.is_empty())
            && (snapshot.composer.text != self.state.editor.lines().join("\n")
                || snapshot.composer.attachments != self.state.attachments)
        {
            self.state.queued.push_back(snapshot.composer);
        }
        self.state.queued.extend(snapshot.queued);
        if let Some(in_flight) = snapshot.in_flight {
            if let Some(previous) = self.state.recovery.replace(in_flight.clone()) {
                if previous != in_flight && !self.state.queued.contains(&previous) {
                    self.state.queued.push_back(previous);
                }
            }
        }
        self.state.queue_paused = true;
        self.state.notice("Draft restored. Queued messages are paused; /retry recalls interrupted input for review.", false);
        if let Some(warning) = loaded.warning {
            self.state.notice(warning, true);
        }
    }

    /// Retry background storage failures at most once per second. Explicit
    /// dispatch and exit still call persist_draft to make one immediate attempt.
    pub fn autosave_draft(&mut self) -> bool {
        if self
            .drafts
            .as_ref()
            .is_none_or(|drafts| !drafts.autosave_ready())
        {
            return false;
        }
        self.persist_draft()
    }

    pub(super) fn draft_snapshot(&self) -> DraftSnapshot {
        let mut queued: Vec<_> = self.state.queued.iter().cloned().collect();
        // History browsing temporarily hides the unsent editor. Preserve that
        // original (including its cursor); recalled submissions remain in history.
        let editor = self
            .history_draft
            .as_ref()
            .filter(|_| self.history_index.is_some())
            .unwrap_or(&self.state.editor);
        let composer = editor.lines().join("\n");
        for steering in self
            .state
            .steering_messages
            .iter()
            .filter(|item| item.state.is_pending())
        {
            if composer != steering.text
                && composer.strip_prefix("/steer ") != Some(steering.text.as_str())
                && !queued.iter().any(|draft: &MessageDraft| {
                    draft.text == steering.text && draft.attachments.is_empty()
                })
            {
                queued.push(steering.text.clone().into());
            }
        }
        let tui_textarea::DataCursor(row, column) = editor.cursor();
        DraftSnapshot {
            composer: MessageDraft {
                text: composer,
                attachments: self.state.attachments.clone(),
            },
            cursor: (row, column),
            queued,
            queue_paused: self.state.queue_paused,
            in_flight: self
                .in_flight
                .clone()
                .or_else(|| self.state.recovery.clone()),
            ..Default::default()
        }
    }

    pub fn persist_draft(&mut self) -> bool {
        let snapshot = self.draft_snapshot();
        let Some(drafts) = &mut self.drafts else {
            return false;
        };
        let report_error = !drafts.save_failed();
        match drafts.save(snapshot) {
            Ok(saved) => saved,
            Err(error) => {
                if report_error {
                    self.state.notice(
                        format!(
                            "Could not save drafts: {error}. Your input is still available here."
                        ),
                        true,
                    );
                }
                false
            }
        }
    }

    pub(super) fn durable_session(&self) -> Option<String> {
        let id = self.state.session_id.as_ref()?;
        (self.in_flight.is_some()
            || self.state.sessions.iter().any(|session| &session.id == id)
            || self
                .state
                .entries
                .iter()
                .any(|entry| matches!(entry, Entry::User(_))))
        .then(|| id.clone())
    }

    pub(super) fn load_draft_scope(&mut self, scope: Option<String>) -> bool {
        let Some(drafts) = &mut self.drafts else {
            return false;
        };
        match drafts.activate(scope) {
            Ok(Some(loaded)) => self.restore_draft(loaded),
            Ok(None) => {}
            Err(error) => {
                self.state.notice(
                    format!("Could not restore this session's draft: {error}"),
                    true,
                );
                return false;
            }
        }
        true
    }

    pub(super) fn bind_prompt_draft(&mut self, draft: &MessageDraft) -> bool {
        let submission = if let Some(drafts) = &mut self.drafts {
            let target = self.state.session_id.clone().expect("prepared session");
            match drafts.prepare_submission(target) {
                Ok((submission, loaded)) => {
                    if let Some(loaded) = loaded {
                        self.restore_draft(loaded);
                    }
                    Some(submission)
                }
                Err(error) => {
                    self.state.notice(
                        format!("Could not restore this session's draft: {error}"),
                        true,
                    );
                    return false;
                }
            }
        } else {
            None
        };
        // Loading a scope can restore earlier interrupted input. Keep it
        // alongside the new request before publishing the in-flight snapshot.
        if let Some(recovered) = self.state.recovery.take() {
            self.state.queued.push_back(recovered);
            self.state.queue_paused = true;
        }
        self.in_flight = Some(draft.clone());
        let Some(submission) = submission else {
            return true;
        };
        let snapshot = self.draft_snapshot();
        let drafts = self.drafts.as_mut().expect("draft persistence exists");
        let report_error = !drafts.save_failed();
        match drafts.commit_submission(submission, snapshot) {
            Ok(warning) => {
                if let Some(warning) = warning {
                    self.state.notice(warning, true);
                }
                true
            }
            Err(error) => {
                self.in_flight = None;
                if report_error {
                    self.state.notice(
                        format!(
                            "Could not save drafts: {error}. Your input is still available here."
                        ),
                        true,
                    );
                }
                false
            }
        }
    }

    pub(super) fn prepare_recovered_session(&mut self) -> Vec<Action> {
        if self.draft_to_restore.is_some() {
            self.recovering_session = false;
            if !self.persist_draft() {
                self.draft_to_restore = None;
                return self.ready("Draft recovery paused");
            }
            if let Some(id) = &self.state.session_id {
                let action = request("session/close", json!({"sessionId":id}), Pending::NewClose);
                self.begin("close", "Preparing to recover input in a new conversation…");
                return vec![action];
            }
            self.reset_conversation();
            self.finish_new_draft();
            return self.prepare_session();
        }
        self.persist_draft();
        self.state.session_id = None;
        self.recovering_session = false;
        self.reset_conversation();
        self.start_new_draft();
        self.state.queue_paused = true;
        self.state.notice("The saved conversation is unavailable. Preparing a new session; recovered input remains paused for review.", false);
        self.prepare_session()
    }

    pub(super) fn retry_input(&mut self) -> Vec<Action> {
        let Some(draft) = self.state.recovery.take() else {
            self.state.notice("No interrupted input to restore.", false);
            return vec![];
        };
        self.restore_message(draft);
        if self.state.phase == Phase::Failed {
            self.reconnect()
        } else {
            self.state.notice(
                "Interrupted input restored for review. Enter sends it when ready.",
                false,
            );
            vec![]
        }
    }

    pub(super) fn restore_message(&mut self, draft: MessageDraft) {
        if self.state.editor.lines().join("\n").is_empty() && self.state.attachments.is_empty() {
            self.set_draft(&draft.text);
            self.state.attachments = draft.attachments;
        } else {
            self.state.queued.push_front(draft);
            self.state.queue_paused = true;
            self.state
                .notice("Recovered input is paused in the queue (Ctrl+E).", false);
        }
    }
}
