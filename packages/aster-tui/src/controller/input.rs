// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;

impl Controller {
    pub fn toggle_tool(&mut self, id: &str) {
        for (index, entry) in self.state.entries.iter_mut().enumerate() {
            if let Entry::Tool(t) = entry {
                if t.id == id {
                    t.expanded = !t.expanded;
                    if !t.expanded {
                        self.state.expanded_entries.remove(&index);
                    }
                    self.state.rendered_rows = None;
                    self.state.focus_entry = Some(index);
                    self.state.search_highlight.clear();
                }
            }
        }
    }

    pub fn toggle_entry(&mut self, index: usize) {
        match self.state.entries.get_mut(index) {
            Some(Entry::User(_)) => {}
            Some(Entry::Tool(tool)) => tool.expanded = true,
            _ => return,
        }
        if !self.state.expanded_entries.remove(&index) {
            self.state.expanded_entries.insert(index);
        }
        self.state.rendered_rows = None;
        self.state.focus_entry = Some(index);
        self.state.search_highlight.clear();
    }

    pub fn composer_mouse(&mut self, area: Rect, mouse: MouseEvent) -> bool {
        if self.state.overlay.is_some() {
            self.state.composer.cancel_pointer();
            return false;
        }
        let handled = crate::composer::handle_mouse(
            &mut self.state.editor,
            &mut self.state.composer,
            area,
            mouse,
        );
        if handled && mouse.kind == MouseEventKind::Down(MouseButton::Left) {
            self.state.reading_selection.clear();
        }
        handled
    }

    pub fn copy_composer_selection(&self) -> Vec<Action> {
        if self.state.overlay.is_some() {
            return vec![];
        }
        self.selected_text()
            .map(|text| vec![Action::CopySelection { text, cut: false }])
            .unwrap_or_default()
    }

    pub fn reading_mouse(
        &mut self,
        regions: &[crate::text_selection::Region],
        mouse: MouseEvent,
    ) -> crate::text_selection::Outcome {
        let scope = self.state.text_scope();
        let outcome = self.state.reading_selection.mouse(&scope, regions, mouse);
        if let Some((target, top, max)) = outcome.scroll {
            match target {
                crate::text_selection::ScrollTarget::Transcript => {
                    self.state.scroll = max.saturating_sub(top)
                }
                crate::text_selection::ScrollTarget::Detail => {
                    self.state.detail_scroll = top.min(u16::MAX as usize) as u16
                }
            }
        }
        if outcome.handled {
            self.state.exit_confirmation = None;
            self.state.escape_confirmation = None;
            if mouse.kind == MouseEventKind::Down(MouseButton::Left) {
                if let Some(view) = self.state.context_view.as_mut() {
                    view.clear_selection();
                }
            }
        }
        outcome
    }

    /// Selecting in the read-only context reader copies on release without editing the draft.
    pub fn context_mouse(&mut self, area: Option<Rect>, mouse: MouseEvent) -> Option<Vec<Action>> {
        let view = self.state.context_view.as_mut()?;
        let Some(area) = area.filter(|_| self.state.overlay == Some(Overlay::Context)) else {
            view.cancel_pointer();
            return None;
        };
        if !view.mouse(area, mouse) {
            return None;
        }
        if mouse.kind == MouseEventKind::Down(MouseButton::Left) {
            self.state.reading_selection.clear();
        }
        self.state.exit_confirmation = None;
        self.state.escape_confirmation = None;
        Some(if mouse.kind == MouseEventKind::Up(MouseButton::Left) {
            view.selected_text()
                .map(|text| vec![Action::CopySelection { text, cut: false }])
                .unwrap_or_default()
        } else {
            vec![]
        })
    }

    pub(super) fn selected_text(&self) -> Option<String> {
        let (start, end) = self.state.editor.selection_range()?;
        if start == end {
            return None;
        }
        Some(
            self.state.editor.lines()[start.0..=end.0]
                .iter()
                .enumerate()
                .map(|(offset, line)| {
                    let row = start.0 + offset;
                    let from = if row == start.0 { start.1 } else { 0 };
                    let to = if row == end.0 {
                        end.1
                    } else {
                        line.chars().count()
                    };
                    line.chars().skip(from).take(to - from).collect::<String>()
                })
                .collect::<Vec<_>>()
                .join("\n"),
        )
    }

    /// Called only after clipboard writing succeeds and its input snapshot still matches.
    pub fn cut_selection(&mut self) -> bool {
        if self.state.overlay.is_some() || self.selected_text().is_none() {
            return false;
        }
        self.state.editor.delete_char();
        self.state.draft_changed();
        self.clear_draft_notice();
        self.history_index = None;
        self.history_draft = None;
        self.state.slash_selected = 0;
        self.state.slash_dismissed = false;
        true
    }

    pub fn paste(&mut self, text: String) {
        self.state.reading_selection.clear();
        self.state.composer.cancel_pointer();
        self.state.exit_confirmation = None;
        self.state.escape_confirmation = None;
        if self.state.overlay == Some(Overlay::Shortcuts) {
            self.state.overlay = None;
        }
        let text = clean(&text.replace("\r\n", "\n").replace('\r', "\n"));
        if let Some(overlay) = self.state.overlay {
            if self.state.overlay_searchable() {
                self.state.query.push_str(&text.replace('\n', " "));
                self.state.selected = 0;
                if overlay == Overlay::Tree {
                    self.tree_query_changed();
                }
            }
        } else {
            self.state.composer.reset_navigation();
            let before = self.state.editor.lines().to_vec();
            self.state.editor.insert_str(text);
            if self.state.editor.lines() != before {
                self.state.draft_changed();
                self.clear_draft_notice();
                self.history_index = None;
                self.history_draft = None;
                self.state.slash_selected = 0;
                self.state.slash_dismissed = false;
            }
        }
    }

    pub fn key(&mut self, key: KeyEvent) -> Vec<Action> {
        if key.kind == KeyEventKind::Release {
            return vec![];
        }
        if key.code == KeyCode::Esc && key.kind == KeyEventKind::Repeat {
            return vec![];
        }
        self.state.composer.cancel_pointer();
        if let Some(view) = self.state.context_view.as_mut() {
            view.cancel_pointer();
        }
        self.state.reading_selection.cancel_pointer();
        if key.code != KeyCode::Esc || key.modifiers != KeyModifiers::NONE {
            self.state.escape_confirmation = None;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        if ctrl && !alt && matches!(key.code, KeyCode::Char('c' | 'C' | 'x' | 'X')) {
            if let Some(text) = self
                .state
                .reading_selection
                .selected_text(&self.state.text_scope())
            {
                self.state.exit_confirmation = None;
                return if key.kind == KeyEventKind::Repeat
                    || matches!(key.code, KeyCode::Char('x' | 'X'))
                {
                    vec![]
                } else {
                    vec![Action::CopySelection { text, cut: false }]
                };
            }
        }
        if ctrl
            && !alt
            && self.state.overlay == Some(Overlay::Context)
            && matches!(key.code, KeyCode::Char('c' | 'C'))
        {
            if let Some(text) = self
                .state
                .context_view
                .as_ref()
                .and_then(|view| view.selected_text())
            {
                self.state.exit_confirmation = None;
                return if key.kind == KeyEventKind::Repeat {
                    vec![]
                } else {
                    vec![Action::CopySelection { text, cut: false }]
                };
            }
        }
        if ctrl
            && !alt
            && self.state.overlay.is_none()
            && matches!(key.code, KeyCode::Char('c' | 'C' | 'x' | 'X'))
        {
            if let Some(text) = self.selected_text() {
                self.state.exit_confirmation = None;
                return if key.kind == KeyEventKind::Repeat {
                    vec![]
                } else {
                    vec![Action::CopySelection {
                        text,
                        cut: matches!(key.code, KeyCode::Char('x' | 'X')),
                    }]
                };
            }
        }
        if ctrl && !alt && matches!(key.code, KeyCode::Char('c' | 'C')) {
            if key.kind == KeyEventKind::Repeat {
                return vec![];
            }
            let now = Instant::now();
            if self.state.exit_confirmation.is_some_and(|time| now < time) {
                return self.quit();
            }
            self.state.exit_confirmation = Some(now + EXIT_CONFIRMATION_TIMEOUT);
            return vec![];
        }
        self.state.exit_confirmation = None;
        if !matches!(key.code, KeyCode::Up | KeyCode::Down) || ctrl || alt {
            self.state.composer.reset_navigation();
        }
        if ctrl && key.code == KeyCode::Char('q') {
            return self.quit();
        }
        if !alt
            && ((ctrl && matches!(key.code, KeyCode::Char('v' | 'V')))
                || (key.code == KeyCode::Insert && key.modifiers == KeyModifiers::SHIFT))
        {
            return vec![Action::PasteClipboard];
        }
        if let Some(overlay) = self.state.overlay {
            self.state.escape_confirmation = None;
            return self.overlay_key(overlay, key);
        }
        if (key.code == KeyCode::BackTab
            && (key.modifiers == KeyModifiers::NONE || key.modifiers == KeyModifiers::SHIFT))
            || (key.code == KeyCode::Tab && key.modifiers == KeyModifiers::SHIFT)
        {
            if key.kind != KeyEventKind::Press {
                return vec![];
            }
            let next = match self.state.permission_mode() {
                "manual" => "accept_edits",
                "accept_edits" => "plan",
                "plan" => "auto",
                _ => "manual",
            };
            return self.configure(json!({"permissionMode": next}));
        }
        if key.code == KeyCode::Backspace
            && (key.modifiers == KeyModifiers::ALT
                || (key.modifiers == KeyModifiers::NONE
                    && self.state.editor.lines() == [""]
                    && !self.state.attachments.is_empty()))
        {
            if key.kind != KeyEventKind::Repeat {
                if let Some(index) = self.state.attachments.len().checked_sub(1) {
                    self.remove_attachment(index);
                }
            }
            return vec![];
        }
        let choices = self.state.slash_choices();
        if !choices.is_empty() && key.modifiers == KeyModifiers::NONE {
            self.state.slash_selected = self.state.slash_selected.min(choices.len() - 1);
            match key.code {
                KeyCode::Up => {
                    self.state.slash_selected = self.state.slash_selected.saturating_sub(1);
                    return vec![];
                }
                KeyCode::Down => {
                    self.state.slash_selected =
                        (self.state.slash_selected + 1).min(choices.len() - 1);
                    return vec![];
                }
                KeyCode::Tab => {
                    self.complete_slash(self.state.slash_selected);
                    return vec![];
                }
                KeyCode::Enter => return self.choose_slash(self.state.slash_selected),
                KeyCode::Esc => {
                    self.state.escape_confirmation = None;
                    self.state.slash_dismissed = true;
                    return vec![];
                }
                _ => {}
            }
        }
        if key.modifiers == KeyModifiers::NONE && matches!(key.code, KeyCode::Up | KeyCode::Down) {
            let previous = key.code == KeyCode::Up;
            if (previous || self.history_index.is_some())
                && crate::composer::at_vertical_edge(
                    &self.state.editor,
                    &self.state.composer,
                    previous,
                )
            {
                self.history_move(previous);
                return vec![];
            }
        }
        let before = self.state.editor.lines().to_vec();
        match key.code {
            KeyCode::Char('?') if !ctrl && !alt && self.state.editor.lines() == [""] => {
                self.state.open(Overlay::Shortcuts);
            }
            KeyCode::Char('@')
                if !ctrl && !alt && {
                    let tui_textarea::DataCursor(row, column) = self.state.editor.cursor();
                    column == 0
                        || self.state.editor.lines()[row]
                            .chars()
                            .nth(column - 1)
                            .is_some_and(char::is_whitespace)
                } =>
            {
                return self.open_files()
            }
            KeyCode::Char('a' | 'A') if alt && !ctrl => return self.open_files(),
            KeyCode::Char('t' | 'T') if alt && !ctrl => return self.open_tasks(),
            KeyCode::Char('p' | 'P') if alt && !ctrl => {
                return if key.kind == KeyEventKind::Repeat {
                    vec![]
                } else {
                    self.input("/model".into())
                };
            }
            KeyCode::Char('k') if ctrl => self.state.open(Overlay::Commands),
            KeyCode::Char('x') if ctrl => self.state.open(Overlay::Help),
            KeyCode::Char('e') if ctrl => self.state.open(Overlay::Queue),
            KeyCode::Char('f') if ctrl => self.state.open(Overlay::Search),
            KeyCode::Char('s') if ctrl => return self.continue_queue(),
            KeyCode::Char('s' | 'S') if alt => {
                let text = self.state.editor.lines().join("\n");
                return self.steer(text.clone(), text);
            }
            KeyCode::Char('r') if ctrl => {
                self.state.open(Overlay::Sessions);
                if !self.state.busy() {
                    return self.list(ListPurpose::Browse);
                }
            }
            KeyCode::Char('t') if ctrl => self.state.open(Overlay::Tools),
            KeyCode::Char('g') if ctrl => return self.open_changes(),
            KeyCode::Char('b') if alt => {
                self.state.show_sidebar = !self.state.show_sidebar;
                if self.state.show_sidebar
                    && self.session_listing == Some(SessionListing::RecentFailed)
                {
                    self.session_listing = None;
                }
            }
            KeyCode::Char('o') if ctrl => {
                let expand = self.state.expanded_entries.is_empty()
                    && !self
                        .state
                        .entries
                        .iter()
                        .any(|e| matches!(e, Entry::Tool(t) if t.expanded));
                self.state.expanded_entries.clear();
                for (index, entry) in self.state.entries.iter_mut().enumerate() {
                    if let Entry::Tool(t) = entry {
                        t.expanded = expand;
                    }
                    if expand && matches!(entry, Entry::User(_) | Entry::Tool(_)) {
                        self.state.expanded_entries.insert(index);
                    }
                }
                self.state.rendered_rows = None;
            }
            KeyCode::Char('p') if ctrl => {
                self.history_move(true);
                return vec![];
            }
            KeyCode::Char('n') if ctrl => {
                self.history_move(false);
                return vec![];
            }
            KeyCode::Char('z') if ctrl && !alt => {
                if self.state.can_undo_attachment() {
                    if key.kind != KeyEventKind::Repeat {
                        self.undo_attachment();
                    }
                } else {
                    self.state.editor.undo();
                }
            }
            KeyCode::F(1) => self.state.open(Overlay::Help),
            KeyCode::PageUp => self.state.scroll = self.state.scroll.saturating_add(10),
            KeyCode::PageDown => self.state.scroll = self.state.scroll.saturating_sub(10),
            KeyCode::End if ctrl => {
                self.state.reading_selection.clear();
                self.state.scroll = 0;
                self.state.search_highlight.clear();
                self.state.focus_entry = None;
            }
            KeyCode::Esc if key.modifiers == KeyModifiers::NONE => return self.escape(),
            KeyCode::Esc => {}
            KeyCode::Char('j') if ctrl && !alt => {
                self.state.editor.insert_newline();
            }
            KeyCode::Tab
                if !ctrl && !alt && self.state.busy() && self.state.active_turn_id.is_some() =>
            {
                return self.send_editor(self.state.editor.lines().join("\n"));
            }
            KeyCode::Enter if alt || key.modifiers.contains(KeyModifiers::SHIFT) => {
                self.state.editor.insert_newline();
            }
            KeyCode::Enter => {
                let text = self.state.editor.lines().join("\n");
                if self.state.steering_supported
                    && self.state.phase == Phase::Busy
                    && self.state.active_turn_id.is_some()
                    && self.state.attachments.is_empty()
                    && !text.trim_start().starts_with('/')
                {
                    return self.steer(text.clone(), text);
                }
                return self.send_editor(text);
            }
            _ => {
                if !crate::composer::handle_key(
                    &mut self.state.editor,
                    &mut self.state.composer,
                    key,
                ) {
                    self.state.editor.input(key);
                }
            }
        }
        if self.state.editor.lines() != before {
            self.state.draft_changed();
            self.clear_draft_notice();
            self.history_index = None;
            self.history_draft = None;
            self.state.slash_selected = 0;
            self.state.slash_dismissed = false;
        }
        vec![]
    }

    pub(super) fn escape(&mut self) -> Vec<Action> {
        if self.state.busy() {
            self.state.escape_confirmation = None;
            return self.cancel();
        }
        if !self.state.search_highlight.is_empty() {
            self.state.escape_confirmation = None;
            self.state.search_highlight.clear();
            return vec![];
        }
        let now = Instant::now();
        if self
            .state
            .escape_confirmation
            .take()
            .is_none_or(|until| now >= until)
        {
            self.state.escape_confirmation = Some(now + DOUBLE_ESCAPE_TIMEOUT);
            return vec![];
        }
        if self.state.editor.lines().join("\n").is_empty() {
            return self.open_rewind();
        }
        // One editor transaction keeps the complete draft in the existing
        // undo history, including leading/trailing whitespace and line breaks.
        self.state.editor.select_all();
        self.state.editor.delete_char();
        self.state.draft_changed();
        self.history_index = None;
        self.history_draft = None;
        self.state.composer.reset_navigation();
        self.state.slash_selected = 0;
        self.state.slash_dismissed = false;
        self.state.status = DRAFT_CLEARED_STATUS.into();
        vec![]
    }

    pub(super) fn clear_draft_notice(&mut self) {
        if self.state.status == DRAFT_CLEARED_STATUS {
            self.state.status = "Ready".into();
        }
    }

    pub(super) fn complete_slash(&mut self, index: usize) {
        let Some(completion) = self.state.draft_completion() else {
            return;
        };
        let Some(choice) = completion.choices.get(index) else {
            return;
        };
        let mut replacement = choice.value.clone();
        if completion.row + 1 == self.state.editor.lines().len()
            && completion.end == self.state.editor.lines()[completion.row].chars().count()
        {
            replacement.push(' ');
        }
        self.state.editor.cancel_selection();
        for _ in self.state.editor.cursor().1..completion.end {
            self.state.editor.move_cursor(CursorMove::Forward);
        }
        self.state.editor.start_selection();
        for _ in completion.start..completion.end {
            self.state.editor.move_cursor(CursorMove::Back);
        }
        self.paste(replacement);
        self.state.slash_dismissed = true;
    }

    /// A skill selection edits the current token without submitting the draft.
    pub fn choose_slash(&mut self, index: usize) -> Vec<Action> {
        let Some(completion) = self.state.draft_completion() else {
            return vec![];
        };
        let Some(choice) = completion.choices.get(index) else {
            return vec![];
        };
        self.state.slash_selected = index;
        if self.state.slash_choice_fills_draft(choice) {
            self.complete_slash(index);
            return vec![];
        }
        let mut lines = self.state.editor.lines().to_vec();
        let characters: Vec<_> = lines[completion.row].chars().collect();
        lines[completion.row] = format!(
            "{}{}{}",
            characters[..completion.start].iter().collect::<String>(),
            choice.value,
            characters[completion.end..].iter().collect::<String>(),
        );
        self.send_editor(lines.join("\n"))
    }

    pub(super) fn send_editor(&mut self, text: String) -> Vec<Action> {
        let command = text.split_whitespace().next().unwrap_or("");
        if command.starts_with('/') && !self.state.is_known_command(command) {
            self.state.notice(
                if self.state.commands_received {
                    format!("Unknown command: {command}. Use /help or Ctrl+K.")
                } else {
                    "The command catalog is not available yet. Wait a moment and try again. Your draft is kept.".into()
                },
                self.state.commands_received,
            );
            return vec![];
        }
        let needs_prompt = !command.starts_with('/') || self.state.is_skill_command(command);
        if self.state.model.is_empty() && needs_prompt {
            self.state.notice(
                "Choose a configured model with /model before sending. Your draft is kept.",
                false,
            );
            return vec![];
        }
        if self.state.attachment_loading && needs_prompt {
            self.state.notice(
                "Reading the selected attachment. Your draft is kept until it is ready.",
                false,
            );
            return vec![];
        }
        if command == "/steer" {
            let payload = text
                .trim_start()
                .strip_prefix("/steer")
                .unwrap_or("")
                .trim_start_matches(char::is_whitespace);
            if payload.trim().is_empty() {
                self.set_draft("/steer ");
                return vec![];
            }
            return self.steer(payload.to_owned(), text);
        }
        if self
            .pending
            .values()
            .any(|pending| matches!(pending, Pending::Steer { draft, .. } if draft == &text))
        {
            self.state.notice("This draft is being sent as a correction. Wait for its acknowledgement or edit a new message.", false);
            return vec![];
        }
        if self.state.busy()
            && (!needs_prompt || !self.can_enqueue())
            && !matches!(
                command,
                "/exit"
                    | "/quit"
                    | "/help"
                    | "/"
                    | "/tools"
                    | "/changes"
                    | "/queue"
                    | "/search"
                    | "/logs"
                    | "/context"
                    | "/hud"
                    | "/cancel"
                    | "/status"
                    | "/attach"
                    | "/attachments"
                    | "/reconnect"
                    | "/retry"
                    | "/model"
                    | "/effort"
                    | "/reasoning"
                    | "/mode"
                    | "/permissions"
                    | "/sandbox"
                    | "/tasks"
                    | "/skills"
                    | "/mcp"
                    | "/stop"
            )
        {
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
        self.state.draft_changed();
        self.state.editor = TextArea::default();
        self.history_index = None;
        self.history_draft = None;
        self.state.slash_selected = 0;
        self.state.slash_dismissed = false;
        self.input(text)
    }

    pub(super) fn history_move(&mut self, previous: bool) {
        if self.history.is_empty() {
            return;
        }
        let index = match (previous, self.history_index) {
            (true, None) => {
                self.history_draft = Some(self.state.editor.clone());
                // Automatic queue submissions may append while the user is
                // browsing. Keep the return-to-draft boundary stable.
                self.history_end = self.history.len();
                self.history.len() - 1
            }
            (true, Some(i)) => i.saturating_sub(1),
            (false, Some(i)) if i + 1 < self.history_end => i + 1,
            (false, Some(_)) => {
                if let Some(draft) = self.history_draft.take() {
                    self.state.draft_changed();
                    self.state.editor = draft;
                }
                self.state.composer.reset_navigation();
                self.state.slash_selected = 0;
                self.state.slash_dismissed = false;
                self.history_index = None;
                return;
            }
            (false, None) => return,
        };
        self.history_index = Some(index);
        self.set_draft(&self.history[index].clone());
        // Recalling a slash command must not steal Up/Down for suggestions.
        self.state.slash_dismissed = true;
    }

    pub(super) fn record_history(&mut self, text: &str) {
        if let Some(store) = &self.history_store {
            if let Err(error) = store.append(text) {
                self.state
                    .notice(format!("Could not save input history: {error}"), true);
            }
        }
        self.history.push(text.to_owned());
    }

    pub(super) fn set_draft(&mut self, text: &str) {
        self.state.draft_changed();
        self.clear_draft_notice();
        self.state.escape_confirmation = None;
        self.state.composer.reset_navigation();
        let text = clean(text);
        self.state.editor = TextArea::from(text.split('\n').map(String::from).collect::<Vec<_>>());
        self.state.editor.move_cursor(CursorMove::Bottom);
        self.state.editor.move_cursor(CursorMove::End);
        self.state.slash_selected = 0;
        self.state.slash_dismissed = false;
    }

    pub(super) fn insert_command(&mut self, command: &str) {
        if !self.state.editor.lines().join("\n").is_empty() {
            self.state.status =
                "Keep or clear your current draft before inserting a command.".into();
            self.state.notice(self.state.status.clone(), false);
            return;
        }
        self.state.overlay = None;
        self.set_draft(&format!("{command} "));
    }

    pub(super) fn overlay_key(&mut self, overlay: Overlay, key: KeyEvent) -> Vec<Action> {
        if overlay == Overlay::Shortcuts {
            self.state.overlay = None;
            return if matches!(key.code, KeyCode::Esc | KeyCode::Char('?')) {
                vec![]
            } else {
                self.key(key)
            };
        }
        if overlay == Overlay::Mcp && key.modifiers == KeyModifiers::CONTROL {
            if key.code == KeyCode::Char('r') {
                return if key.kind == KeyEventKind::Repeat {
                    vec![]
                } else {
                    self.request_mcp(None)
                };
            }
            if key.code == KeyCode::Char('k') {
                if key.kind == KeyEventKind::Press {
                    if let Some(choice) = self.state.choices().get(self.state.selected) {
                        return self.request_mcp(Some(choice.value.clone()));
                    }
                }
                return vec![];
            }
        }
        if overlay == Overlay::Skills {
            if key.code == KeyCode::Char('r') && key.modifiers == KeyModifiers::CONTROL {
                if key.kind == KeyEventKind::Repeat {
                    return vec![];
                }
                let name = self
                    .state
                    .skills
                    .detail
                    .as_ref()
                    .and_then(|skill| skill["name"].as_str())
                    .map(str::to_owned);
                return self.request_skills(name);
            }
            if self.state.skills.detail.is_some() {
                match key.code {
                    KeyCode::Esc | KeyCode::Left => {
                        self.state.skills.generation = self.state.skills.generation.wrapping_add(1);
                        self.state.skills.detail = None;
                        self.state.skills.loading = false;
                        self.state.skills.error = None;
                        self.state.detail_scroll = 0;
                    }
                    KeyCode::Up => {
                        self.state.detail_scroll = self.state.detail_scroll.saturating_sub(1)
                    }
                    KeyCode::Down => {
                        self.state.detail_scroll = self.state.detail_scroll.saturating_add(1)
                    }
                    KeyCode::PageUp => {
                        self.state.detail_scroll = self.state.detail_scroll.saturating_sub(10)
                    }
                    KeyCode::PageDown => {
                        self.state.detail_scroll = self.state.detail_scroll.saturating_add(10)
                    }
                    KeyCode::Home => self.state.detail_scroll = 0,
                    KeyCode::End => self.state.detail_scroll = u16::MAX,
                    _ => {}
                }
                return vec![];
            }
            if key.code == KeyCode::Enter && key.kind == KeyEventKind::Press {
                if let Some(choice) = self.state.choices().get(self.state.selected) {
                    return self.request_skills(Some(choice.value.clone()));
                }
                return vec![];
            }
        }
        if overlay == Overlay::Context {
            return self.context_key(key);
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if overlay == Overlay::Attachments
            && key.code == KeyCode::Char('z')
            && key.modifiers == KeyModifiers::CONTROL
        {
            if key.kind != KeyEventKind::Repeat {
                self.undo_attachment();
            }
            return vec![];
        }
        if overlay == Overlay::Approval {
            return self.approval_key(key);
        }
        if matches!(
            overlay,
            Overlay::Models
                | Overlay::Reasoning
                | Overlay::Modes
                | Overlay::Permissions
                | Overlay::Sandbox
        ) && self.state.query.is_empty()
            && key.modifiers == KeyModifiers::NONE
        {
            if let KeyCode::Char(digit @ '1'..='9') = key.code {
                if key.kind != KeyEventKind::Press {
                    return vec![];
                }
                let index = digit as usize - '1' as usize;
                if index < self.state.choices().len() {
                    self.state.selected = index;
                    return self
                        .overlay_key(overlay, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
                }
            }
        }
        if matches!(overlay, Overlay::Models | Overlay::Reasoning)
            && key.modifiers == KeyModifiers::NONE
        {
            match key.code {
                KeyCode::Enter if key.kind == KeyEventKind::Repeat => return vec![],
                KeyCode::Left | KeyCode::Right => {
                    let increase = key.code == KeyCode::Right;
                    if overlay == Overlay::Models {
                        self.state.adjust_model_effort(increase);
                    } else {
                        self.state.selected = if increase {
                            (self.state.selected + 1)
                                .min(self.state.choices().len().saturating_sub(1))
                        } else {
                            self.state.selected.saturating_sub(1)
                        };
                    }
                    return vec![];
                }
                KeyCode::Char(_) | KeyCode::Backspace if overlay == Overlay::Reasoning => {
                    return vec![];
                }
                _ => {}
            }
        }
        let query_before = self.state.query.clone();
        match key.code {
            KeyCode::Char('u') if ctrl && overlay == Overlay::Changes => {
                return self.open_rollback()
            }
            KeyCode::Char('x') if ctrl && overlay == Overlay::Tasks => {
                if let Some(choice) = self.state.choices().get(self.state.selected) {
                    if let Some(id) = choice.value.strip_prefix("job:").map(str::to_owned) {
                        return self.stop_task(&id);
                    }
                }
            }
            KeyCode::Char('r') if ctrl && overlay == Overlay::Tasks => {
                return self.runtime_request(
                    "_aster/session/tasks",
                    json!({}),
                    RuntimeRequest::Tasks,
                );
            }
            KeyCode::Tab if overlay == Overlay::Changes => {
                self.state.conversation_changes = !self.state.conversation_changes;
                self.state.query.clear();
                self.state.selected = 0;
                self.state.detail_scroll = 0;
                if !self.state.conversation_changes {
                    return self.refresh_changes();
                }
            }
            KeyCode::Char('r') if ctrl && overlay == Overlay::Changes => {
                if !self.state.conversation_changes {
                    return self.refresh_changes();
                }
            }
            KeyCode::Esc => {
                self.state.overlay = None;
                if overlay == Overlay::Models {
                    self.state.model_effort_drafts.clear();
                }
            }
            KeyCode::Char('s') if ctrl => return self.continue_queue(),
            KeyCode::Delete if overlay == Overlay::Queue => {
                if let Some(index) = self
                    .state
                    .choices()
                    .get(self.state.selected)
                    .and_then(|choice| choice.value.parse::<usize>().ok())
                {
                    self.state.queued.remove(index);
                    self.state.selected = self
                        .state
                        .selected
                        .min(self.state.choices().len().saturating_sub(1));
                    if self.state.queued.is_empty() && !self.state.busy() {
                        self.state.queue_paused = false;
                    }
                }
            }
            KeyCode::Delete if overlay == Overlay::Attachments => {
                if let Some(index) = self
                    .state
                    .choices()
                    .get(self.state.selected)
                    .and_then(|choice| choice.value.parse::<usize>().ok())
                {
                    self.remove_attachment(index);
                }
            }
            KeyCode::PageUp => {
                self.state.detail_scroll = self.state.detail_scroll.saturating_sub(10)
            }
            KeyCode::PageDown => {
                self.state.detail_scroll = self.state.detail_scroll.saturating_add(10)
            }
            KeyCode::Up => {
                self.state.selected = self.state.selected.saturating_sub(1);
                self.state.detail_scroll = 0;
            }
            KeyCode::Down => {
                self.state.selected =
                    (self.state.selected + 1).min(self.state.choices().len().saturating_sub(1));
                self.state.detail_scroll = 0;
            }
            KeyCode::Enter if overlay == Overlay::Attachments => {
                if key.kind != KeyEventKind::Repeat {
                    return self.open_original_image();
                }
            }
            KeyCode::Enter => {
                if let Some(choice) = self.state.choices().get(self.state.selected).cloned() {
                    match overlay {
                        Overlay::Hud => {
                            if choice.value == "info" {
                                self.state.open(Overlay::HudInfo);
                            } else if let Err(error) = self.state.hud.configure(&choice.value) {
                                self.state.notice(format!("HUD: {error:#}"), true);
                                self.state.hud.problem = Some(format!("{error:#}"));
                            }
                        }
                        Overlay::Rollback => return self.prepare_rollback(&choice.value),
                        Overlay::RollbackConfirm | Overlay::UndoConfirm => {
                            if choice.value == "apply" {
                                return self.confirm_rollback(overlay == Overlay::UndoConfirm);
                            }
                            self.state.overlay = None;
                            self.state.rollback.plan = None;
                        }
                        Overlay::Commands => {
                            if choice.value == "/resume" {
                                self.state.open(Overlay::Sessions);
                                if !self.state.busy() {
                                    return self.list(ListPurpose::Browse);
                                }
                            } else if choice.value.starts_with('/')
                                && !default_commands().iter().any(|c| c.name == choice.value)
                            {
                                self.insert_command(&choice.value);
                            } else {
                                self.state.overlay = None;
                                return self.input(choice.value);
                            }
                        }
                        Overlay::Sessions => return self.resume(choice.value),
                        Overlay::Drafts => {
                            if let Ok(index) = choice.value.parse::<usize>() {
                                return self.restore_saved_draft(index);
                            }
                        }
                        Overlay::Files => return self.attach_file(choice.value),
                        Overlay::Models if self.state.model.is_empty() => {
                            return self.model_selection_request(
                                ModelSelectionRequest::Select,
                                json!({"model":choice.value}),
                            );
                        }
                        Overlay::Models => {
                            let mut params = json!({"model":choice.value});
                            if let Some(level) =
                                self.state.model_effort_drafts.get(&choice.value).cloned()
                            {
                                let (levels, _) = self.state.model_effort_choices(&choice.value);
                                if !levels
                                    .iter()
                                    .any(|choice| choice.value == level.as_deref().unwrap_or(""))
                                {
                                    self.state.model_effort_drafts.remove(&choice.value);
                                    self.state.notice("Available effort levels changed. Choose the effort again before confirming.", false);
                                    return vec![];
                                }
                                params["reasoningLevel"] = json!(level);
                            }
                            return self.configure(params);
                        }
                        Overlay::Reasoning => {
                            let level = (!choice.value.is_empty()).then_some(choice.value);
                            return self.configure(json!({"reasoningLevel":level}));
                        }
                        Overlay::Modes => return self.configure(json!({"mode":choice.value})),
                        Overlay::Permissions => {
                            return self.configure(json!({"permissionMode":choice.value}))
                        }
                        Overlay::Sandbox => {
                            return self.configure(json!({"executionBackend":choice.value}))
                        }
                        Overlay::Rewind => {
                            if let Ok(index) = choice.value.parse::<usize>() {
                                return self.rewind(index);
                            }
                        }
                        Overlay::Tree => return self.navigate_tree(choice.value),
                        Overlay::Tools => self.toggle_tool(&choice.value),
                        Overlay::Queue => {
                            if !self.state.editor.lines().join("\n").is_empty()
                                || !self.state.attachments.is_empty()
                            {
                                self.state.status = "Keep or clear your current draft before editing a queued message.".into();
                                self.state.notice(self.state.status.clone(), false);
                            } else if let Ok(index) = choice.value.parse::<usize>() {
                                if let Some(draft) = self.state.queued.remove(index) {
                                    self.state.queue_paused = true;
                                    self.set_draft(&draft.text);
                                    self.state.attachments = draft.attachments;
                                    self.state.overlay = None;
                                }
                            }
                        }
                        Overlay::Search => {
                            if let Ok(index) = choice.value.parse::<usize>() {
                                if index < self.state.entries.len() {
                                    if matches!(
                                        self.state.entries[index],
                                        Entry::User(_) | Entry::Tool(_)
                                    ) {
                                        self.state.expanded_entries.insert(index);
                                    }
                                    self.state.focus_entry = Some(index);
                                    self.state.search_highlight =
                                        self.state.query.trim().to_owned();
                                    if let Entry::Tool(tool) = &mut self.state.entries[index] {
                                        tool.expanded = true;
                                    }
                                    self.state.overlay = None;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            KeyCode::Backspace => {
                self.state.query.pop();
                self.state.selected = 0;
            }
            KeyCode::Char(' ') if overlay == Overlay::Commands && !ctrl => {
                // Slash commands with arguments remain directly typeable, e.g.
                // /resume <id>, without sending the draft or losing its cursor.
                let prefix = self.state.query.trim_start_matches('/');
                if let Some(command) = self
                    .state
                    .commands
                    .iter()
                    .find(|c| c.name.trim_start_matches('/') == prefix)
                    .cloned()
                {
                    self.insert_command(&command.name);
                } else {
                    self.state.query.push(' ');
                    self.state.selected = 0;
                }
            }
            KeyCode::Char(c)
                if !ctrl
                    && !key.modifiers.contains(KeyModifiers::ALT)
                    && self.state.overlay_searchable() =>
            {
                self.state.query.push(c);
                self.state.selected = 0;
                self.state.detail_scroll = 0;
            }
            _ => {}
        }
        if overlay == Overlay::Files && query_before != self.state.query {
            return self.search_files();
        }
        if overlay == Overlay::Tree && query_before != self.state.query {
            self.tree_query_changed();
        }
        vec![]
    }
}
