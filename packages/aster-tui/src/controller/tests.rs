// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;
fn ready() -> Controller {
    let mut c = Controller::new(
        State::new("C:/work".into(), "test".into(), false),
        None,
        false,
    );
    c.ready("Ready");
    c.state.commands_received = true;
    c
}
fn reply(c: &mut Controller, pending: Pending, result: Value) -> Vec<Action> {
    c.registered(1, pending);
    c.message(json!({"id":1,"result":result}))
}
fn update(c: &mut Controller, update: Value) {
    c.message(json!({"method":"session/update","params":{"sessionId":"s","update":update}}));
}

fn initialize_reply(c: &mut Controller) -> Vec<Action> {
    reply(
        c,
        Pending::Initialize,
        json!({"protocolVersion":1,
        "agentCapabilities":{"loadSession":true,"sessionCapabilities":{"list":{},"close":{}}}}),
    )
}

#[test]
fn initial_model_picker_does_not_inherit_the_initialize_timeout() {
    let mut c = Controller::new(State::new("C:/work".into(), "".into(), false), None, false);
    c.paste("kept draft".into());
    // A completed initialize request must not time out a later human choice.
    c.deadline = Some(Instant::now() - Duration::from_millis(1));
    let actions = reply(
        &mut c,
        Pending::Initialize,
        json!({
            "protocolVersion":1,
            "agentCapabilities":{
                "loadSession":true,
                "sessionCapabilities":{"list":{},"close":{}}
            },
            "_meta":{"aster":{"modelSelection":true}}
        }),
    );
    assert!(c.tick().is_empty());
    assert_eq!(c.state.phase, Phase::Ready);
    assert_eq!(c.state.overlay, Some(Overlay::Models));
    let Action::Request { pending, .. } = actions.into_iter().next().unwrap() else {
        panic!("expected configured model listing");
    };
    reply(&mut c, pending, json!({"models":[{"id":"official"}]}));
    assert!(c.deadline.is_none());
    assert!(c.tick().is_empty());
    assert!(c.fatal_error.is_none());
    assert_eq!(c.state.editor.lines(), &["kept draft"]);

    let actions = c.input("/model official".into());
    let Action::Request { pending, .. } = actions.into_iter().next().unwrap() else {
        panic!("expected configured model selection");
    };
    let actions = reply(&mut c, pending, json!({"model":"official"}));
    assert!(matches!(
        actions.as_slice(),
        [Action::Request {
            method: "session/new",
            ..
        }]
    ));
    assert!(c.deadline.is_some(), "session startup still has a timeout");
}

fn running_with_steering() -> Controller {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.state.steering_supported = true;
    let action = c.input("initial task".into()).pop().unwrap();
    let Action::Request { pending, .. } = action else {
        panic!("prompt request")
    };
    c.registered(90, pending);
    c
}

#[test]
fn sandbox_preparation_has_no_request_deadline_but_cancellation_does() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.state.runtime_supported = true;
    c.state.runtime = json!({"executionBackends":["native", "sandbox"]});
    assert_eq!(c.input("/sandbox on".into()).len(), 1);
    assert!(c.state.can_cancel());
    assert!(c.deadline.is_none());
    assert_eq!(c.cancel().len(), 1);
    assert!(!c.state.can_cancel());
    assert!(c.deadline.is_some());
    c.deadline = Some(Instant::now() - Duration::from_millis(1));
    assert!(c.tick().is_empty());
    assert_eq!(c.state.phase, Phase::Cancelling);
    assert!(c.state.queue_paused);
    assert!(c.fatal_error.is_none());
}

#[test]
fn cancel_availability_follows_the_active_operation_and_lifecycle() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    assert!(!c.state.can_cancel());
    c.input("work".into());
    assert!(c.state.can_cancel());
    c.cancel();
    assert!(!c.state.can_cancel());
    reply(&mut c, Pending::Prompt, json!({"stopReason":"cancelled"}));
    assert!(!c.state.can_cancel());

    c.input("more work".into());
    assert!(c.state.can_cancel());
    c.failure("backend disconnected");
    assert!(!c.state.can_cancel());
    c.reconnect();
    assert!(!c.state.can_cancel());
    c.reconnected();
    assert!(!c.state.can_cancel());

    c.ready("Ready");
    c.state.runtime_supported = true;
    c.state.runtime = json!({"executionBackends":["native", "sandbox"]});
    c.input("/sandbox on".into());
    assert!(c.state.can_cancel());
    c.apply_runtime_response(
        RuntimeRequest::Configure,
        &json!({"result":{"executionBackend":"sandbox"}}),
    );
    assert!(!c.state.can_cancel());
    c.configure(json!({"model":"test"}));
    assert!(!c.state.can_cancel());
    c.apply_runtime_response(RuntimeRequest::Configure, &json!({"result":{}}));
    c.resume("another-session".into());
    assert!(!c.state.can_cancel());
    c.ready("Ready");
    c.close_for_exit();
    assert!(!c.state.can_cancel());
}

#[test]
fn waiting_input_only_advertises_escape_for_a_cancellable_operation() {
    for operation in ["configure", "load", "sandbox", "close"] {
        for editor in [false, true] {
            let mut c = ready();
            c.state.session_id = Some("s".into());
            if operation == "close" {
                c.close_for_exit();
            } else {
                c.begin(operation, "Waiting");
            }
            c.paste("keep this draft".into());
            let actions = if editor {
                c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            } else {
                c.input("keep this draft".into())
            };
            assert!(actions.is_empty());
            assert_eq!(c.state.editor.lines(), &["keep this draft"]);
            let Entry::Notice { text, .. } = c.state.entries.last().unwrap() else {
                panic!("expected waiting guidance");
            };
            assert!(text.contains("Your draft is kept"));
            assert_eq!(text.contains("Esc stops"), operation == "sandbox");
        }
    }
}

fn preview_permission(id: &str, preview: Value) -> Value {
    json!({
        "id": id,
        "params": {
            "sessionId": "s",
            "toolCall": {
                "title": "Run shell command?",
                "rawInput": {"code": "result = await self.shell.run('Get-Location')\nprint(result)"},
                "_meta": {"aster": {"approvalPreview": preview}}
            },
            "options": [
                {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                {"optionId": "allow_session", "name": "Allow all code for this session", "kind": "allow_always"},
                {"optionId": "reject", "name": "Reject", "kind": "reject_once"}
            ]
        }
    })
}

#[test]
fn approval_preview_toggle_scroll_and_queue_do_not_grant_execution() {
    let mut c = running_with_steering();
    let preview = json!({"summary": "Run shell command", "details": ["Command: Get-Location"], "complete": true});
    assert!(c
        .permission_request(&preview_permission("first", preview))
        .is_empty());
    assert_eq!(c.state.selected, 0);
    assert!(!c.state.approvals[0].show_code);
    assert!(c
        .key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .is_empty());
    assert!(c.state.approvals[0].show_code);
    assert_eq!(c.state.selected, 0);
    assert!(c
        .key(KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE))
        .is_empty());
    assert_eq!(c.state.detail_scroll, 1);
    c.state.selected = 2;
    assert!(c
        .permission_request(&preview_permission("second", Value::Null))
        .is_empty());
    assert_eq!(c.state.selected, 2);
    assert_eq!(c.state.detail_scroll, 1);
    assert!(c.state.approvals[0].show_code);
    let actions = c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(matches!(&actions[..], [Action::Reply { id, result }]
        if id == "first" && result["outcome"]["outcome"] == "cancelled"));
    assert_eq!(c.state.selected, 0);
    assert_eq!(c.state.detail_scroll, 0);
    assert!(c.state.approvals[0].show_code);
    assert!(c
        .key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .is_empty());
    assert!(
        c.state.approvals[0].show_code,
        "unknown code cannot be hidden behind a summary"
    );
    let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(matches!(&actions[..], [Action::Reply { id, result }]
        if id == "second" && result["outcome"]["optionId"] == "allow_once"));
    assert!(c.state.approvals.is_empty());
}

#[test]
fn approval_previews_show_full_code_when_missing_incomplete_or_malformed() {
    for preview in [
        Value::Null,
        json!({"summary": "Run Python code", "details": ["Additional code"], "complete": false}),
        json!({"summary": "Run shell command", "details": ["Command: Get-Location"], "complete": "true"}),
        json!({"summary": "Run shell command", "details": [], "complete": true}),
        json!({"summary": "Run shell command", "details": [7], "complete": true}),
        json!({"summary": "x".repeat(161), "details": ["command"], "complete": true}),
        json!({"summary": "Run shell command", "details": ["x".repeat(8193)], "complete": true}),
        json!({"summary": "Run shell command", "details": vec!["command"; 17], "complete": true}),
        json!({"summary": "Run shell command", "details": ["Command: \u{1b}[31mGet-Location"], "complete": true}),
    ] {
        let mut c = running_with_steering();
        assert!(c
            .permission_request(&preview_permission("first", preview))
            .is_empty());
        let approval = &c.state.approvals[0];
        assert!(approval.show_code);
        assert!(approval.code.contains("self.shell.run"));
        assert_eq!(c.state.selected, 0);
        if let Some(preview) = &approval.preview {
            assert!(!preview
                .details
                .iter()
                .any(|detail| detail.contains('\u{1b}')));
        }
    }
}

fn polish_attachment(name: &str) -> crate::attachments::Attachment {
    crate::attachments::Attachment::from_image(name, b"\x89PNG\r\n\x1a\npixels").unwrap()
}

#[test]
fn attachment_enter_opens_the_filtered_original_without_changing_the_draft() {
    let mut c = ready();
    c.paste("保留这段文字".into());
    for name in ["first.png", "chosen.png"] {
        c.add_attachment(0, Ok(polish_attachment(name)));
    }
    c.state.editor.select_all();
    let attachments = c.state.attachments.clone();
    let cursor = c.state.editor.cursor();
    let selection = c.state.editor.selection_range();
    let revision = c.state.draft_revision;
    c.state.open(Overlay::Attachments);
    c.state.query = "chosen".into();

    let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(
        actions.len(),
        1,
        "Enter must open the selected original image"
    );
    let Action::OpenOriginalImage {
        attachment,
        generation,
    } = &actions[0]
    else {
        panic!("original-image action, not a model request");
    };
    assert_eq!(attachment, &attachments[1]);
    assert_eq!(*generation, c.state.conversation_generation);
    assert_eq!(c.state.overlay, Some(Overlay::Attachments));
    assert_eq!(c.state.query, "chosen");
    assert_eq!(c.state.attachments, attachments);
    assert_eq!(c.state.editor.lines(), &["保留这段文字"]);
    assert_eq!(c.state.editor.cursor(), cursor);
    assert_eq!(c.state.editor.selection_range(), selection);
    assert_eq!(c.state.draft_revision, revision);
}

#[test]
fn original_image_actions_require_an_image_selection_and_a_new_key_press() {
    let mut c = ready();
    c.add_attachment(0, Ok(polish_attachment("image.png")));
    c.add_attachment(
        0,
        Ok(crate::attachments::Attachment::Text {
            name: "notes.txt".into(),
            uri: "file:///notes.txt".into(),
            text: "context".into(),
        }),
    );
    assert!(c.open_original_image().is_empty());
    c.state.open(Overlay::Attachments);
    for kind in [KeyEventKind::Repeat, KeyEventKind::Release] {
        assert!(c
            .key(KeyEvent::new_with_kind(
                KeyCode::Enter,
                KeyModifiers::NONE,
                kind
            ))
            .is_empty());
    }
    c.state.selected = 1;
    assert!(c
        .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .is_empty());
    c.state.query = "no match".into();
    assert!(c.open_original_image().is_empty());
    c.state.query.clear();
    c.state.selected = usize::MAX;
    assert!(c.open_original_image().is_empty());
    c.state.open(Overlay::Commands);
    assert!(c.open_original_image().is_empty());
}

#[test]
fn composer_attachment_undo_restores_original_position_and_snapshot() {
    let mut c = ready();
    c.paste("保留文字\nsecond line".into());
    for name in ["first.png", "middle.png", "last.png"] {
        c.add_attachment(0, Ok(polish_attachment(name)));
    }
    c.state.editor.select_all();
    let text = c.state.editor.lines().to_vec();
    let cursor = c.state.editor.cursor();
    let selection = c.state.editor.selection_range();
    let attachments = c.state.attachments.clone();
    c.state.queued.push_back(MessageDraft {
        text: "queued independently".into(),
        attachments: attachments.clone(),
    });
    assert!(c.remove_attachment(1));
    assert!(c.open_attachment(1));
    assert_eq!(c.state.selected, 1);
    c.key(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::CONTROL));
    assert_eq!(c.state.attachments, attachments);
    assert_eq!(c.state.queued[0].attachments, attachments);
    assert_eq!(c.state.editor.lines(), text);
    assert_eq!(c.state.editor.cursor(), cursor);
    assert_eq!(c.state.editor.selection_range(), selection);
    assert_eq!(c.state.selected, 1);
    assert!(!c.state.can_undo_attachment());
}

#[test]
fn composer_attachment_undo_yields_to_the_next_actual_edit() {
    let mut c = ready();
    c.paste("draft".into());
    c.add_attachment(0, Ok(polish_attachment("kept.png")));
    c.add_attachment(0, Ok(polish_attachment("removed.png")));
    c.remove_attachment(1);
    c.key(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE));
    c.add_attachment(0, Err(anyhow::anyhow!("fixture read failure")));
    c.add_attachment(0, Ok(polish_attachment("kept.png")));
    c.paste(String::new());
    assert!(c.state.can_undo_attachment());
    c.key(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE));
    assert!(!c.state.can_undo_attachment());
    c.key(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::CONTROL));
    assert_eq!(c.state.editor.lines(), &["draft"]);
    assert_eq!(c.state.attachments.len(), 1);
    assert!(!c.undo_attachment());
    c.remove_attachment(0);
    c.add_attachment(0, Ok(polish_attachment("new.png")));
    assert!(!c.state.can_undo_attachment());
}

#[test]
fn composer_attachment_undo_stays_with_its_draft() {
    for boundary in [
        "send", "input", "queue", "recall", "switch", "clear", "history",
    ] {
        let mut c = ready();
        c.state.session_id = Some("s".into());
        c.paste("draft".into());
        c.add_attachment(0, Ok(polish_attachment("removed.png")));
        c.remove_attachment(0);
        match boundary {
            "send" => {
                c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
            }
            "input" => {
                c.input("direct input".into());
            }
            "queue" => {
                c.enqueue("queued".into());
            }
            "recall" => c.set_draft("another draft"),
            "switch" => c.reset_conversation(),
            "clear" => {
                c.escape();
                c.escape();
            }
            "history" => {
                c.history.push("earlier input".into());
                c.history_move(true);
                c.history_move(false);
            }
            _ => unreachable!(),
        }
        assert!(!c.state.can_undo_attachment(), "{boundary}");
        assert!(!c.undo_attachment(), "{boundary}");
    }
}

#[test]
fn composer_attachment_undo_survives_independent_queue_submission_and_warmup() {
    let mut c = Controller::new(
        State::new("C:/work".into(), "test".into(), false),
        None,
        false,
    );
    assert!(c.input("send this separately".into()).is_empty());
    c.paste("my draft".into());
    c.add_attachment(0, Ok(polish_attachment("removed.png")));
    c.remove_attachment(0);
    initialize_reply(&mut c);
    assert!(c.state.can_undo_attachment());
    let actions = reply(
        &mut c,
        Pending::Prepare,
        json!({"sessionId":"prepared-session"}),
    );
    assert!(matches!(
        actions.as_slice(),
        [Action::Request {
            pending: Pending::Prompt,
            ..
        }]
    ));
    assert!(c.state.queued.is_empty());
    assert!(c.undo_attachment());
    assert_eq!(c.state.editor.lines(), &["my draft"]);
    assert_eq!(c.state.attachments[0].name(), "removed.png");
}

#[test]
fn composer_attachment_undo_keeps_a_failed_restore_available() {
    let mut c = ready();
    c.add_attachment(0, Ok(polish_attachment("restore.png")));
    c.remove_attachment(0);
    for index in 0..crate::attachments::MAX_ATTACHMENTS {
        c.state
            .attachments
            .push(polish_attachment(&format!("{index}.png")));
    }
    assert!(!c.undo_attachment());
    assert_eq!(
        c.state.attachments.len(),
        crate::attachments::MAX_ATTACHMENTS
    );
    assert!(c.state.can_undo_attachment());
    c.state.attachments.pop();
    assert!(c.undo_attachment());
    assert_eq!(c.state.attachments[0].name(), "restore.png");
}

#[test]
fn composer_copy_and_cut_require_a_nonempty_focused_selection() {
    let mut c = ready();
    c.paste("前中文\n👩‍💻 end".into());
    c.state.editor.move_cursor(CursorMove::Jump(0, 1));
    c.state.editor.start_selection();
    c.state.editor.move_cursor(CursorMove::Jump(1, 3));
    let original = c.state.editor.lines().to_vec();
    for (code, cut) in [('c', false), ('x', true)] {
        let actions = c.key(KeyEvent::new(KeyCode::Char(code), KeyModifiers::CONTROL));
        assert!(
            matches!(actions.as_slice(), [Action::CopySelection { text, cut: actual }]
            if text == "中文\n👩‍💻" && *actual == cut)
        );
        assert_eq!(c.state.editor.lines(), original);
        assert!(c.state.exit_confirmation.is_none());
        assert!(c.state.overlay.is_none());
    }
    c.state.open(Overlay::Help);
    assert!(c
        .key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .is_empty());
    assert!(c.state.exit_confirmation.is_some());
    c.state.overlay = None;
    c.state.editor.cancel_selection();
    c.state.exit_confirmation = None;
    c.key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::CONTROL));
    assert_eq!(c.state.overlay, Some(Overlay::Help));
}

fn register_steer(c: &mut Controller, actions: Vec<Action>) -> Value {
    let Action::Request {
        method,
        params,
        pending,
    } = actions.into_iter().next().unwrap()
    else {
        panic!("steering request")
    };
    assert_eq!(method, "_aster/session/steer");
    c.registered(91, pending);
    params
}

#[test]
fn tab_queues_and_enter_steers_waiting_for_ack_before_clearing() {
    let mut c = running_with_steering();
    c.paste("next turn".into());
    assert!(c
        .key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .is_empty());
    assert_eq!(c.state.queued.front().unwrap(), "next turn");
    c.paste("  改为只检查\nkeep indentation\n".into());
    let original = c.state.editor.lines().join("\n");
    let started = c.state.started;
    let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    let params = register_steer(&mut c, actions);
    assert_eq!(params["text"], original);
    assert_eq!(c.state.editor.lines().join("\n"), original);
    assert_eq!(c.state.steering_messages[0].state, SteeringState::Sending);
    assert!(c
        .message(json!({"id":91,"result":{
            "turnId":params["turnId"],"messageId":params["messageId"],"state":"accepted"
        }}))
        .is_empty());
    assert_eq!(c.state.editor.lines(), &[""]);
    assert_eq!(c.state.steering_messages[0].state, SteeringState::Accepted);
    assert_eq!(c.operation, "prompt");
    assert_eq!(c.state.started, started);
    assert_eq!(c.state.phase, Phase::Busy);
    update(
        &mut c,
        json!({"sessionUpdate":"session_info_update","_meta":{"aster":{
            "steering":{"messageId":params["messageId"],"turnId":params["turnId"],"state":"applied"}
        }}}),
    );
    assert_eq!(c.state.steering_messages[0].state, SteeringState::Applied);
    assert_eq!(c.state.queued.len(), 1);
}

#[test]
fn only_acknowledged_steering_is_saved_to_persistent_history() {
    let workspace = tempfile::tempdir().unwrap();
    let store = InputHistory::for_workspace(workspace.path());
    let mut accepted = running_with_steering();
    accepted.attach_history(store.clone());
    accepted.paste("/steer keep this change".into());
    let actions = accepted.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    let params = register_steer(&mut accepted, actions);
    assert!(store.load().unwrap().is_empty());
    accepted.message(json!({"id":91,"result":{
        "turnId":params["turnId"],"messageId":params["messageId"],"state":"accepted"
    }}));
    assert_eq!(store.load().unwrap(), ["/steer keep this change"]);

    let mut rejected = running_with_steering();
    rejected.attach_history(store.clone());
    rejected.paste("/steer rejected change".into());
    let actions = rejected.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    let params = register_steer(&mut rejected, actions);
    rejected.message(json!({"id":91,"error":{"code":-32000,"message":"rejected"}}));
    assert_eq!(store.load().unwrap(), ["/steer keep this change"]);
    assert_eq!(params["text"], "rejected change");
}

#[test]
fn steering_rejection_never_finishes_the_active_prompt_or_overwrites_new_input() {
    let mut c = running_with_steering();
    c.paste("/steer check only\nwith 中文".into());
    let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    let params = register_steer(&mut c, actions);
    assert_eq!(params["text"], "check only\nwith 中文");
    c.set_draft("new draft");
    assert!(c
        .message(json!({"id":91,"error":{"code":-32000,"message":"Turn already finished"}}))
        .is_empty());
    assert_eq!(c.state.phase, Phase::Busy);
    assert_eq!(c.operation, "prompt");
    assert!(c.state.started.is_some());
    assert_eq!(c.state.editor.lines(), &["new draft"]);
    assert_eq!(c.state.queued.front().unwrap(), "check only\nwith 中文");
    assert!(c.state.queue_paused);
}

#[test]
fn steering_ack_reordering_and_completion_preserve_current_turn_state() {
    let mut c = running_with_steering();
    c.paste("correction".into());
    let actions = c.key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::ALT));
    let params = register_steer(&mut c, actions);
    update(
        &mut c,
        json!({"sessionUpdate":"session_info_update","_meta":{"aster":{
            "steering":{"messageId":params["messageId"],"turnId":params["turnId"],"state":"applied"}
        }}}),
    );
    c.message(json!({"id":90,"result":{"stopReason":"end_turn"}}));
    c.set_draft("a newer draft");
    c.message(json!({"id":91,"result":{"turnId":params["turnId"],"messageId":params["messageId"],"state":"accepted"}}));
    assert_eq!(c.state.phase, Phase::Ready);
    assert!(c.state.active_turn_id.is_none());
    assert_eq!(c.state.steering_messages.len(), 1);
    assert_eq!(c.state.steering_messages[0].state, SteeringState::Applied);
    assert_eq!(c.state.editor.lines(), &["a newer draft"]);
}

#[test]
fn steering_unknown_notifications_keep_the_pending_draft() {
    let mut c = running_with_steering();
    c.paste("preserve this correction".into());
    let actions = c.key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::ALT));
    let params = register_steer(&mut c, actions);
    let entry_count = c.state.entries.len();
    for status in [json!("future_state"), Value::Null, json!({"accepted":null})] {
        for message_id in [params["messageId"].clone(), json!("unknown-message")] {
            update(
                &mut c,
                json!({"sessionUpdate":"session_info_update","_meta":{"aster":{
                    "steering":{"messageId":message_id,"turnId":params["turnId"],
                        "text":"unknown update text","state":status,"reason":"ignore me"}
                }}}),
            );
        }
    }
    assert_eq!(c.state.steering_messages.len(), 1);
    assert_eq!(c.state.steering_messages[0].state, SteeringState::Sending);
    assert!(c.state.steering_messages[0].reason.is_empty());
    assert_eq!(c.state.entries.len(), entry_count);
    assert_eq!(c.state.editor.lines(), &["preserve this correction"]);
    assert!(c.state.queued.is_empty());
    c.message(json!({"id":91,"result":{
        "turnId":params["turnId"],"messageId":params["messageId"],"state":"accepted"
    }}));
    assert_eq!(c.state.editor.lines(), &[""]);
    assert_eq!(c.state.steering_messages[0].state, SteeringState::Accepted);
}

#[test]
fn steering_unknown_ack_retains_input_and_active_prompt() {
    for status in [json!("future_state"), Value::Null, json!({"accepted":null})] {
        let mut c = running_with_steering();
        c.paste("preserve this correction".into());
        let actions = c.key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::ALT));
        let params = register_steer(&mut c, actions);
        c.message(json!({"id":91,"result":{
            "turnId":params["turnId"],"messageId":params["messageId"],"state":status
        }}));
        assert_eq!(c.state.steering_messages[0].state, SteeringState::Rejected);
        assert_eq!(c.state.editor.lines(), &["preserve this correction"]);
        assert!(c.state.queued.is_empty());
        assert!(c.state.queue_paused);
        assert_eq!(c.state.phase, Phase::Busy);
        assert_eq!(c.operation, "prompt");
    }
}

#[test]
fn unavailable_steering_preserves_drafts_and_cancel_deadline() {
    for phase in [Phase::Ready, Phase::Preparing, Phase::Cancelling] {
        let mut c = running_with_steering();
        c.state.phase = phase;
        c.paste("correction".into());
        let deadline = c.deadline;
        assert!(c
            .key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::ALT))
            .is_empty());
        assert_eq!(c.state.editor.lines(), &["correction"]);
        assert_eq!(c.deadline, deadline);
    }
    let mut c = running_with_steering();
    c.state.steering_supported = false;
    c.paste("/steer do less".into());
    assert!(c
        .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .is_empty());
    assert_eq!(c.state.editor.lines(), &["/steer do less"]);
}

#[test]
fn warmup_starts_without_a_message_and_keeps_draft_cursor_and_undo() {
    let mut c = Controller::new(
        State::new("C:/work".into(), "test".into(), false),
        None,
        false,
    );
    c.paste("draft 中文".into());
    c.state.editor.move_cursor(CursorMove::Back);
    let cursor = c.state.editor.cursor();
    let actions = initialize_reply(&mut c);
    assert!(
        matches!(actions.as_slice(), [Action::Request { method:"session/new", pending:Pending::Prepare, params }]
        if params["_meta"]["aster"]["prepare"] == true)
    );
    assert!(c.state.preparing());
    assert!(reply(&mut c, Pending::Prepare, json!({"sessionId":"warmed"})).is_empty());
    assert_eq!(c.state.phase, Phase::Ready);
    assert!(c.state.entries.is_empty());
    assert!(c.state.sessions.is_empty());
    assert!(c.history.is_empty());
    assert_eq!(c.state.editor.cursor(), cursor);
    assert_eq!(c.state.editor.lines(), &["draft 中文"]);
    assert_eq!(c.state.conversation_generation, 0);
    assert!(c.state.editor.undo());
    assert_eq!(c.state.editor.lines(), &[""]);
}

#[test]
fn warmup_early_enter_and_escape_work_in_every_startup_stage() {
    for stage in 0..2 {
        for recall in [false, true] {
            let mut c = Controller::new(
                State::new("C:/work".into(), "test".into(), false),
                None,
                false,
            );
            if stage >= 1 {
                initialize_reply(&mut c);
            }
            c.paste("  early 中文\nnext\n".into());
            assert!(c
                .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
                .is_empty());
            assert_eq!(c.state.queued.len(), 1);
            assert!(c.history.is_empty());
            assert!(c.state.entries.is_empty());
            assert!(c.state.started.is_none());
            if recall {
                assert!(c
                    .key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
                    .is_empty());
                assert!(c.state.preparing());
                assert!(!c.cancelled);
                assert!(c.state.queued.is_empty());
                assert_eq!(c.state.editor.lines(), &["  early 中文", "next", ""]);
            }
            if stage < 1 {
                initialize_reply(&mut c);
            }
            let actions = reply(&mut c, Pending::Prepare, json!({"sessionId":"s"}));
            if recall {
                assert!(actions.is_empty());
                assert!(c.state.entries.is_empty());
                assert!(c.history.is_empty());
                let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
                assert_eq!(prompt_text(&actions), "  early 中文\nnext\n");
            } else {
                assert_eq!(prompt_text(&actions), "  early 中文\nnext\n");
            }
            assert_eq!(c.history, ["  early 中文\nnext\n"]);
            assert_eq!(c.state.entries.len(), 1);
        }
    }
}

#[test]
fn warmup_recall_keeps_another_draft_and_pauses_all_waiting_messages() {
    let mut c = ready();
    c.input("first".into());
    c.input("second".into());
    c.paste("another draft".into());
    c.state.editor.move_cursor(CursorMove::Back);
    let cursor = c.state.editor.cursor();
    assert!(c.cancel().is_empty());
    assert_eq!(c.state.overlay, Some(Overlay::Queue));
    assert_eq!(c.state.editor.lines(), &["another draft"]);
    assert_eq!(c.state.editor.cursor(), cursor);
    assert_eq!(
        c.state
            .queued
            .iter()
            .map(MessageDraft::as_str)
            .collect::<Vec<_>>(),
        ["first", "second"]
    );
    assert!(c.state.queue_paused);
    assert!(reply(&mut c, Pending::Prepare, json!({"sessionId":"s"})).is_empty());
    assert!(c.history.is_empty());
    assert_eq!(prompt_text(&c.continue_queue()), "first");
}

#[test]
fn warmup_resume_preserves_early_input_and_does_not_create_an_extra_session() {
    for resume in [None, Some("old".to_owned())] {
        for recall in [false, true] {
            let purpose = if resume.is_some() {
                ListPurpose::Resume("old".into())
            } else {
                ListPurpose::Continue
            };
            let mut c = Controller::new(
                State::new("C:/work".into(), "test".into(), false),
                resume.clone(),
                resume.is_none(),
            );
            c.input("follow up".into());
            if recall {
                c.cancel();
            }
            initialize_reply(&mut c);
            let actions = reply(
                &mut c,
                Pending::List(purpose),
                json!({"sessions":[{"sessionId":"old","title":"saved"}]}),
            );
            assert!(matches!(
                actions.as_slice(),
                [Action::Request {
                    method: "session/load",
                    ..
                }]
            ));
            assert!(c.state.preparing());
            assert_eq!(c.state.conversation_generation, 0);
            let actions = reply(
                &mut c,
                Pending::Load {
                    id: "old".into(),
                    previous: None,
                },
                json!({}),
            );
            if recall {
                assert!(actions.is_empty());
                assert_eq!(c.state.editor.lines(), &["follow up"]);
            } else {
                assert_eq!(prompt_text(&actions), "follow up");
            }
            assert_eq!(c.state.session_id.as_deref(), Some("old"));
        }
    }
    let mut c = Controller::new(
        State::new("C:/work".into(), "test".into(), false),
        None,
        true,
    );
    initialize_reply(&mut c);
    assert!(matches!(
        reply(
            &mut c,
            Pending::List(ListPurpose::Continue),
            json!({"sessions":[]})
        )
        .as_slice(),
        [Action::Request {
            pending: Pending::Prepare,
            ..
        }]
    ));
}

#[test]
fn warmup_failure_keeps_waiting_input_until_explicit_retry() {
    let mut c = ready();
    c.input("waiting".into());
    c.paste("draft".into());
    c.registered(7, Pending::Prepare);
    assert!(c
        .message(json!({"id":7,"error":{"message":"invalid model configuration"}}))
        .is_empty());
    assert_eq!(c.state.phase, Phase::Ready);
    assert!(c.state.queue_paused);
    assert_eq!(c.state.editor.lines(), &["draft"]);
    assert_eq!(
        c.state.queued.front().map(MessageDraft::as_str),
        Some("waiting")
    );
    assert!(c.history.is_empty());
    assert!(matches!(
        c.continue_queue().as_slice(),
        [Action::Request {
            pending: Pending::Prepare,
            ..
        }]
    ));
    assert_eq!(
        prompt_text(&reply(&mut c, Pending::Prepare, json!({"sessionId":"s"}))),
        "waiting"
    );
}

#[test]
fn warmup_timeout_keeps_input_and_late_success_does_not_send_it_unasked() {
    let mut c = ready();
    c.input("waiting".into());
    c.deadline = Some(Instant::now() - Duration::from_millis(1));
    assert!(c.tick().is_empty());
    assert!(c.state.preparing());
    assert!(c.fatal_error.is_none());
    assert!(c.state.queue_paused);
    let entries = c.state.entries.len();
    assert!(c.tick().is_empty());
    assert_eq!(c.state.entries.len(), entries);
    assert!(reply(&mut c, Pending::Prepare, json!({"sessionId":"s"})).is_empty());
    assert_eq!(prompt_text(&c.continue_queue()), "waiting");
}

#[test]
fn warmup_new_conversation_prepares_again_and_exit_does_not_wait_for_it() {
    let mut c = ready();
    c.state.session_id = Some("old".into());
    c.input("/new".into());
    assert!(matches!(
        reply(&mut c, Pending::NewClose, json!({})).as_slice(),
        [Action::Request {
            pending: Pending::Prepare,
            ..
        }]
    ));
    assert_eq!(c.state.conversation_generation, 1);
    assert!(ctrl_c(&mut c).is_empty());
    assert!(matches!(ctrl_c(&mut c).as_slice(), [Action::Exit]));
    assert!(c.fatal_error.is_none());
}

#[test]
fn warmup_repeated_session_page_pauses_input_after_failed_restore() {
    let mut c = Controller::new(
        State::new("C:/work".into(), "test".into(), false),
        Some("old".into()),
        false,
    );
    c.input("waiting for old".into());
    initialize_reply(&mut c);
    for _ in 0..2 {
        reply(
            &mut c,
            Pending::List(ListPurpose::Resume("old".into())),
            json!({"sessions":[],"nextCursor":"again"}),
        );
    }
    assert!(c.state.queue_paused);
    assert!(c.input("another message".into()).is_empty());
    assert_eq!(c.state.queued.len(), 2);
    assert!(c.state.session_id.is_none());
}

fn assistant_chunk(id: &str, text: &str, state: &str) -> Value {
    json!({
        "sessionUpdate":"agent_message_chunk", "content":{"type":"text","text":text},
        "_meta":{"aster":{"messageId":id,"messageState":state,"replace":state == "complete"}}
    })
}

#[test]
fn public_summary_expands_by_default_and_resets_on_retry() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.state.hud.config.language = "en".into();
    c.input("task".into());
    let summary = |state: &str, text: &str| {
        json!({"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":text},
               "_meta":{"aster":{"summaryState":state, "toolPreview":false}}})
    };
    update(
        &mut c,
        json!({"sessionUpdate":"agent_thought_chunk","content":{"text":"hidden"}}),
    );
    update(&mut c, summary("start", "first attempt"));
    let screen = streaming_screen(&mut c);
    assert!(screen.contains("Reasoning summary"));
    assert!(screen.contains("first attempt"));
    let summary_index = c.state.entries.len() - 1;
    assert!(c.state.expanded_entries.contains(&summary_index));
    c.key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
    let screen = streaming_screen(&mut c);
    assert!(screen.contains("Reasoning summary · 1 line"));
    assert!(!screen.contains("first attempt"));
    update(&mut c, summary("interrupted", ""));
    assert!(!c.state.expanded_entries.contains(&summary_index));
    c.key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
    update(&mut c, summary("start", "Checking \x1b["));
    assert!(streaming_screen(&mut c).contains("Checking"));
    update(&mut c, summary("delta", "31mfiles"));
    let screen = streaming_screen(&mut c);
    assert!(screen.contains("Checking files"));
    assert!(!screen.contains("first attempt") && !screen.contains("hidden"));
    assert_eq!(c.state.streaming_entry, None);
    update(&mut c, assistant_chunk("m", "Done", "delta"));
    assert!(c.state.streaming_entry.is_some());
    update(&mut c, assistant_chunk("m", "Done", "complete"));
    reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    update(&mut c, summary("delta", "late fragment"));
    let screen = streaming_screen(&mut c);
    assert_eq!(screen.matches("Checking files").count(), 1);
    assert_eq!(screen.matches("Done").count(), 1);
    assert!(!screen.contains("late fragment"));

    c.key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
    let screen = streaming_screen(&mut c);
    assert!(screen.contains("Reasoning summary · 1 line"));
    assert!(!screen.contains("Checking files"));
    assert!(screen.contains("Done"));
    c.input("/search Checking files".into());
    c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(streaming_screen(&mut c).contains("Checking files"));
}

#[test]
fn modern_and_legacy_tool_progress_previews_stay_plain_until_interrupted() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.state.hud.config.language = "en".into();
    c.input("task".into());
    for meta in [
        json!({"summaryState":"start"}),
        json!({"summaryState":"start", "toolPreview":true}),
    ] {
        update(
            &mut c,
            json!({"sessionUpdate":"agent_thought_chunk", "content":{"text":"Checking for changes"},
                   "_meta":{"aster":meta}}),
        );
        let screen = streaming_screen(&mut c);
        assert!(screen.contains("· Checking for changes"), "{screen}");
        assert!(!screen.contains("Reasoning summary"), "{screen}");
        update(
            &mut c,
            json!({"sessionUpdate":"agent_thought_chunk",
                   "_meta":{"aster":{"summaryState":"interrupted"}}}),
        );
        assert!(!streaming_screen(&mut c).contains("Checking for changes"));
    }
}

#[test]
fn streaming_reply_renders_before_completion_and_reconciles_without_duplicates() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("task".into());
    c.paste("unsent draft".into());
    c.state.editor.move_cursor(CursorMove::Jump(0, 3));
    update(&mut c, assistant_chunk("m", "First ", "delta"));
    assert!(c.state.busy());
    assert!(matches!(c.state.entries.last(), Some(Entry::Assistant(text)) if text == "First "));
    let reply_index = c.state.entries.len() - 1;
    assert_eq!(c.state.streaming_entry, Some(reply_index));
    update(
        &mut c,
        json!({"sessionUpdate":"tool_call_update", "toolCallId":"tool", "title":"Ran Python", "status":"completed"}),
    );
    update(&mut c, assistant_chunk("m", "中文\nnext", "delta"));
    assert_eq!(c.state.streaming_entry, Some(reply_index));
    let complete = assistant_chunk("m", "First 中文\nnext!", "complete");
    update(&mut c, complete.clone());
    assert_eq!(c.state.streaming_entry, None);
    update(&mut c, assistant_chunk("m", "late fragment", "delta"));
    assert_eq!(c.state.streaming_entry, None);
    update(&mut c, complete);
    let messages: Vec<_> = c
        .state
        .entries
        .iter()
        .filter_map(|e| {
            if let Entry::Assistant(text) = e {
                Some(text.as_str())
            } else {
                None
            }
        })
        .collect();
    assert_eq!(messages, ["First 中文\nnext!"]);
    assert_eq!(c.state.editor.lines(), &["unsent draft"]);
    assert_eq!(c.state.editor.cursor(), (0, 3));
    reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    assert_eq!(c.state.phase, Phase::Ready);
}

#[test]
fn streaming_retry_replaces_the_interrupted_preview_after_tools_only_in_the_same_turn() {
    for stream_retry in [true, false] {
        let mut c = ready();
        c.state.session_id = Some("s".into());
        c.input("first task".into());
        update(&mut c, assistant_chunk("old", "needle draft", "delta"));
        assert!(streaming_screen(&mut c).contains("needle draft"));
        update(&mut c, assistant_chunk("old", "", "interrupted"));
        update(
            &mut c,
            json!({"sessionUpdate":"tool_call_update", "toolCallId":"tool",
                "title":"Ran Python", "status":"completed"}),
        );
        if stream_retry {
            update(&mut c, assistant_chunk("new", "needle", "delta"));
            let replay = streaming_screen(&mut c);
            assert_eq!(replay.matches("needle").count(), 1, "{replay}");
            assert!(replay.contains("needle draft") && !replay.contains("incomplete"));
            update(&mut c, assistant_chunk("new", " fin", "delta"));
            let revised = streaming_screen(&mut c);
            assert!(revised.contains("needle fin") && !revised.contains("needle draft"));
        }
        update(&mut c, assistant_chunk("new", "needle final", "complete"));
        update(&mut c, assistant_chunk("old", "needle stale", "complete"));
        reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));

        let screen = streaming_screen(&mut c);
        assert_eq!(screen.matches("needle").count(), 1, "{screen}");
        assert!(screen.find("Ran Python").unwrap() < screen.find("needle final").unwrap());
        assert!(!screen.contains("incomplete"), "{screen}");
        c.input("/search needle".into());
        assert_eq!(c.state.choices().len(), 1);
        c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));

        c.input("second task".into());
        update(&mut c, assistant_chunk("next", "needle final", "complete"));
        reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
        assert_eq!(streaming_screen(&mut c).matches("needle final").count(), 2);
    }
}

fn streaming_screen(c: &mut Controller) -> String {
    use ratatui::{backend::TestBackend, Terminal};
    let mut terminal = Terminal::new(TestBackend::new(100, 40)).unwrap();
    terminal
        .draw(|frame| {
            crate::ui::draw(frame, &mut c.state);
        })
        .unwrap()
        .buffer
        .content
        .iter()
        .map(|cell| cell.symbol())
        .collect()
}

#[test]
fn streaming_interruption_keeps_partial_text_on_cancellation_or_failure() {
    for cancel in [true, false] {
        let mut c = ready();
        c.state.session_id = Some("s".into());
        c.input("task".into());
        update(&mut c, assistant_chunk("old", "partial answer", "delta"));
        if cancel {
            c.cancel();
        }
        update(&mut c, assistant_chunk("old", "", "interrupted"));
        if cancel {
            reply(&mut c, Pending::Prompt, json!({"stopReason":"cancelled"}));
        } else {
            c.registered(1, Pending::Prompt);
            c.message(json!({"id":1,"error":{"message":"provider failed"}}));
        }
        let screen = streaming_screen(&mut c);
        assert_eq!(screen.matches("partial answer").count(), 1, "{screen}");
        assert_eq!(screen.matches("incomplete").count(), 1, "{screen}");
    }
}

#[test]
fn streaming_retry_disconnect_keeps_only_bytes_received_by_the_new_attempt() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("task".into());
    update(&mut c, assistant_chunk("old", "摘要 stale", "delta"));
    update(&mut c, assistant_chunk("old", "", "interrupted"));
    update(&mut c, assistant_chunk("new", "摘要", "delta"));
    assert!(streaming_screen(&mut c).contains("stale"));
    c.failure("disconnected");
    assert!(crate::search::choices(&c.state.entries, "stale").is_empty());
    assert_eq!(crate::search::choices(&c.state.entries, "摘要").len(), 1);
    assert_eq!(streaming_screen(&mut c).matches("incomplete").count(), 1);
}

#[test]
fn streaming_progress_does_not_replace_cancelled_text() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("task".into());
    update(&mut c, assistant_chunk("old", "partial answer", "delta"));
    update(&mut c, assistant_chunk("old", "", "interrupted"));
    update(&mut c, assistant_chunk("progress", "Checking", "complete"));
    c.cancel();
    reply(&mut c, Pending::Prompt, json!({"stopReason":"cancelled"}));
    let screen = streaming_screen(&mut c);
    assert!(screen.contains("Checking") && screen.contains("partial answer"));
    assert_eq!(screen.matches("incomplete").count(), 1);
}

#[test]
fn streaming_filters_split_controls_and_keeps_cancelled_text_distinct_from_replay() {
    let mut c = ready();
    for text in ["visible\x1b]52;", "c;secret", "\x07 tail"] {
        update(&mut c, assistant_chunk("one", text, "delta"));
    }
    assert_eq!(c.state.streaming_entry, None);
    update(&mut c, assistant_chunk("one", "", "interrupted"));
    update(&mut c, assistant_chunk("one", "late", "delta"));
    assert!(matches!(&c.state.entries[0], Entry::Assistant(text) if text == "visible tail"));
    assert!(matches!(&c.state.entries[1], Entry::Notice{text,..} if text.contains("incomplete")));
    c.reset_conversation();
    update(&mut c, assistant_chunk("one", "replayed first", "complete"));
    update(
        &mut c,
        assistant_chunk("two", "replayed second", "complete"),
    );
    assert_eq!(c.state.streaming_entry, None);
    assert_eq!(c.state.entries.len(), 2);
    assert!(matches!(&c.state.entries[0], Entry::Assistant(text) if text == "replayed first"));
    assert!(matches!(&c.state.entries[1], Entry::Assistant(text) if text == "replayed second"));
}

#[test]
fn streaming_entry_tracks_only_live_assistant_deltas_in_the_current_turn() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("first task".into());
    c.input("queued task".into());
    update(&mut c, assistant_chunk("first", "partial", "delta"));
    assert!(c.state.streaming_entry.is_some());

    // A prompt may finish without a final message update.
    reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    assert!(c.state.active_turn_id.is_some());
    assert_eq!(c.state.streaming_entry, None);
    update(&mut c, assistant_chunk("first", "late fragment", "delta"));
    let mut user = assistant_chunk("user", "input", "delta");
    user["sessionUpdate"] = json!("user_message_chunk");
    update(&mut c, user);
    assert_eq!(c.state.streaming_entry, None);

    update(&mut c, assistant_chunk("second", "reply", "delta"));
    let index = c.state.entries.len() - 1;
    update(&mut c, assistant_chunk("first", "final", "complete"));
    assert_eq!(c.state.streaming_entry, Some(index));
    update(&mut c, assistant_chunk("second", "", "interrupted"));
    assert_eq!(c.state.streaming_entry, None);

    update(&mut c, assistant_chunk("retry", "retrying", "delta"));
    assert!(c.state.streaming_entry.is_some());
    c.cancel();
    update(&mut c, assistant_chunk("late", "stopping", "delta"));
    assert_eq!(c.state.streaming_entry, None);
}

#[test]
fn workspace_changes_refresh_runs_independently_and_keeps_draft() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("active task".into());
    c.paste("draft stays".into());
    assert!(matches!(
        c.key(KeyEvent::new(KeyCode::Char('g'), KeyModifiers::CONTROL))
            .as_slice(),
        [Action::LoadWorkspaceChanges]
    ));
    assert!(c.state.busy());
    assert!(c.state.changes_loading);
    assert!(c.refresh_changes().is_empty());
    c.key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    assert!(c.state.conversation_changes);
    c.state.detail_scroll = 50;
    c.changes_result(Err(anyhow::anyhow!("not a Git repository")));
    assert_eq!(c.state.detail_scroll, 50);
    assert!(!c.state.changes_loading);
    assert!(c.state.conversation_changes);
    assert!(c.state.busy());
    assert!(matches!(
        c.key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
            .as_slice(),
        [Action::LoadWorkspaceChanges]
    ));
    c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    c.changes_result(Ok(crate::workspace_changes::WorkspaceChanges {
        root: "C:/work".into(),
        files: vec![],
        notice: None,
    }));
    assert!(c.state.overlay.is_none());
    assert_eq!(c.state.editor.lines(), &["draft stays"]);
    assert!(c.state.queued.is_empty());
}

#[test]
fn warmup_recall_retains_handle_and_skips_prompt() {
    let mut c = ready();
    assert!(c.state.session_id.is_none());
    let actions = c.input("中文任务".into());
    assert!(matches!(
        &actions[0],
        Action::Request {
            pending: Pending::Prepare,
            ..
        }
    ));
    assert!(c.cancel().is_empty());
    assert!(reply(&mut c, Pending::Prepare, json!({"sessionId":"s"})).is_empty());
    assert_eq!(c.state.session_id.as_deref(), Some("s"));
    assert!(!c.state.busy());
    assert_eq!(c.state.editor.lines(), &["中文任务"]);
    assert!(c.history.is_empty());
    assert!(matches!(
        c.input("next".into())[0],
        Action::Request {
            pending: Pending::Prompt,
            ..
        }
    ));
}
#[test]
fn busy_draft_and_cursor_survive_events_and_picker() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("task".into());
    c.paste("中文\nsecond line".into());
    c.state.editor.move_cursor(CursorMove::Head);
    let cursor = c.state.editor.cursor();
    update(
        &mut c,
        json!({"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"reply"}}),
    );
    c.key(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL));
    c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["中文", "second line"]);
    assert_eq!(c.state.editor.cursor(), cursor);
}
#[test]
fn snapshot_output_replaces_and_completed_tools_remain_browsable() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    for text in ["one", "one\ntwo"] {
        update(
            &mut c,
            json!({"sessionUpdate":"tool_call_update","toolCallId":"t","status":"in_progress","content":[{"type":"content","content":{"type":"text","text":text}}]}),
        );
    }
    update(
        &mut c,
        json!({"sessionUpdate":"tool_call_update","toolCallId":"t","status":"completed"}),
    );
    update(
        &mut c,
        json!({"sessionUpdate":"tool_call","toolCallId":"aster-progress-1","title":"Working"}),
    );
    c.state.open(Overlay::Tools);
    assert_eq!(c.state.choices().len(), 1);
    assert_eq!(c.state.selected_tool().unwrap().content, "one\ntwo");
    assert_eq!(c.state.selected_tool().unwrap().status, "completed");
}

#[test]
fn backend_duration_survives_batched_tool_notifications() {
    let mut c = ready();
    for status in ["in_progress", "completed"] {
        update(
            &mut c,
            json!({"sessionUpdate":"tool_call_update", "toolCallId":"timed",
            "title":"Ran Python", "status":status,
            "_meta":{"aster":{"elapsedSeconds":1.237}}}),
        );
    }
    let Entry::Tool(tool) = &c.state.entries[0] else {
        panic!("tool missing")
    };
    assert_eq!(tool.elapsed, Some(1.237));
}

#[test]
fn python_tool_content_hides_transport_fences_and_keeps_literal_output() {
    let mut c = ready();
    let source = "import subprocess\nprint('```literal```')\n";
    let output = "  import of 'subprocess' is blocked.\n\n```literal output```\n";
    // Live progress and restored final cards use the same content contract.
    for kind in ["tool_call_update", "tool_call"] {
        update(
            &mut c,
            json!({"sessionUpdate":kind,"toolCallId":"python","title":"Python failed","status":"failed",
            "content":[
                {"type":"content","content":{"type":"text","text":format!("````python\n{source}\n````"),"_meta":{"aster":{"format":"fenced-code"}}}},
                {"type":"content","content":{"type":"text","text":format!("````text\n{output}\n````"),"_meta":{"aster":{"format":"fenced-code"}}}}
            ]}),
        );
        c.state.open(Overlay::Tools);
        assert_eq!(
            c.state.selected_tool().unwrap().content,
            format!("{source}\n{output}")
        );
        c.state.open(Overlay::Search);
        c.state.query = "literal output".into();
        assert_eq!(c.state.choices().len(), 1);
        c.state.open(Overlay::Tools);
    }
    // Terminal output that happens to contain Markdown remains literal.
    for (text, meta) in [
        ("```python\nprint('terminal output')\n```", json!({})),
        (
            "```python\nunfinished",
            json!({"aster":{"format":"fenced-code"}}),
        ),
        ("ordinary output", json!({"aster":{"format":"fenced-code"}})),
    ] {
        update(
            &mut c,
            json!({"sessionUpdate":"tool_call_update","toolCallId":"python","content":[
                {"type":"content","content":{"type":"text","text":text,"_meta":meta}}
            ]}),
        );
        assert_eq!(c.state.selected_tool().unwrap().content, text);
    }
}

#[test]
fn completed_only_tool_has_no_fabricated_elapsed_time() {
    let mut c = ready();
    update(
        &mut c,
        json!({"sessionUpdate":"tool_call", "toolCallId":"file-edit",
        "title":"Edited file", "status":"completed"}),
    );
    let Entry::Tool(tool) = &c.state.entries[0] else {
        panic!("tool missing")
    };
    assert_eq!(tool.elapsed, None);
}

#[test]
fn failed_python_card_renders_error_and_source_without_transport_markup() {
    use ratatui::{backend::TestBackend, Terminal};

    let source = format!(
        "import subprocess\n{}",
        (1..=11)
            .map(|n| format!("# source line {n}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let error = "Cell In[1], line 1\n    ^\nimport of 'subprocess' is blocked.";
    for columns in [48, 100] {
        let mut c = ready();
        update(
            &mut c,
            json!({
                "sessionUpdate":"tool_call_update","toolCallId":"python","title":"Python failed","status":"failed",
                "_meta":{"aster":{"elapsedSeconds":0.01}},
                "content":[
                    {"type":"content","content":{"type":"text","text":format!("```python\n{source}\n```"),"_meta":{"aster":{"format":"fenced-code"}}}},
                    {"type":"content","content":{"type":"text","text":format!("```text\n{error}\n```"),"_meta":{"aster":{"format":"fenced-code"}}}}
                ]
            }),
        );
        c.toggle_tool("python");
        for view in [0, 1, 2] {
            if view == 1 {
                c.toggle_entry(0);
            } else if view == 2 {
                c.state.open(Overlay::Tools);
            }
            let mut terminal = Terminal::new(TestBackend::new(columns, 40)).unwrap();
            terminal
                .draw(|frame| {
                    crate::ui::draw(frame, &mut c.state);
                })
                .unwrap();
            let screen = terminal
                .backend()
                .buffer()
                .content
                .chunks(columns as usize)
                .map(|row| row.iter().map(|cell| cell.symbol()).collect::<String>())
                .collect::<Vec<_>>()
                .join("\n");
            assert!(!screen.contains("```"), "{screen}");
            assert!(!screen.contains("failed · failed"), "{screen}");
            if view == 0 {
                assert!(screen.contains("10 more lines"), "{screen}");
                assert!(screen.contains("is blocked."), "{screen}");
                assert!(!screen.contains("# source line 5"), "{screen}");
            } else {
                assert!(screen.contains("# source line 5"), "{screen}");
            }
        }
    }
}
#[test]
fn failed_resume_restores_conversation_and_does_not_close_previous() {
    let mut c = ready();
    c.state.session_id = Some("old".into());
    c.state.title = "original".into();
    c.state.entries.push(Entry::User("kept".into()));
    c.state.expanded_entries.insert(0);
    let actions = c.resume("other".into());
    assert!(c.state.expanded_entries.is_empty());
    assert!(matches!(
        &actions[0],
        Action::Request {
            pending: Pending::Load { .. },
            ..
        }
    ));
    c.registered(
        2,
        Pending::Load {
            id: "other".into(),
            previous: Some("old".into()),
        },
    );
    c.message(json!({"method":"session/update","params":{"sessionId":"other","update":{"sessionUpdate":"agent_message_chunk","content":{"text":"partial replay"}}}}));
    let actions = c.message(json!({"id":2,"error":{"message":"in use"}}));
    assert!(actions.is_empty());
    assert_eq!(c.state.title, "original");
    assert_eq!(c.state.session_id.as_deref(), Some("old"));
    assert!(matches!(&c.state.entries[0],Entry::User(s) if s=="kept"));
    assert_eq!(c.state.entries.len(), 2);
    assert_eq!(c.state.expanded_entries, HashSet::from([0]));
}
#[test]
fn restore_accepts_replay_before_response_and_closes_previous_after_success() {
    let mut c = ready();
    c.state.session_id = Some("old".into());
    c.resume("new".into());
    c.message(json!({"method":"session/update","params":{"sessionId":"new","update":{"sessionUpdate":"user_message_chunk","content":{"text":"restored"}}}}));
    let actions = reply(
        &mut c,
        Pending::Load {
            id: "new".into(),
            previous: Some("old".into()),
        },
        json!({}),
    );
    assert_eq!(c.state.session_id.as_deref(), Some("new"));
    assert!(
        matches!(&actions[0],Action::Request{method:"session/close",params,..} if params["sessionId"]=="old")
    );
    assert!(matches!(&c.state.entries[0],Entry::User(s) if s=="restored"));
}
fn esc(c: &mut Controller) -> Vec<Action> {
    c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
}

fn rewind_ready() -> Controller {
    let mut c = ready();
    c.rewind_supported = true;
    c.state.session_id = Some("old".into());
    c.state.entries.push(Entry::User("first".into()));
    c.state.entries.push(Entry::Assistant("first reply".into()));
    c.state.entries.push(Entry::User("second".into()));
    c.state
        .entries
        .push(Entry::Assistant("second reply".into()));
    c
}

fn rewind_choices(c: &mut Controller) {
    c.input("/rewind".into());
    let generation = c.state.conversation_generation;
    reply(
        c,
        Pending::Checkpoints {
            source: "old".into(),
            generation,
        },
        json!({
            "checkpoints":[{"userMessageIndex":0,"prompt":"first"},
                {"userMessageIndex":1,"prompt":"  second 中文\nnext  \n"}]
        }),
    );
}

fn rewind_response(c: &mut Controller) -> Vec<Action> {
    let generation = c.state.conversation_generation;
    reply(
        c,
        Pending::Rewind {
            source: "old".into(),
            generation,
        },
        json!({"sessionId":"fork","prompt":"  second 中文\nnext  \n"}),
    )
}

#[test]
fn double_escape_clears_the_whole_draft_as_one_undoable_edit() {
    for undo in ['z', 'u'] {
        let mut c = ready();
        c.paste("  中文\n  next  \n".into());
        c.state.editor.move_cursor(CursorMove::Jump(1, 3));
        c.state.editor.start_selection();
        c.state.editor.move_cursor(CursorMove::Back);
        let cursor = c.state.editor.cursor();
        let selection = c.state.editor.selection_range();
        c.state.queued.push_back("queued stays".into());
        assert!(esc(&mut c).is_empty());
        assert_eq!(c.state.editor.lines(), &["  中文", "  next  ", ""]);
        assert_eq!(c.state.editor.cursor(), cursor);
        assert_eq!(c.state.editor.selection_range(), selection);
        assert!(esc(&mut c).is_empty());
        assert_eq!(c.state.editor.lines(), &[""]);
        assert!(c.state.escape_confirmation.is_none());
        c.key(KeyEvent::new(KeyCode::Char(undo), KeyModifiers::CONTROL));
        assert_eq!(c.state.editor.lines(), &["  中文", "  next  ", ""]);
        assert_eq!(c.state.status, "Ready");
        assert!(c.state.editor.undo());
        assert_eq!(c.state.editor.lines(), &[""]);
        assert_eq!(c.state.queued.front().unwrap(), "queued stays");
        assert!(c.state.entries.is_empty());
    }
}

#[test]
fn double_escape_requires_two_unmodified_presses_within_the_window() {
    let mut c = ready();
    c.paste("keep".into());
    esc(&mut c);
    let until = c.state.escape_confirmation.unwrap();
    for kind in [KeyEventKind::Release, KeyEventKind::Repeat] {
        c.key(KeyEvent::new_with_kind(
            KeyCode::Esc,
            KeyModifiers::NONE,
            kind,
        ));
        assert_eq!(c.state.escape_confirmation, Some(until));
        assert_eq!(c.state.editor.lines(), &["keep"]);
    }
    c.state.escape_confirmation = Some(Instant::now() - Duration::from_millis(1));
    esc(&mut c);
    assert_eq!(c.state.editor.lines(), &["keep"]);
    assert!(c.state.escape_confirmation.unwrap() > until);
    c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::ALT));
    assert!(c.state.escape_confirmation.is_none());
    esc(&mut c);
    assert_eq!(c.state.editor.lines(), &["keep"]);
    c.state.escape_confirmation = Some(Instant::now() - Duration::from_millis(1));
    c.tick();
    assert!(c.state.escape_confirmation.is_none());
}

#[test]
fn other_input_and_conversation_transitions_disarm_double_escape() {
    for intervention in 0..5 {
        let mut c = rewind_ready();
        c.paste("keep".into());
        esc(&mut c);
        match intervention {
            0 => {
                c.key(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE));
            }
            1 => c.paste(String::new()),
            2 => {
                ctrl_c(&mut c);
            }
            3 => {
                c.state.open(Overlay::Help);
                esc(&mut c);
            }
            _ => c.reset_conversation(),
        }
        assert!(c.state.escape_confirmation.is_none());
        esc(&mut c);
        assert_eq!(c.state.editor.lines(), &["keep"]);
    }
}

#[test]
fn escape_consumed_by_cancel_or_dismissal_cannot_start_a_destructive_gesture() {
    let mut c = rewind_ready();
    c.input("working".into());
    c.paste("draft".into());
    assert!(matches!(
        esc(&mut c).as_slice(),
        [Action::Notify {
            method: "session/cancel",
            ..
        }]
    ));
    assert!(esc(&mut c).is_empty());
    assert_eq!(c.state.editor.lines(), &["draft"]);
    reply(&mut c, Pending::Prompt, json!({"stopReason":"cancelled"}));
    esc(&mut c);
    assert_eq!(c.state.editor.lines(), &["draft"]);

    for dismissal in 0..3 {
        let mut c = rewind_ready();
        if dismissal == 0 {
            c.paste("/help".into());
        } else {
            c.paste("keep".into());
        }
        if dismissal == 1 {
            c.state.open(Overlay::Help);
        }
        if dismissal == 2 {
            c.state.search_highlight = "search".into();
        }
        esc(&mut c);
        assert!(c.state.escape_confirmation.is_none());
        esc(&mut c);
        assert!(!c.state.editor.lines().join("\n").is_empty());
        esc(&mut c);
        assert_eq!(c.state.editor.lines(), &[""]);
    }
}

#[test]
fn empty_double_escape_lists_only_real_checkpoints_and_selects_latest() {
    let mut c = rewind_ready();
    esc(&mut c);
    let actions = esc(&mut c);
    assert!(
        matches!(actions.as_slice(), [Action::Request { method:"_aster/session/checkpoints", params, .. }] if params["sessionId"] == "old")
    );
    assert!(c.state.rewind_loading);
    assert_eq!(c.state.overlay, Some(Overlay::Rewind));
    let generation = c.state.conversation_generation;
    reply(
        &mut c,
        Pending::Checkpoints {
            source: "old".into(),
            generation,
        },
        json!({"checkpoints":[{"userMessageIndex":1,"prompt":"second"}]}),
    );
    assert_eq!(c.state.phase, Phase::Ready);
    assert_eq!(c.state.choices().len(), 1);
    assert_eq!(c.state.choices()[0].value, "1");
    assert_eq!(c.state.selected, 0);
    assert_eq!(c.state.entries.len(), 4);
    assert_eq!(c.state.editor.lines(), &[""]);
}

#[test]
fn double_escape_rewind_does_not_flash_welcome_while_loading() {
    use ratatui::{backend::TestBackend, Terminal};

    let mut c = rewind_ready();
    assert!(esc(&mut c).is_empty());
    assert!(matches!(
        esc(&mut c).as_slice(),
        [Action::Request {
            method: "_aster/session/checkpoints",
            ..
        }]
    ));
    let generation = c.state.conversation_generation;
    reply(
        &mut c,
        Pending::Checkpoints {
            source: "old".into(),
            generation,
        },
        json!({"checkpoints":[{"userMessageIndex":1,"prompt":"second"}]}),
    );
    assert!(matches!(
        c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .as_slice(),
        [Action::Request {
            method: "_aster/session/rewind",
            ..
        }]
    ));
    assert!(matches!(
        rewind_response(&mut c).as_slice(),
        [Action::Request {
            method: "session/load",
            ..
        }]
    ));
    assert_eq!(c.state.phase, Phase::Busy);
    assert!(c.state.entries.is_empty());
    for (columns, rows) in [(80, 24), (40, 12)] {
        let mut terminal = Terminal::new(TestBackend::new(columns, rows)).unwrap();
        terminal
            .draw(|frame| {
                let hits = crate::ui::draw(frame, &mut c.state);
                assert!(
                    hits.welcome_rows.is_empty(),
                    "rewind must not display the welcome screen before replay arrives"
                );
            })
            .unwrap();
        let screen: String = terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(screen.contains("Restoring"), "{columns}x{rows}: {screen}");
    }
}

#[test]
fn cancelled_first_message_rewind_keeps_welcome_hidden_through_empty_replay() {
    use ratatui::{backend::TestBackend, Terminal};

    let render = |c: &mut Controller, stage: &str| {
        for (columns, rows) in [(80, 24), (40, 12)] {
            let mut terminal = Terminal::new(TestBackend::new(columns, rows)).unwrap();
            terminal
                .draw(|frame| {
                    assert!(
                        crate::ui::draw(frame, &mut c.state).welcome_rows.is_empty(),
                        "welcome flashed at {stage} ({columns}x{rows})"
                    );
                })
                .unwrap();
        }
    };
    let mut c = ready();
    c.rewind_supported = true;
    c.state.runtime_supported = true;
    c.state.session_id = Some("old".into());
    c.paste("你好".into());
    assert!(matches!(
        c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)).as_slice(),
        [Action::Request { method: "session/prompt", params, .. }]
            if params["prompt"][0]["text"] == "你好"
    ));
    render(&mut c, "first prompt sent");
    assert!(matches!(
        esc(&mut c).as_slice(),
        [Action::Notify {
            method: "session/cancel",
            ..
        }]
    ));
    render(&mut c, "cancellation pending");
    assert!(reply(&mut c, Pending::Prompt, json!({"stopReason":"cancelled"})).is_empty());
    render(&mut c, "cancelled");
    assert!(esc(&mut c).is_empty());
    render(&mut c, "first escape");
    assert!(matches!(
        esc(&mut c).as_slice(),
        [Action::Request {
            method: "_aster/session/checkpoints",
            ..
        }]
    ));
    render(&mut c, "checkpoints pending");
    let generation = c.state.conversation_generation;
    reply(
        &mut c,
        Pending::Checkpoints {
            source: "old".into(),
            generation,
        },
        json!({"checkpoints":[{"userMessageIndex":0,"prompt":"你好"}]}),
    );
    render(&mut c, "checkpoint picker");
    assert!(matches!(
        c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)).as_slice(),
        [Action::Request { method: "_aster/session/rewind", params, .. }]
            if params["userMessageIndex"] == 0
    ));
    render(&mut c, "rewind pending");
    let actions = reply(
        &mut c,
        Pending::Rewind {
            source: "old".into(),
            generation,
        },
        json!({"sessionId":"fork","prompt":"你好"}),
    );
    assert!(matches!(
        actions.as_slice(),
        [Action::Request {
            method: "session/load",
            ..
        }]
    ));
    assert!(c.state.entries.is_empty());
    render(&mut c, "empty replay pending");
    let actions = reply(
        &mut c,
        Pending::Load {
            id: "fork".into(),
            previous: Some("old".into()),
        },
        json!({}),
    );
    assert!(matches!(
        actions.as_slice(),
        [Action::Request {
            method: "session/close",
            ..
        }]
    ));
    assert_eq!(c.state.editor.lines(), &["你好"]);
    render(&mut c, "empty replay committed");
    let mut actions = reply(&mut c, Pending::OldClose("old".into()), json!({}));
    render(&mut c, "old session closed");
    assert_eq!(actions.len(), 1);
    let Action::Request {
        method, pending, ..
    } = actions.pop().unwrap()
    else {
        panic!("expected runtime request");
    };
    assert_eq!(method, "_aster/session/runtime");
    assert!(reply(&mut c, pending, json!({})).is_empty());
    render(&mut c, "runtime refreshed");
    assert_eq!(c.state.session_id.as_deref(), Some("fork"));
    assert_eq!(c.state.editor.lines(), &["你好"]);
    assert_eq!(c.state.phase, Phase::Ready);
    assert!(c.state.queued.is_empty());
    assert!(!c
        .state
        .entries
        .iter()
        .any(|entry| matches!(entry, Entry::User(_))));
}

#[test]
fn rewind_success_replays_before_committing_draft_and_never_auto_sends() {
    let mut c = rewind_ready();
    rewind_choices(&mut c);
    assert_eq!(c.state.choices()[0].value, "1");
    let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(
        matches!(actions.as_slice(), [Action::Request { method:"_aster/session/rewind", params, .. }] if params["userMessageIndex"] == 1 && params["sessionId"] == "old")
    );
    assert_eq!(c.state.entries.len(), 4);
    assert!(
        matches!(rewind_response(&mut c).as_slice(), [Action::Request { method:"session/load", params, .. }] if params["sessionId"] == "fork")
    );
    assert_eq!(c.state.session_id.as_deref(), Some("old"));
    assert_eq!(c.state.editor.lines(), &[""]);
    c.message(json!({"method":"session/update","params":{"sessionId":"fork","update":{"sessionUpdate":"user_message_chunk","content":{"text":"first"}}}}));
    let actions = reply(
        &mut c,
        Pending::Load {
            id: "fork".into(),
            previous: Some("old".into()),
        },
        json!({}),
    );
    assert!(
        matches!(actions.as_slice(), [Action::Request { method:"session/close", params, .. }] if params["sessionId"] == "old")
    );
    assert_eq!(c.state.editor.lines(), &["  second 中文", "next  ", ""]);
    assert_eq!(c.state.session_id.as_deref(), Some("fork"));
    assert!(reply(&mut c, Pending::OldClose("old".into()), json!({})).is_empty());
    assert!(c.state.queued.is_empty());
    assert_eq!(
        c.state
            .entries
            .iter()
            .filter(|e| matches!(e, Entry::User(_)))
            .count(),
        1
    );
    let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(
        matches!(actions.as_slice(), [Action::Request { method:"session/prompt", params, .. }] if params["sessionId"] == "fork" && params["prompt"][0]["text"] == "  second 中文\nnext  \n")
    );
}

#[test]
fn failed_rewind_or_load_keeps_the_original_conversation_and_draft() {
    for during_load in [false, true] {
        let mut c = rewind_ready();
        c.state.title = "original title".into();
        c.state.expanded_entries.insert(0);
        rewind_choices(&mut c);
        c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        let pending = if during_load {
            rewind_response(&mut c);
            c.message(json!({"method":"session/update","params":{"sessionId":"fork","update":{"sessionUpdate":"agent_message_chunk","content":{"text":"partial replay"}}}}));
            Pending::Load {
                id: "fork".into(),
                previous: Some("old".into()),
            }
        } else {
            Pending::Rewind {
                source: "old".into(),
                generation: c.state.conversation_generation,
            }
        };
        c.paste("new draft".into());
        c.state.editor.move_cursor(CursorMove::Back);
        let cursor = c.state.editor.cursor();
        c.registered(42, pending);
        assert!(c
            .message(json!({"id":42,"error":{"message":"could not restore"}}))
            .is_empty());
        assert_eq!(c.state.session_id.as_deref(), Some("old"));
        assert_eq!(c.state.title, "original title");
        assert_eq!(c.state.editor.lines(), &["new draft"]);
        assert_eq!(c.state.editor.cursor(), cursor);
        assert_eq!(
            c.state
                .entries
                .iter()
                .filter(|e| matches!(e, Entry::User(_)))
                .count(),
            2
        );
        assert!(c
            .state
            .entries
            .iter()
            .any(|e| matches!(e, Entry::Assistant(s) if s == "second reply")));
        assert!(!c
            .state
            .entries
            .iter()
            .any(|e| matches!(e, Entry::Assistant(s) if s == "partial replay")));
        assert_eq!(c.state.expanded_entries, HashSet::from([0]));
        assert!(c.rewind_prompt.is_none());
    }
}

#[test]
fn new_typing_during_rewind_keeps_both_drafts_with_the_recalled_one_paused() {
    let mut c = rewind_ready();
    rewind_choices(&mut c);
    c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    rewind_response(&mut c);
    c.paste("typed during restore".into());
    c.state.editor.move_cursor(CursorMove::Back);
    let cursor = c.state.editor.cursor();
    reply(
        &mut c,
        Pending::Load {
            id: "fork".into(),
            previous: Some("old".into()),
        },
        json!({}),
    );
    assert!(reply(&mut c, Pending::OldClose("old".into()), json!({})).is_empty());
    assert_eq!(c.state.editor.lines(), &["typed during restore"]);
    assert_eq!(c.state.editor.cursor(), cursor);
    assert_eq!(c.state.queued.front().unwrap(), "  second 中文\nnext  \n");
    assert!(c.state.queue_paused);
    assert!(c.state.editor.undo());
    assert_eq!(c.state.editor.lines(), &[""]);
}

#[test]
fn rewind_blocks_pending_queue_and_never_overwrites_an_existing_draft() {
    let mut c = rewind_ready();
    c.state.queued.push_back("pending".into());
    assert!(c.input("/rewind".into()).is_empty());
    assert_eq!(c.state.overlay, Some(Overlay::Queue));
    assert!(c.state.queue_paused);
    c.state.queued.clear();
    rewind_choices(&mut c);
    // Closing the picker and typing while its request is in flight can
    // leave a new composer draft when the user opens the picker again.
    c.state.editor.insert_str("keep draft");
    assert!(c
        .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .is_empty());
    assert_eq!(c.state.editor.lines(), &["keep draft"]);
    assert_eq!(c.state.session_id.as_deref(), Some("old"));
}

#[test]
fn stale_rewind_responses_cannot_switch_another_conversation() {
    for pending in [
        Pending::Checkpoints {
            source: "old".into(),
            generation: 0,
        },
        Pending::Rewind {
            source: "old".into(),
            generation: 0,
        },
    ] {
        let mut c = rewind_ready();
        c.state.conversation_generation = 1;
        c.state.session_id = Some("another".into());
        c.state.editor.insert_str("kept");
        assert!(reply(
            &mut c,
            pending,
            json!({"sessionId":"fork","prompt":"stale","checkpoints":[]})
        )
        .is_empty());
        assert_eq!(c.state.session_id.as_deref(), Some("another"));
        assert_eq!(c.state.editor.lines(), &["kept"]);
        assert_eq!(c.state.entries.len(), 4);
    }
}

#[test]
fn unsupported_backend_and_missing_checkpoints_do_not_fake_a_rewind() {
    let mut c = ready();
    c.state.session_id = Some("old".into());
    esc(&mut c);
    assert!(esc(&mut c).is_empty());
    assert_eq!(c.state.overlay, None);
    assert!(c.state.entries.iter().any(
        |e| matches!(e, Entry::Notice { error:true, text } if text.contains("does not support"))
    ));
    c.rewind_supported = true;
    c.input("/rewind".into());
    let generation = c.state.conversation_generation;
    reply(
        &mut c,
        Pending::Checkpoints {
            source: "old".into(),
            generation,
        },
        json!({"checkpoints":[]}),
    );
    assert_eq!(c.state.overlay, Some(Overlay::Rewind));
    assert!(c.state.choices().is_empty());
    assert!(c
        .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .is_empty());
}

#[test]
fn exit_while_fork_is_pending_closes_source_without_loading_fork() {
    let mut c = rewind_ready();
    rewind_choices(&mut c);
    c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(c.quit().is_empty());
    assert!(
        matches!(rewind_response(&mut c).as_slice(), [Action::Request { method:"session/close", params, pending:Pending::ExitClose }] if params["sessionId"] == "old")
    );
    assert_eq!(c.state.session_id.as_deref(), Some("old"));
}

fn ctrl_c(c: &mut Controller) -> Vec<Action> {
    c.key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
}

#[test]
fn keymap_ctrl_d_keeps_empty_input_open_and_ctrl_q_still_quits() {
    for working in [false, true] {
        let mut c = ready();
        c.state.session_id = Some("saved".into());
        if working {
            c.input("work".into());
            c.input("queued".into());
        }
        assert_eq!(c.state.editor.lines(), &[""]);
        assert!(c
            .key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL))
            .is_empty());
        assert!(!c.is_exiting());
        assert!(!c.cancelled);
        assert!(!c.state.queue_paused);
        assert_eq!(
            c.state.phase,
            if working { Phase::Busy } else { Phase::Ready }
        );
        assert_eq!(c.state.queued.len(), usize::from(working));

        let actions = c.key(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL));
        assert!(c.is_exiting());
        if working {
            assert!(matches!(
                actions.as_slice(),
                [Action::Notify {
                    method: "session/cancel",
                    ..
                }]
            ));
        } else {
            assert!(matches!(
                actions.as_slice(),
                [Action::Request {
                    method: "session/close",
                    pending: Pending::ExitClose,
                    ..
                }]
            ));
        }
    }
}

#[test]
fn keymap_double_ctrl_c_confirms_exit_without_clearing_drafts_or_panels() {
    for overlay in [
        None,
        Some(Overlay::Commands),
        Some(Overlay::Queue),
        Some(Overlay::Search),
    ] {
        let mut c = ready();
        c.state.editor.insert_str("draft 中文");
        c.state.editor.move_cursor(CursorMove::Back);
        c.state.overlay = overlay;
        c.state.query = "filter".into();
        let cursor = c.state.editor.cursor();
        let status = c.state.status.clone();
        assert!(ctrl_c(&mut c).is_empty());
        assert!(!c.exiting);
        assert_eq!(c.state.editor.lines(), &["draft 中文"]);
        assert_eq!(c.state.editor.cursor(), cursor);
        assert_eq!(c.state.overlay, overlay);
        assert_eq!(c.state.query, "filter");
        assert_eq!(c.state.status, status);
        assert!(c.state.exit_confirmation.is_some());
        assert!(matches!(ctrl_c(&mut c).as_slice(), [Action::Exit]));
        assert!(c.state.exit_confirmation.is_none());
    }
}

#[test]
fn keymap_first_ctrl_c_does_not_interrupt_work_or_startup() {
    let mut c = Controller::new(
        State::new("C:/work".into(), "test".into(), false),
        None,
        false,
    );
    assert!(ctrl_c(&mut c).is_empty());
    assert!(!c.exiting);
    assert_eq!(c.state.phase, Phase::Connecting);
    assert!(matches!(ctrl_c(&mut c).as_slice(), [Action::Exit]));

    let mut c = ready();
    c.state.session_id = Some("saved".into());
    c.input("work".into());
    c.input("queued".into());
    assert!(ctrl_c(&mut c).is_empty());
    assert!(!c.cancelled);
    assert!(!c.exiting);
    assert!(!c.state.queue_paused);
    assert_eq!(c.state.phase, Phase::Busy);
    assert!(matches!(
        ctrl_c(&mut c).as_slice(),
        [Action::Notify {
            method: "session/cancel",
            ..
        }]
    ));
    assert!(c.exiting);
    assert!(c.state.queue_paused);
}

#[test]
fn keymap_exit_confirmation_expires_and_ignores_releases_and_repeats() {
    let mut c = ready();
    assert!(ctrl_c(&mut c).is_empty());
    let until = c.state.exit_confirmation.unwrap();
    for kind in [KeyEventKind::Release, KeyEventKind::Repeat] {
        let mut key = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        key.kind = kind;
        assert!(c.key(key).is_empty());
        assert!(!c.exiting);
        assert_eq!(c.state.exit_confirmation, Some(until));
    }
    c.state.exit_confirmation = Some(Instant::now() - Duration::from_millis(1));
    assert!(c.tick().is_empty());
    assert!(c.state.exit_confirmation.is_none());
    assert!(ctrl_c(&mut c).is_empty());
    // Expiry is checked at the key boundary, even before another timer tick.
    c.state.exit_confirmation = Some(Instant::now() - Duration::from_millis(1));
    assert!(ctrl_c(&mut c).is_empty());
    assert!(!c.exiting);
    assert!(matches!(ctrl_c(&mut c).as_slice(), [Action::Exit]));
}

#[test]
fn keymap_typing_pasting_and_escape_cancel_the_exit_confirmation() {
    for input in 0..4 {
        let mut c = ready();
        ctrl_c(&mut c);
        match input {
            0 => {
                c.key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE));
            }
            1 => c.paste("pasted".into()),
            2 => {
                c.key(KeyEvent::new(
                    KeyCode::Char('c'),
                    KeyModifiers::CONTROL | KeyModifiers::ALT,
                ));
            }
            _ => {
                c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
            }
        }
        assert!(c.state.exit_confirmation.is_none());
        assert!(ctrl_c(&mut c).is_empty());
        assert!(!c.exiting);
    }
}

#[test]
fn keymap_backend_completion_does_not_reset_exit_confirmation() {
    let mut c = ready();
    c.state.session_id = Some("saved".into());
    c.input("work".into());
    ctrl_c(&mut c);
    let confirmation = c.state.exit_confirmation;
    assert!(reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"})).is_empty());
    assert_eq!(c.state.phase, Phase::Ready);
    assert_eq!(c.state.exit_confirmation, confirmation);
    assert!(matches!(
        ctrl_c(&mut c).as_slice(),
        [Action::Request {
            pending: Pending::ExitClose,
            ..
        }]
    ));
}

#[test]
fn keymap_escape_cancels_work_and_keeps_draft_and_queue() {
    let mut c = ready();
    c.state.session_id = Some("saved".into());
    c.input("work".into());
    c.input("queued".into());
    c.state.editor.insert_str("keep this draft");
    assert!(matches!(
        c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
            .as_slice(),
        [Action::Notify {
            method: "session/cancel",
            ..
        }]
    ));
    assert!(!c.exiting);
    assert_eq!(c.state.phase, Phase::Cancelling);
    assert_eq!(c.state.editor.lines(), &["keep this draft"]);
    assert!(c.state.exit_confirmation.is_none());
    assert!(c
        .key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL))
        .is_empty());
    assert!(!c.state.queue_paused);
    assert_eq!(c.state.queued.len(), 1);
}

#[test]
fn keymap_stalled_cancellation_only_exits_when_the_user_confirms() {
    let mut c = ready();
    c.state.session_id = Some("saved".into());
    c.input("work".into());
    c.cancel();
    c.deadline = Some(Instant::now() - Duration::from_millis(1));
    assert!(c.tick().is_empty());
    assert!(!c.exiting);
    assert!(c.fatal_error.is_none());
    assert!(ctrl_c(&mut c).is_empty());
    assert!(!c.exiting);
    assert!(matches!(ctrl_c(&mut c).as_slice(), [Action::Exit]));
    assert!(c.exiting);
}

#[test]
fn cancellation_deadline_keeps_the_ui_open_and_the_queue_paused() {
    let mut c = ready();
    c.state.session_id = Some("saved-session".into());
    c.input("first".into());
    c.input("second".into());
    assert!(c.deadline.is_none());

    let before = Instant::now();
    assert!(matches!(
        c.cancel().as_slice(),
        [Action::Notify {
            method: "session/cancel",
            ..
        }]
    ));
    let deadline = c.deadline.expect("cancelling must have a time bound");
    assert!(deadline >= before + Duration::from_secs(20));
    assert!(deadline <= Instant::now() + Duration::from_secs(20));
    assert_eq!(c.state.phase, Phase::Cancelling);
    assert!(c.cancel().is_empty());
    assert_eq!(c.deadline, Some(deadline));
    assert!(c.tick().is_empty());
    c.state.editor.insert_str("Unsent draft");

    // Advance the existing deadline instead of sleeping for the grace period.
    c.deadline = Some(Instant::now() - Duration::from_millis(1));
    assert!(c.tick().is_empty());
    assert_eq!(c.state.phase, Phase::Cancelling);
    assert!(c.fatal_error.is_none());
    assert!(c.deadline.is_none());
    assert_eq!(c.state.editor.lines(), &["Unsent draft"]);
    assert!(c.state.queue_paused);
    assert_eq!(
        c.state.queued.front().map(MessageDraft::as_str),
        Some("second")
    );
    assert!(c.continue_queue().is_empty());
    assert!(c.state.entries.iter().any(|entry| matches!(entry,
        Entry::Notice { text, .. } if text.contains("still stopping") && text.contains("Ctrl+C"))));
    let notice_count = c.state.entries.len();
    assert!(c.tick().is_empty());
    assert_eq!(c.state.entries.len(), notice_count);
    assert!(reply(&mut c, Pending::Prompt, json!({"stopReason":"cancelled"})).is_empty());
    assert_eq!(c.state.phase, Phase::Ready);
    assert!(c.state.queue_paused);
    // A late terminal result restores normal session closing, not forced exit.
    assert!(matches!(
        c.quit().as_slice(),
        [Action::Request {
            pending: Pending::ExitClose,
            ..
        }]
    ));
}

#[test]
fn warmup_recall_does_not_cancel_or_extend_background_preparation() {
    for remaining in [Duration::from_secs(2), Duration::from_secs(60)] {
        let mut c = ready();
        c.input("first".into());
        let existing = Instant::now() + remaining;
        c.deadline = Some(existing);
        assert!(c.cancel().is_empty());
        let deadline = c.deadline.expect("preparation must have a time bound");
        assert_eq!(deadline, existing);
        assert_eq!(c.state.editor.lines(), &["first"]);
        assert!(c.state.queued.is_empty());
        assert!(!c.cancelled);
        assert!(c.cancel().is_empty());
        assert_eq!(c.deadline, Some(deadline));
        c.deadline = Some(Instant::now() - Duration::from_millis(1));
        assert!(c.tick().is_empty());
        assert_eq!(c.state.phase, Phase::Preparing);
        assert!(c.fatal_error.is_none());
        assert!(c.deadline.is_none());
    }
}

#[test]
fn cancellation_deadline_clears_on_terminal_result_and_does_not_affect_the_next_prompt() {
    for response in [
        json!({"id":1,"result":{"stopReason":"cancelled"}}),
        json!({"id":1,"result":{"stopReason":"end_turn"}}),
        json!({"id":1,"error":{"message":"provider stopped"}}),
    ] {
        let mut c = ready();
        c.state.session_id = Some("s".into());
        c.input("first".into());
        c.registered(1, Pending::Prompt);
        c.cancel();
        assert!(c.deadline.is_some());
        assert!(c.message(response).is_empty());
        assert_eq!(c.state.phase, Phase::Ready);
        assert!(c.deadline.is_none());
        assert!(c.tick().is_empty());

        assert!(matches!(
            c.input("next".into()).as_slice(),
            [Action::Request {
                pending: Pending::Prompt,
                ..
            }]
        ));
        assert!(!c.cancelled);
        assert!(c.deadline.is_none());
        assert!(matches!(c.cancel().as_slice(), [Action::Notify { .. }]));
        assert!(c.deadline.is_some());
    }
}

#[test]
fn warmup_recalled_message_is_not_sent_when_preparation_finishes() {
    let mut c = ready();
    c.input("first".into());
    c.cancel();
    assert!(c.deadline.is_some());
    assert!(reply(&mut c, Pending::Prepare, json!({"sessionId":"s"})).is_empty());
    assert_eq!(c.state.phase, Phase::Ready);
    assert!(c.deadline.is_none());
    assert_eq!(c.state.session_id.as_deref(), Some("s"));
    assert!(matches!(
        c.input("next".into()).as_slice(),
        [Action::Request {
            pending: Pending::Prompt,
            ..
        }]
    ));
    assert!(!c.cancelled);
    assert!(c.deadline.is_none());
}

#[test]
fn cancellation_deadline_is_not_extended_by_quit_or_repeated_cancellation() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("first".into());
    c.cancel();
    let earlier = Instant::now() + Duration::from_secs(2);
    c.deadline = Some(earlier);
    assert!(c.quit().is_empty());
    assert_eq!(c.deadline, Some(earlier));
    assert!(c.cancel().is_empty());
    assert!(c.quit().is_empty());
    assert_eq!(c.deadline, Some(earlier));
    c.deadline = Some(Instant::now() - Duration::from_millis(1));
    assert!(matches!(c.tick().as_slice(), [Action::Exit]));
    assert!(c
        .fatal_error
        .as_deref()
        .unwrap()
        .contains("Closing timed out"));
}

#[test]
fn shutdown_waits_for_cancelled_prompt_then_closes_session() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("work".into());
    assert!(matches!(
        &c.quit()[0],
        Action::Notify {
            method: "session/cancel",
            ..
        }
    ));
    assert!(c.state.busy());
    assert!(c.quit().is_empty());
    let actions = reply(&mut c, Pending::Prompt, json!({"stopReason":"cancelled"}));
    assert!(matches!(
        &actions[0],
        Action::Request {
            pending: Pending::ExitClose,
            ..
        }
    ));
    assert!(matches!(
        reply(&mut c, Pending::ExitClose, json!({}))[0],
        Action::Exit
    ));
}
#[test]
fn pagination_resolves_exact_id_over_prefix_and_updates_commands() {
    let mut c = ready();
    c.list(ListPurpose::Resume("s".into()));
    let actions = reply(
        &mut c,
        Pending::List(ListPurpose::Resume("s".into())),
        json!({"sessions":[{"sessionId":"s-more"}],"nextCursor":"2"}),
    );
    assert!(matches!(&actions[0],Action::Request{params,..} if params["cursor"]=="2"));
    let actions = reply(
        &mut c,
        Pending::List(ListPurpose::Resume("s".into())),
        json!({"sessions":[{"sessionId":"s"}]}),
    );
    assert!(matches!(&actions[0],Action::Request{pending:Pending::Load{id,..},..} if id=="s"));
    update(
        &mut c,
        json!({"sessionUpdate":"available_commands_update","availableCommands":[{"name":"compact","description":"Compact context"}]}),
    );
    assert!(c.state.commands.iter().any(|v| v.name == "/compact"));
}
#[test]
fn multiline_paste_is_not_submitted_and_cjk_backspace_is_safe() {
    let mut c = ready();
    c.paste("你好\r\n世界\x1b[2J".into());
    assert!(c.state.entries.is_empty());
    assert_eq!(c.state.editor.lines(), &["你好", "世界"]);
    c.key(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["你好", "世"]);
}

#[test]
fn input_regression_arrows_recall_sent_messages_and_restore_draft() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    for text in ["first message", "第二条消息"] {
        c.paste(text.into());
        c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    }
    c.paste("unsent draft".into());
    c.state.editor.move_cursor(CursorMove::Jump(0, 3));
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["第二条消息"]);
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["first message"]);
    c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["第二条消息"]);
    c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["unsent draft"]);
    assert_eq!(c.state.editor.cursor(), (0, 3));
    assert!(c.state.editor.undo());
    assert_eq!(c.state.editor.lines(), &[""]);
}

#[test]
fn fresh_controller_recalls_submitted_input_without_resuming_session() {
    let workspace = tempfile::tempdir().unwrap();
    let store = InputHistory::for_workspace(workspace.path());
    {
        let mut first = ready();
        first.attach_history(store.clone());
        first.paste("  中文\nprevious prompt  \n".into());
        first.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        reply(&mut first, Pending::Prepare, json!({"sessionId":"s"}));
        first.paste("do not persist this draft".into());
    }
    let mut restarted = ready();
    restarted.attach_history(store);
    restarted.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(
        restarted.state.editor.lines(),
        &["  中文", "previous prompt  ", ""]
    );
    assert!(restarted.state.entries.is_empty());
    assert!(restarted.state.session_id.is_none());
}

#[test]
fn builtin_commands_are_persisted_and_recalled_after_restart() {
    let workspace = tempfile::tempdir().unwrap();
    let store = InputHistory::for_workspace(workspace.path());
    let mut first = ready();
    first.attach_history(store.clone());

    assert!(first.input("/help".into()).is_empty());
    assert_eq!(store.load().unwrap(), ["/help"]);

    let mut restarted = ready();
    restarted.attach_history(store);
    restarted.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(restarted.state.editor.lines(), &["/help"]);
}

#[test]
fn legacy_input_history_bootstrap_is_persisted_without_replaying_conversation() {
    let workspace = tempfile::tempdir().unwrap();
    let store = InputHistory::for_workspace(workspace.path());
    let mut c = ready();
    c.attach_history(store.clone());
    let actions = c.list(ListPurpose::Browse);
    assert!(matches!(&actions[0], Action::Request { params, .. }
        if params["_meta"]["aster"]["includeInputHistory"] == true));
    reply(
        &mut c,
        Pending::List(ListPurpose::Browse),
        json!({"sessions":[],
        "_meta":{"aster":{"inputHistory":["old input", "  latest\ninput  "]}}}),
    );
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["  latest", "input  "]);
    assert!(c.state.entries.is_empty());
    assert!(c.state.session_id.is_none());
    let mut next = ready();
    next.attach_history(store);
    let actions = next.list(ListPurpose::Browse);
    assert!(matches!(&actions[0], Action::Request { params, .. } if params.get("_meta").is_none()));
    next.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(next.state.editor.lines(), &["  latest", "input  "]);
}

#[test]
fn timed_out_history_import_retries_after_sending_and_preserves_recall() {
    let workspace = tempfile::tempdir().unwrap();
    let store = InputHistory::for_workspace(workspace.path());
    let mut c = Controller::new(
        State::new("C:/work".into(), "test".into(), false),
        None,
        false,
    );
    c.attach_history(store.clone());
    assert!(c.input("first question".into()).is_empty());
    let actions = initialize_reply(&mut c);
    let [Action::Request {
        pending: prepare, ..
    }, Action::Request {
        pending: import, ..
    }] = actions.as_slice()
    else {
        panic!("expected concurrent preparation and import: {actions:?}");
    };
    c.registered(2, import.clone());
    assert!(reply(&mut c, prepare.clone(), json!({"sessionId":"s"})).is_empty());
    c.deadline = Some(Instant::now());
    assert_eq!(prompt_text(&c.tick()), "first question");
    reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));

    c.paste("unsent input".into());
    c.history_move(true);
    assert_eq!(c.state.editor.lines(), &["first question"]);
    let listing = c.list(ListPurpose::Browse);
    assert!(matches!(&listing[0], Action::Request { params, .. }
        if params["_meta"]["aster"]["includeInputHistory"] == true));
    reply(
        &mut c,
        Pending::List(ListPurpose::Browse),
        json!({"sessions":[], "_meta":{"aster":{"inputHistory":["old question","first question"]}}}),
    );
    assert_eq!(store.load().unwrap(), ["old question", "first question"]);
    c.history_move(true);
    assert_eq!(c.state.editor.lines(), &["old question"]);
    c.history_move(false);
    assert_eq!(c.state.editor.lines(), &["first question"]);
    c.history_move(false);
    assert_eq!(c.state.editor.lines(), &["unsent input"]);
}

#[test]
fn history_storage_error_does_not_block_submitting_or_memory_recall() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::write(workspace.path().join(".aster"), "not a directory").unwrap();
    let mut c = ready();
    c.attach_history(InputHistory::for_workspace(workspace.path()));
    let actions = c.input("still send this".into());
    assert!(matches!(
        &actions[0],
        Action::Request {
            method: "session/new",
            ..
        }
    ));
    assert_eq!(
        prompt_text(&reply(&mut c, Pending::Prepare, json!({"sessionId":"s"}))),
        "still send this"
    );
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["still send this"]);
    assert!(c
        .state
        .entries
        .iter()
        .any(|entry| matches!(entry, Entry::Notice { error: true, .. })));
}

#[test]
fn input_regression_ctrl_v_requests_system_clipboard() {
    for overlay in [None, Some(Overlay::Search), Some(Overlay::Commands)] {
        for key in [
            KeyEvent::new(KeyCode::Char('v'), KeyModifiers::CONTROL),
            KeyEvent::new(
                KeyCode::Char('V'),
                KeyModifiers::CONTROL | KeyModifiers::SHIFT,
            ),
            KeyEvent::new(KeyCode::Insert, KeyModifiers::SHIFT),
        ] {
            let mut c = ready();
            c.paste("draft".into());
            c.state.overlay = overlay;
            c.state.query = "query".into();
            assert!(matches!(c.key(key).as_slice(), [Action::PasteClipboard]));
            assert_eq!(c.state.editor.lines(), &["draft"]);
            assert_eq!(c.state.query, "query");
            assert!(c.state.entries.is_empty());
            let release = KeyEvent {
                kind: KeyEventKind::Release,
                ..key
            };
            assert!(c.key(release).is_empty());
        }
    }
}

#[test]
fn input_regression_history_yields_to_visual_navigation_and_selection() {
    use ratatui::{backend::TestBackend, Terminal};
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("old".into());
    reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    c.paste("abcdefghi\nsecond".into());
    let mut terminal = Terminal::new(TestBackend::new(4, 6)).unwrap();
    terminal
        .draw(|frame| {
            crate::composer::draw(
                frame,
                frame.area(),
                &mut c.state.editor,
                &mut c.state.composer,
                true,
            );
        })
        .unwrap();
    c.state.editor.move_cursor(CursorMove::Jump(0, 6));
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.cursor(), (0, 2));
    assert_eq!(c.state.editor.lines(), &["abcdefghi", "second"]);
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::SHIFT));
    assert_eq!(c.state.editor.lines(), &["abcdefghi", "second"]);
    assert!(c.state.editor.is_selecting());
    c.state.editor.cancel_selection();
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["old"]);
    c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["abcdefghi", "second"]);
    assert_eq!(c.state.editor.cursor(), (0, 2));
}

#[test]
fn input_regression_editing_recalled_history_keeps_the_new_draft() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("old".into());
    reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    c.paste(" edited".into());
    c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["old edited"]);
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["old"]);
    c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["old edited"]);
    assert_eq!(c.history, ["old"]);
}

#[test]
fn input_regression_history_includes_resumed_messages() {
    let mut c = ready();
    c.resume("s".into());
    update(
        &mut c,
        json!({"sessionUpdate":"user_message_chunk", "content":{"type":"text", "text":"restored input"}}),
    );
    update(
        &mut c,
        json!({"sessionUpdate":"agent_message_chunk", "content":{"type":"text", "text":"answer"}}),
    );
    reply(
        &mut c,
        Pending::Load {
            id: "s".into(),
            previous: None,
        },
        json!({}),
    );
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["restored input"]);
}

#[test]
fn input_regression_queued_submission_preserves_history_draft() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("first".into());
    c.input("queued".into());
    c.paste("original draft".into());
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["first"]);
    reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    assert!(c.state.busy());
    c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["original draft"]);
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["queued"]);
}
#[test]
fn diff_shows_changed_lines_with_context() {
    let value = diff(
        &json!({"path":"main.py","oldText":"first\nold\nlast\n","newText":"first\nnew\nlast\n"}),
    );
    assert!(value.contains("-old\n+new"));
    assert!(value.contains(" first"));
    assert!(value.contains(" last"));
}

#[test]
fn sending_pasted_code_preserves_indentation_and_trailing_newlines() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    let text = "    return value  \n\n";
    let actions = c.input(text.into());
    assert!(
        matches!(&actions[0], Action::Request {params,..} if params["prompt"][0]["text"]==text)
    );
}

#[test]
fn removed_monitor_commands_are_rejected_without_sending_a_prompt() {
    for (text, command) in [
        ("/dev", "/dev"),
        ("/dev on", "/dev"),
        ("/dev off", "/dev"),
        ("/perf", "/perf"),
    ] {
        let mut c = ready();
        c.state.session_id = Some("s".into());
        c.paste(text.into());
        assert!(c.state.slash_choices().is_empty());
        assert!(c
            .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .is_empty());
        assert!(c.pending.is_empty());
        assert!(c.state.queued.is_empty());
        assert!(c.state.overlay.is_none());
        assert_eq!(c.state.phase, Phase::Ready);
        assert!(matches!(
            c.state.entries.as_slice(),
            [Entry::Notice { text, error: true }]
                if text == &format!("Unknown command: {command}. Use /help or Ctrl+K.")
        ));
    }
}

#[test]
fn slash_picker_transitions_to_arguments_without_submitting() {
    let mut c = ready();
    for ch in "/resume ".chars() {
        c.key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
    }
    assert!(c.state.overlay.is_none());
    assert_eq!(c.state.editor.lines(), &["/resume "]);
    assert!(c.pending.is_empty());
}

#[test]
fn inline_slash_suggestions_keep_draft_and_tab_adds_arguments() {
    let mut c = ready();
    for ch in "/res".chars() {
        c.key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
    }
    assert_eq!(c.state.editor.lines(), &["/res"]);
    assert_eq!(
        c.state
            .slash_choices()
            .iter()
            .map(|choice| choice.value.as_str())
            .collect::<Vec<_>>(),
        ["/resume"]
    );
    c.key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["/resume "]);
    assert!(c.state.slash_choices().is_empty());
    assert!(c.pending.is_empty());
}

#[test]
fn inline_slash_navigation_and_escape_preserve_typed_command() {
    let mut c = ready();
    c.state.commands.push(Command {
        name: "/reset".into(),
        description: "Reset this view".into(),
        ..Command::default()
    });
    c.key(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE));
    assert_eq!(c.state.slash_choices().len(), c.state.commands.len());
    c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(c.state.slash_selected, 1);
    c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(c.state.slash_choices().is_empty());
    assert_eq!(c.state.editor.lines(), &["/"]);
    c.key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE));
    assert!(!c.state.slash_choices().is_empty());
}

#[test]
fn inline_slash_enter_executes_selected_command_without_opening_modal() {
    for (input, selected, expected) in [
        ("/compact", 0, "/compact"),
        ("/comp", 0, "/compact"),
        ("/comp", 1, "/compare"),
    ] {
        let mut c = ready();
        for name in ["/compact", "/compare"] {
            c.state.commands.push(Command {
                name: name.into(),
                ..Command::default()
            });
        }
        for ch in input.chars() {
            c.key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        for _ in 0..selected {
            c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        }
        assert_eq!(c.state.slash_choices()[selected].value, expected);
        let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(c.state.overlay.is_none());
        assert!(matches!(
            actions.first(),
            Some(Action::Request {
                method: "session/new",
                pending: Pending::Prepare,
                ..
            })
        ));
        assert_eq!(
            c.state.queued.front().map(MessageDraft::as_str),
            Some(expected)
        );
        assert!(c.state.editor.lines().is_empty() || c.state.editor.lines() == [""]);
    }
}

#[test]
fn inline_model_prefix_enters_model_settings_instead_of_being_rejected() {
    let mut c = ready();
    c.state.runtime_supported = true;
    for ch in "/mod".chars() {
        c.key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
    }
    assert!(c
        .state
        .slash_choices()
        .iter()
        .any(|choice| choice.value == "/model"));
    let _actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(c.state.overlay, Some(Overlay::Models));
    assert!(!c.state.entries.iter().any(
        |entry| matches!(entry, Entry::Notice { text, .. } if text.contains("Unknown command: /mod"))
    ));
}

#[test]
fn ctrl_x_opens_help_without_affecting_a_slash_draft() {
    let mut c = ready();
    c.key(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE));
    c.key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::CONTROL));
    assert_eq!(c.state.overlay, Some(Overlay::Help));
    c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["/"]);
}

#[test]
fn busy_slash_selection_preserves_draft_and_escape_does_not_cancel_request() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("working".into());
    c.paste("/ne".into());
    assert!(c.choose_slash(0).is_empty());
    assert_eq!(c.state.editor.lines(), &["/ne"]);
    assert!(c.state.queued.is_empty());
    assert_eq!(c.state.phase, Phase::Busy);
    assert!(c
        .key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
        .is_empty());
    assert_eq!(c.state.phase, Phase::Busy);
    assert!(!c.cancelled);
    assert!(c.state.slash_dismissed);
    c.key(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE));
    assert!(!c.state.slash_choices().is_empty());
}

#[test]
fn slash_draft_is_independent_of_search_and_modal_command_filter() {
    let mut c = ready();
    c.paste("/res".into());
    let cursor = c.state.editor.cursor();
    c.key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL));
    c.paste("Chinese 中文".into());
    assert!(c.state.slash_choices().is_empty());
    assert_eq!(c.state.query, "Chinese 中文");
    c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["/res"]);
    assert_eq!(c.state.editor.cursor(), cursor);
    assert_eq!(c.state.slash_choices()[0].value, "/resume");
    c.key(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL));
    c.paste("tool".into());
    assert_eq!(c.state.choices()[0].value, "/tools");
    c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["/res"]);
}

#[test]
fn command_palette_preserves_nonempty_draft_cursor_and_undo() {
    for (query, key) in [("resume", KeyCode::Char(' ')), ("custom", KeyCode::Enter)] {
        let mut c = ready();
        c.state.commands.push(Command {
            name: "/custom".into(),
            description: "Custom command".into(),
            ..Command::default()
        });
        c.paste("important unsent draft\n中文".into());
        c.state.editor.move_cursor(CursorMove::Head);
        c.paste("edited ".into());
        let draft = c.state.editor.lines().to_vec();
        let cursor = c.state.editor.cursor();

        c.key(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL));
        c.paste(query.into());
        assert!(c.key(KeyEvent::new(key, KeyModifiers::NONE)).is_empty());
        assert_eq!(c.state.editor.lines(), draft);
        assert_eq!(c.state.editor.cursor(), cursor);
        assert_eq!(c.state.overlay, Some(Overlay::Commands));
        assert!(c.state.status.contains("current draft"));

        c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(c.state.editor.lines(), draft);
        assert_eq!(c.state.editor.cursor(), cursor);
        assert!(c.state.editor.undo());
        assert_eq!(c.state.editor.lines(), &["important unsent draft", "中文"]);
    }
}

#[test]
fn command_palette_fills_empty_composer() {
    for (query, key) in [("resume", KeyCode::Char(' ')), ("custom", KeyCode::Enter)] {
        let mut c = ready();
        c.state.commands.push(Command {
            name: "/custom".into(),
            description: "Custom command".into(),
            ..Command::default()
        });
        c.key(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL));
        c.paste(query.into());
        assert!(c.key(KeyEvent::new(key, KeyModifiers::NONE)).is_empty());
        assert_eq!(c.state.editor.lines(), &[format!("/{query} ")]);
        assert!(c.state.overlay.is_none());
    }
}

#[test]
fn slash_arguments_and_multiline_paste_are_sent_without_completion_rewriting() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.state.commands.push(Command {
        name: "/compact".into(),
        description: "Compact context".into(),
        ..Command::default()
    });
    let text = "/compact 保留中文\n    code = 1\n";
    c.paste(text.into());
    assert!(c.state.slash_choices().is_empty());
    let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(prompt_text(&actions), text);
    assert!(c.state.queued.is_empty());
}

fn text_skill_commands(c: &mut Controller, names: &[&str]) {
    update(
        c,
        json!({
            "sessionUpdate": "available_commands_update",
            "availableCommands": names.iter().map(|name| json!({
                "name": name,
                "description": "Apply a text skill to the current task",
                "input": {"hint": "[task]"},
                "_meta": {"aster": {"kind": "skill"}}
            })).collect::<Vec<_>>()
        }),
    );
}

#[test]
fn text_skill_waits_for_initial_commands_without_opening_the_browser() {
    for text in [
        "/skill",
        "/SKILL",
        "/review",
        "/review inspect \"two words\"  ",
    ] {
        let mut c = ready();
        c.state.commands_received = false;
        c.state.session_id = Some("s".into());
        c.paste(text.into());
        c.state.attachments.push(polish_attachment("draft.png"));
        let attachments = c.state.attachments.clone();
        assert!(c.state.slash_choices().is_empty());
        assert!(c.choose_slash(0).is_empty());
        assert!(c
            .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .is_empty());
        assert_eq!(c.state.editor.lines(), &[text]);
        assert_eq!(c.state.attachments, attachments);
        assert!(c.state.overlay.is_none());
        assert!(c.pending.is_empty());
        assert!(c.state.queued.is_empty());
        assert!(c.state.entries.iter().any(
            |entry| matches!(entry, Entry::Notice { text, .. } if text.contains("not available yet"))
        ));

        text_skill_commands(&mut c, &["skill", "review"]);
        assert!(c.state.commands_received);
        assert_eq!(c.state.editor.lines(), &[text]);
        if !text.contains(' ') {
            assert!(c
                .key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
                .is_empty());
            assert_eq!(
                c.state.editor.lines(),
                &[format!("{} ", text.to_lowercase())]
            );
        }
        assert_eq!(c.state.attachments, attachments);
        assert!(c.pending.is_empty());
        assert!(c.state.overlay.is_none());
    }
}

#[test]
fn text_skill_unknown_prefix_enter_keeps_the_exact_draft() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    text_skill_commands(&mut c, &["review"]);
    for text in [
        "/skill inspect",
        "/unknown-missing-skill",
        "/unknown-missing-skill  ",
    ] {
        c.set_draft(text);
        assert!(c.state.slash_choices().is_empty());
        assert!(c
            .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .is_empty());
        assert_eq!(c.state.editor.lines(), &[text]);
        assert!(c.state.overlay.is_none());
        assert!(c.pending.is_empty());
        assert!(c.state.queued.is_empty());
    }
    c.set_draft("/skill");
    c.key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["/skills "]);
    assert!(c.state.overlay.is_none());

    c.set_draft("/skill");
    c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(c.state.overlay, Some(Overlay::Skills));
}

#[test]
fn text_skill_completion_fills_the_draft_before_sending() {
    for key in [KeyCode::Tab, KeyCode::Enter] {
        let mut c = ready();
        c.state.session_id = Some("s".into());
        text_skill_commands(&mut c, &["review", "cmd.help"]);
        c.paste("/rev".into());
        assert_eq!(c.state.slash_choices()[0].value, "/review");
        assert!(c.state.slash_choices()[0].label.contains("[task]"));
        assert!(c.key(KeyEvent::new(key, KeyModifiers::NONE)).is_empty());
        assert_eq!(c.state.editor.lines(), &["/review "]);
        assert!(c.state.slash_choices().is_empty());
        assert!(c.state.overlay.is_none());
        assert!(c.pending.is_empty());

        c.paste("inspect the task".into());
        let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(prompt_text(&actions), "/review inspect the task");
    }
}

#[test]
fn text_skill_completion_replaces_only_the_token_and_keeps_attachments() {
    for (text, row, prefix, expected) in [
        (
            "/revOLD inspect \"two words\" C:\\repo\\file.py  \nnext",
            0,
            "/rev",
            "/review inspect \"two words\" C:\\repo\\file.py  \nnext",
        ),
        (
            "first\n检查 $revOLD  后续 \"two words\"  \nlast",
            1,
            "$rev",
            "first\n检查 $review  后续 \"two words\"  \nlast",
        ),
        (
            "first\n检查 $cmd.heOLD  后续\nlast",
            1,
            "$cmd.he",
            "first\n检查 $cmd.help  后续\nlast",
        ),
        ("检查 $rev.  后续", 0, "$rev", "检查 $review.  后续"),
        ("first\n$rev\nlast", 1, "$rev", "first\n$review\nlast"),
    ] {
        for key in [Some(KeyCode::Tab), Some(KeyCode::Enter), None] {
            let mut c = ready();
            text_skill_commands(&mut c, &["review", "cmd.help"]);
            c.paste(text.into());
            let line = &c.state.editor.lines()[row];
            let column = line[..line.find(prefix).unwrap() + prefix.len()]
                .chars()
                .count();
            c.state
                .editor
                .move_cursor(CursorMove::Jump(row as u16, column as u16));
            c.state.attachments.push(polish_attachment("draft.png"));
            let attachments = c.state.attachments.clone();
            assert_eq!(c.state.slash_choices().len(), 1);
            let actions = if let Some(key) = key {
                c.key(KeyEvent::new(key, KeyModifiers::NONE))
            } else {
                c.choose_slash(0)
            };
            assert!(actions.is_empty());
            assert_eq!(c.state.editor.lines().join("\n"), expected);
            assert_eq!(c.state.attachments, attachments);
            assert!(c.state.slash_choices().is_empty());
            assert!(c.state.queued.is_empty());
            assert!(c.pending.is_empty());
            assert!(c.state.editor.undo());
            assert!(c.state.editor.undo());
            assert_eq!(c.state.editor.lines().join("\n"), text);
        }
    }
}

#[test]
fn text_skill_mentions_ignore_unknown_names_escapes_paths_and_code() {
    for text in [
        "$PATH",
        "$reviewer",
        r"literal \$re",
        "url/$re",
        "https://host.invalid?q=$re",
        "word$re",
        "    $re",
        "\t$re",
        " \t$re",
        "  \t$re",
        "`$re",
        "``$re",
        "```python\n$re",
        "~~~python\n$re",
        "~~~python\n> ~~~\n$re",
        "~~~python\n- ~~~\n$re",
        "> ~~~python\n> > ~~~\n> $re",
        "- ~~~python\n  > ~~~\n  $re",
        "first\n~~~\n$re",
        "> ~~~python\n> $re",
        "- ~~~python\n  $re",
        "1. ~~~python\n  $re",
        "> - ~~~python\n>   $re",
        "$review.",
    ] {
        let mut c = ready();
        c.state.session_id = Some("s".into());
        text_skill_commands(&mut c, &["review"]);
        c.paste(text.into());
        assert!(c.state.slash_choices().is_empty(), "{text}");
        let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(prompt_text(&actions), text);
    }
    for text in [
        "`literal` $re",
        "```python\n$literal\n```\n$re",
        "~~~\n$literal\n~~~\n$re",
        "> ~~~\n> $literal\n> ~~~\n$re",
        "- ~~~\n  $literal\n  ~~~\n$re",
        "> - ~~~\n>   $literal\n>   ~~~\n$re",
        "> > ~~~\n> > $literal\n> > ~~~\n$re",
        "literal $",
    ] {
        let mut c = ready();
        text_skill_commands(&mut c, &["review"]);
        c.paste(text.into());
        assert_eq!(c.state.slash_choices()[0].value, "$review", "{text}");
    }
}

#[test]
fn text_skill_picker_keeps_paths_with_a_token_under_the_cursor() {
    for text in ["$re/path", r"$re\path", "first\n$re/path"] {
        let mut c = ready();
        text_skill_commands(&mut c, &["review"]);
        c.paste(text.into());
        let row = c.state.editor.lines().len() - 1;
        c.state.editor.move_cursor(CursorMove::Jump(row as u16, 3));
        assert!(c.state.slash_choices().is_empty(), "{text}");
        assert!(c.choose_slash(0).is_empty());
        assert_eq!(c.state.editor.lines().join("\n"), text);
    }
}

#[test]
fn text_skill_aliases_share_identity_without_duplicate_menu_entries() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    update(
        &mut c,
        json!({
            "sessionUpdate": "available_commands_update",
            "availableCommands": [{
                "name": "review",
                "description": "Review the task",
                "input": {"hint": "[task]"},
                "_meta": {"aster": {
                    "kind": "skill",
                    "aliases": ["cmd.review", "review-id", "", "bad value", "/invalid"]
                }}
            }]
        }),
    );
    assert!(c.state.is_skill_command("/review"));
    assert!(c.state.is_skill_command("/CMD.REVIEW"));
    assert!(c.state.is_known_command("/review-id"));
    c.set_draft("/");
    assert_eq!(c.state.slash_choices().len(), c.state.commands.len());
    c.set_draft("$");
    assert_eq!(c.state.slash_choices().len(), 1);
    assert_eq!(c.state.slash_choices()[0].value, "$review");

    for (text, expected) in [
        ("/cmd.re", "/cmd.review "),
        ("use $cmd.re", "use $cmd.review "),
        ("use $review-i", "use $review-id "),
    ] {
        c.set_draft(text);
        assert_eq!(c.state.slash_choices().len(), 1);
        assert!(c
            .key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
            .is_empty());
        assert_eq!(c.state.editor.lines(), &[expected]);
        assert!(c.pending.is_empty());
    }
    c.set_draft("/CMD.REVIEW inspect the task  ");
    let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(prompt_text(&actions), "/CMD.REVIEW inspect the task  ");

    let mut unicode = ready();
    unicode.state.commands.push(Command {
        name: "/strasse".into(),
        is_skill: true,
        aliases: vec!["/straße".into(), "/prüfung".into()],
        ..Command::default()
    });
    assert!(unicode.state.is_skill_command("/Straße"));
    assert!(unicode.state.is_skill_command("/PRÜFUNG"));
    unicode.paste("use $PRÜ".into());
    assert_eq!(unicode.state.slash_choices()[0].value, "$prüfung");
}

#[test]
fn text_skill_refresh_and_escape_keep_the_inline_draft() {
    let mut c = ready();
    text_skill_commands(&mut c, &["cmd.old"]);
    c.paste("keep $cmd.".into());
    assert_eq!(c.state.slash_choices()[0].value, "$cmd.old");
    text_skill_commands(&mut c, &["cmd.new"]);
    assert_eq!(c.state.editor.lines(), &["keep $cmd."]);
    assert_eq!(c.state.slash_choices()[0].value, "$cmd.new");
    c.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(c.state.slash_choices().is_empty());
    assert_eq!(c.state.editor.lines(), &["keep $cmd."]);
    assert!(c.pending.is_empty());

    text_skill_commands(&mut c, &["help", "cmd.help"]);
    c.set_draft("/help");
    assert_eq!(
        c.state.slash_choices()[0].detail,
        "Keyboard shortcuts and commands"
    );
    assert!(!c.state.is_skill_command("/help"));
    assert!(c
        .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .is_empty());
    assert_eq!(c.state.overlay, Some(Overlay::Help));
}

#[test]
fn text_skill_submission_waits_for_the_model_and_attachment() {
    for missing_model in [true, false] {
        for text in [
            "/REVIEW inspect the attachment  \nnext",
            "Inspect the attachment with $review  \nnext",
        ] {
            let mut c = ready();
            c.state.session_id = Some("s".into());
            text_skill_commands(&mut c, &["review"]);
            if missing_model {
                c.state.model.clear();
            } else {
                c.state.attachment_loading = true;
            }
            c.paste(text.into());
            c.state.attachments.push(polish_attachment("draft.png"));
            let attachments = c.state.attachments.clone();
            assert!(c
                .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
                .is_empty());
            assert_eq!(c.state.editor.lines().join("\n"), text);
            assert_eq!(c.state.attachments, attachments);
            assert!(c.pending.is_empty());
            assert!(c.state.queued.is_empty());
            assert_eq!(c.state.phase, Phase::Ready);
        }
    }
}

#[test]
fn text_skill_task_arguments_are_sent_unchanged_without_completion() {
    for text in [
        "/review inspect \"two words\" C:\\repo\\file.py  ",
        "/cmd.help 保留中文\n    code = {value}\n",
        "Use $review for \"two words\"\n    code = {value}\n",
    ] {
        let mut c = ready();
        c.state.session_id = Some("s".into());
        text_skill_commands(&mut c, &["review", "cmd.help"]);
        c.paste(text.into());
        assert!(c.state.slash_choices().is_empty());
        let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(prompt_text(&actions), text);
        assert!(c.state.overlay.is_none());
    }
}

#[test]
fn text_skill_drafts_can_queue_and_escape_closes_only_the_picker() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    text_skill_commands(&mut c, &["review"]);
    c.input("working".into());
    c.paste("/review inspect later".into());
    c.state.attachments.push(polish_attachment("queued.png"));
    let attachments = c.state.attachments.clone();
    assert!(c
        .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .is_empty());
    assert_eq!(c.state.queued[0].text, "/review inspect later");
    assert_eq!(c.state.queued[0].attachments, attachments);

    c.paste("next $re".into());
    assert_eq!(c.state.slash_choices()[0].value, "$review");
    assert!(c
        .key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
        .is_empty());
    assert_eq!(c.state.editor.lines(), &["next $re"]);
    assert_eq!(c.state.phase, Phase::Busy);
    assert!(!c.cancelled);
}

#[test]
fn text_skill_catalog_is_restored_after_a_failed_session_load() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    text_skill_commands(&mut c, &["review"]);
    let actions = c.resume("missing".into());
    assert!(!c.state.commands_received);
    assert!(!c.state.is_skill_command("/review"));
    let pending = match &actions[0] {
        Action::Request { pending, .. } => pending.clone(),
        action => panic!("expected a load request, got {action:?}"),
    };
    c.paste("/review keep this task".into());
    c.registered(42, pending);
    c.message(json!({"id":42,"error":{"message":"could not restore"}}));
    assert!(c.state.commands_received);
    assert!(c.state.is_skill_command("/review"));
    assert_eq!(c.state.editor.lines(), &["/review keep this task"]);

    c.reset_conversation();
    assert!(!c.state.commands_received);
    text_skill_commands(&mut c, &[]);
    assert!(c.state.commands_received);
    assert!(!c.state.is_skill_command("/review"));
}

#[test]
fn text_skill_picker_yields_to_newline_and_existing_selections() {
    for modifiers in [KeyModifiers::SHIFT, KeyModifiers::ALT] {
        let mut c = ready();
        text_skill_commands(&mut c, &["review"]);
        c.paste("check $re".into());
        assert!(!c.state.slash_choices().is_empty());
        assert!(c.key(KeyEvent::new(KeyCode::Enter, modifiers)).is_empty());
        assert_eq!(c.state.editor.lines(), &["check $re", ""]);
        assert!(c.pending.is_empty());
    }
    let mut c = ready();
    text_skill_commands(&mut c, &["review"]);
    c.paste("check $re".into());
    c.state.editor.select_all();
    assert!(c.state.slash_choices().is_empty());
}

#[test]
fn typed_command_argument_completions_remain_available() {
    let mut c = ready();
    update(
        &mut c,
        json!({
            "sessionUpdate": "available_commands_update",
            "availableCommands": [{
                "name": "report",
                "description": "Choose a report",
                "input": {"hint": "<format>"},
                "_meta": {"aster": {"completions": ["json", "markdown", "bad value", ""]}}
            }]
        }),
    );
    c.paste("/report js".into());
    assert_eq!(c.state.slash_choices()[0].value, "/report json");
    assert!(!c.state.is_skill_command("/report"));
    assert!(c
        .key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .is_empty());
    assert_eq!(c.state.editor.lines(), &["/report json "]);
    assert!(c.pending.is_empty());
}

fn prompt_text(actions: &[Action]) -> &str {
    match &actions[0] {
        Action::Request {
            method: "session/prompt",
            params,
            ..
        } => params["prompt"][0]["text"].as_str().unwrap(),
        action => panic!("expected a prompt, got {action:?}"),
    }
}

#[test]
fn enter_queues_multiline_messages_and_sends_them_serially_in_order() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    assert_eq!(prompt_text(&c.input("first".into())), "first");
    c.paste("    第二条\n\n".into());
    assert!(c
        .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .is_empty());
    assert_eq!(c.state.editor.lines(), &[""]);
    assert_eq!(c.state.queued.front().unwrap(), "    第二条\n\n");
    assert!(c.input("third".into()).is_empty());
    assert_eq!(c.state.entries.len(), 1);

    let actions = reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    assert_eq!(prompt_text(&actions), "    第二条\n\n");
    assert_eq!(c.state.queued.len(), 1);
    assert!(c.state.busy());
    let actions = reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    assert_eq!(prompt_text(&actions), "third");
    assert!(c.state.queued.is_empty());
    assert!(reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"})).is_empty());
    assert_eq!(c.state.phase, Phase::Ready);
    assert_eq!(c.history, ["first", "    第二条\n\n", "third"]);
}

#[test]
fn queue_waits_for_new_session_and_the_original_prompt_to_finish() {
    let mut c = ready();
    c.input("first".into());
    assert!(c.input("second".into()).is_empty());
    let actions = reply(&mut c, Pending::Prepare, json!({"sessionId":"s"}));
    assert_eq!(prompt_text(&actions), "first");
    assert_eq!(c.state.queued.len(), 1);
    let actions = reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    assert_eq!(prompt_text(&actions), "second");
}

#[test]
fn cancelled_prompt_keeps_history_without_requeueing_old_input() {
    for reason in ["cancelled", "end_turn"] {
        let mut c = ready();
        c.state.session_id = Some("s".into());
        let original = "  你好\n原始输入  \n";
        c.input(original.into());
        c.paste("keep this draft".into());
        esc(&mut c);
        assert!(reply(&mut c, Pending::Prompt, json!({"stopReason":reason})).is_empty());
        assert_eq!(c.state.editor.lines(), &["keep this draft"]);
        c.history_move(true);
        assert_eq!(c.state.editor.lines().join("\n"), original);
        c.history_move(false);
        assert_eq!(c.state.editor.lines(), &["keep this draft"]);

        c.set_draft("new message");
        let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(prompt_text(&actions), "new message");
        assert!(c.state.queued.is_empty());
        assert!(c.state.recovery.is_none());
        assert!(reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"})).is_empty());
        c.set_draft("third message");
        let actions = c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(prompt_text(&actions), "third message");
        assert!(c.state.queued.is_empty());
        assert_eq!(c.history, [original, "new message", "third message"]);
    }
}

#[test]
fn cancelled_prompt_does_not_return_as_recovery_after_restart() {
    let workspace = tempfile::tempdir().unwrap();
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.attach_drafts(DraftStore::for_workspace(workspace.path()).unwrap());
    c.input("cancelled old input".into());
    c.paste("unsent draft".into());
    c.state.attachments.push(polish_attachment("draft.png"));
    let attachments = c.state.attachments.clone();
    esc(&mut c);
    assert!(reply(&mut c, Pending::Prompt, json!({"stopReason":"cancelled"})).is_empty());
    assert!(c.autosave_draft());

    let mut restored = Controller::new(
        State::new(
            workspace.path().to_string_lossy().into_owned(),
            "test".into(),
            false,
        ),
        Some("s".into()),
        false,
    );
    restored.attach_drafts(DraftStore::for_workspace(workspace.path()).unwrap());
    assert_eq!(restored.state.editor.lines(), &["unsent draft"]);
    assert_eq!(restored.state.attachments, attachments);
    assert!(restored.state.recovery.is_none());
    assert!(restored.state.queued.is_empty());
}

#[test]
fn cancelled_prompt_waits_for_confirmation_then_sends_new_input_once() {
    for reason in ["cancelled", "end_turn"] {
        let mut c = ready();
        c.state.session_id = Some("s".into());
        c.input("old message".into());
        esc(&mut c);
        c.paste("new message".into());
        assert!(c
            .key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .is_empty());
        assert_eq!(c.state.phase, Phase::Cancelling);
        assert_eq!(
            c.state
                .queued
                .iter()
                .map(MessageDraft::as_str)
                .collect::<Vec<_>>(),
            ["new message"]
        );
        assert!(esc(&mut c).is_empty());
        let actions = reply(&mut c, Pending::Prompt, json!({"stopReason":reason}));
        assert_eq!(actions.len(), 1);
        assert_eq!(prompt_text(&actions), "new message");
        assert!(c.state.queued.is_empty());
        assert!(c.state.recovery.is_none());
        assert!(reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"})).is_empty());
        assert_eq!(c.history, ["old message", "new message"]);
    }
}

#[test]
fn cancelled_prompt_continues_queued_work_unless_it_was_already_paused() {
    for reason in ["cancelled", "end_turn"] {
        for paused in [false, true] {
            let mut c = ready();
            c.state.session_id = Some("s".into());
            c.input("first".into());
            c.input("second".into());
            c.state.queue_paused = paused;
            c.cancel();
            let actions = reply(&mut c, Pending::Prompt, json!({"stopReason":reason}));
            assert_eq!(c.state.queue_paused, paused);
            assert!(c.state.recovery.is_none());
            if paused {
                assert!(actions.is_empty());
                assert_eq!(c.state.queued.front().unwrap(), "second");
                assert_eq!(prompt_text(&c.continue_queue()), "second");
            } else {
                assert_eq!(prompt_text(&actions), "second");
            }
            assert!(c.state.queued.is_empty());
        }
    }
}

#[test]
fn failed_prompt_stays_in_history_without_becoming_a_queued_message() {
    let workspace = tempfile::tempdir().unwrap();
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.attach_drafts(DraftStore::for_workspace(workspace.path()).unwrap());
    let enter = KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE);
    let up = KeyEvent::new(KeyCode::Up, KeyModifiers::NONE);

    c.paste("hello".into());
    assert_eq!(prompt_text(&c.key(enter)), "hello");
    c.registered(1, Pending::Prompt);
    let error = json!({"id":1,"error":{"message":"Insufficient Balance"}});
    assert!(c.message(error).is_empty());
    assert!(c.state.queued.is_empty());
    assert_eq!(c.state.recovery.as_ref().unwrap().text, "hello");
    assert!(c.persist_draft());

    c.paste("hi".into());
    assert_eq!(prompt_text(&c.key(enter)), "hi");
    assert!(c.state.queued.is_empty());
    assert!(c.state.recovery.is_none());
    assert!(!c.state.queue_paused);
    assert!(reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"})).is_empty());
    assert!(c.persist_draft());
    let store = DraftStore::for_workspace(workspace.path()).unwrap();
    assert!(store.load(Some("s")).unwrap().unwrap().snapshot.is_empty());

    assert!(c.key(up).is_empty());
    assert_eq!(c.state.editor.lines(), &["hi"]);
    assert!(c.key(up).is_empty());
    assert_eq!(c.state.editor.lines(), &["hello"]);
}

#[test]
fn prompt_error_and_nonstandard_stop_reasons_preserve_and_pause_queue() {
    for result in [
        json!({"error":{"message":"provider failed"}}),
        json!({"result":{"stopReason":"max_tokens"}}),
        json!({"result":{"stopReason":"refusal"}}),
    ] {
        for cancelled in [false, true] {
            let mut c = ready();
            c.state.session_id = Some("s".into());
            c.input("first".into());
            c.input("second".into());
            c.input("third".into());
            if cancelled {
                c.cancel();
            }
            c.registered(2, Pending::Prompt);
            let mut message = result.clone();
            message["id"] = json!(2);
            assert!(c.message(message).is_empty());
            assert!(c.state.queue_paused);
            assert_eq!(c.state.queued.front().unwrap(), "second");
            assert_eq!(
                c.state.recovery.as_ref().map(MessageDraft::as_str),
                Some("first")
            );
            assert_eq!(c.state.phase, Phase::Ready);
            let expected = if result.get("error").is_some() {
                "Request failed"
            } else if cancelled {
                "Cancelled"
            } else {
                "Request stopped"
            };
            assert_eq!(c.state.status, expected);
            assert_eq!(prompt_text(&c.continue_queue()), "second");
            assert!(c.state.recovery.is_none());
            let actions = reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
            assert_eq!(prompt_text(&actions), "third");
            assert!(c.state.queued.is_empty());
        }
    }
}

#[test]
fn continue_during_a_prompt_never_submits_concurrently() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("first".into());
    c.input("second".into());
    c.state.queue_paused = true;
    assert!(c
        .key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL))
        .is_empty());
    assert!(!c.state.queue_paused);
    assert_eq!(c.state.queued.len(), 1);
    assert_eq!(
        prompt_text(&reply(
            &mut c,
            Pending::Prompt,
            json!({"stopReason":"end_turn"})
        )),
        "second"
    );
}

#[test]
fn pending_messages_cannot_cross_a_new_or_resumed_conversation() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.state.queued.push_back("belongs to s".into());
    assert!(c.input("/new".into()).is_empty());
    assert_eq!(c.state.session_id.as_deref(), Some("s"));
    assert_eq!(c.state.overlay, Some(Overlay::Queue));
    assert!(c.resume("other".into()).is_empty());
    assert_eq!(c.state.session_id.as_deref(), Some("s"));
    c.key(KeyEvent::new(KeyCode::Delete, KeyModifiers::NONE));
    assert!(c.state.queued.is_empty());
    assert!(matches!(
        &c.resume("other".into())[0],
        Action::Request {
            pending: Pending::Load { .. },
            ..
        }
    ));
}

#[test]
fn editing_filtered_queue_items_preserves_existing_drafts_and_pauses_the_rest() {
    let mut c = ready();
    c.state
        .queued
        .extend(["first".into(), "    第二条\nkeep whitespace\n".into()]);
    c.paste("unsent draft".into());
    c.state.open(Overlay::Queue);
    c.state.query = "whitespace".into();
    c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(c.state.queued.len(), 2);
    assert_eq!(c.state.editor.lines(), &["unsent draft"]);
    assert_eq!(c.state.overlay, Some(Overlay::Queue));
    c.state.editor = TextArea::default();
    c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(
        c.state.editor.lines(),
        &["    第二条", "keep whitespace", ""]
    );
    assert_eq!(c.state.queued.front().unwrap(), "first");
    assert!(c.state.queue_paused);
    assert!(c.state.overlay.is_none());
}

#[test]
fn automatic_queue_submission_keeps_the_selected_message_for_editing_or_deleting() {
    for (query, messages, selected) in [
        ("", vec!["first", "target", "last"], 1),
        (
            "keep",
            vec!["keep first", "hidden", "keep target", "keep last"],
            1,
        ),
        (
            "keep",
            vec!["hidden", "keep first", "keep target", "keep last"],
            1,
        ),
        (
            "keep",
            vec![
                "keep first",
                "keep duplicate",
                "keep duplicate",
                "keep last",
            ],
            2,
        ),
    ] {
        for key in [KeyCode::Enter, KeyCode::Delete] {
            let mut c = ready();
            c.state.session_id = Some("s".into());
            c.input("running".into());
            for text in &messages {
                c.input((*text).into());
            }
            c.state.open(Overlay::Queue);
            c.state.query = query.into();
            c.state.selected = selected;
            let original = c.state.choices()[selected].clone();
            let original_index: usize = original.value.parse().unwrap();

            let actions = reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
            assert_eq!(prompt_text(&actions), messages[0]);
            let current = c.state.choices()[c.state.selected].clone();
            assert_eq!(
                current.label, original.label,
                "query {query:?}, key {key:?}"
            );
            assert_eq!(current.value, (original_index - 1).to_string());

            let mut remaining = c.state.queued.clone();
            let selected_text = remaining.remove(original_index - 1).unwrap();
            c.key(KeyEvent::new(key, KeyModifiers::NONE));
            assert_eq!(c.state.queued, remaining);
            if key == KeyCode::Enter {
                assert_eq!(c.state.editor.lines().join("\n"), selected_text);
                assert!(c.state.queue_paused);
            } else {
                assert_eq!(c.state.editor.lines(), &[""]);
            }
        }
    }
}

#[test]
fn successful_resume_keeps_history_navigation_and_the_original_draft() {
    for persistent in [true, false] {
        let workspace = tempfile::tempdir().unwrap();
        let mut c = ready();
        if persistent {
            c.attach_history(InputHistory::for_workspace(workspace.path()));
        }
        c.state.session_id = Some("old".into());
        c.input("previous input".into());
        reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
        c.paste("original 中文".into());
        c.paste("\nsecond line".into());
        c.state.editor.move_cursor(CursorMove::Jump(0, 3));
        let draft = c.state.editor.lines().to_vec();
        let cursor = c.state.editor.cursor();
        c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(c.state.editor.lines(), &["previous input"]);

        c.resume("s".into());
        update(
            &mut c,
            json!({"sessionUpdate":"user_message_chunk", "content":{"text":"restored input"}}),
        );
        reply(
            &mut c,
            Pending::Load {
                id: "s".into(),
                previous: Some("old".into()),
            },
            json!({}),
        );
        reply(&mut c, Pending::OldClose("old".into()), json!({}));
        if persistent {
            assert_eq!(c.state.editor.lines(), &["previous input"]);
            c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        }
        assert_eq!(
            c.state.editor.lines(),
            draft,
            "persistent history: {persistent}"
        );
        assert_eq!(c.state.editor.cursor(), cursor);
        assert!(c.state.editor.undo());
        assert_eq!(c.state.editor.lines(), &["original 中文"]);
        if !persistent {
            c.key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL));
            assert_eq!(c.state.editor.lines(), &["restored input"]);
        }
    }
}

#[test]
fn failed_resume_keeps_history_navigation_and_the_original_draft() {
    for persistent in [true, false] {
        let workspace = tempfile::tempdir().unwrap();
        let mut c = ready();
        if persistent {
            c.attach_history(InputHistory::for_workspace(workspace.path()));
        }
        c.state.session_id = Some("old".into());
        c.input("previous input".into());
        reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
        c.paste("original 中文".into());
        c.paste("\nsecond line".into());
        c.state.editor.move_cursor(CursorMove::Jump(0, 3));
        let draft = c.state.editor.lines().to_vec();
        let cursor = c.state.editor.cursor();
        c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));

        c.resume("s".into());
        c.registered(
            2,
            Pending::Load {
                id: "s".into(),
                previous: Some("old".into()),
            },
        );
        c.message(json!({"id":2,"error":{"message":"session is in use"}}));
        assert_eq!(c.state.session_id.as_deref(), Some("old"));
        c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(c.state.editor.lines(), draft);
        assert_eq!(c.state.editor.cursor(), cursor);
        assert!(c.state.editor.undo());
        assert_eq!(c.state.editor.lines(), &["original 中文"]);
    }
}

#[test]
fn quitting_with_queue_closes_session_without_sending_more_messages() {
    let mut c = ready();
    c.state.session_id = Some("s".into());
    c.input("first".into());
    c.input("second".into());
    c.quit();
    let actions = reply(&mut c, Pending::Prompt, json!({"stopReason":"end_turn"}));
    assert!(matches!(
        &actions[0],
        Action::Request {
            pending: Pending::ExitClose,
            ..
        }
    ));
    assert_eq!(c.state.queued.front().unwrap(), "second");
    assert!(c.continue_queue().is_empty());
}

#[test]
fn searching_folded_messages_and_tools_reveals_full_content() {
    for tool in [false, true] {
        let mut c = ready();
        if tool {
            update(
                &mut c,
                json!({"sessionUpdate":"tool_call","toolCallId":"t","title":"Read file","content":[{"type":"content","content":{"type":"text","text":"before\nneedle\nafter"}}]}),
            );
        } else {
            c.state
                .entries
                .push(Entry::User("before\nneedle\nafter".into()));
        }
        c.input("/search needle".into());
        c.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(c.state.expanded_entries.contains(&0));
        assert_eq!(c.state.focus_entry, Some(0));
        if tool {
            assert!(matches!(&c.state.entries[0], Entry::Tool(t) if t.expanded));
        }
    }
}

#[test]
fn folding_details_tracks_full_tool_output_and_resets_scroll_baseline() {
    let mut c = ready();
    c.state.entries.push(Entry::User("long prompt".into()));
    update(
        &mut c,
        json!({"sessionUpdate":"tool_call","toolCallId":"t","title":"Read file"}),
    );
    c.state.rendered_rows = Some((100, 80));
    c.toggle_entry(0);
    assert_eq!(c.state.expanded_entries, HashSet::from([0]));
    assert!(c.state.rendered_rows.is_none());
    c.toggle_entry(1);
    assert!(matches!(&c.state.entries[1], Entry::Tool(t) if t.expanded));
    assert_eq!(c.state.expanded_entries, HashSet::from([0, 1]));
    c.toggle_tool("t");
    assert_eq!(c.state.expanded_entries, HashSet::from([0]));
    c.key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
    assert!(c.state.expanded_entries.is_empty());
    c.key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
    assert_eq!(c.state.expanded_entries, HashSet::from([0, 1]));
    assert!(matches!(&c.state.entries[1], Entry::Tool(t) if t.expanded));
    c.reset_conversation();
    assert!(c.state.expanded_entries.is_empty());
}

#[test]
fn wrapped_composer_navigation_preserves_editing_and_slash_priority() {
    use ratatui::{backend::TestBackend, Terminal};
    let mut c = ready();
    c.paste("abcdefgh".into());
    c.state.editor.move_cursor(CursorMove::Jump(0, 6));
    let mut terminal = Terminal::new(TestBackend::new(4, 3)).unwrap();
    terminal
        .draw(|frame| {
            crate::composer::draw(
                frame,
                frame.area(),
                &mut c.state.editor,
                &mut c.state.composer,
                true,
            );
        })
        .unwrap();
    c.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(c.state.editor.cursor(), (0, 2));
    c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::SHIFT));
    assert_eq!(c.state.editor.selection_range(), Some(((0, 2), (0, 6))));
    c.key(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE));
    assert_eq!(c.state.editor.lines(), &["ab!gh"]);
    assert!(c.state.editor.undo());
    assert_eq!(c.state.editor.lines(), &["abgh"]);
    assert!(c.state.editor.undo());
    assert_eq!(c.state.editor.lines(), &["abcdefgh"]);

    c.set_draft("/");
    c.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(c.state.slash_selected, 1);
    assert_eq!(c.state.editor.lines(), &["/"]);
    let cursor = c.state.editor.cursor();
    c.state.scroll = 10;
    c.key(KeyEvent::new(KeyCode::End, KeyModifiers::CONTROL));
    assert_eq!(c.state.scroll, 0);
    assert_eq!(c.state.editor.cursor(), cursor);
}
