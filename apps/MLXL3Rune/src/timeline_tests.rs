//! The activity column as `AssistantMessageView` builds it, and `ChatTimelineCheck`'s rules.

use serde_json::json;

use super::*;

#[test]
fn a_long_conversation_keeps_the_model_controls_inside_the_window() {
    use rune::{Env, Runtime};

    for width in [920.0, 1180.0] {
        let mut s = State::default();
        crate::scene_agent_transcript_light(&mut s);
        let selected = s.selected.clone().unwrap();
        s.ws.conversations
            .iter_mut()
            .find(|c| c.id == selected)
            .unwrap()
            .title = "Conversation title ".repeat(20);
        let mut ui = Runtime::new(s, crate::view::view, (width, 680.0), Env::default());
        ui.frame(0.0);
        for key in [
            "agent-folder",
            "model",
            "unload-model",
            "toolbar.mtp",
            "generation",
        ] {
            let ([x, _, w, _], _) = ui.presented(key).unwrap();
            assert!(
                x >= 0.0 && w >= 24.0 && x + w <= width,
                "{key} at {x} + {w} exceeds {width}"
            );
        }
    }
}

#[test]
fn the_rendered_chat_updates_during_prefill_and_exposes_tool_details_and_unload() {
    use crate::{Active, EngineState, engine::Event, store::Conversation};
    use rune::{Env, Runtime};

    crate::i18n::set_french(false);
    let mut s = State::default();
    s.accel.dry_run = true;
    let mut c = Conversation::new("Test");
    let reply = Message::new("assistant", "");
    let active = Active {
        conversation: c.id.clone(),
        message: reply.id.clone(),
        request_id: "test".into(),
        started: 0.0,
    };
    c.messages = vec![Message::new("user", "hello"), reply];
    s.selected = Some(c.id.clone());
    s.ws.conversations.push(c);
    s.active = Some(active.clone());
    s.engine = EngineState::Ready {
        model: "Test".into(),
        context_limit: Some(4096),
        info: Default::default(),
    };
    let mut ui = Runtime::new(s, crate::view::view, (1180.0, 780.0), Env::default());
    let shows = |ui: &Runtime<State>, text: &str| {
        ui.elements()
            .iter()
            .any(|e| e.text.as_deref() == Some(text))
    };
    ui.frame(0.0);
    assert!(shows(&ui, "Preparing response"));
    let _ = ui.try_click("unload-model");
    assert!(
        ui.state.active.is_some(),
        "a busy toolbar must not interrupt a turn"
    );
    let event = |text: &str| Event::Status {
        request_id: "test".into(),
        text: text.into(),
        phase: Some("prefill".into()),
    };
    for (second, label) in [
        (1.0, "Reading context · 8 / 32"),
        (2.0, "Reading context · 16 / 32"),
    ] {
        ui.update(|s, _| {
            s.clock = second;
            s.apply(event(label));
        });
        ui.frame(second);
        assert!(shows(&ui, label), "{label}");
    }
    ui.update(|s, _| s.clock = 4.0);
    ui.frame(4.0);
    assert!(shows(&ui, "3 s"), "elapsed time advances without a token");
    ui.update(|s, _| {
        s.apply(Event::ToolStart {
            request_id: "test".into(),
            id: "call".into(),
            server: Some("pi".into()),
            name: "read".into(),
            arguments: Some(r#"{"path":"test.txt"}"#.into()),
        });
        s.apply(Event::ToolResult {
            request_id: "test".into(),
            id: "call".into(),
            result: Some("verified output".into()),
            error: false,
        });
        s.apply(Event::Complete {
            request_id: "test".into(),
            stats: None,
            answer: Some("Done".into()),
            stop_reason: None,
            context_full: false,
        });
    });
    ui.frame(4.1);
    assert!(shows(&ui, "Read the context · 16 / 32"));
    let tool_button = ui
        .elements()
        .into_iter()
        .filter_map(|e| e.key)
        .find(|k| k.starts_with(&format!("tool-{}-", active.message)))
        .unwrap();
    ui.click(&tool_button);
    ui.frame(4.2);
    assert!(shows(&ui, "verified output"));
    ui.click("unload-model");
    ui.frame(4.3);
    assert!(matches!(ui.state.engine, EngineState::Idle));
    assert!(
        !ui.elements()
            .iter()
            .any(|e| e.key.as_deref() == Some("unload-model"))
    );
}

fn message(extra: serde_json::Value, thinking: &str, content: &str) -> Message {
    let mut m = Message::new("assistant", content);
    m.id = "M".into();
    m.thinking = thinking.into();
    if let serde_json::Value::Object(o) = extra {
        m.extra = o
    }
    m
}

#[test]
fn saved_parts_keep_their_order_and_older_saves_are_rebuilt() {
    let m = message(
        json!({
            "parts": [
                {"id": "1", "kind": "thinking", "text": "plan", "elapsed": 4.4},
                {"id": "2", "kind": "tool", "text": "", "toolID": "t1", "elapsed": 1.2},
                {"id": "3", "kind": "thinking", "text": "again"},
                {"id": "4", "kind": "answer", "text": "done"},
                {"id": "5", "kind": "processing", "text": "Reading context", "interrupted": true},
                {"id": "6", "kind": "answer", "text": "more"}
            ],
            "toolActivities": [{"id": "t1", "toolName": "read", "state": "complete", "arguments": "{\"path\":\"a\"}"}]
        }),
        "planagain",
        "donemore",
    );
    let p = parts(&m, Some(9.0));
    assert_eq!(
        p.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
        ["1", "2", "3", "4", "5", "6"]
    );
    assert_eq!(
        (p[0].elapsed, p[1].tool_id.as_deref(), p[4].interrupted),
        (Some(4.4), Some("t1"), true)
    );
    let s = segments(p);
    assert_eq!(
        s.iter()
            .map(|s| s.iter().map(|p| p.id.as_str()).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        vec![vec!["1", "2", "3"], vec!["4"], vec!["5"], vec!["6"]],
        "never move later reasoning above a tool call"
    );

    // Older saves: reasoning, the tools, then the answer; the answer keeps the message's id.
    let old = message(
        json!({"toolActivities": [
        {"id": "a", "toolName": "bash", "state": "failed"}, {"id": "b", "toolName": "x", "state": "nope"}]}),
        "hm",
        "ok",
    );
    let p = parts(&old, Some(2.0));
    assert_eq!(
        p.iter()
            .map(|p| (p.kind, p.id.as_str()))
            .collect::<Vec<_>>(),
        [
            (PartKind::Thinking, "M-thinking"),
            (PartKind::Tool, "M-tool-a"),
            (PartKind::Answer, "M")
        ]
    );
    assert_eq!(p[0].elapsed, Some(2.0));
    // A part the app could not decode: the whole list is rebuilt, as for an older save.
    let bad = message(
        json!({"parts": [{"id": "1", "kind": "answer"}]}),
        "",
        "text",
    );
    assert_eq!(parts(&bad, None).len(), 1);
    assert!(parts(&message(json!({}), "", ""), None).is_empty());
}

#[test]
fn durations_titles_and_progress_read_as_the_app() {
    crate::i18n::set_french(false);
    assert_eq!(
        [
            duration(0.0),
            duration(0.49),
            duration(0.5),
            duration(59.4),
            duration(59.5),
            duration(72.0),
            duration(-3.0),
            duration(f64::NAN)
        ],
        [
            "0 s",
            "0 s",
            "1 s",
            "59 s",
            "1 min 0 s",
            "1 min 12 s",
            "0 s",
            "0 s"
        ]
    );
    assert_eq!(thinking_title(true, Some(9.0)), "Thinking");
    assert_eq!(
        thinking_title(false, Some(0.9)),
        "Thought",
        "under a second says no time"
    );
    assert_eq!(thinking_title(false, Some(4.4)), "Thought for 4 s");
    assert_eq!(thinking_title(false, None), "Thought");
    crate::i18n::set_french(true);
    assert_eq!(thinking_title(false, Some(75.0)), "Réflexion · 1 min 15 s");
    // The engine writes French labels; the English interface translates them (`L(french, english)`).
    assert_eq!(
        localized_progress("Lecture du contexte · 1 024 nouveaux tokens · 300 en cache"),
        "Lecture du contexte · 1 024 nouveaux tokens · 300 en cache"
    );
    assert_eq!(
        localized_progress("Preparing tool call (bash)"),
        "Préparation de la commande (bash)"
    );
    crate::i18n::set_french(false);
    assert_eq!(
        localized_progress("Lecture du contexte · 1 024 nouveaux tokens · 300 en cache"),
        "Reading context · 1 024 new tokens · 300 cached"
    );
    assert_eq!(
        localized_progress("Finalisation du contexte · lancement de la réponse"),
        "Finalizing context · starting response"
    );
    crate::i18n::set_french(true);
}

#[test]
fn long_sections_offer_show_all() {
    assert!(!long_text(&"a\n".repeat(13), 14));
    assert!(
        long_text(&"a\n".repeat(14), 14),
        "15 lines with the last empty one"
    );
    assert!(
        !long_text(&"a\r\n".repeat(20), 14),
        "a CRLF is one character, no break"
    );
    assert!(!long_text(&"é".repeat(14 * 120), 14));
    assert!(
        long_text(&"e\u{301}".repeat(14 * 120 + 1), 14),
        "counted in characters, not bytes"
    );
}

#[test]
fn the_next_step_is_awaited_after_a_finished_tool() {
    let tool = |state| ToolActivity {
        id: "t".into(),
        server_name: None,
        tool_name: "read".into(),
        state,
        result: None,
        arguments: None,
    };
    let p = vec![Part {
        id: "1".into(),
        kind: PartKind::Tool,
        text: String::new(),
        phase: None,
        tool_id: Some("t".into()),
        elapsed: None,
        interrupted: false,
        started: None,
    }];
    assert!(awaiting_next_step(true, &p, &[tool(ToolState::Complete)]));
    assert!(awaiting_next_step(true, &p, &[tool(ToolState::Failed)]));
    assert!(
        awaiting_next_step(true, &p, &[]),
        "an unknown tool is not running"
    );
    assert!(!awaiting_next_step(true, &p, &[tool(ToolState::Running)]));
    assert!(!awaiting_next_step(false, &p, &[tool(ToolState::Complete)]));
}

#[test]
fn rows_open_with_the_stream_until_the_reader_chooses() {
    let mut s = State::default();
    assert!(expanded(&s, "k", true) && !expanded(&s, "k", false));
    toggle(&mut s, "k", true);
    assert!(
        !expanded(&s, "k", true),
        "folded by hand stays folded while streaming"
    );
    toggle(&mut s, "k", false);
    assert!(expanded(&s, "k", false));
    assert_eq!(s.expanded.len(), 1);
}

#[test]
fn tool_icons_follow_the_file() {
    let shown = |name: &str, args: &str| {
        Presentation::new(&ToolActivity {
            id: "x".into(),
            server_name: Some("sandbox".into()),
            tool_name: name.into(),
            state: ToolState::Complete,
            result: None,
            arguments: Some(args.into()),
        })
    };
    assert_eq!(
        tool_glyph(&shown("read_file", r#"{"path":"src/main.rs"}"#)),
        (crate::nerd::named("rust").unwrap().0, Some(0xDEA584))
    );
    assert_eq!(
        tool_glyph(&shown("read_file", r#"{"path":"notes.unknown"}"#)),
        ('\u{EA7B}', None)
    );
    assert_eq!(
        tool_glyph(&shown("write_file", r#"{"path":"x"}"#)),
        ('\u{EA7F}', None)
    );
    assert_eq!(
        tool_glyph(&shown("bash", r#"{"command":"ls"}"#)),
        ('\u{E691}', None)
    );
    assert_eq!(
        tool_glyph(&shown("javascript", "return 1")).1,
        Some(0xF0DB4F)
    );
    assert_eq!(tool_glyph(&shown("fetch_url", "{}")), ('\u{EB01}', None));
}

#[test]
fn a_short_reading_leaves_the_reply_unless_it_was_interrupted() {
    assert!(processing_shown(true, false, 0.2));
    assert!(!processing_shown(false, false, 0.99));
    assert!(processing_shown(false, false, 1.0));
    assert!(
        processing_shown(false, true, 0.1),
        "an interrupted reading stays, however short"
    );
}
