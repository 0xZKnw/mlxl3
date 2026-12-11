use super::*;

fn live_reply() -> (State, String) {
    let mut s = State::default();
    crate::scene_home(&mut s);
    s.engine = EngineState::Loading("demo".into());
    s.draft = rune::TextEdit::new("Test");
    s.send(&mut rune::Tx::default());
    let id = s.active.as_ref().unwrap().request_id.clone();
    (s, id)
}

fn piece(id: &str, phase: &str, text: &str) -> Value {
    json!({"type":"delta", "request_id":id, "phase":phase, "text":text})
}

#[test]
fn stream_cadence_preserves_every_byte_and_starts_without_waiting() {
    let (mut s, id) = live_reply();
    let mut times = Vec::new();
    let mut expected = String::new();
    let mut shown = String::new();
    // Two bursts at 100 chunks/s, a pause, then a single token.
    for ms in 0..=550 {
        s.clock = f64::from(ms) / 1000.0;
        if ms % 10 == 0 && (ms < 150 || (250..400).contains(&ms) || ms == 490) {
            let word = ["Été ", "👩‍💻 ", "e\u{301} ", "東京 "][ms as usize / 10 % 4];
            expected.push_str(word);
            s.pi_dispatch(piece(&id, "answer", word));
        }
        s.pi_tick();
        let text = &s.active_message().unwrap().content;
        assert!(expected.starts_with(text.as_str()) && text.starts_with(&shown));
        if text != &shown {
            times.push(ms);
            shown.clone_from(text);
        }
    }
    assert_eq!(shown, expected);
    assert!(!expected.is_empty());
    eprintln!("{} bytes, updates at {times:?} ms", shown.len());
    assert!(times.starts_with(&[0]) && times.contains(&250) && times.contains(&490));
    assert!(times.windows(2).all(|p| p[1] - p[0] >= 30));
}

#[test]
fn a_timer_alone_repaints_the_tail_without_extending_the_deadline() {
    let (mut s, id) = live_reply();
    let mut tx = rune::Tx::default();
    s.clock = 0.0;
    s.pi_dispatch(piece(&id, "answer", "one"));
    assert!(s.poll_pi(&mut tx));
    for ms in [4, 17, 30] {
        s.clock = f64::from(ms) / 1000.0;
        s.pi_dispatch(piece(&id, "answer", "."));
        let wait = s.pi_tick().unwrap();
        assert!((s.clock + wait - 0.033).abs() < 1e-9);
        assert_eq!(s.active_message().unwrap().content, "one");
    }
    s.clock = 0.033;
    assert!(s.poll_pi(&mut tx));
    assert_eq!(s.active_message().unwrap().content, "one...");
    assert!(!s.poll_pi(&mut tx));
    assert!(s.pi_tick().is_none());
}

#[test]
fn boundaries_flush_before_tools_and_terminal_events() {
    for terminal in ["complete", "cancelled", "error", "stop"] {
        let (mut s, id) = live_reply();
        s.pi_dispatch(piece(&id, "thinking", "思"));
        s.pi_tick();
        s.pi_dispatch(piece(&id, "thinking", "考"));
        s.pi_dispatch(piece(&id, "answer", "hello"));
        s.pi_dispatch(json!({"type":"tool_start","request_id":id,"tool_call_id":"call","tool_name":"read","arguments":{}}));
        s.pi_dispatch(json!({"type":"tool_result","request_id":id,"tool_call_id":"call","text":"ok","is_error":false}));
        s.pi_dispatch(piece(&id, "answer", " world"));
        s.pi_tick();
        s.pi_dispatch(piece(&id, "answer", " 👋"));
        if terminal == "stop" {
            s.stop_pi_turn(&id);
        } else {
            s.pi_dispatch(json!({"type":terminal,"request_id":id,"message":"failed"}));
        }
        assert!(s.active.is_none(), "{terminal}");
        assert!(s.pi.deltas.pending.is_none());
        let reply = s.conversation().unwrap().messages.last().unwrap();
        assert_eq!(reply.thinking, "思考");
        assert_eq!(reply.content, "hello world 👋");
        assert_eq!(reply.error.is_some(), terminal == "error");
        let parts = crate::timeline::parts(reply, None);
        assert_eq!(parts.iter().map(|p| p.kind).collect::<Vec<_>>(), {
            use crate::timeline::PartKind::*;
            vec![Thinking, Answer, Tool, Answer]
        });
    }
}

#[test]
fn only_live_text_fades_and_settles_in_the_rune_workspace() {
    for phase in ["thinking", "answer"] {
        let (s, id) = live_reply();
        let mut ui = rune::Runtime::new(s, crate::view::view, (940.0, 660.0), rune::Env::default());
        ui.frame(0.0);
        let append = |ui: &mut rune::Runtime<State>, now, text| {
            ui.update(|s, tx| {
                s.clock = now;
                s.pi_dispatch(piece(&id, phase, text));
                assert!(s.poll_pi(tx));
            });
            ui.frame(1.0 / 60.0);
        };
        append(&mut ui, 0.0, "First ");
        ui.frame(1.0 / 12.0);
        append(&mut ui, 0.1, "second third");
        let fading = |ui: &rune::Runtime<State>| {
            ui.elements().into_iter().any(|e| {
                !e.exiting
                    && e.revealing
                    && e.text
                        .as_deref()
                        .is_some_and(|t| t.contains("second third"))
            })
        };
        assert!(fading(&ui), "{phase} should fade new words");
        ui.frame(1.0 / 30.0);
        assert!(fading(&ui));
        for _ in 0..12 {
            ui.frame(1.0 / 60.0);
        }
        assert!(!fading(&ui));
        append(&mut ui, 0.5, " fourth");
        ui.update(|s, _| {
            s.pi_dispatch(piece(&id, phase, " fifth"));
            s.pi_dispatch(json!({"type":"complete","request_id":id}));
        });
        ui.frame(1.0 / 60.0);
        assert!(ui.state.active.is_none());
        let reply = ui.state.conversation().unwrap().messages.last().unwrap();
        let expected = "First second third fourth fifth";
        if phase == "answer" {
            assert_eq!(reply.content, expected);
            assert!(
                ui.elements()
                    .iter()
                    .any(|e| !e.exiting && e.text.as_deref() == Some(expected))
            );
        } else {
            assert_eq!(reply.thinking, expected);
        }
        for _ in 0..12 {
            ui.frame(1.0 / 60.0);
        }
        assert!(!fading(&ui), "{phase} should settle after completion");
    }
}
