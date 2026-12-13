//! The composer's attachments end to end: imports on their thread, the draft per
//! conversation, the message and the engine request they become, cancel, paste, dictation.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::*;
use crate::engine::{Event, Inbox};
use crate::{EngineState, State, TextEdit, Tx};

/// A 1×1 PNG.
const PIXEL: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("mlxl3-rune-composer-{}", crate::macos::uuid()));
        std::fs::create_dir_all(&p).unwrap();
        Temp(p.canonicalize().unwrap())
    }
    fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The demo chat with a vision model ready (no bridge: nothing is sent anywhere).
fn state(vision: bool) -> State {
    let mut s = State::default();
    crate::scene_chat(&mut s);
    s.inbox = Some(Inbox::new(Arc::new(|| {})));
    s.voice.demo = true;
    if let Some(m) = s.models.first_mut() {
        m.model_type = if vision { "lfm3_vl" } else { "qwen3_5_moe" }.into()
    }
    s.engine = EngineState::Ready {
        model: s.models[0].name.clone(),
        context_limit: None,
        info: Box::new(crate::engine::ReadyInfo {
            images_supported: vision,
            ..Default::default()
        }),
    };
    s
}

fn pump(s: &mut State) {
    let start = Instant::now();
    while s.importing_files() {
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "the import never finished"
        );
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    for e in s.inbox.as_ref().unwrap().drain() {
        s.apply(e)
    }
}

fn names(list: &[crate::attachment::ChatAttachment]) -> Vec<String> {
    list.iter().map(|a| a.file_name.clone()).collect()
}

#[test]
fn missing_model_keeps_the_entire_draft_until_send_can_succeed() {
    let t = Temp::new();
    let mut s = state(true);
    s.new_chat();
    s.import_chat_files(vec![t.file("notes.md", b"Review this")]);
    pump(&mut s);
    s.inbox = None;
    s.draft = rune::TextEdit::new("Review");
    s.work_in_folder(Some(t.0.to_string_lossy().into_owned()));
    s.ws.model = None;
    s.engine = EngineState::Idle;
    let before = s.ws.conversations.len();
    s.send(&mut Tx::default());
    assert_eq!(s.ws.conversations.len(), before);
    assert_eq!(s.page, crate::Page::Models);
    assert_eq!(s.draft.text, "Review");
    assert_eq!(names(s.pending_attachments()), ["notes.md"]);
    assert_eq!(s.agent_folder(), t.0.to_str());
    s.close_models();
    s.ws.model = Some(s.models[0].name.clone());
    s.engine = EngineState::Loading(s.models[0].name.clone());
    s.send(&mut Tx::default());
    assert!(s.pending_send);
    assert_eq!(s.ws.conversations.len(), before + 1);
    let c = s.conversation().unwrap();
    assert_eq!(c.agent_folder.as_deref(), t.0.to_str());
    assert_eq!(c.messages[0].content, "Review");
    assert_eq!(
        c.messages[0].extra["attachments"].as_array().unwrap().len(),
        1
    );
}

#[test]
fn a_home_import_becomes_the_first_message_and_the_request() {
    let t = Temp::new();
    let notes = t.file("notes.md", "# Plan\nShip lot 11.".as_bytes());
    let pixel = t.file(
        "pixel.png",
        &crate::attachment::base64_decode(PIXEL).unwrap(),
    );
    let bad = t.file("budget.xlsx", b"PK\x03\x04");
    let mut s = state(true);
    s.new_chat();
    assert_eq!(s.selected, None, "the home screen");
    s.import_chat_files(vec![notes, pixel, bad]);
    assert!(s.importing_files() && !s.can_import_files());
    assert_eq!(
        s.attachment_block_reason().as_deref(),
        Some("Import de fichiers en cours")
    );
    pump(&mut s);
    assert_eq!(names(s.pending_attachments()), ["notes.md", "pixel.png"]);
    assert_eq!(
        s.attachment_error().unwrap(),
        &format!("budget.xlsx: {}", ImportError::Unsupported.message())
    );
    assert!(s.has_draft_content() && s.images_sendable());

    // An empty draft sends the attachments with the app's own question; the title is the file's.
    s.engine = EngineState::Loading(s.models[0].name.clone());
    let before = s.ws.conversations.len();
    s.send(&mut Tx::default());
    assert_eq!(s.ws.conversations.len(), before + 1);
    let c = s.conversation().unwrap();
    assert_eq!(c.title, "notes.md");
    let question = c.messages[0].clone();
    let question = &question;
    assert_eq!(question.content, "Analyse les fichiers joints.");
    assert_eq!(
        names(&crate::attach_state::message_attachments(question)),
        ["notes.md", "pixel.png"]
    );
    assert!(
        s.pending_attachments().is_empty()
            && s.attachment_error().is_none()
            && s.attach.drafts.is_empty(),
        "the draft went with the message"
    );

    // The request: documents in the text, the picture as a data URL, only on that message.
    let a = s.active.clone().unwrap();
    let request = s.generate_request(&a);
    let messages = request["messages"].as_array().unwrap();
    let user = messages.iter().find(|m| m["role"] == "user").unwrap();
    assert_eq!(
        user["content"],
        "Analyse les fichiers joints.\n\nAttached documents (reference material):\n\n--- File: \"notes.md\" ---\n# Plan\nShip lot 11.\n--- End of file ---"
    );
    assert_eq!(
        user["images"],
        serde_json::json!([format!("data:image/png;base64,{PIXEL}")])
    );
    assert!(
        messages
            .iter()
            .filter(|m| m["role"] != "user")
            .all(|m| m.get("images").is_none())
    );
    // The stored form round-trips through the history file's JSON.
    let saved: crate::store::Message =
        serde_json::from_str(&serde_json::to_string(question).unwrap()).unwrap();
    assert_eq!(
        crate::attach_state::message_attachments(&saved),
        crate::attach_state::message_attachments(question)
    );
}

#[test]
fn pictures_need_a_vision_model_and_fit_the_limits() {
    let t = Temp::new();
    let pixel = t.file(
        "pixel.png",
        &crate::attachment::base64_decode(PIXEL).unwrap(),
    );
    let mut s = state(false);
    s.import_chat_files(vec![pixel.clone()]);
    pump(&mut s);
    assert!(
        s.pending_attachments().is_empty(),
        "no picture without a vision model"
    );
    assert_eq!(
        s.attachment_error().unwrap(),
        &format!("pixel.png: {}", ImportError::Unsupported.message())
    );
    s.import_pasted_image(crate::attachment::base64_decode(PIXEL).unwrap());
    assert!(!s.importing_files());
    assert_eq!(
        s.attachment_error().map(String::as_str),
        Some("Chargez un modèle compatible avec les images.")
    );
    s.dismiss_attachment_error();
    assert!(s.attachment_error().is_none());

    // A conversation that already holds a picture cannot go on with a text-only model.
    let mut v = state(true);
    v.import_pasted(Pasted::Data(
        crate::attachment::base64_decode(PIXEL).unwrap(),
    ));
    pump(&mut v);
    assert_eq!(names(v.pending_attachments()), ["Image"]);
    if let Some(m) = v.models.first_mut() {
        m.model_type = "qwen3_5_moe".into()
    }
    assert!(!v.images_sendable());
    assert_eq!(
        v.attachment_block_reason().as_deref(),
        Some(
            "Cette conversation contient des images. Chargez LFM3-VL ou Inkling 2 Mini pour continuer."
        )
    );
    if let Some(m) = v.models.first_mut() {
        m.model_type = "lfm3_vl".into()
    }
    if let EngineState::Ready { info, .. } = &mut v.engine {
        info.images_supported = false
    }
    assert_eq!(
        v.attachment_block_reason().as_deref(),
        Some("Mettez le moteur à jour pour envoyer des images avec LFM3-VL.")
    );
    let count = v.conversation().map(|c| c.messages.len());
    v.draft = TextEdit::new("Describe it");
    v.send(&mut Tx::default());
    assert_eq!(
        v.conversation().map(|c| c.messages.len()),
        count,
        "not sent"
    );
    if let EngineState::Ready { info, .. } = &mut v.engine {
        info.images_supported = true
    }
    // Nine pictures are over the limit even when each is fine.
    let key = v.draft_key();
    let one = v.pending_attachments()[0].clone();
    v.attach.drafts.insert(
        key,
        (0..9)
            .map(|_| {
                let mut a = one.clone();
                a.id = crate::macos::uuid();
                a
            })
            .collect(),
    );
    assert!(!v.image_input_within_limits());
    assert!(
        v.attachment_block_reason()
            .unwrap()
            .starts_with("Limite de 8 images")
    );
}

#[test]
fn drafts_follow_their_conversation_and_stale_imports_are_dropped() {
    let t = Temp::new();
    let a_file = t.file("a.txt", b"A");
    let mut s = state(false);
    let first = s.selected.clone().unwrap();
    s.import_chat_files(vec![a_file.clone()]);
    pump(&mut s);
    assert_eq!(names(s.pending_attachments()), ["a.txt"]);
    let other = s.ws.conversations[1].id.clone();
    s.select(other.clone());
    assert!(
        s.pending_attachments().is_empty(),
        "another conversation's composer"
    );
    s.select(first.clone());
    assert_eq!(names(s.pending_attachments()), ["a.txt"]);

    // The same file again is kept once; remove takes it away (not while importing).
    s.import_chat_files(vec![a_file.clone()]);
    pump(&mut s);
    assert_eq!(s.pending_attachments().len(), 1);
    let id = s.pending_attachments()[0].id.clone();
    s.remove_chat_attachment(&id);
    assert!(s.pending_attachments().is_empty());

    // A result that is not the current import's changes nothing.
    s.apply(Event::Attach(Done {
        token: 999,
        batch: Batch {
            attachments: vec![],
            errors: vec!["x".into()],
        },
    }));
    assert!(s.attachment_error().is_none());

    // Cancelled: whatever the thread finds is dropped, and the composer is free again.
    let slow: Recognizer = Arc::new(|_: &Path, _: &str| {
        std::thread::sleep(Duration::from_millis(300));
        Ok("late".into())
    });
    s.attach.recognize = Some(slow);
    let memo = t.0.join("memo.wav");
    crate::attachment::tests::wav(&memo, 8000, 1);
    s.import_chat_files(vec![memo.clone()]);
    assert!(s.transcribing_files());
    s.cancel_chat_file_import();
    assert!(!s.importing_files() && s.can_import_files());
    std::thread::sleep(Duration::from_millis(500));
    for e in s.inbox.as_ref().unwrap().drain() {
        s.apply(e)
    }
    assert!(
        s.pending_attachments().is_empty(),
        "the cancelled transcript is not attached"
    );

    // Deleting a conversation while it imports: the result has nowhere to go.
    s.import_chat_files(vec![memo.clone()]);
    s.delete(&first);
    pump(&mut s);
    assert!(!s.attach.drafts.contains_key(&first));

    // A transcript through the recognizer, stamped as the app does.
    let heard: Recognizer = Arc::new(|_: &Path, locale: &str| {
        assert_eq!(locale, "fr-FR");
        crate::attachment::audio::transcript(&[(0.0, "Bonjour".into()), (65.2, "à tous".into())])
    });
    s.attach.recognize = Some(heard);
    s.select(other);
    s.import_chat_files(vec![memo]);
    pump(&mut s);
    let a = &s.pending_attachments()[0];
    assert!(a.is_audio_transcript());
    assert_eq!(a.text, "[00:00] Bonjour\n[01:05] à tous");
}

#[test]
fn a_running_import_owns_the_composer() {
    let t = Temp::new();
    let note = t.file("note.txt", b"kept");
    let memo = t.0.join("memo.wav");
    crate::attachment::tests::wav(&memo, 8000, 1);
    let mut s = state(false);
    let id = s.selected.clone().unwrap();
    s.import_chat_files(vec![note]);
    pump(&mut s);
    let kept = s.pending_attachments()[0].id.clone();
    let slow: Recognizer = Arc::new(|_: &Path, _: &str| {
        std::thread::sleep(Duration::from_millis(400));
        Ok("[00:00] late".into())
    });
    s.attach.recognize = Some(slow);
    s.import_chat_files(vec![memo.clone()]);
    // An older import's answer arriving now changes nothing, and the import goes on.
    let running = s.attach.import.as_ref().unwrap().token;
    s.apply(Event::Attach(Done {
        token: running.wrapping_sub(1),
        batch: Batch {
            attachments: vec![],
            errors: vec!["stale".into()],
        },
    }));
    assert!(s.importing_files() && s.attachment_error().is_none());
    assert_eq!(names(s.pending_attachments()), ["note.txt"]);
    // Nothing is removed while it runs.
    s.remove_chat_attachment(&kept);
    assert_eq!(names(s.pending_attachments()), ["note.txt"]);
    // Clearing the conversation's draft stops its import.
    let cancel = s.attach.import.as_ref().unwrap().cancel.clone();
    s.clear_attachment_draft(&id);
    assert!(s.attach.import.is_none() && cancel.load(std::sync::atomic::Ordering::Relaxed));
    std::thread::sleep(Duration::from_millis(600));
    for e in s.inbox.as_ref().unwrap().drain() {
        s.apply(e)
    }
    assert!(s.pending_attachments().is_empty() && !s.importing_files());
}

#[test]
fn only_messages_with_pictures_carry_images() {
    let mut s = state(true);
    s.import_pasted_image(crate::attachment::base64_decode(PIXEL).unwrap());
    pump(&mut s);
    assert_eq!(names(s.pending_attachments()), ["Image"]);
    s.engine = EngineState::Loading(s.models[0].name.clone());
    s.draft = TextEdit::new("What is it?");
    s.send(&mut Tx::default());
    let a = s.active.clone().unwrap();
    s.apply(Event::Complete {
        request_id: a.request_id.clone(),
        stats: None,
        answer: Some("A pixel.".into()),
        stop_reason: None,
        context_full: false,
    });
    s.draft = TextEdit::new("And now?");
    s.send(&mut Tx::default());
    let a = s.active.clone().unwrap();
    let request = s.generate_request(&a);
    let users: Vec<&serde_json::Value> = request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "user")
        .collect();
    // The demo conversation's earlier question, the picture's, then the text-only one.
    let with: Vec<usize> = users
        .iter()
        .enumerate()
        .filter(|(_, m)| m.get("images").is_some())
        .map(|(i, _)| i)
        .collect();
    assert_eq!(with, [users.len() - 2], "{users:?}");
    assert_eq!(
        users[users.len() - 2]["images"].as_array().map(Vec::len),
        Some(1)
    );
    assert_eq!(users[users.len() - 1]["content"], "And now?");
}

#[test]
fn nothing_imports_while_generating() {
    let t = Temp::new();
    let a = t.file("a.txt", b"A");
    let mut s = state(false);
    s.engine = EngineState::Loading(s.models[0].name.clone());
    s.draft = TextEdit::new("Hi");
    s.send(&mut Tx::default());
    assert!(s.generating() && !s.can_import_files());
    s.import_chat_files(vec![a]);
    assert!(!s.importing_files());
    s.import_pasted_image(crate::attachment::base64_decode(PIXEL).unwrap());
    assert!(!s.importing_files() && s.attachment_error().is_none());
}

#[test]
fn dictation_types_into_the_draft() {
    use crate::speech::{Draft, Heard};
    let mut d = Draft {
        confirmed: "Hello".into(),
        french_spacing: false,
    };
    assert_eq!(d.receive("world", false), "Hello world");
    assert_eq!(d.confirmed, "Hello", "a partial phrase is not kept");
    assert_eq!(d.receive("world", true), "Hello world");
    assert_eq!(d.receive("!", true), "Hello world!");
    assert_eq!(d.receive(", then", true), "Hello world!, then");
    assert_eq!(d.receive("", true), "Hello world!, then");
    let mut f = Draft {
        confirmed: "Bonjour".into(),
        french_spacing: true,
    };
    assert_eq!(f.receive("?", true), "Bonjour ?");
    assert_eq!(f.receive(")", true), "Bonjour ?)");
    let mut e = Draft::default();
    assert_eq!(e.receive("Start", true), "Start");
    let mut sp = Draft {
        confirmed: "end ".into(),
        french_spacing: false,
    };
    assert_eq!(sp.receive("next", true), "end next");

    let mut s = state(false);
    s.draft = TextEdit::new("Note:");
    s.start_dictation();
    assert!(s.voice.starting);
    let token = s.voice_token();
    s.dictation_receive(Heard {
        token,
        kind: 2,
        text: "fr".into(),
    });
    assert!(s.voice.recording && !s.voice.starting);
    s.dictation_receive(Heard {
        token,
        kind: 0,
        text: "ça marche".into(),
    });
    assert_eq!(s.draft.text, "Note: ça marche");
    s.dictation_receive(Heard {
        token,
        kind: 1,
        text: "ça marche".into(),
    });
    s.dictation_receive(Heard {
        token,
        kind: 1,
        text: "!".into(),
    });
    assert_eq!(s.draft.text, "Note: ça marche !");
    // Another conversation's composer is left alone.
    let other = s.ws.conversations[1].id.clone();
    s.select(other);
    s.draft = TextEdit::new("");
    s.dictation_receive(Heard {
        token,
        kind: 0,
        text: "plus".into(),
    });
    assert_eq!(s.draft.text, "");
    s.toggle_dictation();
    assert!(!s.voice.recording && !s.voice.starting);
    // A stopped session's events are ignored; an error stops and shows.
    s.dictation_receive(Heard {
        token,
        kind: 4,
        text: "late".into(),
    });
    assert!(s.voice.error.is_none());
    s.start_dictation();
    let t2 = s.voice_token();
    s.dictation_receive(Heard {
        token: t2,
        kind: 4,
        text: "Reconnaissance vocale non autorisée.".into(),
    });
    assert!(
        !s.voice.starting
            && s.voice.error.as_deref() == Some("Reconnaissance vocale non autorisée.")
    );
    s.start_dictation();
    assert!(s.voice.error.is_none(), "a new start clears the error");
    s.stop_dictation();
}

#[test]
fn recognizer_results_parse() {
    assert_eq!(
        crate::speech::results(r#"[[0.5,"a"],[null,"b"]]"#).map(|v| v.len()),
        Some(2)
    );
    assert!(
        crate::speech::results(r#"[[null,"b"]]"#).unwrap()[0]
            .0
            .is_nan()
    );
    assert_eq!(crate::speech::results("[]"), Some(vec![]));
    for bad in ["", "{}", r#"[["x","y"]]"#, r#"[[1]]"#, r#"[[1, 2]]"#] {
        let parsed = crate::speech::results(bad);
        assert!(
            parsed.is_none()
                || parsed
                    .as_ref()
                    .is_some_and(|v| v.iter().all(|(s, _)| s.is_nan())),
            "{bad}: {parsed:?}"
        );
    }
}

/// The real recognizer on a spoken file (`say`), when `MLXL3_SPEECH_REAL=1`: downloads the
/// language's assets the first time.
#[test]
#[ignore]
fn real_transcription() {
    if std::env::var("MLXL3_SPEECH_REAL").as_deref() != Ok("1") {
        return;
    }
    let t = Temp::new();
    let aiff = t.0.join("spoken.aiff");
    let wav = t.0.join("spoken.wav");
    assert!(
        std::process::Command::new("say")
            .args(["-v", "Thomas", "-o"])
            .arg(&aiff)
            .arg("Bonjour à tous. Nous livrons le portage Rune la semaine prochaine.")
            .status()
            .unwrap()
            .success()
    );
    assert!(
        std::process::Command::new("afconvert")
            .args(["-f", "WAVE", "-d", "LEI16@16000"])
            .arg(&aiff)
            .arg(&wav)
            .status()
            .unwrap()
            .success()
    );
    let never = std::sync::atomic::AtomicBool::new(false);
    let text = crate::speech::transcribe_file(&wav, "fr-FR", &never).unwrap();
    eprintln!("transcript: {text:?}");
    assert!(text.starts_with("[00:0"), "{text}");
    assert!(
        text.to_lowercase().contains("rune") || text.to_lowercase().contains("portage"),
        "{text}"
    );
    // Cancelled before it starts: the recognizer stops and says so.
    let cancelled = std::sync::atomic::AtomicBool::new(true);
    assert_eq!(
        crate::speech::transcribe_file(&wav, "fr-FR", &cancelled),
        Err(ImportError::Cancelled)
    );
    // Not audio.
    let junk = t.file("junk.wav", b"nope");
    assert_eq!(
        crate::speech::transcribe_file(&junk, "fr-FR", &never),
        Err(ImportError::InvalidAudio)
    );
}

/// The app's recognizer and this port's on the same files: `MLXL3_SPEECH_ORACLE=<folder>`
/// holding the audio files and `swift-<lang>.jsonl` (the oracle's `audio` mode).
#[test]
#[ignore]
fn speech_matches_the_app() {
    let Some(dir) = std::env::var_os("MLXL3_SPEECH_ORACLE").map(PathBuf::from) else {
        return;
    };
    let never = std::sync::atomic::AtomicBool::new(false);
    let mut compared = 0;
    for (lang, locale) in [("fr", "fr-FR"), ("en", "en-US")] {
        crate::i18n::set_french(true);
        for line in std::fs::read_to_string(dir.join(format!("swift-{lang}.jsonl")))
            .unwrap()
            .lines()
        {
            let want: serde_json::Value = serde_json::from_str(line).unwrap();
            let name = want["name"].as_str().unwrap();
            let recognize = |p: &Path| crate::speech::transcribe_file(p, locale, &never);
            let got = match crate::attachment::audio::read(&dir.join(name), &recognize) {
                Ok(a) => {
                    serde_json::json!({"name": name, "text": a.text, "fileBytes": a.file_bytes})
                }
                Err(e) => serde_json::json!({"name": name, "error": e.message()}),
            };
            assert_eq!(got, want, "{name}");
            compared += 1;
        }
    }
    assert_eq!(compared, 5);
}
