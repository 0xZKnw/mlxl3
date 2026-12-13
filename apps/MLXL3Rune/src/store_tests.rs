//! `ConversationStore`: where the history lives, what is refused, how it is replaced.

use super::*;
use serde_json::json;
use std::os::unix::fs::MetadataExt;

struct Temp(PathBuf);
impl Temp {
    fn new() -> Temp {
        let p = std::env::temp_dir().join(format!("mlxl3-rune-store-{}", uuid()));
        std::fs::create_dir_all(&p).unwrap();
        Temp(p)
    }
    fn file(&self) -> PathBuf {
        self.0.join("conversations.json")
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn conversation(id: &str, messages: &[(&str, &str)]) -> Conversation {
    let mut c = Conversation::new("t");
    c.id = id.into();
    c.messages = messages
        .iter()
        .map(|(id, role)| {
            let mut m = Message::new(role, "x");
            m.id = (*id).into();
            m
        })
        .collect();
    c
}

fn workspace() -> Workspace {
    Workspace {
        conversations: vec![conversation(
            "A0000000-0000-4000-8000-000000000001",
            &[("M1", "user"), ("M2", "assistant")],
        )],
        ..Workspace::default()
    }
}

fn with(mut w: Workspace, key: &str, v: Value) -> Workspace {
    w.extra.insert(key.into(), v);
    w
}

#[test]
fn the_packaged_app_uses_the_apps_history_and_builds_their_own() {
    assert!(is_app_executable(Path::new(
        "/Applications/MLXL3 Desktop.app/Contents/MacOS/MLXL3Studio"
    )));
    assert!(is_app_executable(Path::new(
        "/x/dist/rune/MLXL3 Desktop.app/Contents/MacOS/MLXL3Studio"
    )));
    for other in [
        "/x/target/release/mlxl3-rune-prototype",
        "/x/target/debug/deps/mlxl3_rune_prototype-1",
        "/x/MLXL3Studio",
        "/x/Other/Contents/MacOS/MLXL3Studio",
        "/x/A.app/Contents/MacOS/Other",
        "/x/A.app/MacOS/MLXL3Studio",
        "MacOS/MLXL3Studio",
    ] {
        assert!(!is_app_executable(Path::new(other)), "{other}");
    }
    // Tests run outside a bundle: never the app's own file.
    if std::env::var_os("MLXL3_CONVERSATIONS_PATH").is_none() {
        assert_ne!(default_path(), app_history_path())
    }
}

#[test]
fn unchanged_history_is_not_rewritten_and_the_previous_file_is_the_backup() {
    let t = Temp::new();
    let path = t.file();
    let backup = t.0.join("conversations.json.backup");
    let mut written = None;
    let mut w = workspace();
    assert_eq!(save(&path, &w, &mut written), Ok(true));
    assert!(!backup.exists(), "nothing to keep the first time");
    let first = std::fs::metadata(&path).unwrap().ino();
    assert_eq!(
        save(&path, &w, &mut written),
        Ok(false),
        "same content, our file: no write"
    );
    assert_eq!(std::fs::metadata(&path).unwrap().ino(), first);
    w.system_prompt = "changed".into();
    let before = std::fs::read(&path).unwrap();
    assert_eq!(save(&path, &w, &mut written), Ok(true));
    assert_eq!(std::fs::read(&backup).unwrap(), before);
    assert_eq!(
        std::fs::metadata(&backup).unwrap().ino(),
        first,
        "the backup is the previous file, linked, not copied"
    );
    assert_eq!(load(&path).unwrap(), Some(w.clone()));
    assert!(std::fs::read_dir(&t.0).unwrap().all(|e| {
        let n = e.unwrap().file_name();
        let n = n.to_string_lossy();
        !n.contains(".tmp-") && !n.contains(".backup-")
    }));
    // Another process replaced the file: the same content is written again (it is not ours).
    std::fs::write(&path, serde_json::to_vec(&workspace()).unwrap()).unwrap();
    assert_eq!(save(&path, &w, &mut written), Ok(true));
    assert_eq!(load(&path).unwrap(), Some(w));
}

#[test]
fn a_history_that_cannot_be_read_is_never_overwritten() {
    let t = Temp::new();
    let path = t.file();
    for foreign in [&br#"{"version":3,"conversations":[],"temperature":0,"topK":0,"repetitionPenalty":1,"systemPrompt":""}"#[..], b"{", b""] {
        std::fs::write(&path, foreign).unwrap();
        let mut written = None;
        assert!(save(&path, &workspace(), &mut written).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), foreign);
        assert!(written.is_none() && !t.0.join("conversations.json.backup").exists());
    }
    // A file this store wrote and that changed under it is read again before being replaced.
    let mut written = None;
    std::fs::remove_file(&path).unwrap();
    save(&path, &workspace(), &mut written).unwrap();
    std::fs::write(&path, b"{").unwrap();
    assert!(save(&path, &workspace(), &mut written).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"{");
}

#[test]
fn what_the_app_refuses_to_read_or_save() {
    let ok = workspace();
    assert_eq!(validate(&ok), Ok(()));
    let mut dup = workspace();
    dup.conversations
        .push(conversation("a0000000-0000-4000-8000-000000000001", &[]));
    let mut msg = workspace();
    msg.conversations[0].messages[1].id = "m1".into();
    let mut role = workspace();
    role.conversations[0].messages[0].role = "system".into();
    let c = "A0000000-0000-4000-8000-000000000001";
    let draft = |text: &str| json!({"conversationID": c, "text": text, "attachments": []});
    let project = |id: &str, name: &str| json!({"id": id, "name": name});
    let p = "B0000000-0000-4000-8000-000000000002";
    let mut in_unknown = workspace();
    in_unknown.conversations[0].project_id = Some(p.into());
    let mut in_known = with(workspace(), "projects", json!([project(p, "Site")]));
    in_known.conversations[0].project_id = Some(p.to_lowercase());
    assert_eq!(validate(&in_known), Ok(()), "ids compare as UUIDs");
    let doc = |project: &str, text: &str| json!({"id": uuid(), "projectID": project, "text": text});
    let many_drafts: Vec<Workspace> = vec![{
        let mut w = workspace();
        w.conversations = (0..129)
            .map(|i| conversation(&format!("C{i}"), &[]))
            .collect();
        w.extra.insert("drafts".into(), Value::Array((0..129).map(|i| json!({"conversationID": format!("C{i}"), "text": "x", "attachments": []})).collect()));
        w
    }];
    let ok_cases = [
        with(
            workspace(),
            "drafts",
            json!([draft(&"x".repeat(64 * 1024))]),
        ),
        with(
            workspace(),
            "projects",
            json!([project(p, &"e\u{301}".repeat(100))]),
        ),
        with(workspace(), "labUsage", json!({"days": {}})),
        with(
            with(workspace(), "projects", json!([project(p, "Site")])),
            "documents",
            json!([doc(p, &"x".repeat(crate::attachment::MAX_TEXT_BYTES))]),
        ),
    ];
    for (i, w) in ok_cases.iter().enumerate() {
        assert_eq!(validate(w), Ok(()), "accepted case {i}")
    }
    let bad = [
        dup,
        msg,
        role,
        in_unknown,
        with(
            workspace(),
            "drafts",
            json!([draft(&"x".repeat(64 * 1024 + 1))]),
        ),
        with(workspace(), "drafts", json!([draft("a"), draft("b")])),
        with(
            workspace(),
            "drafts",
            json!([{"conversationID": "C9", "text": "x", "attachments": []}]),
        ),
        with(
            workspace(),
            "drafts",
            json!([{"conversationID": c, "text": "x"}]),
        ),
        with(workspace(), "drafts", json!({})),
        with(workspace(), "projects", json!([project(p, " \n\u{200B}")])),
        with(
            workspace(),
            "projects",
            json!([project(p, &"e\u{301}".repeat(101))]),
        ),
        with(
            workspace(),
            "projects",
            json!([project(p, "a"), project(&p.to_lowercase(), "b")]),
        ),
        with(workspace(), "projects", json!([{"id": p}])),
        with(workspace(), "profiles", json!([{"id": p}, {"id": p}])),
        with(workspace(), "documents", json!([doc(p, "x")])),
        with(
            with(workspace(), "projects", json!([project(p, "Site")])),
            "documents",
            json!([doc(p, &"x".repeat(crate::attachment::MAX_TEXT_BYTES + 1))]),
        ),
        with(workspace(), "labUsage", json!({"days": [1, 2]})),
        many_drafts[0].clone(),
    ];
    for (i, w) in bad.iter().enumerate() {
        assert!(validate(w).is_err(), "refused case {i}")
    }
    // A refused workspace is neither saved nor read.
    let t = Temp::new();
    assert!(save(&t.file(), &bad[0], &mut None).is_err() && !t.file().exists());
    std::fs::write(t.file(), serde_json::to_vec(&bad[4]).unwrap()).unwrap();
    assert!(load(&t.file()).is_err());
}

#[test]
fn drafts_keep_their_text_and_attachments() {
    use crate::attachment::{ChatAttachment, ChatImage};
    let d = Draft {
        plan: false,
        conversation: "C".into(),
        text: "hé".into(),
        attachments: vec![
            ChatAttachment::new("a.txt", "abc", 3, None),
            ChatAttachment::new(
                "p.png",
                "",
                4,
                Some(ChatImage {
                    mime_type: "image/png".into(),
                    data: vec![1, 2, 3, 4],
                }),
            ),
        ],
    };
    assert_eq!(Draft::from_json(&d.to_json()), Some(d.clone()));
    assert_eq!(d.byte_count(), 3 + 3 + 4);
    assert!(d.valid());
    let mut nine = d.clone();
    nine.attachments = (0..9)
        .map(|i| ChatAttachment::new(format!("{i}.txt"), "x", 1, None))
        .collect();
    assert!(!nine.valid());
    let mut gif = d.clone();
    gif.attachments[1].image.as_mut().unwrap().mime_type = "image/gif".into();
    assert!(!gif.valid());
}

#[test]
fn v2_workspace_opens_without_replaying_tools_and_round_trips_with_backup() {
    let dir = Temp::new();
    let path = dir.file();
    let mut w = workspace();
    let task = w.conversations[0].id.clone();
    w.model = Some("local-model".into());
    let project = uuid();
    w.conversations[0].project_id = Some(project.clone());
    w.conversations[0].messages[1].was_streaming = true;
    w.extra.insert(
        "projects".into(),
        json!([{"id":project,"name":"Tests","instructions":"retain"}]),
    );
    w.extra.insert(
        "memories".into(),
        json!([{"id":uuid(),"text":"Bonjour","createdAt":"2026-12-01T10:00:00Z"}]),
    );
    w.extra.insert("futureField".into(), json!({"keep":42}));
    let original = serde_json::to_vec(&w).unwrap();
    std::fs::write(&path, &original).unwrap();
    let mut s = crate::open_history(path.clone(), false);
    assert!(s.warning.is_none(), "{:?}", s.warning);
    assert_eq!(s.projects().len(), 1);
    assert_eq!(s.memories().len(), 1);
    assert_eq!(s.ws.model, w.model);
    assert!(!s.generating());
    assert_eq!(std::fs::read(&path).unwrap(), original);
    assert_eq!(s.selected.as_ref(), Some(&task));
    assert_eq!(s.conversation().unwrap().messages[1].content, "x");
    assert!(!s.conversation().unwrap().messages[1].was_streaming);
    s.resume_interrupted("M2");
    assert!(!s.draft.text.is_empty() && !s.generating());
    s.draft = rune::TextEdit::new("my own draft");
    s.resume_interrupted("M2");
    assert_eq!(s.draft.text, "my own draft");
    s.save_now();
    let backup = dir.0.join("conversations.json.backup");
    assert_eq!(std::fs::read(&backup).unwrap(), original);
    assert_eq!(load(&backup).unwrap(), Some(w));
    let mut back = crate::open_history(path, false);
    back.select(task);
    assert_eq!(back.draft.text, "my own draft");
    assert_eq!(back.ws.extra["futureField"]["keep"], 42);
    assert_eq!(back.memories()[0].text, "Bonjour");
    assert_eq!(back.ws.version, 2);
}

#[test]
fn initial_backup_survives_rotation_and_recovery_with_undo() {
    let t = Temp::new();
    let path = t.file();
    let mut original = workspace();
    original.extra.insert("futureField".into(), json!({"n":42}));
    let original = serde_json::to_vec_pretty(&original).unwrap();
    std::fs::write(&path, &original).unwrap();
    let mut s = crate::open_history(path.clone(), false);
    assert!(s.recovery.is_none());
    for name in ["second", "third"] {
        s.ws.conversations[0].title = name.into();
        assert!(s.try_save_history());
    }
    let initial = t.0.join("conversations.json.initial-v3");
    assert_eq!(std::fs::read(&initial).unwrap(), original);
    assert_eq!(
        load(&t.0.join("conversations.json.backup"))
            .unwrap()
            .unwrap()
            .conversations[0]
            .title,
        "second"
    );
    let last = std::fs::read(&path).unwrap();
    crate::recovery::open(&mut s);
    let mut ui = rune::Runtime::new(s, crate::view::view, (820., 600.), rune::Env::default());
    ui.frame(0.);
    assert!(ui.find("recovery-panel").is_some());
    ui.click("recovery-1");
    ui.frame(0.1);
    assert_eq!(std::fs::read(&path).unwrap(), last);
    ui.click("recovery-confirm");
    ui.frame(0.2);
    assert!(ui.state.quit_requested && ui.state.path.is_none());
    ui.state.will_terminate();
    assert_eq!(std::fs::read(&path).unwrap(), original);
    assert_eq!(
        std::fs::read(t.0.join("conversations.json.before-restore")).unwrap(),
        last
    );
}

#[test]
fn corrupt_primary_is_archived_and_replaced_only_after_confirmation() {
    let t = Temp::new();
    let path = t.file();
    std::fs::write(&path, b"{").unwrap();
    let copy = t.0.join("conversations.json.backup");
    let expected = serde_json::to_vec(&workspace()).unwrap();
    std::fs::write(&copy, &expected).unwrap();
    let s = crate::open_history(path.clone(), false);
    let mut ui = rune::Runtime::new(s, crate::view::view, (1180., 780.), rune::Env::default());
    ui.frame(0.);
    ui.click("recovery-0");
    ui.frame(0.1);
    std::fs::write(&copy, b"{}").unwrap();
    ui.click("recovery-confirm");
    ui.frame(0.2);
    assert!(!ui.state.quit_requested);
    assert_eq!(std::fs::read(&path).unwrap(), b"{");
    ui.click("recovery-close");
    ui.frame(0.3);
    std::fs::write(&copy, &expected).unwrap();
    ui.update(|s, _| crate::recovery::open(s));
    ui.frame(0.4);
    ui.click("recovery-0");
    ui.frame(0.5);
    ui.click("recovery-confirm");
    ui.frame(0.6);
    assert!(ui.state.quit_requested);
    assert_eq!(std::fs::read(&path).unwrap(), expected);
    assert!(
        std::fs::read_dir(&t.0).unwrap().flatten().any(|e| e
            .file_name()
            .to_string_lossy()
            .contains(".damaged-")
            && std::fs::read(e.path()).unwrap() == b"{")
    );
}

#[test]
fn recovery_never_offers_to_replace_a_future_version() {
    let t = Temp::new();
    let path = t.file();
    std::fs::write(&path, br#"{"version":99}"#).unwrap();
    std::fs::write(
        t.0.join("conversations.json.backup"),
        serde_json::to_vec(&workspace()).unwrap(),
    )
    .unwrap();
    let s = crate::open_history(path.clone(), false);
    let mut ui = rune::Runtime::new(s, crate::view::view, (820., 600.), rune::Env::default());
    ui.frame(0.);
    assert!(ui.find("recovery-panel").is_some() && ui.find("recovery-confirm").is_none());
    ui.click("recovery-close");
    ui.frame(0.1);
    assert!(!ui.state.try_save_history());
    assert_eq!(std::fs::read(path).unwrap(), br#"{"version":99}"#);
}

#[test]
fn home_draft_survives_relaunch_and_clears_after_removal() {
    let t = Temp::new();
    let path = t.file();
    let mut s = crate::open_history(path.clone(), false);
    s.draft = rune::TextEdit::new("pas encore envoyé");
    s.attach.drafts.insert(
        String::new(),
        vec![crate::attachment::ChatAttachment::new(
            "notes.txt",
            "abc",
            3,
            None,
        )],
    );
    assert!(s.try_save_history());
    let mut s = crate::open_history(path.clone(), false);
    assert_eq!(s.draft.text, "pas encore envoyé");
    assert_eq!(s.pending_attachments()[0].text, "abc");
    s.draft = rune::TextEdit::new("");
    s.clear_attachment_draft("");
    assert!(s.try_save_history());
    assert!(
        !load(&path)
            .unwrap()
            .unwrap()
            .extra
            .contains_key("trellisHomeDraft")
    );
}

#[test]
fn sampling_switch_is_independent_and_survives_restart() {
    let dir = Temp::new();
    let mut s = crate::open_history(dir.file(), false);
    s.switch_sampling_model(Some("alpha".into()));
    s.sampling.temperature = 0.73;
    s.sampling.top_k = 12;
    s.switch_sampling_model(Some("beta".into()));
    assert_eq!(
        s.sampling.temperature,
        crate::engine::Sampling::default().temperature
    );
    s.sampling.temperature = 0.8;
    s.save_now();
    let mut b = crate::open_history(dir.file(), false);
    assert_eq!(b.sampling.temperature, 0.8);
    b.switch_sampling_model(Some("alpha".into()));
    assert_eq!((b.sampling.temperature, b.sampling.top_k), (0.73, 12));
    b.ws.extra.get_mut("modelSampling").unwrap()["bad"] = json!([50, 42, 1, 1, 0]);
    b.switch_sampling_model(Some("bad".into()));
    assert_eq!(
        b.sampling.temperature,
        crate::engine::Sampling::default().temperature
    );
}

#[test]
fn crash_reopens_a_real_checkpoint_without_replaying_the_request() {
    let dir = Temp::new();
    let mut s = crate::State::default();
    crate::scene_estampe_qwen(&mut s);
    s.path = Some(dir.file());
    s.engine = crate::EngineState::Loading(s.ws.model.clone().unwrap());
    s.draft = rune::TextEdit::new("Continue the review");
    let mut tx = rune::Tx::default();
    s.send(&mut tx);
    let active = s.active.as_ref().unwrap();
    let id = active.request_id.clone();
    let first = crate::open_history(dir.file(), false);
    assert_eq!(first.selected, s.selected);
    assert_eq!(
        first.conversation().unwrap().messages[0].content,
        "Continue the review"
    );
    assert!(!first.generating() && !first.pending_send);
    s.clock = 2.;
    s.apply(crate::engine::Event::Delta {
        request_id: id,
        phase: crate::engine::Phase::Answer,
        text: "Saved partial reply".into(),
    });
    crate::poll(&mut s, 3.1, &mut tx);
    let reopened = crate::open_history(dir.file(), false);
    let reply = &reopened.conversation().unwrap().messages[1];
    assert_eq!(reply.content, "Saved partial reply");
    assert_eq!(reply.extra["interrupted"], true);
    assert!(!reopened.generating() && !reopened.pending_send);
}

#[test]
fn opt_in_session_restores_task_draft_and_panels_without_replaying_work() {
    let dir = Temp::new();
    let domain = format!("io.mlxl3.rune.resume.{}", uuid());
    let defaults = || crate::defaults::Defaults::open(&domain).unwrap();
    let reopen = || crate::open_session(dir.file(), false, Some(defaults()));
    let mut s = reopen();
    assert!(!s.prefs.resume_task);
    s.ws = workspace();
    let id = s.ws.conversations[0].id.clone();
    s.select(id.clone());
    s.draft = rune::TextEdit::new("not sent");
    s.will_terminate();
    assert!(reopen().selected.is_none());
    defaults().set_f64(crate::prefs::key::RESUME_TASK, 2.);
    assert!(reopen().selected.is_none());
    s.prefs.resume_task = true;
    s.sidebar = true;
    s.inspector = true;
    s.draft = rune::TextEdit::new("before sleep");
    s.touch();
    s.power_changed(rune::PowerEvent::WillSleep);
    assert_eq!(reopen().draft.text, "before sleep");
    s.power_changed(rune::PowerEvent::DidWake { user: false });
    s.power_changed(rune::PowerEvent::DidWake { user: true });
    assert!(s.dirty_at.is_none() && !s.pending_send && !s.generating());
    s.draft = rune::TextEdit::new("not sent");
    s.will_terminate();
    let mut next = reopen();
    assert_eq!(next.selected.as_deref(), Some(id.as_str()));
    assert_eq!(next.draft.text, "not sent");
    assert!(next.inspector && next.sidebar);
    assert!(!next.pending_send && !next.generating() && next.studio.is_none());
    next.new_chat();
    next.will_terminate();
    let home = reopen();
    assert!(home.selected.is_none() && !home.inspector && home.draft.text.is_empty());
    next.ws.selected = Some(uuid());
    next.save_now();
    assert!(reopen().selected.is_none());
    next.select(id.clone());
    next.prefs.resume_task = false;
    next.will_terminate();
    assert!(reopen().selected.is_none());
    let mut w = workspace();
    w.conversations[0].messages[1].was_streaming = true;
    w.conversations
        .push(conversation(&uuid(), &[("M3", "user")]));
    w.selected = Some(w.conversations[1].id.clone());
    save(&dir.file(), &w, &mut None).unwrap();
    defaults().set_bool(crate::prefs::key::RESUME_TASK, true);
    let recovered = reopen();
    assert_eq!(recovered.selected, Some(id));
    assert!(!recovered.pending_send && !recovered.generating());
    defaults().remove_domain();
}
