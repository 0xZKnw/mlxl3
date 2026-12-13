//! `drafts`: each conversation keeps its composer text and attachments, through selection,
//! deletion, a save and the next launch.

use rune::TextEdit;
use serde_json::json;

use crate::State;
use crate::attachment::ChatAttachment;
use crate::store::{self, Conversation};

fn state(n: usize) -> (State, Vec<String>) {
    let mut s = State::default();
    s.accel.dry_run = true;
    s.ws.conversations = (0..n).map(|i| Conversation::new(format!("c{i}"))).collect();
    let ids = s.ws.conversations.iter().map(|c| c.id.clone()).collect();
    (s, ids)
}

fn saved(s: &State) -> Vec<(String, String)> {
    store::drafts(&s.ws)
        .unwrap()
        .into_iter()
        .map(|d| (d.conversation, d.text))
        .collect()
}

#[test]
fn each_conversation_keeps_its_own_text() {
    let (mut s, ids) = state(3);
    s.draft = TextEdit::new("home");
    s.select(ids[0].clone());
    assert_eq!(
        s.draft.text, "",
        "a conversation without a draft opens empty"
    );
    s.draft = TextEdit::new("zero");
    s.select(ids[1].clone());
    s.draft = TextEdit::new("one");
    s.select(ids[0].clone());
    assert_eq!(s.draft.text, "zero");
    assert_eq!(
        (
            s.draft_text(&ids[1]),
            s.draft_text(&ids[0]),
            s.draft_text(&ids[2])
        ),
        ("one", "zero", "")
    );
    s.select(ids[0].clone());
    assert_eq!(
        s.draft.text, "zero",
        "selecting the open one changes nothing"
    );
    s.new_chat();
    assert_eq!(s.draft.text, "home", "the home screen keeps its own");
    // Emptied text leaves no draft behind.
    s.select(ids[1].clone());
    s.draft = TextEdit::new("");
    s.select(ids[2].clone());
    assert!(!s.attach.texts.contains_key(&ids[1]));
    assert!(
        !s.attach.texts.contains_key(&ids[2]),
        "the open one's text is only in the composer"
    );
}

#[test]
fn a_message_sent_from_home_leaves_no_draft_anywhere() {
    let (mut s, _) = state(0);
    let mut tx = rune::Tx::default();
    s.engine = crate::EngineState::Loading("local".into());
    s.draft = TextEdit::new("Bonjour");
    s.send(&mut tx);
    assert!(s.pending_send);
    let id = s.selected.clone().unwrap();
    assert!(s.draft.text.is_empty() && s.attach.texts.is_empty());
    s.new_chat();
    assert_eq!(
        s.draft.text, "",
        "the sent text is not the home screen's draft"
    );
    s.select(id);
    assert_eq!(s.draft.text, "");
}

#[test]
fn a_deleted_conversation_comes_back_with_its_draft() {
    let (mut s, ids) = state(3);
    s.select(ids[1].clone());
    s.draft = TextEdit::new("not finished");
    s.select(ids[0].clone());
    s.draft = TextEdit::new("open one");
    // Deleting another conversation takes its draft with it.
    s.delete(&ids[1]);
    assert!(!s.attach.texts.contains_key(&ids[1]));
    assert_eq!(s.deleted.as_ref().unwrap().text, "not finished");
    assert_eq!(s.draft.text, "open one");
    s.undo_delete_conversation();
    assert_eq!(
        (s.selected.as_deref(), s.draft.text.as_str()),
        (Some(ids[1].as_str()), "not finished")
    );
    assert_eq!(s.draft_text(&ids[0]), "open one");
    // Deleting the open conversation: home's draft in the composer, its own kept for the undo.
    s.new_chat();
    s.draft = TextEdit::new("home");
    s.select(ids[0].clone());
    s.delete(&ids[0]);
    assert_eq!(
        (s.selected.as_deref(), s.draft.text.as_str()),
        (None, "home")
    );
    s.undo_delete_conversation();
    assert_eq!(s.draft.text, "open one");
}

#[test]
fn drafts_are_saved_open_one_first_and_restored_at_launch() {
    let (mut s, ids) = state(3);
    let dir = std::env::temp_dir().join(format!("mlxl3-rune-drafts-{}", store::uuid()));
    let path = dir.join("conversations.json");
    s.path = Some(path.clone());
    s.select(ids[2].clone());
    s.draft = TextEdit::new("two");
    s.attach.drafts.insert(
        ids[0].clone(),
        vec![ChatAttachment::new("a.txt", "abc", 3, None)],
    );
    s.select(ids[1].clone());
    s.draft = TextEdit::new("one");
    s.save_now();
    assert!(s.warning.is_none(), "{:?}", s.warning);
    assert_eq!(
        saved(&s),
        [
            (ids[1].clone(), "one".into()),
            (ids[0].clone(), String::new()),
            (ids[2].clone(), "two".into())
        ]
    );
    // The next launch.
    let before = std::fs::read(&path).unwrap();
    let mut t = crate::open_history(path.clone(), false);
    assert!(t.on_home() && t.ws.selected.is_none());
    assert!(t.draft.text.is_empty() && t.pending_attachments().is_empty());
    assert_eq!(t.history().len(), 3);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "opening the app must not rewrite history"
    );
    t.select(ids[1].clone());
    assert_eq!(
        (t.draft.text.as_str(), t.draft_text(&ids[2])),
        ("one", "two")
    );
    assert_eq!(t.attach.drafts[&ids[0]][0].text, "abc");
    // An empty composer everywhere saves an empty list.
    for id in &ids {
        t.attach.texts.remove(id);
        t.attach.drafts.remove(id);
    }
    t.draft = TextEdit::new("");
    t.path = Some(path.clone());
    t.save_now();
    assert_eq!(
        store::load(&path).unwrap().unwrap().extra["drafts"],
        json!([])
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_draft_past_the_limits_stays_open_but_is_not_saved() {
    let (mut s, ids) = state(2);
    let dir = std::env::temp_dir().join(format!("mlxl3-rune-drafts-{}", store::uuid()));
    s.path = Some(dir.join("conversations.json"));
    s.select(ids[0].clone());
    s.draft = TextEdit::new("x".repeat(64 * 1024 + 1));
    s.attach.texts.insert(ids[1].clone(), "kept".into());
    s.save_now();
    assert!(
        s.warning.as_deref().is_some_and(|w| w.contains("64")),
        "{:?}",
        s.warning
    );
    assert_eq!(saved(&s), [(ids[1].clone(), "kept".into())]);
    assert_eq!(s.draft.text.len(), 64 * 1024 + 1, "never truncated");
    // Exactly at the limit is saved.
    s.draft = TextEdit::new("x".repeat(64 * 1024));
    s.warning = None;
    s.save_now();
    assert!(s.warning.is_none());
    assert_eq!(saved(&s).len(), 2);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_unreadable_history_is_reported_and_kept() {
    let (mut s, _) = state(1);
    let dir = std::env::temp_dir().join(format!("mlxl3-rune-drafts-{}", store::uuid()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("conversations.json");
    std::fs::write(&path, b"{\"version\":9}").unwrap();
    s.path = Some(path.clone());
    s.save_now();
    assert!(
        s.warning
            .as_deref()
            .is_some_and(|w| w.starts_with("Échec de sauvegarde") || w.starts_with("Save failed"))
    );
    assert_eq!(std::fs::read(&path).unwrap(), b"{\"version\":9}");
    let _ = std::fs::remove_dir_all(dir);
}
