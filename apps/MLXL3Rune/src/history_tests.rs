//! Export and import of the workspace (`exportConversations`, `importWorkspace(from:)`).

use rune::TextEdit;
use serde_json::{Value, json};

use crate::State;
use crate::store::{self, Conversation, Workspace};

struct Temp(std::path::PathBuf);
impl Temp {
    fn new() -> Temp {
        let p = std::env::temp_dir().join(format!("mlxl3-rune-history-{}", store::uuid()));
        std::fs::create_dir_all(&p).unwrap();
        Temp(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn memory(text: &str) -> Value {
    json!({"id": store::uuid(), "text": text, "createdAt": "2026-12-01T10:00:00Z"})
}

fn state(t: &Temp) -> State {
    let mut s = State::default();
    s.accel.dry_run = true;
    s.path = Some(t.0.join("conversations.json"));
    s
}

fn ids(s: &State, key: &str) -> Vec<String> {
    s.ws.extra
        .get(key)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|v| v["id"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn an_export_is_the_workspace_with_its_drafts() {
    let t = Temp::new();
    let mut s = state(&t);
    s.ws.conversations = vec![Conversation::new("a")];
    let id = s.ws.conversations[0].id.clone();
    s.select(id.clone());
    s.draft = TextEdit::new("unsent");
    let file = t.0.join("Trellis-conversations.json");
    s.export_conversations(&file);
    assert!(s.warning.is_none());
    let back = store::load(&file).unwrap().unwrap();
    assert_eq!(back.conversations, s.ws.conversations);
    assert_eq!(store::drafts(&back).unwrap()[0].text, "unsent");
    // A folder that cannot be written is reported.
    s.export_conversations(&t.0.join("missing/x.json"));
    assert!(s.warning.is_some());
}

#[test]
fn an_import_adds_only_what_is_new_and_saves_at_once() {
    let t = Temp::new();
    let mut s = state(&t);
    let (p1, p2) = (store::uuid(), store::uuid());
    let mut mine = Conversation::new("mine");
    mine.project_id = Some(p1.clone());
    let shared = Conversation::new("shared");
    s.ws.conversations = vec![mine.clone(), shared.clone()];
    s.ws.extra
        .insert("projects".into(), json!([{"id": p1, "name": "One"}]));
    s.ws.extra
        .insert("memories".into(), json!([memory("kept")]));
    s.select(mine.id.clone());
    s.draft = TextEdit::new("my draft");

    let mut theirs = Workspace::default();
    let mut new = Conversation::new("new");
    new.project_id = Some(p2.clone());
    let mut again = shared.clone();
    again.id = again.id.to_lowercase();
    again.title = "their copy".into();
    theirs.conversations = vec![new.clone(), again];
    theirs.extra.insert(
        "projects".into(),
        json!([{"id": p1.to_lowercase(), "name": "Theirs"}, {"id": p2, "name": "Two"}]),
    );
    theirs.extra.insert(
        "profiles".into(),
        json!([{"id": store::uuid(), "name": "P"}]),
    );
    theirs.extra.insert(
        "documents".into(),
        json!([{"id": store::uuid(), "projectID": p2, "text": "doc"}]),
    );
    theirs.extra.insert(
        "drafts".into(),
        json!([{"conversationID": new.id, "text": "their draft", "attachments": []},
        {"conversationID": shared.id, "text": "ignored", "attachments": []}]),
    );
    theirs.extra.insert(
        "memories".into(),
        json!([memory("added"), s.ws.extra["memories"][0].clone()]),
    );
    let file = t.0.join("backup.json");
    std::fs::write(&file, serde_json::to_vec(&theirs).unwrap()).unwrap();

    s.import_workspace(&file);
    assert!(s.warning.is_none(), "{:?}", s.warning);
    let titles: Vec<&str> =
        s.ws.conversations
            .iter()
            .map(|c| c.title.as_str())
            .collect();
    assert_eq!(
        titles,
        ["new", "mine", "shared"],
        "new ones first, a known id (any case) is not added again"
    );
    assert_eq!(
        s.ws.conversations[0].agent,
        Some(true),
        "adopted as an Agent task"
    );
    assert_eq!(ids(&s, "projects"), [p1.clone(), p2.clone()]);
    assert_eq!(
        s.ws.extra["projects"][0]["name"], "One",
        "the current project wins"
    );
    assert_eq!(
        (ids(&s, "profiles").len(), ids(&s, "documents").len()),
        (1, 1)
    );
    assert_eq!(
        s.memories()
            .iter()
            .map(|m| m.text.as_str())
            .collect::<Vec<_>>(),
        ["kept", "added"]
    );
    assert_eq!(
        (
            s.draft.text.as_str(),
            s.draft_text(&new.id),
            s.draft_text(&shared.id)
        ),
        ("my draft", "their draft", "")
    );
    // Saved at once, the open draft included.
    let saved = store::load(s.path.as_ref().unwrap()).unwrap().unwrap();
    assert_eq!(saved.conversations.len(), 3);
    let drafts: Vec<String> = store::drafts(&saved)
        .unwrap()
        .into_iter()
        .map(|d| d.text)
        .collect();
    assert_eq!(drafts, ["my draft", "their draft"]);
    // Importing the same file again adds nothing.
    s.import_workspace(&file);
    assert_eq!(s.ws.conversations.len(), 3);
}

#[test]
fn a_file_that_cannot_be_read_or_merged_changes_nothing() {
    let t = Temp::new();
    let mut s = state(&t);
    s.ws.conversations = vec![Conversation::new("a")];
    let before = s.ws.clone();
    let bad = t.0.join("bad.json");
    std::fs::write(&bad, b"{").unwrap();
    s.import_workspace(&bad);
    assert!(
        s.warning
            .as_deref()
            .is_some_and(|w| w.starts_with("Import"))
    );
    assert_eq!(s.ws, before);
    // Valid alone, refused merged: 129 drafts in all.
    let mut theirs = Workspace {
        conversations: (0..128)
            .map(|i| Conversation::new(format!("t{i}")))
            .collect(),
        ..Workspace::default()
    };
    theirs.extra.insert(
        "drafts".into(),
        Value::Array(
            theirs
                .conversations
                .iter()
                .map(|c| json!({"conversationID": c.id, "text": "x", "attachments": []}))
                .collect(),
        ),
    );
    std::fs::write(&bad, serde_json::to_vec(&theirs).unwrap()).unwrap();
    s.warning = None;
    s.select(before.conversations[0].id.clone());
    s.draft = TextEdit::new("one more");
    s.import_workspace(&bad);
    assert!(s.warning.is_some());
    assert_eq!(s.ws.conversations, before.conversations);
    assert!(s.attach.texts.is_empty() && !t.0.join("conversations.json").exists());
    // A missing file adds nothing and says nothing; neither does a generation in progress.
    s.warning = None;
    s.import_workspace(&t.0.join("missing.json"));
    assert!(s.warning.is_none() && s.ws.conversations == before.conversations);
}
