//! Projects, profiles and the library, as `StudioModel` keeps them, and the passages a
//! question in a project carries to the model.

use rune::{TextEdit, Tx};
use serde_json::{Value, json};

use super::*;
use crate::EngineState;
use crate::store::Conversation;

fn state() -> State {
    let mut s = State::default();
    s.accel.dry_run = true;
    s
}

fn ids(list: &[Value]) -> Vec<String> {
    list.iter()
        .map(|v| v["id"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn names_are_trimmed_and_bounded() {
    assert!(valid_name("Thèse"));
    assert!(!valid_name("  \u{200B} \n"));
    assert!(valid_name(&"é".repeat(100)));
    assert!(!valid_name(&"é".repeat(101)));
    let mut s = state();
    s.add_project("   ");
    s.add_project(&"x".repeat(101));
    assert!(s.project_objects().is_empty());
    s.add_project("  Thèse \u{200B}");
    let p = s.project_objects();
    assert_eq!((p.len(), p[0]["name"].as_str()), (1, Some("Thèse")));
    assert_eq!(
        s.project.as_deref(),
        p[0]["id"].as_str(),
        "a new project is chosen"
    );
    s.ws.extra.insert("projects".into(), Value::Array((0..256).map(|i| json!({"id": format!("P{i}"), "name": "p", "instructions": "", "allowedTools": []})).collect()));
    s.add_project("one more");
    assert_eq!(s.project_objects().len(), 256, "256 projects at most");
}

#[test]
fn removing_a_project_drops_its_documents_and_keeps_its_conversations() {
    let mut s = state();
    s.add_project("A");
    s.add_project("B");
    let [a, b] = <[String; 2]>::try_from(ids(&s.project_objects())).unwrap();
    s.ws.extra.insert(
        "documents".into(),
        json!([
            Document {
                id: "D1".into(),
                project: a.clone(),
                file_name: "a.txt".into(),
                original_path: "/a".into(),
                text: "alpha".into()
            }
            .to_json(),
            Document {
                id: "D2".into(),
                project: b.clone(),
                file_name: "b.txt".into(),
                original_path: "/b".into(),
                text: "beta".into()
            }
            .to_json(),
        ]),
    );
    let mut c = Conversation::new("c".to_string());
    c.project_id = Some(a.to_lowercase());
    s.ws.conversations.push(c);
    s.project = Some(a.clone());
    s.delete_project(&a.to_lowercase());
    assert_eq!(ids(&s.project_objects()), std::slice::from_ref(&b));
    assert_eq!(
        s.library()
            .iter()
            .map(|d| d.id.as_str())
            .collect::<Vec<_>>(),
        ["D2"]
    );
    assert_eq!(s.ws.conversations[0].project_id, None);
    assert_eq!(s.project, None, "the open project closes");
    crate::store::validate(&s.ws).unwrap();
}

#[test]
fn updating_the_current_project_refuses_a_blank_name() {
    let mut s = state();
    s.add_project("A");
    s.update_project("instructions", json!("Réponds en latin."));
    s.update_project("name", json!("  "));
    s.update_project("profileID", json!("X"));
    s.update_project("profileID", Value::Null);
    let p = s.current_project().unwrap();
    assert_eq!(
        (
            p["name"].as_str(),
            p["instructions"].as_str(),
            p.get("profileID")
        ),
        (Some("A"), Some("Réponds en latin."), None)
    );
    s.project = None;
    s.update_project("name", json!("B"));
    assert_eq!(
        s.project_objects()[0]["name"],
        "A",
        "no project open: nothing changes"
    );
}

#[test]
fn choosing_a_project_opens_its_task_and_applies_its_profile() {
    let mut s = state();
    s.add_project("A");
    let a = s.project.clone().unwrap();
    let mut c = Conversation::new("task".to_string());
    c.project_id = Some(a.clone());
    c.agent = Some(true);
    let task = c.id.clone();
    s.ws.conversations.push(c);
    s.sampling.temperature = 0.3;
    s.system_prompt = TextEdit::new("Sois bref.");
    s.save_profile("Précis");
    let profile = ids(&s.profile_objects())[0].clone();
    let saved = &s.profile_objects()[0];
    assert_eq!(
        (
            saved["temperature"].as_f64(),
            saved["systemPrompt"].as_str(),
            saved.get("model")
        ),
        (Some(0.3), Some("Sois bref."), None)
    );
    s.update_project("profileID", json!(profile));
    s.sampling.temperature = 1.5;
    s.system_prompt = TextEdit::new("");
    s.choose_project(None);
    assert_eq!(s.selected, None, "no project: the home screen");
    s.choose_project(Some(a));
    assert_eq!(s.selected.as_deref(), Some(task.as_str()));
    assert_eq!(
        (s.sampling.temperature, s.system_prompt.text.as_str()),
        (0.3, "Sois bref.")
    );
    // A profile out of range is refused with a warning.
    let mut list = s.profile_objects();
    list[0]["temperature"] = json!(9.0);
    s.ws.extra.insert("profiles".into(), Value::Array(list));
    s.sampling.temperature = 1.0;
    s.apply_profile(&profile);
    assert_eq!(s.sampling.temperature, 1.0);
    assert!(s.warning.is_some());
    // Deleting it frees the projects that opened with it.
    s.delete_profile(&profile.to_lowercase());
    assert!(s.profile_objects().is_empty());
    assert_eq!(s.current_project().unwrap().get("profileID"), None);
    crate::store::validate(&s.ws).unwrap();
}

#[test]
fn a_library_import_reads_files_and_folders_and_skips_what_it_already_has() {
    let dir = std::env::temp_dir().join(format!("mlxl3-rune-library-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("folder/sub")).unwrap();
    std::fs::create_dir_all(dir.join("folder/.hidden")).unwrap();
    std::fs::write(dir.join("one.txt"), "alpha beta").unwrap();
    std::fs::write(dir.join("folder/two.md"), "gamma").unwrap();
    std::fs::write(dir.join("folder/sub/three.txt"), "delta").unwrap();
    std::fs::write(dir.join("folder/.hidden/four.txt"), "hidden").unwrap();
    std::fs::write(dir.join("folder/.dot.txt"), "dot").unwrap();
    let (docs, failures) = import("P", &[dir.join("one.txt"), dir.join("folder")], &[]);
    let mut names: Vec<&str> = docs.iter().map(|d| d.file_name.as_str()).collect();
    names.sort();
    assert_eq!(names, ["one.txt", "three.txt", "two.md"]);
    assert!(failures.is_empty(), "{failures:?}");
    assert!(docs.iter().all(|d| d.project == "P"));
    // The same file with the same text is skipped; a changed one comes in again.
    let (again, _) = import("P", &[dir.join("one.txt")], &docs);
    assert!(again.is_empty());
    std::fs::write(dir.join("one.txt"), "alpha changed").unwrap();
    assert_eq!(import("P", &[dir.join("one.txt")], &docs).0.len(), 1);
    // The 128 document limit.
    let full: Vec<Document> = (0..128)
        .map(|i| Document {
            id: i.to_string(),
            project: "Q".into(),
            file_name: "x".into(),
            original_path: "/x".into(),
            text: String::new(),
        })
        .collect();
    let (none, failures) = import("P", &[dir.join("one.txt")], &full);
    assert!(none.is_empty());
    assert_eq!(
        failures,
        [l(
            "Limite de 128 documents atteinte.",
            "128 document limit reached."
        )]
    );
    // Through the page: the import lands once the thread is done, for an existing project.
    let mut s = state();
    s.add_project("A");
    let a = s.project.clone().unwrap();
    s.import_library(a.clone(), vec![dir.join("folder/two.md")]);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while s.projects_page.importing.is_some() && std::time::Instant::now() < deadline {
        s.poll_library();
        std::thread::yield_now()
    }
    assert_eq!(
        s.project_documents(&a)
            .iter()
            .map(|d| d.text.as_str())
            .collect::<Vec<_>>(),
        ["gamma"]
    );
    s.import_library("gone".into(), vec![dir.join("folder/two.md")]);
    while s.projects_page.importing.is_some() && std::time::Instant::now() < deadline {
        s.poll_library();
        std::thread::yield_now()
    }
    assert_eq!(s.library().len(), 1, "a removed project gets nothing");
    let id = s.library()[0].id.clone();
    s.remove_document(&id);
    assert!(s.library().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_question_in_a_project_carries_its_instructions_and_passages() {
    let mut s = state();
    crate::scene_chat(&mut s);
    s.add_project("Thèse");
    let a = s.project.clone().unwrap();
    s.update_project("instructions", json!("Cite tes sources."));
    s.ws.extra.insert(
        "documents".into(),
        json!([Document {
            id: "d1".into(),
            project: a.clone(),
            file_name: "notes.txt".into(),
            original_path: "/n".into(),
            text: "Les aurores boréales sont vertes.".into()
        }
        .to_json(),]),
    );
    s.ws.system_prompt = "Be brief.".into();
    s.engine = EngineState::Loading("m".into());
    s.draft = TextEdit::new("De quelle couleur sont les aurores ?");
    s.send(&mut Tx::default());
    let c = s.conversation().unwrap();
    assert_eq!(c.project_id.as_deref(), Some(a.as_str()));
    let sources = crate::projects_view::message_sources(&c.messages[0]);
    assert_eq!(
        sources.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(),
        ["D1-0"]
    );
    assert_eq!(
        crate::projects_view::message_sources(&c.messages[1]),
        sources,
        "the reply keeps them too"
    );
    let m = s.request_messages();
    assert_eq!(
        m[0],
        (
            "system".into(),
            format!(
                "Be brief.\n\nCite tes sources.\n\n{}",
                crate::documents::INSTRUCTION
            )
        )
    );
    assert_eq!(m[1].1, "De quelle couleur sont les aurores ?\n\n<document_excerpts>\n[D1-0] notes.txt\nLes aurores boréales sont vertes.\n\n</document_excerpts>".to_string());
    // Nothing matches: no passages, no citation rule.
    s.stop();
    s.draft = TextEdit::new("zzz");
    s.send(&mut Tx::default());
    let m = s.request_messages();
    assert_eq!(m[0].1, "Be brief.\n\nCite tes sources.");
    assert_eq!(m.last().unwrap().1, "zzz");
}

#[test]
fn a_citation_link_opens_its_passage_and_other_links_open_nothing_here() {
    let mut s = state();
    let mut c = Conversation::new("c".to_string());
    let mut m = crate::store::Message::new("assistant", "Vertes [source](mlxl3-source://d1-0).");
    let e = crate::documents::Excerpt {
        id: "D1-0".into(),
        document: "D1".into(),
        file_name: "n.txt".into(),
        original_path: "/n".into(),
        page: Some(2),
        text: "vertes".into(),
    };
    m.extra.insert("sources".into(), json!([e.to_json()]));
    let id = m.id.clone();
    c.messages.push(m);
    s.ws.conversations.push(c);
    s.open_chat_link(&id, "mlxl3-source://d1-0");
    assert_eq!(s.cited.as_ref(), Some(&e));
    s.open_chat_link(&id, "mlxl3-source://D9-9");
    assert_eq!(s.cited, None, "an invented source shows nothing");
    s.open_chat_link(&id, "file:///etc/passwd");
    assert_eq!(s.cited, None);
}

#[test]
fn beta9_project_reopens_latest_agent_task_even_after_import() {
    let mut s = state();
    let mut task = Conversation::new("Older");
    task.project_id = Some("abcdef".into());
    task.updated_at = Some("2026-11-01T10:00:00Z".into());
    s.ws.conversations.push(task);
    let mut recent = Conversation::new("Newer");
    recent.project_id = Some("ABCDEF".into());
    recent.updated_at = Some("2026-12-01T10:00:00Z".into());
    let id = recent.id.clone();
    s.ws.conversations.push(recent);
    let mut other = Conversation::new("Other project");
    other.updated_at = Some("2026-12-02T10:00:00Z".into());
    s.ws.conversations.push(other);
    let mut legacy = Conversation::new("Archived");
    legacy.project_id = Some("abcdef".into());
    legacy.updated_at = Some("2026-12-03T10:00:00Z".into());
    legacy.agent = Some(false);
    s.ws.conversations.push(legacy);
    for _ in 0..4 {
        s.choose_project(Some("abcdef".into()));
        assert_eq!(s.selected.as_ref(), Some(&id));
        assert!(s.history().iter().any(|&i| s.ws.conversations[i].id == id));
        s.ws.conversations.rotate_left(1);
    }
}

#[test]
fn beta12_project_notes_are_ranked_bounded_and_isolated() {
    let notes = "Résumé projet\nRésumé café\nBudget\nBudget\nCafé résumé budget\nConfidentiel";
    let got = related_notes(notes, "resume budget cafe");
    assert!(got.contains("Résumé café") && got.contains("Résumé projet"));
    assert_eq!(got.lines().filter(|l| l.starts_with("- ")).count(), 3);
    assert_eq!(
        got.lines().find(|l| l.starts_with("- ")),
        Some("- Café résumé budget")
    );
    assert!(!got.contains("Confidentiel"));
    assert!(related_notes(notes, "les et pour").is_empty());
    assert!(related_notes(&"café ".repeat(512), "café").is_empty());
    let mut s = state();
    crate::scene_chat(&mut s);
    s.add_project("Secret");
    let other = s.project.clone();
    s.update_project("trellisNotes", json!("budget secret"));
    s.add_project("Public");
    s.update_project("trellisNotes", json!("budget public"));
    s.engine = EngineState::Loading("m".into());
    s.prefs.mcp = true;
    s.set_plan(true);
    s.draft = TextEdit::new("budget");
    s.send(&mut Tx::default());
    s.project = other;
    let turns = s.request_messages();
    assert!(turns[0].1.contains("budget public") && !turns[0].1.contains("secret"));
    assert!(turns[0].1.contains("For this turn only"));
    assert_eq!(turns[1].1, "budget");
    let request = s.generate_request(&s.active.clone().unwrap());
    assert_eq!(request["allowed_tools"], json!([]));
    assert_eq!(request["mcp_enabled"], false);
    assert!(s.prefs.mcp);
}
