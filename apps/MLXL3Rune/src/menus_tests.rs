use rune::TextEdit;

use super::*;
use crate::engine::Event;
use crate::models::Tab;

fn state() -> State {
    let mut s = State::default();
    s.accel.dry_run = true;
    s
}

fn conversation(title: &str) -> Conversation {
    Conversation::new(title.to_string())
}

#[test]
fn the_last_deleted_conversation_comes_back_and_its_empty_replacement_goes() {
    let mut s = state();
    let mut only = conversation("only");
    only.agent = Some(true);
    only.project_id = Some("gone".into());
    let id = only.id.clone();
    s.ws.conversations = vec![only];
    s.select(id.clone());
    s.delete(&id);
    assert_eq!(s.ws.conversations.len(), 1, "the last one is replaced");
    let replacement = s.ws.conversations[0].clone();
    assert!(
        replacement.messages.is_empty()
            && replacement.agent == Some(true)
            && replacement.project_id.as_deref() == Some("gone")
    );
    assert_eq!(
        s.deleted.as_ref().and_then(|d| d.replacement.clone()),
        Some(replacement.id.clone())
    );
    s.undo_delete_conversation();
    // The replacement is an Agent task: it may already have files, so it stays.
    assert_eq!(
        s.ws.conversations
            .iter()
            .map(|c| c.title.as_str())
            .collect::<Vec<_>>(),
        vec!["only", replacement.title.as_str()]
    );
    assert_eq!(s.selected.as_deref(), Some(id.as_str()));
    assert_eq!(
        s.ws.conversations[0].project_id, None,
        "a project that no longer exists is dropped"
    );
    assert!(s.deleted.is_none());
    s.undo_delete_conversation();
    assert_eq!(s.ws.conversations.len(), 2, "restored once");

    let mut s = state();
    let mut plain = conversation("plain");
    plain.agent = None;
    let id = plain.id.clone();
    s.ws.conversations = vec![plain];
    s.delete(&id);
    let replacement = s.ws.conversations[0].id.clone();
    s.undo_delete_conversation();
    assert!(
        s.ws.conversations.iter().all(|c| c.id != replacement),
        "an untouched plain replacement is discarded"
    );
    assert_eq!(s.ws.conversations.len(), 1);

    // An Agent task's replacement stays even untouched and in the same project.
    let mut s = state();
    let task = conversation("task");
    let id = task.id.clone();
    s.ws.conversations = vec![task];
    s.delete(&id);
    s.undo_delete_conversation();
    assert_eq!(s.ws.conversations.len(), 2);
}

#[test]
fn a_restore_waits_for_the_generation_and_keeps_two_conversations_apart() {
    let mut s = state();
    let (a, b) = (conversation("a"), conversation("b"));
    let (ida, idb) = (a.id.clone(), b.id.clone());
    s.ws.conversations = vec![a, b];
    s.delete(&ida);
    assert_eq!(
        s.deleted.as_ref().map(|d| d.replacement.clone()),
        Some(None),
        "another conversation remains: no replacement"
    );
    s.active = Some(crate::Active {
        request_id: "r".into(),
        conversation: idb.clone(),
        message: "m".into(),
        started: 0.0,
    });
    s.undo_delete_conversation();
    assert_eq!(s.ws.conversations.len(), 1, "not during a generation");
    s.active = None;
    s.undo_delete_conversation();
    assert_eq!(s.ws.conversations[0].id, ida, "back at the top");
    // Deleting the other one replaces what can be restored: only the latest comes back.
    s.delete(&ida);
    s.delete(&idb);
    s.undo_delete_conversation();
    assert!(
        s.ws.conversations.iter().any(|c| c.id == idb)
            && !s.ws.conversations.iter().any(|c| c.id == ida)
    );
}

#[test]
fn the_view_menu_switches_modes_with_the_apps_guards() {
    let mut s = state();
    s.page = Page::Agent;
    s.select_mode(Page::Server);
    assert_eq!(s.page, Page::Server);
    s.active = Some(crate::Active {
        request_id: "r".into(),
        conversation: "c".into(),
        message: "m".into(),
        started: 0.0,
    });
    s.select_mode(Page::Decision);
    s.select_mode(Page::Lab);
    assert_eq!(s.page, Page::Server, "nothing while generating");
    s.active = None;
    s.page = Page::Settings;
    s.select_mode(Page::Lab);
    assert_eq!(
        s.page,
        Page::Settings,
        "Lab not over Settings (`canOpenLab`)"
    );
    s.page = Page::Agent;
    s.select_mode(Page::Lab);
    assert_eq!(s.page, Page::Lab);
    assert_eq!(
        MODES.map(mode_title),
        ["Agent", "Decision", "Server", "Lab"]
    );
    assert_eq!(
        items().len(),
        3 + MODES.len() + usize::from(crate::image::hardware().0)
    );
}

#[test]
fn the_menu_bar_shows_the_engine_the_model_the_last_speeds_and_memory() {
    let mut s = state();
    let rows = s.menu_bar_rows();
    assert_eq!(rows[0], crate::i18n::l("Modèle éjecté", "Model unloaded"));
    assert!(rows[1].ends_with(crate::i18n::l("Aucun modèle chargé", "No model loaded")));
    assert_eq!(rows[2], "Decode — tok/s · Prefill — tok/s · TTFT — ms");
    assert!(rows[3].contains(crate::i18n::l("Go", "GB")), "{}", rows[3]);
    assert!(!s.can_eject());
    assert_eq!(s.tray_menu().len(), 9);
    let info = crate::engine::ReadyInfo::default();
    s.engine = EngineState::Ready {
        model: "Qwen3.5-9B".into(),
        context_limit: None,
        info: Box::new(info),
    };
    let mut c = conversation("c");
    c.context_usage = Some(crate::store::ContextUsage {
        used: 1,
        limit: 10,
        model: "Qwen3.5-9B".into(),
    });
    let mut m = crate::store::Message::new("assistant", "");
    m.stats = Some(
        serde_json::json!({"decode_tps": 51.25, "prefill_tps": 1234.56, "ttft_seconds": 0.0429}),
    );
    c.messages.push(m);
    let id = c.id.clone();
    s.ws.conversations = vec![c];
    s.select(id.clone());
    let rows = s.menu_bar_rows();
    assert_eq!(rows[0], crate::i18n::l("Prêt", "Ready"));
    assert!(rows[1].ends_with("Qwen3.5-9B"));
    assert_eq!(
        rows[2],
        "Decode 51.2 tok/s · Prefill 1234.6 tok/s · TTFT 43 ms"
    );
    // Stats measured with another model are not this model's.
    s.conversation_mut(&id)
        .unwrap()
        .context_usage
        .as_mut()
        .unwrap()
        .model = "other".into();
    assert_eq!(
        s.menu_bar_rows()[2],
        "Decode — tok/s · Prefill — tok/s · TTFT — ms"
    );
    assert!(s.can_eject());
    s.tray_receive("unload");
    assert_eq!(s.engine, EngineState::Idle);
    s.tray_receive("quit");
    assert!(s.quit_requested);
}

fn details(id: &str, supported: &[bool]) -> Vec<u8> {
    let variants: Vec<serde_json::Value> = supported
        .iter()
        .enumerate()
        .map(|(i, ok)| {
            serde_json::json!({"id": format!("v{i}"), "label": "4.0 bpw", "size_bytes": 1000,
        "preview": {"model_type": "x", "architecture_supported": ok}})
        })
        .collect();
    serde_json::to_vec(&serde_json::json!({"id": id, "revision": "main", "commit": "0".repeat(40), "branches": ["main"], "variants": variants,
        "readme": "", "gated": false, "downloads": 1, "likes": 0})).unwrap()
}

#[test]
fn a_link_opens_its_repository_in_models_and_an_unusable_one_says_why() {
    let mut s = state();
    s.page = Page::Settings;
    s.lib.query = TextEdit::new("old search");
    s.handle_open_url("trellis://models/download?repo=org/Model-EXL3&revision=main");
    assert_eq!(
        (s.page, s.lib.tab, s.lib.query.text.as_str()),
        (Page::Models, Tab::Hub, "")
    );
    assert!(s.lib.loading_detail && s.lib.link_open);
    let op = s.lib_detail_op().unwrap();
    s.apply(Event::InstallDone {
        op,
        result: Ok(details("org/Model-EXL3", &[true])),
    });
    assert_eq!(s.lib.linked_repo.as_deref(), Some("org/Model-EXL3"));
    assert!(s.lib.detail.is_some() && !s.lib.link_open);
    // Opening another repository by hand drops the notice; the same one keeps it.
    s.hub_open("org/model-exl3", None, None);
    assert_eq!(
        s.lib.linked_repo.as_deref(),
        Some("org/Model-EXL3"),
        "same repository, any case"
    );
    s.hub_open("org/Other", None, None);
    assert_eq!(s.lib.linked_repo, None);
    // Unsupported architecture: refused, nothing left on screen.
    s.handle_open_url("MLXL3://models/download?repo=org/Unsupported");
    let op = s.lib_detail_op().unwrap();
    s.apply(Event::InstallDone {
        op,
        result: Ok(details("org/Unsupported", &[false])),
    });
    assert!(s.lib.detail.is_none() && s.lib.linked_repo.is_none());
    assert_eq!(
        s.lib.error,
        crate::deep_link::refusal(
            crate::deep_link::Support::UnsupportedArchitecture,
            "org/Unsupported"
        )
    );
    // A failing link does not leave the previous page.
    s.handle_open_url("mlxl3://models/download?repo=org/Missing");
    let op = s.lib_detail_op().unwrap();
    s.apply(Event::InstallDone {
        op,
        result: Err("404".into()),
    });
    assert_eq!(
        (
            s.lib.error.as_deref(),
            s.lib.loading_detail,
            s.lib.detail.is_none()
        ),
        (Some("404"), false, true)
    );
    // An invalid link says why at once; another scheme is not ours.
    s.handle_open_url("trellis://models/download?repo=org");
    assert_eq!(
        s.lib.error,
        Some(crate::deep_link::Failure::InvalidRepository.message())
    );
    s.lib.error = None;
    s.page = Page::Agent;
    s.handle_open_url("https://models/download?repo=org/x");
    assert_eq!((s.page, s.lib.error.clone()), (Page::Agent, None));
}

#[test]
fn a_link_during_a_lab_comparison_opens_models_when_it_ends() {
    let mut s = state();
    s.mode = Page::Lab;
    s.page = Page::Settings;
    s.lab.compare.running = true;
    s.handle_open_url("trellis://models/download?repo=org/Model");
    assert_eq!(
        s.page,
        Page::Lab,
        "Settings gives way to the page below it, and the comparison keeps the window"
    );
    assert!(s.hub_link_waits_for_lab);
    s.lab.compare.cancelled = true;
    let serial = s.lab.compare.serial;
    s.compare_signal(&format!("lab:compare:next:{serial}"));
    assert!(!s.lab.compare.running);
    assert_eq!(
        (s.page, s.lib.tab, s.hub_link_waits_for_lab),
        (Page::Models, Tab::Hub, false)
    );
    assert!(s.lib.loading_detail, "the link's details are still coming");
}
