//! Agent Studio's model end to end, as `AgentStudioModel` drives it: the store's work runs on
//! its threads and comes back through the inbox, in temporary folders only.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::*;
use crate::engine::Inbox;

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("mlxl3-rune-studio-{}", crate::macos::uuid()));
        std::fs::create_dir_all(&p).unwrap();
        Temp(p.canonicalize().unwrap())
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The demo chat with its history in `t`, and the task's own copy holding `files`.
fn state(t: &Temp, files: &[(&str, &str)]) -> (State, PathBuf) {
    let mut s = State::default();
    crate::scene_chat(&mut s);
    s.inbox = Some(Inbox::new(Arc::new(|| {})));
    s.path = Some(t.0.join("conversations.json"));
    let workspace = s.task_workspace().expect("the demo task has a folder");
    for (path, text) in files {
        let url = workspace.join(path);
        std::fs::create_dir_all(url.parent().unwrap()).unwrap();
        std::fs::write(url, text).unwrap();
    }
    (s, workspace)
}

/// Drain the inbox until the studio is idle (nothing busy, nothing loading).
fn settle(s: &mut State) {
    let start = Instant::now();
    loop {
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        s.studio_follow_preview();
        let st = s.studio.as_ref();
        let idle = st.is_none_or(|m| {
            !m.busy
                && !m.loading
                && (m.tab != Tab::Preview
                    || m.preview_key.is_none()
                    || m.preview_root.is_some()
                    || m.error.is_some())
        });
        if idle {
            return;
        }
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "the studio never settled: {:?}",
            st.map(|m| (&m.error, m.busy, m.loading))
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn studio(s: &State) -> &Studio {
    s.studio.as_ref().expect("the studio is open")
}

#[test]
fn opening_snapshots_the_task_and_selects_the_first_file() {
    let t = Temp::new();
    let (mut s, _) = state(
        &t,
        &[
            ("src/main.py", "print(1)\n"),
            ("README.md", "# hi\n"),
            ("b.txt", "b"),
        ],
    );
    s.open_studio(None, false, None);
    assert!(studio(&s).busy, "the studio is busy while it opens");
    settle(&mut s);
    let m = studio(&s);
    assert_eq!(m.error, None);
    assert_eq!(m.versions.len(), 1);
    assert_eq!(m.versions[0].title, "Workspace snapshot");
    assert_eq!(
        m.paths,
        ["README.md", "b.txt", "src/main.py"],
        "Swift's `sorted()`: code points, not the Finder's order"
    );
    assert_eq!(m.selected, "README.md");
    assert_eq!(
        (m.code.as_str(), m.saved_code.as_str()),
        ("# hi\n", "# hi\n")
    );
    assert!(m.is_current() && m.editable() && !m.dirty());
    assert_eq!(m.tab, Tab::Code);
    assert!(!m.permissions_open);
    assert_eq!(m.state_words(), m.state_words(), "state words are stable");

    // A second open without changes makes no second snapshot.
    s.open_studio(None, false, None);
    settle(&mut s);
    assert_eq!(studio(&s).versions.len(), 1);
}

#[test]
fn an_html_file_opens_in_preview_and_is_materialized() {
    let t = Temp::new();
    let (mut s, workspace) = state(&t, &[("index.html", "<h1>x</h1>"), ("style.css", "h1{}")]);
    s.open_studio(Some(workspace.join("index.html")), false, None);
    assert_eq!(studio(&s).tab, Tab::Preview);
    settle(&mut s);
    let m = studio(&s);
    assert_eq!(m.selected, "index.html");
    let root = m
        .preview_root
        .clone()
        .expect("the revision is materialized for the page");
    assert_eq!(
        std::fs::read_to_string(root.join("index.html")).unwrap(),
        "<h1>x</h1>"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("style.css")).unwrap(),
        "h1{}"
    );
    let page = preview_spec(m).expect("the page shows");
    assert_eq!(page.source, "<h1>x</h1>");
    assert_eq!(PathBuf::from(&page.file), root.join("index.html"));
    assert_eq!(editor_spec(m, false), None, "no editor under Aperçu");

    // Code shows the editor; a file that is not HTML leaves Aperçu for Code.
    s.studio_tab(Tab::Code);
    s.studio_follow_preview();
    assert_eq!(
        studio(&s).preview_root,
        None,
        "the preview's task ends with its tab"
    );
    let spec = editor_spec(studio(&s), false).unwrap();
    assert!(spec.editable && !spec.diff && spec.language == "html");
    assert_eq!(
        editor_spec(studio(&s), true).map(|e| e.editable),
        Some(false),
        "read-only while the studio works"
    );
    s.studio_tab(Tab::Preview);
    assert!(s.studio_select("style.css"));
    settle(&mut s);
    assert_eq!(studio(&s).tab, Tab::Code);
}

#[test]
fn edits_are_saved_as_a_version_and_update_the_folder() {
    let t = Temp::new();
    let (mut s, workspace) = state(&t, &[("a.txt", "one\n")]);
    s.open_studio(None, false, None);
    settle(&mut s);
    let doc = studio(&s).doc;
    s.studio_receive(Message::Edited {
        doc,
        text: "two\n".into(),
    });
    assert!(studio(&s).dirty());
    assert_eq!(studio(&s).lines(), 2);
    assert!(
        !s.studio_select("a.txt"),
        "no navigation over unsaved edits"
    );
    assert!(s.studio_save());
    settle(&mut s);
    let m = studio(&s);
    assert_eq!(m.error, None);
    assert_eq!(
        std::fs::read_to_string(workspace.join("a.txt")).unwrap(),
        "two\n"
    );
    assert_eq!(m.versions.len(), 2, "the save is a version");
    assert_eq!((m.saved_code.as_str(), m.dirty()), ("two\n", false));

    // ⌘S from the editor saves the same way; nothing to save does nothing.
    s.studio_receive(Message::SaveKey { doc });
    assert!(!studio(&s).busy);
}

#[test]
fn unsaved_edits_ask_before_navigating() {
    let t = Temp::new();
    let (mut s, workspace) = state(&t, &[("a.txt", "a"), ("b.txt", "b")]);
    s.open_studio(None, false, None);
    settle(&mut s);
    let doc = studio(&s).doc;

    // Annuler keeps the edits and the file.
    s.studio_receive(Message::Edited {
        doc,
        text: "a2".into(),
    });
    s.studio_navigate(Nav::Select("b.txt".into()));
    assert_eq!(studio(&s).confirm, Some(Confirm::Edits));
    assert!(s.studio_escape(), "Escape answers the dialog first");
    assert_eq!(
        (
            studio(&s).confirm,
            studio(&s).selected.as_str(),
            studio(&s).code.as_str()
        ),
        (None, "a.txt", "a2")
    );

    // Ignorer drops them and goes on.
    s.studio_navigate(Nav::Select("b.txt".into()));
    s.studio_confirm(Some(1));
    settle(&mut s);
    assert_eq!(
        (studio(&s).selected.as_str(), studio(&s).code.as_str()),
        ("b.txt", "b")
    );
    assert_eq!(
        std::fs::read_to_string(workspace.join("a.txt")).unwrap(),
        "a"
    );

    // Enregistrer et continuer saves, then goes on once the save is through.
    s.studio_receive(Message::Edited {
        doc,
        text: "b2".into(),
    });
    s.studio_navigate(Nav::Select("a.txt".into()));
    s.studio_confirm(Some(0));
    assert!(studio(&s).busy);
    settle(&mut s);
    settle(&mut s);
    let m = studio(&s);
    assert_eq!(
        std::fs::read_to_string(workspace.join("b.txt")).unwrap(),
        "b2"
    );
    assert_eq!(
        (m.selected.as_str(), m.code.as_str(), m.error.as_ref()),
        ("a.txt", "a", None)
    );
}

#[test]
fn an_older_version_is_read_only_and_can_be_restored() {
    let t = Temp::new();
    let (mut s, workspace) = state(&t, &[("a.txt", "first")]);
    s.open_studio(None, false, None);
    settle(&mut s);
    std::fs::write(workspace.join("a.txt"), "second").unwrap();
    std::fs::write(workspace.join("new.txt"), "n").unwrap();
    s.studio_navigate(Nav::Reload);
    settle(&mut s);
    let versions: Vec<String> = studio(&s).versions.iter().map(|v| v.id.clone()).collect();
    assert_eq!(versions.len(), 2);
    assert_eq!(studio(&s).code, "second");

    s.studio_navigate(Nav::RevisionThenCode(versions[1].clone()));
    settle(&mut s);
    let m = studio(&s);
    assert!(!m.is_current() && !m.editable());
    assert_eq!(m.code, "first");
    assert_eq!(m.tab, Tab::Code);
    let doc = m.doc;
    s.studio_receive(Message::Edited {
        doc,
        text: "ignored".into(),
    });
    assert_eq!(studio(&s).code, "first", "an older version takes no edits");
    assert!(!s.studio_save());

    s.studio_navigate(Nav::Restore);
    assert_eq!(studio(&s).confirm, Some(Confirm::Restore));
    s.studio_confirm(Some(0));
    settle(&mut s);
    let m = studio(&s);
    assert_eq!(m.error, None);
    assert_eq!(
        std::fs::read_to_string(workspace.join("a.txt")).unwrap(),
        "first"
    );
    assert!(
        !workspace.join("new.txt").exists(),
        "a file added later is gone"
    );
    assert!(m.is_current(), "the restored state is the latest version");
    let titles: Vec<&str> = m.versions.iter().map(|v| v.title.as_str()).collect();
    assert_eq!(
        titles[1..],
        ["Before restore", "Workspace snapshot", "Workspace snapshot"],
        "the app forces its « Before restore »"
    );
    assert_eq!(titles[0], format!("Restored {}", &versions[1][..8]));
}

#[test]
fn the_diff_tab_compares_two_versions() {
    let t = Temp::new();
    let (mut s, workspace) = state(&t, &[("a.txt", "one\n")]);
    s.open_studio(None, false, None);
    settle(&mut s);
    std::fs::write(workspace.join("a.txt"), "two\n").unwrap();
    s.studio_reload();
    settle(&mut s);
    s.studio_tab(Tab::Diff);
    let m = studio(&s);
    assert!(
        m.diff.contains("-one") && m.diff.contains("+two"),
        "{}",
        m.diff
    );
    let spec = editor_spec(m, false).unwrap();
    assert!(spec.diff && !spec.editable && spec.language == "diff");
    s.studio_tab(Tab::History);
    assert_eq!(editor_spec(studio(&s), false), None);
}

#[test]
fn permissions_open_on_request_and_hosts_are_parsed_and_saved() {
    let t = Temp::new();
    let (mut s, _) = state(&t, &[("a.txt", "a")]);
    s.open_studio(None, true, None);
    assert!(
        !studio(&s).permissions_open,
        "the popover waits for the studio to open"
    );
    settle(&mut s);
    assert!(studio(&s).permissions_open);

    s.studio_permissions(|p| p.internet = true);
    settle(&mut s);
    assert!(studio(&s).state.permissions.internet);
    s.studio.as_mut().unwrap().hosts_draft =
        rune::TextEdit::new("Example.com., api.example.com  example.com, bad host!");
    s.studio.as_mut().unwrap().hosts_editing = true;
    assert!(
        s.studio_escape(),
        "Escape closes the popover and commits the hosts"
    );
    settle(&mut s);
    let m = studio(&s);
    assert!(!m.permissions_open);
    assert_eq!(
        m.state.permissions.internet_hosts,
        ["example.com", "api.example.com", "bad"]
    );
    assert_eq!(
        m.hosts_draft.text, "example.com, api.example.com, bad",
        "the field shows what was kept"
    );
    let saved = m.store.as_ref().unwrap().state().unwrap();
    assert_eq!(
        saved.permissions, m.state.permissions,
        "saved in project.json"
    );

    // A failed save keeps the previous value and says why.
    let previous = m.state.permissions.clone();
    s.studio_permissions(|p| p.command_seconds = 99);
    settle(&mut s);
    assert_eq!(studio(&s).state.permissions, previous);
    assert!(studio(&s).error.is_some());
}

#[test]
fn hosts_parse_as_the_app_does() {
    assert_eq!(
        parse_hosts(" Example.COM., *.cdn.net\nexample.com\tlocalhost "),
        ["example.com", "*.cdn.net", "localhost"]
    );
    assert_eq!(
        parse_hosts("https://a.com/x, a_b.com, ok-1.io"),
        ["ok-1.io"],
        "schemes, paths and underscores are not hosts"
    );
    assert_eq!(parse_hosts("café.fr"), ["café.fr"], "letters of any script");
    assert!(parse_hosts(&"a".repeat(254)).is_empty());
    assert_eq!(parse_hosts(&"a".repeat(253)).len(), 1);
    assert!(parse_hosts(" , ").is_empty());
}

#[test]
fn a_closed_or_reopened_studio_ignores_late_results() {
    let t = Temp::new();
    let (mut s, _) = state(&t, &[("a.txt", "a")]);
    s.open_studio(None, false, None);
    let old = studio(&s).doc;
    s.close_studio();
    s.open_studio(None, false, None);
    let new = studio(&s).doc;
    assert_ne!(old, new);
    settle(&mut s);
    s.studio_receive(Message::Edited {
        doc: old,
        text: "stale".into(),
    });
    s.studio_receive(Message::Exported {
        doc: old,
        result: Err("stale".into()),
    });
    let m = studio(&s);
    assert_eq!((m.code.as_str(), m.error.as_ref()), ("a", None));

    // A selection answered after a newer one is dropped.
    assert!(s.studio_select("a.txt"));
    let ticket = s.studio.as_ref().unwrap().ticket;
    s.studio_receive(Message::Selection {
        doc: new,
        ticket: ticket - 1,
        result: Err("old request".into()),
    });
    assert_eq!(studio(&s).error, None);
    settle(&mut s);

    s.studio_escape();
    assert!(
        s.studio.is_none(),
        "Escape closes a studio with nothing to answer"
    );
}

#[test]
fn a_file_tree_folds_and_orders_as_the_app_sorts() {
    let paths: Vec<String> = ["z.txt", "src/b.rs", "src/a/c.rs", "A.md", "file10", "file2"]
        .iter()
        .map(|p| p.to_string())
        .collect();
    let nodes = tree(&paths, "");
    let mut out = vec![];
    rows(&nodes, &Default::default(), 0, &mut out);
    let shown: Vec<(String, usize)> = out.iter().map(|(n, d)| (n.name.clone(), *d)).collect();
    assert_eq!(
        shown,
        [
            ("A.md", 0),
            ("file10", 0),
            ("file2", 0),
            ("src", 0),
            ("a", 1),
            ("c.rs", 2),
            ("b.rs", 1),
            ("z.txt", 0)
        ]
        .iter()
        .map(|(n, d)| (n.to_string(), *d))
        .collect::<Vec<_>>()
    );
    let collapsed = ["src".to_string()].into_iter().collect();
    let mut out = vec![];
    rows(&nodes, &collapsed, 0, &mut out);
    assert_eq!(out.len(), 5, "a folded folder hides its files");
}

#[test]
fn checkpoint_and_review_against_the_baseline() {
    let t = Temp::new();
    let (mut s, workspace) = state(&t, &[("a.txt", "a")]);
    s.open_studio(None, false, None);
    settle(&mut s);
    s.studio_checkpoint();
    settle(&mut s);
    assert_eq!(studio(&s).versions[0].title, "Manual checkpoint");
    std::fs::write(workspace.join("a.txt"), "b").unwrap();
    s.studio_reload();
    settle(&mut s);
    // A task's own copy has no baseline: there is nothing to review against.
    assert_eq!(studio(&s).state.baseline, None);
    s.studio_navigate(Nav::Review);
    assert_eq!(
        (studio(&s).all_changes, studio(&s).tab, studio(&s).confirm),
        (false, Tab::Code, None)
    );
    s.studio_navigate(Nav::AllChanges(true));
    settle(&mut s);
    assert!(studio(&s).all_changes);
}

/// The survivors of the first mutation run: each guard below changes what the user sees.
#[test]
fn guards_that_keep_the_studio_where_the_user_left_it() {
    let t = Temp::new();
    let (mut s, workspace) = state(
        &t,
        &[
            ("a.txt", "one\n"),
            ("b.txt", "b1\n"),
            ("index.html", "<p>x</p>"),
        ],
    );
    s.open_studio(None, true, None);
    settle(&mut s);
    assert!(studio(&s).permissions_open);
    // The popover opens once per opening, not after each reload.
    s.studio.as_mut().unwrap().permissions_open = false;
    s.studio_reload();
    settle(&mut s);
    assert!(
        !studio(&s).permissions_open,
        "a reload does not reopen the permissions"
    );

    // Aperçu is offered for an HTML file only.
    assert_eq!(studio(&s).selected, "a.txt");
    assert!(!studio(&s).tabs().contains(&Tab::Preview));
    assert!(s.studio_select("index.html"));
    settle(&mut s);
    assert!(studio(&s).tabs().contains(&Tab::Preview));

    // A materialized copy for a preview no longer shown is dropped.
    let doc = studio(&s).doc;
    s.studio_receive(Message::Materialized {
        doc,
        key: "an/older/preview".into(),
        result: Err("late".into()),
    });
    assert_eq!(studio(&s).error, None);

    // Restoring the current version does nothing: no « Before restore » checkpoint.
    let versions = studio(&s).versions.len();
    s.studio_restore();
    settle(&mut s);
    assert_eq!(studio(&s).versions.len(), versions);

    // « Toutes les modifications » diffs every file, not the selected one.
    std::fs::write(workspace.join("a.txt"), "two\n").unwrap();
    std::fs::write(workspace.join("b.txt"), "b2\n").unwrap();
    s.studio_reload();
    settle(&mut s);
    s.studio_tab(Tab::Diff);
    s.studio_perform(Nav::AllChanges(true));
    settle(&mut s);
    let diff = &studio(&s).diff;
    assert!(diff.contains("+two") && diff.contains("+b2"), "{diff}");
    s.studio_perform(Nav::AllChanges(false));
    settle(&mut s);
    assert!(
        !studio(&s).diff.contains("+b2") || !studio(&s).diff.contains("+two"),
        "one file only"
    );

    // A version chosen in the history opens its code once it has loaded.
    s.studio_tab(Tab::History);
    let older = studio(&s).versions[1].id.clone();
    s.studio_perform(Nav::RevisionThenCode(older.clone()));
    settle(&mut s);
    assert_eq!(
        (studio(&s).revision.as_str(), studio(&s).tab),
        (older.as_str(), Tab::Code)
    );
}
