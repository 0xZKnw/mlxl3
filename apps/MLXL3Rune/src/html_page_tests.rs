use serde_json::{Value, json};

use super::*;
use crate::lab_compare::{Run, RunPhase};
use crate::{Page as Mode, State};

#[test]
fn pages_are_recognised_as_the_app_does() {
    assert!(is_document("  \n<!DOCTYPE html><p>"));
    assert!(is_document("<HTML lang=fr>") && is_document("<html>") && is_document("<html\n>"));
    assert!(!is_document("<htmlx>") && !is_document("<div>") && !is_document(""));
    assert!(
        is_document(" \u{301}<html>") && !is_document("<html \u{301}x"),
        "clusters, as Swift's `Character`s"
    );
    assert!(
        can_run(Some("html"), "<p>", true)
            && can_run(Some(" HTM "), "x", true)
            && can_run(Some("text/html"), "x", true)
    );
    assert!(!can_run(Some("html"), "<p>", false), "still arriving");
    assert!(!can_run(Some("html"), "", true));
    assert!(can_run(None, "<!doctype html>", true) && can_run(Some(""), "<html>", true));
    assert!(
        !can_run(Some("js"), "<!doctype html>", true),
        "another language"
    );
    assert!(
        can_run(Some("\u{200B}html\u{3000}"), "x", true),
        "Foundation trims a zero width space"
    );
    assert!(
        can_run(Some("html"), &"x".repeat(MAXIMUM_BYTES), true)
            && !can_run(Some("html"), &"x".repeat(MAXIMUM_BYTES + 1), true)
    );
}

#[test]
fn fences_and_documents_follow_generated_html() {
    let answer = "Voici :\n\n```html\n<p>a</p>\n```\n\n~~~js\nx()\n~~~\n\n```\n<!doctype html>\n<b>b</b>\n````\n\n  ```HTML extra\n  <i>c</i>\n   d\n  ```\n";
    assert_eq!(
        fences(answer),
        vec![
            (Some("html".into()), "<p>a</p>".into()),
            (Some("js".into()), "x()".into()),
            (None, "<!doctype html>\n<b>b</b>".into()),
            (Some("HTML".into()), "<i>c</i>\n d".into()),
        ]
    );
    assert_eq!(
        documents(answer),
        ["<p>a</p>", "<!doctype html>\n<b>b</b>", "<i>c</i>\n d"]
    );
    // The answer itself, when it is a page; an unclosed fence runs to the end.
    assert_eq!(documents("<!doctype html><p>x"), ["<!doctype html><p>x"]);
    assert_eq!(
        fences("```html\n<p>\n"),
        vec![(Some("html".into()), "<p>\n".into())]
    );
    // A shorter closing run, an indented one and backticks in the info string do not count.
    assert_eq!(
        fences("````html\na\n```\n    ````\nb\n````"),
        vec![(Some("html".into()), "a\n```\n    ````\nb".into())]
    );
    // Not an opener: the closing line opens an empty block that runs to the end.
    assert_eq!(fences("```a`b\nx\n```"), vec![(None, String::new())]);
    assert!(fences("    ```html\nx\n    ```").is_empty());
    let many = "```html\n<p>\n```\n".repeat(10);
    assert_eq!(documents(&many).len(), 8);
}

fn state() -> State {
    let mut s = State::default();
    s.page = Mode::Agent;
    s.mode = Mode::Agent;
    s.selected = Some("c1".into());
    s
}

#[test]
fn a_block_shows_its_page_then_full_screen_owns_it() {
    let mut s = state();
    s.code_preview("code-m-0", Some("<p>a</p>".into()));
    let i = s.html.inline.clone().unwrap();
    assert_eq!(
        (
            i.key.as_str(),
            i.source.as_str(),
            i.conversation.as_deref(),
            i.fullscreen
        ),
        ("code-m-0", "<p>a</p>", Some("c1"), false)
    );
    // Another block takes the page; Code on a block that does not show it changes nothing.
    s.code_preview("code-m-1", Some("<p>b</p>".into()));
    s.code_preview("code-m-0", None);
    assert_eq!(s.html.inline.as_ref().unwrap().key, "code-m-1");
    // Full screen from the block: the page follows, and comes back on Esc.
    s.open_fullscreen_code("code-m-1", Some("html".into()), "<p>b</p>".into());
    assert!(s.html.inline.as_ref().unwrap().fullscreen);
    assert_eq!(
        crate::view::code_page("code-m-1", true, Some(&("code-m-1".into(), true, None))),
        crate::view::CodePage::Elsewhere
    );
    s.close_fullscreen_code();
    assert!(s.fullscreen_code.is_none() && !s.html.inline.as_ref().unwrap().fullscreen);
    // Full screen from another block leaves the page in its block.
    s.open_fullscreen_code("code-m-9", None, "x".into());
    assert!(!s.html.inline.as_ref().unwrap().fullscreen);
    s.close_fullscreen_code();
    // Full screen from a block showing code: Aperçu there, then Code, leaves no page.
    s.code_preview("code-m-1", None);
    s.open_fullscreen_code("code-m-2", None, "<!doctype html>".into());
    assert!(s.html.inline.is_none());
    s.fullscreen_preview(true);
    assert_eq!(
        s.html
            .inline
            .as_ref()
            .map(|i| (i.key.as_str(), i.fullscreen)),
        Some((FULLSCREEN, true))
    );
    s.fullscreen_preview(false);
    assert!(s.html.inline.is_none());
    s.fullscreen_preview(true);
    s.close_fullscreen_code();
    assert!(
        s.html.inline.is_none(),
        "a page the full-screen view asked for goes with it"
    );
    // Leaving the conversation closes the page.
    s.code_preview("code-m-0", Some("<p>a</p>".into()));
    s.selected = Some("c2".into());
    s.pages_sync();
    assert!(s.html.inline.is_none());
}

#[test]
fn block_states_follow_the_page_shown() {
    use crate::view::{CodePage, code_page};
    let shown = ("k".to_string(), false, Some("boom".to_string()));
    assert_eq!(code_page("k", false, Some(&shown)), CodePage::None);
    assert_eq!(
        code_page("k", true, Some(&shown)),
        CodePage::Shown(Some("boom".into()))
    );
    assert_eq!(code_page("j", true, Some(&shown)), CodePage::Code);
    assert_eq!(code_page("k", true, None), CodePage::Code);
}

#[test]
fn page_reports_reach_only_the_page_they_name() {
    let mut s = state();
    s.html.sync(
        0,
        Some(crate::editor::PageSpec {
            source: "<p>".into(),
            workspace: None,
        }),
        1.0,
        None,
    );
    let key = s.html.shown[0].clone().unwrap();
    assert!(key.starts_with("page0:"));
    s.apply(crate::engine::Event::PageShown {
        key: "page0:stale".into(),
        error: Some("old".into()),
    });
    assert_eq!(s.html.inline_error(), None);
    s.apply(crate::engine::Event::PageShown {
        key: key.clone(),
        error: Some("The file couldn’t be opened.".into()),
    });
    assert_eq!(s.html.inline_error(), Some("The file couldn’t be opened."));
    // Another source is another page: its error starts over.
    s.html.sync(
        0,
        Some(crate::editor::PageSpec {
            source: "<b>".into(),
            workspace: None,
        }),
        1.0,
        None,
    );
    assert_ne!(s.html.shown[0], Some(key));
    assert_eq!(s.html.inline_error(), None);
    s.html.sync(0, None, 1.0, None);
    assert!(s.html.shown[0].is_none());
    assert_eq!(
        (zoom(640.0, Viewport::Desktop), zoom(0.0, Viewport::Mobile)),
        (0.5, 1.0 / 390.0)
    );
}

fn complete(s: &mut State, i: usize, answer: &str) {
    // The run as `compare_receive` leaves it once its answer is complete.
    let run = &mut s.lab.compare.runs[i];
    run.phase = RunPhase::Complete;
    run.answer = answer.into();
    run.html_document = page_of(answer);
}

#[test]
fn the_lab_compares_two_sites_once_both_answers_hold_one() {
    let mut s = state();
    let model = |name: &str| -> crate::engine::LocalModel {
        serde_json::from_value(
            json!({"name": name, "path": format!("/m/{name}"), "model_type": "qwen3"}),
        )
        .unwrap()
    };
    let run = |name: &str| Run::new(model(name), None);
    s.lab.compare.runs = vec![run("A"), run("B")];
    complete(
        &mut s,
        0,
        "```html\n<p>frag</p>\n```\n```html\n<!doctype html><p>page</p>\n```",
    );
    assert_eq!(
        s.lab.compare.runs[0].html_document.as_deref(),
        Some("<!doctype html><p>page</p>"),
        "a full page first"
    );
    assert_eq!(
        page_of("```html\n<p>a</p>\n```\n```html\n<p>b</p>\n```").as_deref(),
        Some("<p>a</p>"),
        "else the first fence"
    );
    assert_eq!(page_of("no page"), None);
    assert_eq!(
        page_of(&format!("<!doctype html>{}", "x".repeat(MAXIMUM_BYTES))),
        None,
        "too long"
    );
    assert_eq!(s.lab_sites().len(), 1);
    s.html.sites = Some(Viewport::Desktop);
    s.pages_sync();
    assert!(s.html.sites.is_none(), "closed with fewer than two pages");
    complete(&mut s, 1, "<!doctype html><p>B</p>");
    assert_eq!(
        s.lab_sites(),
        vec![
            ("A".to_string(), "<!doctype html><p>page</p>".to_string()),
            ("B".to_string(), "<!doctype html><p>B</p>".to_string())
        ]
    );
    s.page = Mode::Lab;
    s.html.sites = Some(Viewport::Mobile);
    s.pages_sync();
    assert_eq!(s.html.sites, Some(Viewport::Mobile));
    s.lab.compare.running = true;
    s.pages_sync();
    assert!(s.html.sites.is_none(), "a new comparison closes it");
}

/// `MLXL3_HTML_ORACLE=<dir>`: `HTMLPreview.isDocument` and `canRun` against the app's Swift.
#[test]
#[ignore]
fn swift_oracle() {
    let dir =
        std::path::PathBuf::from(std::env::var("MLXL3_HTML_ORACLE").expect("MLXL3_HTML_ORACLE"));
    let cases = std::fs::read_to_string(dir.join("cases.jsonl")).unwrap();
    let swift = std::fs::read_to_string(dir.join("swift.jsonl")).unwrap();
    let (mut n, mut bad) = (0, 0);
    for (c, w) in cases.lines().zip(swift.lines()) {
        let c: Value = serde_json::from_str(c).unwrap();
        let w: Value = serde_json::from_str(w).unwrap();
        let source = c["source"].as_str().unwrap();
        let ours = json!({"document": is_document(source), "run": can_run(c["language"].as_str(), source, c["completed"].as_bool().unwrap())});
        n += 1;
        if ours != w {
            bad += 1;
            if bad < 10 {
                eprintln!("{c} swift {w} rust {ours}")
            }
        }
    }
    assert!(n > 1000 && n == swift.lines().count(), "{n}");
    assert_eq!(bad, 0, "{bad} of {n} differ");
}

#[test]
fn beta12_data_previews_escape_input_and_keep_the_original() {
    let csv = "name,value\n<img onerror=x>,8\nb,4";
    assert!(!can_preview(Some("csv"), csv, false));
    assert!(!can_preview(Some("csv"), &"x".repeat(65537), true));
    let html = preview_source(Some("csv"), csv);
    assert!(html.contains("<table>") && html.contains("value='0.5'") && !html.contains("<img"));
    assert!(!preview_source(Some("csv"), "a,b\nx,NaN").contains("<meter"));
    assert!(!preview_source(Some("markdown"), "# <script>x</script>").contains("<script>"));
    let mut s = state();
    s.open_fullscreen_code("table", Some("csv".into()), csv.into());
    s.fullscreen_preview(true);
    assert_eq!(s.html.inline.as_ref().unwrap().source, html);
    s.fullscreen_preview(false);
    assert_eq!(s.fullscreen_code.as_ref().unwrap().1, csv);
}
