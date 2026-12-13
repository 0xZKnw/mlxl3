//! `InlineHTMLPreview` outside the Agent Studio (`HTMLPreview.swift`): a reply's HTML code
//! block (Code / Aperçu, also full screen, `CodeBlockView` and `CodeFullscreenView`) and the
//! Lab's « Comparer les sites » sheet (`LabSiteComparisonView`). The pages are the app's own
//! WebKit code (`swift/Editor.swift`). One reply page runs at a time: SwiftUI keeps one per
//! block that shows « Aperçu », Rune puts the page in the block that asked last.

use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use crate::editor::{Page, PageSpec};

/// `HTMLPreview.maximumBytes`.
pub const MAXIMUM_BYTES: usize = 2 * 1024 * 1024;

/// `HTMLPreview.isDocument`: the text starts, after white space, with a doctype or `<html`.
/// As Swift's `Character`s: a cluster is white space when its first scalar is, and a prefix
/// matches cluster by cluster (`<html` then a space with an accent on it is no match).
pub fn is_document(source: &str) -> bool {
    use unicode_segmentation::UnicodeSegmentation;
    let rest = source
        .grapheme_indices(true)
        .find(|(_, g)| !g.chars().next().is_some_and(char::is_whitespace))
        .map_or("", |(i, _)| &source[i..]);
    let start = rest
        .graphemes(true)
        .take(64)
        .collect::<String>()
        .to_lowercase();
    let prefix = |p: &str| {
        let mut g = start.graphemes(true);
        p.graphemes(true).all(|x| g.next() == Some(x))
    };
    prefix("<!doctype html") || prefix("<html>") || prefix("<html ") || prefix("<html\n")
}

/// `HTMLPreview.canRun`: a complete HTML fence (or an unnamed one holding a page) of at most
/// 2 MiB.
pub fn can_run(language: Option<&str>, source: &str, completed: bool) -> bool {
    if !completed || source.is_empty() || source.len() > MAXIMUM_BYTES {
        return false;
    }
    // `.whitespacesAndNewlines` is Unicode's white space and U+200B (zero width space).
    let language = language
        .map(|l| {
            l.trim_matches(|c: char| c.is_whitespace() || c == '\u{200B}')
                .to_lowercase()
        })
        .unwrap_or_default();
    matches!(language.as_str(), "html" | "htm" | "text/html")
        || (language.is_empty() && is_document(source))
}

/// `GeneratedHTML.documents`: the answer itself when it is a page, else its first eight
/// fences that can run.
pub fn documents(source: &str) -> Vec<String> {
    if can_run(None, source, true) {
        return vec![source.to_string()];
    }
    fences(source)
        .into_iter()
        .filter(|(l, t)| can_run(l.as_deref(), t, true))
        .map(|(_, t)| t)
        .take(8)
        .collect()
}

/// `LabComparison`'s `htmlDocument`: of a complete answer of at most 2 MiB, its first full page,
/// else its first runnable fence.
pub fn page_of(answer: &str) -> Option<String> {
    if answer.len() > MAXIMUM_BYTES {
        return None;
    }
    let documents = documents(answer);
    documents
        .iter()
        .find(|d| is_document(d))
        .or(documents.first())
        .cloned()
}

/// The fenced code blocks at the top level: three or more backticks or tildes, closed by a run
/// at least as long of the same character (or the end of the text), with the info string's
/// first word as the language. The content loses up to the opener's indentation.
pub fn fences(source: &str) -> Vec<(Option<String>, String)> {
    struct Open<'a> {
        ch: char,
        count: usize,
        indent: usize,
        language: Option<String>,
        lines: Vec<&'a str>,
    }
    let mut out = Vec::new();
    let mut open: Option<Open> = None;
    for line in source.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let indent = line.len() - line.trim_start_matches(' ').len();
        let rest = &line[indent..];
        if let Some(o) = &mut open {
            let run = rest.chars().take_while(|c| *c == o.ch).count();
            if indent < 4 && run >= o.count && rest[run..].trim().is_empty() {
                let o = open.take().unwrap();
                out.push((o.language, o.lines.join("\n")));
            } else {
                o.lines.push(&line[indent.min(o.indent)..]);
            }
            continue;
        }
        if indent > 3 {
            continue;
        }
        for ch in ['`', '~'] {
            let run = rest.chars().take_while(|c| *c == ch).count();
            if run < 3 {
                continue;
            }
            let info = rest[run..].trim();
            if ch == '`' && info.contains('`') {
                break;
            }
            open = Some(Open {
                ch,
                count: run,
                indent,
                language: info.split_whitespace().next().map(str::to_string),
                lines: Vec::new(),
            });
            break;
        }
    }
    if let Some(o) = open {
        out.push((o.language, o.lines.join("\n")))
    }
    out
}

/// The reply block showing its page.
#[derive(Clone, Debug, PartialEq)]
pub struct Inline {
    /// The block's key (`code-<message>-<index>`); `FULLSCREEN` when only the full-screen view
    /// asked for it.
    pub key: String,
    pub source: String,
    /// The task's files, for the page's relative links (agent replies only).
    pub workspace: Option<PathBuf>,
    /// The conversation it belongs to: another one closes it.
    pub conversation: Option<String>,
    /// The full-screen view owns the page; the block shows a placeholder.
    pub fullscreen: bool,
}

/// The key of a page asked for from the full-screen view alone.
pub const FULLSCREEN: &str = "code-fullscreen";

/// `LabSiteComparisonView.Viewport`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Viewport {
    #[default]
    Desktop,
    Mobile,
}

impl Viewport {
    pub fn width(self) -> f64 {
        match self {
            Viewport::Desktop => 1_280.0,
            Viewport::Mobile => 390.0,
        }
    }
}

/// The pages outside the studio and what they report.
#[derive(Default)]
pub struct Pages {
    pub inline: Option<Inline>,
    /// The Lab's sheet, open, in its format.
    pub sites: Option<Viewport>,
    /// Each pane's width as laid out, for the page zoom (`surface.size.width / viewport.width`).
    pub widths: [f64; 2],
    /// The key each slot shows and the error its page reported.
    pub shown: [Option<String>; 3],
    pub errors: [Option<String>; 3],
    pub hosts: [Page; 3],
}

impl Pages {
    /// The error of the reply page, when it is the one `key` shows.
    pub fn inline_error(&self) -> Option<&str> {
        self.errors[0].as_deref()
    }

    /// `Event::PageShown`: an error for the page still shown under `key`.
    pub fn shown(&mut self, key: &str, error: Option<String>) {
        if let Some(i) = self.shown.iter().position(|k| k.as_deref() == Some(key)) {
            self.errors[i] = error
        }
    }

    /// Shows `spec` in slot `i` (nothing with `None`), rebuilt when it changes.
    pub fn sync(
        &mut self,
        i: usize,
        spec: Option<PageSpec>,
        zoom: f64,
        inbox: Option<&crate::engine::Inbox>,
    ) {
        let key = spec.as_ref().map(|s| page_key(i, s));
        if key != self.shown[i] {
            self.shown[i] = key.clone();
            self.errors[i] = None;
        }
        self.hosts[i].show(spec.as_ref(), zoom, inbox, key.as_deref().unwrap_or(""));
    }
}

/// A page's key: its slot and what it shows.
pub fn page_key(slot: usize, spec: &PageSpec) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    spec.hash(&mut h);
    format!("page{slot}:{:016x}", h.finish())
}

/// `pageZoom`: the pane's width over the format's (at least one point wide).
pub fn zoom(width: f64, viewport: Viewport) -> f64 {
    width.max(1.0) / viewport.width()
}

impl crate::State {
    /// `CodeBlockView`'s Code / Aperçu: the block's page, or its code again.
    pub fn code_preview(&mut self, key: &str, source: Option<String>) {
        match source {
            Some(source) => {
                let workspace = (self.mode == crate::Page::Agent)
                    .then(|| self.task_workspace())
                    .flatten();
                self.html.inline = Some(Inline {
                    key: key.to_string(),
                    source,
                    workspace,
                    conversation: self.selected.clone(),
                    fullscreen: false,
                });
            }
            None => {
                if self.html.inline.as_ref().is_some_and(|i| i.key == key) {
                    self.html.inline = None
                }
            }
        }
    }

    /// The full-screen button: the block's page follows it when the block shows one.
    pub fn open_fullscreen_code(&mut self, key: &str, language: Option<String>, source: String) {
        if let Some(i) = &mut self.html.inline
            && i.key == key
        {
            i.fullscreen = true
        }
        self.fullscreen_code = Some((language, source));
    }

    /// `CodeFullscreenView`'s Code / Aperçu.
    pub fn fullscreen_preview(&mut self, on: bool) {
        let Some((language, source)) = self.fullscreen_code.clone() else {
            return;
        };
        if on {
            if !self.html.inline.as_ref().is_some_and(|i| i.fullscreen) {
                self.code_preview(
                    FULLSCREEN,
                    Some(preview_source(language.as_deref(), &source)),
                );
                if let Some(i) = &mut self.html.inline {
                    i.fullscreen = true
                }
            }
        } else if self.html.inline.as_ref().is_some_and(|i| i.fullscreen) {
            self.html.inline = None;
        }
    }

    /// Leaving full screen: the page goes back to its block, or away.
    pub fn close_fullscreen_code(&mut self) {
        self.fullscreen_code = None;
        if self
            .html
            .inline
            .as_ref()
            .is_some_and(|i| i.key == FULLSCREEN)
        {
            self.html.inline = None
        }
        if let Some(i) = &mut self.html.inline {
            i.fullscreen = false
        }
    }

    /// The Lab's two pages, titled as their runs.
    pub fn lab_sites(&self) -> Vec<(String, String)> {
        let runs = &self.lab.compare.runs;
        let names: Vec<String> = runs.iter().map(|r| r.model.name.clone()).collect();
        runs.iter()
            .filter_map(|r| {
                Some((
                    crate::lab_compare::label(&r.model.name, &names),
                    r.html_document.clone()?,
                ))
            })
            .collect()
    }

    /// After the frame's events: each page shown where its view is, and only there.
    pub fn pages_sync(&mut self) {
        if self
            .html
            .inline
            .as_ref()
            .is_some_and(|i| i.conversation != self.selected)
        {
            self.html.inline = None
        }
        if self.html.inline.as_ref().is_some_and(|i| i.fullscreen) && self.fullscreen_code.is_none()
        {
            self.close_fullscreen_code()
        }
        if self.html.sites.is_some() && (self.lab_sites().len() != 2 || self.lab.compare.running) {
            self.html.sites = None
        }
        let inbox = self.inbox.clone();
        // The studio's page is the one running while it is open (`studioDocument == nil`).
        let visible = self.studio.is_none()
            && (self.page == crate::Page::Agent
                || self.html.inline.as_ref().is_some_and(|i| i.fullscreen));
        let inline = self
            .html
            .inline
            .as_ref()
            .filter(|_| visible)
            .map(|i| PageSpec {
                source: i.source.clone(),
                workspace: i
                    .workspace
                    .as_ref()
                    .map(|w| w.to_string_lossy().into_owned()),
            });
        self.html.sync(0, inline, 1.0, inbox.as_ref());
        let sites = self
            .html
            .sites
            .filter(|_| self.page == crate::Page::Lab)
            .map(|v| (v, self.lab_sites()));
        for i in 0..2 {
            let spec = sites.as_ref().map(|(_, s)| PageSpec {
                source: s[i].1.clone(),
                workspace: None,
            });
            let z = sites
                .as_ref()
                .map_or(1.0, |(v, _)| zoom(self.html.widths[i], *v));
            self.html.sync(i + 1, spec, z, inbox.as_ref());
        }
    }
}

/// `LabSiteComparisonView`: the two pages side by side, at the width of a desktop or a phone.
pub fn sites_sheet(s: &crate::State, p: &crate::view::Palette) -> Option<rune::El> {
    use crate::i18n::l;
    use crate::models_view::{Look, button};
    use crate::view::{mode_button, page_view, style};
    use rune::{col, el, row, text};
    let viewport = s.html.sites?;
    let pages = s.lab_sites();
    if pages.len() != 2 {
        return None;
    }
    let formats = row()
        .key("lab-compare-viewport")
        .gap(2.0)
        .padding(3.0)
        .radius(8.0)
        .fill(p.c(0.04))
        .child(mode_button(
            "lab-compare-desktop".into(),
            l("Bureau", "Desktop"),
            '\u{EA7A}',
            viewport == Viewport::Desktop,
            l("Format d’aperçu", "Preview size"),
            p,
            |s| s.html.sites = Some(Viewport::Desktop),
        ))
        .child(mode_button(
            "lab-compare-mobile".into(),
            l("Mobile", "Mobile"),
            '\u{EA8A}',
            viewport == Viewport::Mobile,
            l("Format d’aperçu", "Preview size"),
            p,
            |s| s.html.sites = Some(Viewport::Mobile),
        ));
    let head = row()
        .w_full()
        .gap(10.0)
        .center_y()
        .child(
            text(l("Comparer les sites", "Compare sites"))
                .font(style(17.0, 600.0))
                .color(p.ink)
                .grow(1.0),
        )
        .child(formats)
        .child(
            button(
                "lab-compare-sites-close",
                l("Fermer", "Close"),
                None,
                Look::Secondary,
                28.0,
                false,
                p,
            )
            .on_press(|s: &mut crate::State| s.html.sites = None),
        );
    let mut panes = row().w_full().grow(1.0).min_h(0.0).gap(16.0).items_start();
    for (i, (title, _)) in pages.into_iter().enumerate() {
        let host = &s.html.hosts[i + 1];
        let mut page = el()
            .key(format!("lab-site-{i}"))
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .radius(8.0)
            .clip_rounded(8.0)
            .on_layout(move |s: &mut crate::State, r: [f32; 4]| s.html.widths[i] = f64::from(r[2]))
            .child(page_view(
                format!("lab-site-page-{i}"),
                &host.slot,
                s.html.errors[i + 1].as_deref(),
                p,
            ));
        if viewport == Viewport::Mobile {
            page = page.max_w(390.0)
        }
        let column = col()
            .w_full()
            .grow(1.0)
            .h_full()
            .gap(8.0)
            .items_center()
            .child(
                text(title.clone())
                    .font(style(13.0, 600.0))
                    .color(p.ink)
                    .truncate()
                    .w_full()
                    .max_w(if viewport == Viewport::Mobile {
                        390.0
                    } else {
                        f32::MAX
                    })
                    .help(title),
            )
            .child(page);
        panes = panes.child(column);
    }
    let panel = col()
        .key("lab-compare-sites-sheet")
        .role("dialog")
        .label(l("Comparer les sites", "Compare sites"))
        .w_full()
        .max_w(1_100.0)
        .h_full()
        .max_h(670.0)
        .gap(16.0)
        .padding(20.0)
        .radius(14.0)
        .fill(p.composer)
        .border(0.5, p.c(0.1))
        .shadow(16.0, 40.0, rune::Color::BLACK.alpha(0.3))
        .child(head)
        .child(panes);
    Some(
        el().key("lab-compare-sites-scrim")
            .modal(false, |s: &mut crate::State| s.html.sites = None)
            .absolute(0.0, 0.0)
            .w_full()
            .h_full()
            .padding(30.0)
            .center()
            .fill(rune::Color::BLACK.alpha(0.32))
            .on_press(|_: &mut crate::State| {})
            .child(panel),
    )
}

#[cfg(test)]
#[path = "html_page_tests.rs"]
mod tests;

/// Extra previews are generated locally from escaped text, only on an explicit click.
/// Keep the original fence for Copy and Code. Never reinterpret arbitrary data as HTML.
pub fn can_preview(language: Option<&str>, source: &str, complete: bool) -> bool {
    can_run(language, source, complete)
        || (complete
            && !source.is_empty()
            && source.len() <= 64 * 1024
            && matches!(language, Some("md" | "markdown" | "tsv" | "csv" | "json")))
}

pub fn preview_source(language: Option<&str>, source: &str) -> String {
    fn escape(s: &str) -> String {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    }
    if !can_preview(language, source, true) {
        return String::new();
    }
    if can_run(language, source, true) {
        return source.into();
    }
    let mut page = String::from(
        r#"<!doctype html><meta charset="utf-8"><style>
    :root{color-scheme:light dark}body{font:15px/1.6 system-ui;margin:1.6em;overflow-wrap:anywhere}pre{white-space:pre-wrap}h1,h2,h3{font-family:Georgia,serif}summary{cursor:pointer}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.45em;border-bottom:1px solid #8885}meter{width:100%}</style>"#,
    );
    match language {
        Some("md" | "markdown") if source.lines().count() <= 1000 => {
            for line in source.lines() {
                let (tag, body) = if let Some(t) = line.strip_prefix("# ") {
                    ("h1", t)
                } else if let Some(t) = line.strip_prefix("## ") {
                    ("h2", t)
                } else if let Some(t) = line.strip_prefix("### ") {
                    ("h3", t)
                } else if let Some(t) = line.strip_prefix("- ") {
                    ("li", t)
                } else {
                    ("div", line)
                };
                page.push_str(&format!("<{tag}>{}</{tag}>", escape(body)));
            }
        }
        Some("csv" | "tsv") if !source.contains('"') && source.lines().count() <= 500 => {
            let sep = if language == Some("tsv") { '\t' } else { ',' };
            let rows: Vec<_> = source
                .lines()
                .map(|line| line.split(sep).collect::<Vec<_>>())
                .collect();
            let width = rows.first().map_or(0, Vec::len);
            if !(2..=16).contains(&width) || rows.iter().any(|r| r.len() != width) {
                return page + &format!("<pre>{}</pre>", escape(source));
            }
            if width == 2
                && rows.len() > 1
                && let Some(values) = rows[1..]
                    .iter()
                    .map(|r| {
                        r[1].trim()
                            .parse::<f64>()
                            .ok()
                            .filter(|v| v.is_finite() && *v >= 0.)
                    })
                    .collect::<Option<Vec<_>>>()
            {
                let max = values.iter().copied().fold(0., f64::max);
                if max > 0. {
                    page.push_str("<details open><summary>");
                    page.push_str(&escape(rows[0][1]));
                    page.push_str("</summary>");
                    for (r, value) in rows[1..].iter().zip(values) {
                        page.push_str(&format!(
                            "<div>{} · {}<meter min='0' max='1' value='{}'></meter></div>",
                            escape(r[0]),
                            escape(r[1]),
                            value / max
                        ));
                    }
                    page.push_str("</details>");
                }
            }
            page.push_str("<table>");
            for (i, cells) in rows.iter().enumerate() {
                let tag = if i == 0 { "th" } else { "td" };
                page.push_str("<tr>");
                for cell in cells {
                    page.push_str(&format!("<{tag}>{}</{tag}>", escape(cell)))
                }
                page.push_str("</tr>");
            }
            page.push_str("</table>");
        }
        Some("json") => {
            let value = serde_json::from_str::<serde_json::Value>(source)
                .ok()
                .and_then(|v| serde_json::to_string_pretty(&v).ok())
                .filter(|v| v.len() <= 180_000);
            page.push_str(&format!(
                "<pre>{}</pre>",
                escape(value.as_deref().unwrap_or(source))
            ));
        }
        _ => page.push_str(&format!("<pre>{}</pre>", escape(source))),
    }
    page
}
