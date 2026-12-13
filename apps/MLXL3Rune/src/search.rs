//! Local destinations for the sidebar. Never crawl the disk or send search text to the hub.
use crate::{
    Page, State,
    i18n::l,
    settings,
    view::{Palette, glyph, icon, row_button, style},
};
use rune::{El, Key, KeyEvent, ScrollSpec, TextEdit, Tx, col, row, text, text_input};

#[derive(Clone)]
enum Target {
    Task(String, Option<String>, Option<String>),
    Project(String),
    Document(String, Option<std::ops::Range<usize>>),
    Memory(String),
    Model(String),
    Activity,
    Compare,
    Settings,
    Models,
    Lab,
    New,
    Mcp,
    Projects,
    Decision,
    Server,
    Image,
}
struct Hit(&'static str, String, Target, Option<Snippet>);
struct Snippet {
    text: String,
    mark: std::ops::Range<usize>,
}

// Search a normalized copy, but keep the original UTF-8 byte positions for Rune.
// Mapping only matching bodies avoids a second full-size copy for every document.
fn passages(value: &str, q: &str, limit: usize) -> Vec<std::ops::Range<usize>> {
    use unicode_segmentation::UnicodeSegmentation;
    if q.is_empty() || limit == 0 {
        return vec![];
    }
    let normalized = fold(value);
    let mut hits = normalized.match_indices(q).take(limit).peekable();
    if hits.peek().is_none() {
        return vec![];
    }
    if value.is_ascii() {
        return hits
            .filter_map(|(i, _)| {
                crate::guidance::highlight_end(i, q.len(), value.len()).map(|end| i..end)
            })
            .collect();
    }
    let mut out = vec![];
    let (mut offset, mut start) = (0, 0);
    for (i, g) in value.grapheme_indices(true) {
        let end = offset + fold(g).len();
        while let Some(&(pos, _)) = hits.peek() {
            if pos >= end {
                break;
            }
            if pos >= offset {
                start = i
            }
            if pos + q.len() > end {
                break;
            }
            out.push(start..i + g.len());
            hits.next();
        }
        if hits.peek().is_none() {
            break;
        }
        offset = end;
    }
    out
}

fn snippet(value: &str, range: std::ops::Range<usize>) -> Snippet {
    use unicode_segmentation::UnicodeSegmentation;
    let left = &value[..range.start];
    let right = &value[range.end..];
    let from = left
        .grapheme_indices(true)
        .rev()
        .nth(15)
        .map_or(0, |(i, _)| i);
    let to = right
        .grapheme_indices(true)
        .nth(52)
        .map_or(right.len(), |(i, _)| i);
    let clean = |v: &str| v.replace(['\r', '\n', '\t'], " ");
    let mut text = if from > 0 {
        "…".to_string()
    } else {
        String::new()
    };
    text.push_str(&clean(&left[from..]));
    let start = text.len();
    text.push_str(&clean(&value[range]));
    let mark = start..text.len();
    text.push_str(&clean(&right[..to]));
    if to < right.len() {
        text.push('…')
    }
    Snippet { text, mark }
}
const MAX_HITS: usize = 100;

fn fold(v: &str) -> String {
    use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};
    v.nfd()
        .filter(|c| !is_combining_mark(*c))
        .flat_map(char::to_lowercase)
        .collect()
}

fn matches(s: &State) -> Vec<Hit> {
    let raw = s.quick_find.as_ref().unwrap_or(&s.search).text.trim();
    let q = fold(raw);
    if !raw.is_empty() && q.is_empty() {
        return vec![];
    }
    if q.is_empty() && s.quick_find.is_none() {
        return vec![];
    }
    // A command sharing a message's text must not displace passage navigation.
    let mut hits = if q.is_empty() {
        vec![]
    } else {
        workspace_hits(s, &q)
    };
    for (name, action) in [
        (l("Nouvelle tâche", "New task"), Target::New),
        (l("Modèles", "Models"), Target::Models),
        (l("Réglages", "Settings"), Target::Settings),
        (l("Laboratoire", "Lab"), Target::Lab),
        (
            l("Projets et profils", "Projects and profiles"),
            Target::Projects,
        ),
        (l("Décision", "Decision"), Target::Decision),
        (l("Serveur local", "Local server"), Target::Server),
        (l("Serveurs MCP", "MCP servers"), Target::Mcp),
        (
            l("Comparer deux modèles", "Compare two models"),
            Target::Compare,
        ),
        (
            l("Activité et diagnostic", "Activity and diagnostics"),
            Target::Activity,
        ),
        (l("Générer une image", "Generate an image"), Target::Image),
    ] {
        if matches!(action, Target::Image) && !s.image.supported {
            continue;
        }
        if hits.len() < MAX_HITS && (q.is_empty() || fold(name).contains(&q)) {
            hits.push(Hit(l("Commandes", "Commands"), name.into(), action, None))
        }
    }
    hits
}

fn workspace_hits(s: &State, q: &str) -> Vec<Hit> {
    let mut hits = vec![];
    let has = |v: &str| fold(v).contains(q);
    let projects = s.projects();
    let located = |title: &str, project: Option<&str>| {
        projects
            .iter()
            .find(|(id, _)| project.is_some_and(|p| id.eq_ignore_ascii_case(p)))
            .map_or_else(|| title.to_owned(), |(_, p)| format!("{title}  ·  {p}"))
    };
    for (id, name) in projects.iter().filter(|(_, name)| has(name)).cloned() {
        if hits.len() >= MAX_HITS {
            return hits;
        }
        hits.push(Hit(
            l("Projets", "Projects"),
            name,
            Target::Project(id),
            None,
        ));
    }
    for m in s.chat_models().filter(|m| has(&m.name)) {
        if hits.len() >= MAX_HITS {
            return hits;
        }
        hits.push(Hit(
            l("Modèles", "Models"),
            m.name.clone(),
            Target::Model(m.name.clone()),
            None,
        ));
    }
    for doc in
        s.ws.extra
            .get("documents")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
    {
        if hits.len() >= MAX_HITS {
            return hits;
        }
        let (Some(name), Some(id)) = (doc["fileName"].as_str(), doc["id"].as_str()) else {
            continue;
        };
        let body = doc["text"].as_str().unwrap_or_default();
        let found = passages(body, q, MAX_HITS - hits.len());
        let title = located(name, doc["projectID"].as_str());
        if found.is_empty() && has(name) {
            hits.push(Hit(
                l("Fichiers", "Files"),
                title,
                Target::Document(id.into(), None),
                None,
            ));
        } else {
            for range in found {
                hits.push(Hit(
                    l("Fichiers", "Files"),
                    title.clone(),
                    Target::Document(id.into(), Some(range.clone())),
                    Some(snippet(body, range)),
                ))
            }
        }
    }
    for m in s.memories().into_iter().filter(|m| has(&m.text)) {
        if hits.len() >= MAX_HITS {
            return hits;
        }
        hits.push(Hit(
            l("Souvenirs", "Memories"),
            m.text,
            Target::Memory(m.id),
            None,
        ));
    }
    for c in &s.ws.conversations {
        if hits.len() >= MAX_HITS {
            return hits;
        }
        let title = located(&c.title, c.project_id.as_deref());
        let count = hits.len();
        for m in &c.messages {
            if let Some(range) = passages(&m.content, q, 1).pop() {
                hits.push(Hit(
                    l("Messages", "Messages"),
                    title.clone(),
                    Target::Task(c.id.clone(), c.project_id.clone(), Some(m.id.clone())),
                    Some(snippet(&m.content, range)),
                ));
                if hits.len() >= MAX_HITS {
                    return hits;
                }
            }
        }
        if hits.len() == count && has(&c.title) {
            hits.push(Hit(
                l("Tâches", "Tasks"),
                title,
                Target::Task(c.id.clone(), c.project_id.clone(), None),
                None,
            ))
        }
    }

    hits
}

impl Target {
    fn mark(&self) -> char {
        match self {
            Self::New => icon::NEW,
            Self::Models | Self::Model(_) => icon::MODELS,
            Self::Settings => icon::SETTINGS,
            Self::Compare => icon::DIAL,
            Self::Activity | Self::Lab => icon::DIAL,
            Self::Mcp => icon::TOOLS,
            Self::Projects | Self::Project(_) => icon::FOLDER,
            Self::Decision => icon::DECISION,
            Self::Server => icon::SERVER,
            Self::Image => icon::IMAGE,
            Self::Task(..) => icon::AGENT,
            Self::Memory(_) => icon::REMEMBER,
            Self::Document(..) => '\u{EA7B}',
        }
    }

    fn open(&self, s: &mut State, tx: &mut Tx) {
        if matches!(self, Self::Activity) {
            return crate::activity::open(s);
        }
        if blocked(s) {
            return;
        }
        close(s);
        if s.studio.is_some() {
            s.close_studio();
        }
        if s.page == Page::Image {
            s.close_images();
        }
        s.page = Page::Agent;
        s.search = TextEdit::new("");
        match self {
            Self::Task(task, project, message) => {
                s.project = project.clone();
                s.select(task.clone());
                if let Some(id) = message {
                    s.match_message = Some(id.clone());
                    tx.release_stick_bottom("messages");
                    tx.scroll_key_to(format!("rows-{task}/{id}"), 12.);
                }
            }
            Self::Project(id) => s.choose_project(Some(id.clone())),
            Self::Document(id, range) => {
                if let Some(d) = s.library().into_iter().find(|d| d.id == *id) {
                    s.choose_project(Some(d.project));
                    s.projects_page.tab = 1;
                    s.projects_page.query = TextEdit::new("");
                    s.projects_page.source = Some(crate::documents::Excerpt {
                        id: d.id.clone(),
                        document: d.id,
                        file_name: d.file_name,
                        original_path: d.original_path,
                        page: None,
                        text: d.text,
                    });
                    s.projects_page.search_mark = range.clone();
                    s.page = Page::Projects;
                    if range.is_some() {
                        tx.scroll_key_to("document-match", 48.);
                    }
                }
            }
            Self::Memory(id) => {
                if s.memory_edit.row.is_none()
                    && let Some(m) = s.memories().into_iter().find(|m| m.id == *id)
                {
                    s.memory_edit.row = Some((m.id, TextEdit::new(m.text)));
                }
                s.settings.tab = settings::Tab::Conversations;
                s.page = Page::Settings;
            }
            Self::Model(name) => s.choose_model(name),
            Self::New => {
                s.new_chat();
                tx.focus("composer", false);
            }
            Self::Projects => s.page = Page::Projects,
            Self::Decision => s.select_mode(Page::Decision),
            Self::Server => s.select_mode(Page::Server),
            Self::Image => s.open_images(),
            Self::Settings => s.page = Page::Settings,
            Self::Models => s.open_models(),
            Self::Compare => {
                s.lab_select(crate::lab_view::LabPage::Compare);
                s.lab_open();
            }
            Self::Activity => unreachable!(),
            Self::Lab => s.lab_open(),
            Self::Mcp => s.mcp_open(),
        }
    }
}

pub fn submit(s: &mut State, tx: &mut Tx) {
    let rows = matches(s);
    if let Some(hit) = rows.get(s.search_index.min(rows.len().saturating_sub(1))) {
        hit.2.open(s, tx)
    }
}

pub fn results(s: &State, p: &Palette) -> El {
    let mut list = col().key("search-results").w_full();
    let mut last = "";
    let rows = matches(s);
    let at = s.search_index.min(rows.len().saturating_sub(1));
    let capped = rows.len() >= MAX_HITS;
    for (i, Hit(category, name, target, detail)) in rows.into_iter().enumerate() {
        if last != category {
            list = list.child(
                text(category)
                    .font(style(11., 500.))
                    .color(p.quiet())
                    .px(9.)
                    .pt(9.)
                    .pb(4.),
            );
            last = category;
        }
        let height = if detail.is_some() { 54. } else { 34. };
        let mut content = col().grow(1.).shrink().min_w(0.).gap(3.).child(
            text(name.clone())
                .font(style(13., 450.))
                .color(p.ink)
                .truncate(),
        );
        if let Some(d) = detail {
            content = content.child(
                text(d.text)
                    .font(style(12., 400.))
                    .color(p.secondary())
                    .truncate()
                    .text_highlight(rune::TextHighlight::new(d.mark, p.tint.alpha(0.35))),
            );
        }
        list = list.child(
            row_button(format!("search-hit-{i}"), p, at == i, 7.)
                .label(name)
                .w_full()
                .h(height)
                .px(9.)
                .center_y()
                .disabled(blocked(s) && !matches!(target, Target::Activity))
                .checked(at == i)
                .gap(10.)
                .child(glyph(
                    target.mark(),
                    13.,
                    if at == i { p.signal() } else { p.secondary() },
                ))
                .child(content)
                .on_press(move |s: &mut State, tx: &mut Tx| target.open(s, tx)),
        );
    }
    if capped {
        list = list.child(
            text(l(
                "100 résultats affichés. Précisez la recherche.",
                "Showing 100 results. Refine your search.",
            ))
            .font(style(12., 400.))
            .color(p.secondary())
            .padding(10.),
        );
    }
    if last.is_empty() {
        list = list.child(
            text(l(
                "Aucun résultat. Essayez un autre terme.",
                "No results. Try a different term.",
            ))
            .wrap()
            .font(style(12., 400.))
            .color(p.quiet())
            .padding(10.),
        )
    }
    list
}

fn blocked(s: &State) -> bool {
    s.generating()
        || s.server_holds_model()
        || s.studio.as_ref().is_some_and(|st| st.dirty() || st.busy)
}

pub fn open(s: &mut State, tx: &mut Tx) {
    s.search_index = 0;
    s.quick_find = Some(TextEdit::new(&s.search.text));
    tx.focus("quick-query", false);
}
pub fn close(s: &mut State) {
    s.quick_find = None;
    s.search_index = 0;
}
pub fn changed(s: &mut State, tx: &mut Tx) {
    s.search_index = 0;
    reveal(s, tx);
}
fn reveal(s: &State, tx: &mut Tx) {
    tx.scroll_into_view_in(
        if s.quick_find.is_some() {
            "quick-scroll"
        } else {
            "conversation-scroll"
        },
        format!("search-hit-{}", s.search_index),
    );
}
pub fn navigate(s: &mut State, key: &KeyEvent, tx: &mut Tx) -> bool {
    if !matches!(key.key, Key::Up | Key::Down) || key.mods != Default::default() {
        return false;
    }
    s.search_index =
        crate::guidance::selection(s.search_index, matches(s).len(), key.key == Key::Down);
    reveal(s, tx);
    true
}

pub fn dialog(s: &State, edit: &TextEdit, p: &Palette) -> El {
    let label = l("Rechercher partout", "Search everywhere");
    let hint = if s.studio.as_ref().is_some_and(|st| st.dirty() || st.busy) {
        l(
            "Terminez vos modifications dans le Studio.",
            "Finish editing in Studio first.",
        )
    } else if blocked(s) {
        l(
            "Une opération est en cours.",
            "An operation is in progress.",
        )
    } else {
        l(
            "↑ ↓  Parcourir     ↵  Ouvrir     Échap  Fermer",
            "↑ ↓  Navigate     ↵  Open     Esc  Close",
        )
    };
    let query = row()
        .w_full()
        .h(54.)
        .px(16.)
        .gap(12.)
        .center_y()
        .child(glyph(icon::SEARCH, 16., p.secondary()))
        .child(
            text_input(edit, style(16., 400.))
                .key("quick-query")
                .label(label)
                .placeholder(
                    l(
                        "Tâches, fichiers, modèles, commandes…",
                        "Tasks, files, models, commands…",
                    ),
                    p.quiet(),
                )
                .color(p.ink)
                .grow(1.)
                .single_line()
                .select_all_on_focus(true)
                .on_edit(|s: &mut State| s.quick_find.as_mut().expect("visible search field"))
                .on_input_change(changed)
                .on_input_key(navigate)
                .on_submit(|s: &mut State, tx: &mut Tx| submit(s, tx)),
        )
        .child(
            row_button("quick-close".into(), p, false, 6.)
                .label(l("Fermer", "Close"))
                .size(28., 28.)
                .center()
                .child(glyph(icon::CLOSE, 12., p.quiet()))
                .on_press(close),
        );
    let panel = col()
        .w_full()
        .max_w(600.)
        .max_h(438.)
        .radius(16.)
        .fill(p.composer)
        .border(1., p.edge())
        .shadow(12., 32., rune::Color::BLACK.alpha(0.20))
        .child(query)
        .child(rune::el().w_full().h(1.).fill(p.edge()))
        .child(
            col()
                .w_full()
                .min_h(0.)
                .shrink()
                .px(9.)
                .pb(10.)
                .key("quick-scroll")
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(results(s, p)),
        )
        .child(rune::el().w_full().h(1.).fill(p.edge()))
        .child(
            text(hint)
                .font(style(12., 400.))
                .color(p.secondary())
                .padding(14.),
        );
    col()
        .key("quick-find")
        .transition(rune::Transition::opacity())
        .transition_motion(
            rune::Curve::tween(0.14, rune::Easing::EASE_OUT),
            rune::Curve::tween(0.10, rune::Easing::EASE_OUT),
        )
        .role("dialog")
        .label(label)
        .modal(false, close)
        .absolute(0., 0.)
        .w_full()
        .h_full()
        .items_center()
        .pt(88.)
        .px(24.)
        .fill(rune::Color::BLACK.alpha(0.38))
        .child(
            rune::el()
                .absolute(0., 0.)
                .w_full()
                .h_full()
                .key("quick-backdrop")
                .on_press(close),
        )
        .child(panel)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn commands_follow_content_and_share_the_limit() {
        let mut s = State::default();
        s.search = TextEdit::new("decision");
        for n in 0..=MAX_HITS + 1 {
            let hits = matches(&s);
            assert_eq!(hits.len(), (n + 1).min(MAX_HITS));
            assert!(hits.iter().take(n).all(|h| matches!(h.2, Target::Task(..))));
            if n < MAX_HITS {
                assert!(matches!(hits[n].2, Target::Decision));
            }
            s.ws.conversations
                .push(crate::store::Conversation::new("Décision"));
        }
    }

    #[test]
    fn search_across_projects_routes_without_overwriting_drafts() {
        let mut s = State::default();
        s.add_project("Rivière");
        let project = s.project.clone().unwrap();
        s.add_memory("Rivière bleue");
        let mut c = crate::store::Conversation::new("Autre titre");
        c.messages
            .push(crate::store::Message::new("user", "Rivière"));
        c.project_id = Some(project.clone());
        s.ws.conversations.push(c);
        s.ws.extra.insert("documents".into(),serde_json::json!([{"id":"d","projectID":project,"fileName":"rivière.txt","originalPath":"","text":"salut"}]));
        s.project = None;
        s.search = TextEdit::new("salut");
        let documents = matches(&s);
        assert_eq!(documents.len(), 1);
        assert!(matches!(documents[0].2, Target::Document(..)));
        s.search = TextEdit::new(" RIVIERE ");
        let results = matches(&s);
        assert_eq!(results.len(), 4);
        let mut ui = rune::Runtime::new(s, crate::view::view, (820., 600.), rune::Env::default());
        ui.update(|s, tx| {
            results
                .iter()
                .find(|r| matches!(r.2, Target::Document(..)))
                .unwrap()
                .2
                .open(s, tx)
        });
        let s = &ui.state;
        assert_eq!(s.projects_page.source.as_ref().unwrap().text, "salut");
        assert_eq!(s.project.as_ref(), Some(&project));
        assert!(s.search.text.is_empty());
    }
}

#[cfg(test)]
mod match_tests {
    use super::*;
    #[test]
    fn original_byte_ranges_and_excerpts_keep_graphemes() {
        for value in ["Café", "CAFE\u{301}", "caFÉ", "cafe"] {
            for n in 0..50 {
                let prefix = "👩🏽‍💻".repeat(n);
                let body = format!("{prefix} {value} / {value} après");
                let pairs = passages(&body, "cafe", 100);
                assert_eq!(pairs.len(), 2);
                for r in pairs {
                    assert_eq!(&body[r.clone()], value);
                    let snippet = snippet(&body, r);
                    assert_eq!(&snippet.text[snippet.mark], value);
                }
            }
        }
        assert!(passages("abc", "", 8).is_empty());
        assert_eq!(passages(&"x".repeat(200), "x", 100).len(), 100);
    }
}
