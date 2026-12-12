//! Local destinations for the sidebar. Never crawl the disk or send search text to the hub.
use crate::{
    Page, State,
    i18n::l,
    settings,
    view::{Palette, row_button, style},
};
use rune::{El, Key, KeyEvent, ScrollSpec, TextEdit, Tx, col, row, text, text_input};

#[derive(Clone)]
enum Target {
    Task(String, Option<String>),
    Project(String),
    Document(String),
    Memory(String),
    Model(String),
    Settings,
    Models,
    Lab,
    New,
    Mcp,
}
struct Hit(&'static str, String, Target);

fn fold(v: &str) -> String {
    use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};
    v.nfd()
        .filter(|c| !is_combining_mark(*c))
        .flat_map(char::to_lowercase)
        .collect()
}

fn matches(s: &State) -> Vec<Hit> {
    let q = fold(s.quick_find.as_ref().unwrap_or(&s.search).text.trim());
    let mut hits = vec![];
    if q.is_empty() && s.quick_find.is_none() {
        return hits;
    }
    let has = |v: &str| q.is_empty() || fold(v).contains(&q);
    for (name, action) in [
        (l("Nouvelle tâche", "New task"), Target::New),
        (l("Modèles", "Models"), Target::Models),
        (l("Réglages", "Settings"), Target::Settings),
        (l("Laboratoire", "Lab"), Target::Lab),
        (l("Serveurs MCP", "MCP servers"), Target::Mcp),
    ] {
        if has(name) {
            hits.push(Hit(l("Commandes", "Commands"), name.into(), action))
        }
    }
    if q.is_empty() {
        return hits;
    }
    for (id, name) in s.projects().into_iter().filter(|(_, name)| has(name)) {
        hits.push(Hit(l("Projets", "Projects"), name, Target::Project(id)));
    }
    for m in s.chat_models().filter(|m| has(&m.name)) {
        hits.push(Hit(
            l("Modèles", "Models"),
            m.name.clone(),
            Target::Model(m.name.clone()),
        ));
    }
    for doc in
        s.ws.extra
            .get("documents")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
    {
        if let (Some(name), Some(id)) = (doc["fileName"].as_str(), doc["id"].as_str())
            && (has(name) || doc["text"].as_str().is_some_and(has))
        {
            hits.push(Hit(
                l("Fichiers", "Files"),
                name.into(),
                Target::Document(id.into()),
            ));
        }
    }
    for m in s.memories().into_iter().filter(|m| has(&m.text)) {
        hits.push(Hit(
            l("Souvenirs", "Memories"),
            m.text,
            Target::Memory(m.id),
        ));
    }
    for c in &s.ws.conversations {
        if has(&c.title) || c.messages.iter().any(|m| has(&m.content)) {
            hits.push(Hit(
                l("Tâches", "Tasks"),
                c.title.clone(),
                Target::Task(c.id.clone(), c.project_id.clone()),
            ));
        }
    }
    hits
}

impl Target {
    fn open(&self, s: &mut State) {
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
            Self::Task(id, project) => {
                s.project = project.clone();
                s.select(id.clone())
            }
            Self::Project(id) => s.choose_project(Some(id.clone())),
            Self::Document(id) => {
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
                    s.page = Page::Projects;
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
            Self::New => s.new_chat(),
            Self::Settings => s.page = Page::Settings,
            Self::Models => s.open_models(),
            Self::Lab => s.lab_open(),
            Self::Mcp => s.mcp_open(),
        }
    }
}

pub fn submit(s: &mut State) {
    let rows = matches(s);
    if let Some(hit) = rows.get(s.search_index.min(rows.len().saturating_sub(1))) {
        hit.2.open(s)
    }
}

pub fn results(s: &State, p: &Palette) -> El {
    let mut list = col().key("search-results").w_full();
    let mut last = "";
    let rows = matches(s);
    let at = s.search_index.min(rows.len().saturating_sub(1));
    for (i, Hit(category, name, target)) in rows.into_iter().enumerate() {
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
        list = list.child(
            row_button(format!("search-hit-{i}"), p, at == i, 7.)
                .label(name.clone())
                .w_full()
                .h(30.)
                .px(9.)
                .disabled(blocked(s))
                .child(
                    text(name)
                        .font(style(13., 400.))
                        .color(p.ink)
                        .truncate()
                        .shrink(),
                )
                .on_press(move |s: &mut State| target.open(s)),
        );
    }
    if last.is_empty() {
        list = list.child(
            text(l("Aucun résultat", "No results"))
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
    use crate::view::{glyph, icon};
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
                .on_submit(|s: &mut State, _: &mut Tx| submit(s)),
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
        .max_w(548.)
        .max_h(404.)
        .radius(15.)
        .fill(p.canvas)
        .border(1., p.edge())
        .child(query)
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
        .child(
            text(hint)
                .font(style(12., 400.))
                .color(p.secondary())
                .padding(14.),
        );
    col()
        .key("quick-find")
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
        assert!(matches!(documents[0].2, Target::Document(_)));
        s.search = TextEdit::new(" RIVIERE ");
        let results = matches(&s);
        assert_eq!(results.len(), 4);
        results
            .iter()
            .find(|r| matches!(r.2, Target::Document(_)))
            .unwrap()
            .2
            .open(&mut s);
        assert_eq!(s.projects_page.source.as_ref().unwrap().text, "salut");
        assert_eq!(s.project.as_ref(), Some(&project));
        assert!(s.search.text.is_empty());
    }
}
