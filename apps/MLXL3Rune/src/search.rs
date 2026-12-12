//! Local destinations for the sidebar. Never crawl the disk or send search text to the hub.
use crate::{
    Page, State,
    i18n::l,
    settings,
    view::{Palette, row_button, style},
};
use rune::{El, TextEdit, col, text};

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

fn matches(s: &State) -> Vec<Hit> {
    let q = s.search.text.trim().to_lowercase();
    let mut hits = vec![];
    if q.is_empty() {
        return hits;
    }
    let has = |v: &str| v.to_lowercase().contains(&q);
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
            && has(name)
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
        if s.generating() || s.server_holds_model() {
            return;
        }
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
    if let Some(hit) = matches(s).first() {
        hit.2.open(s)
    }
}

pub fn results(s: &State, p: &Palette) -> El {
    let mut list = col().key("search-results").w_full();
    let mut last = "";
    for (i, Hit(category, name, target)) in matches(s).into_iter().enumerate() {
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
            row_button(format!("search-hit-{i}"), p, false, 7.)
                .label(name.clone())
                .w_full()
                .h(30.)
                .px(9.)
                .disabled(s.generating() || s.server_holds_model())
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
        s.search = TextEdit::new(" RIVIÈRE ");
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
