//! Projects, saved profiles and the project library (`StudioModel`'s `addProject`,
//! `deleteProject`, `updateProject`, `chooseProject`, `saveProfile`, `applyProfile`,
//! `deleteProfile`, `chooseLibraryFiles`, `removeLibraryDocument`). Everything lives in the
//! workspace file's `projects`, `profiles` and `documents`, as the SwiftUI app writes them.

type ImportReceiver = Receiver<(Vec<Document>, Vec<String>)>;

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, TryRecvError};

use serde_json::{Value, json};
use unicode_segmentation::UnicodeSegmentation;

use crate::State;
use crate::documents::{self, Document, Excerpt};
use crate::i18n::l;

/// The page's own state (`WorkspaceManagerView`).
#[derive(Default)]
pub struct Manager {
    /// 0 projects, 1 documents, 2 profiles.
    pub tab: usize,
    pub project_name: rune::TextEdit,
    /// The open project's name and instructions while they are edited, and whose they are.
    pub name: rune::TextEdit,
    pub instructions: rune::TextEdit,
    pub notes: rune::TextEdit,
    pub editing: Option<String>,
    pub profile_name: rune::TextEdit,
    pub query: rune::TextEdit,
    /// The excerpt shown in the source sheet (`DocumentSourceView`).
    pub source: Option<Excerpt>,
    pub search_mark: Option<std::ops::Range<usize>>,
    /// A library import running for this project.
    pub importing: Option<(String, ImportReceiver)>,
}

/// Only user-written notes, never guesses based on other conversations.
pub(crate) fn related_notes(notes: &str, question: &str) -> String {
    use std::collections::BTreeSet;
    use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};
    fn words(s: &str) -> BTreeSet<String> {
        let folded: String = s
            .nfd()
            .filter(|c| !is_combining_mark(*c))
            .flat_map(char::to_lowercase)
            .collect();
        folded
            .unicode_words()
            .filter(|word| {
                word.chars().count() >= 3
                    && !matches!(
                        *word,
                        "les"
                            | "des"
                            | "une"
                            | "avec"
                            | "pour"
                            | "dans"
                            | "sur"
                            | "que"
                            | "est"
                            | "the"
                            | "and"
                            | "for"
                            | "with"
                            | "this"
                            | "that"
                    )
            })
            .take(128)
            .map(String::from)
            .collect()
    }
    let query = words(question);
    if query.is_empty() {
        return String::new();
    }
    let mut ranked = Vec::new();
    for note in notes
        .lines()
        .map(str::trim)
        .filter(|n| !n.is_empty() && n.len() <= 1024)
    {
        let score = words(note).intersection(&query).count();
        if score > 0 && !ranked.iter().any(|&(_, n)| n == note) {
            ranked.push((score, note));
            ranked.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
            ranked.truncate(3);
        }
    }
    if ranked.is_empty() {
        return String::new();
    }
    format!(
        "\n\nProject notes relevant to this request:\n- {}",
        ranked
            .into_iter()
            .map(|(_, n)| n)
            .collect::<Vec<_>>()
            .join("\n- ")
    )
}

fn trimmed(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || c == '\u{200B}')
}

/// A project or profile name the app accepts: not blank, 100 characters at most.
pub fn valid_name(name: &str) -> bool {
    !trimmed(name).is_empty() && name.graphemes(true).count() <= 100
}

fn same(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

impl State {
    fn list(&self, key: &str) -> Vec<Value> {
        self.ws
            .extra
            .get(key)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    }
    fn set_list(&mut self, key: &str, list: Vec<Value>) {
        self.ws.extra.insert(key.into(), Value::Array(list));
    }

    /// `projects`: the saved project objects.
    pub fn project_objects(&self) -> Vec<Value> {
        self.list("projects")
    }
    /// `profiles`: the saved profile objects.
    pub fn profile_objects(&self) -> Vec<Value> {
        self.list("profiles")
    }

    /// `currentProject`.
    pub fn current_project(&self) -> Option<Value> {
        let id = self.project.as_ref()?;
        self.project_objects()
            .into_iter()
            .find(|p| p["id"].as_str().is_some_and(|i| same(i, id)))
    }

    /// `addProject`: a new project, chosen at once.
    pub fn add_project(&mut self, name: &str) {
        let name = trimmed(name).to_string();
        let mut list = self.project_objects();
        if !valid_name(&name) || list.len() >= 256 || self.generating() {
            return;
        }
        let id = crate::store::uuid();
        list.push(json!({"id": id, "name": name, "instructions": "", "allowedTools": []}));
        self.set_list("projects", list);
        self.choose_project(Some(id));
        self.touch();
    }

    /// `deleteProject`: its documents go; its conversations stay, under no project.
    pub fn delete_project(&mut self, id: &str) {
        if self.generating() {
            return;
        }
        let list = self
            .project_objects()
            .into_iter()
            .filter(|p| !p["id"].as_str().is_some_and(|i| same(i, id)))
            .collect();
        self.set_list("projects", list);
        let docs = self
            .list("documents")
            .into_iter()
            .filter(|d| !d["projectID"].as_str().is_some_and(|i| same(i, id)))
            .collect();
        self.set_list("documents", docs);
        for c in &mut self.ws.conversations {
            if c.project_id.as_deref().is_some_and(|p| same(p, id)) {
                c.project_id = None
            }
        }
        if self.project.as_deref().is_some_and(|p| same(p, id)) {
            self.choose_project(None)
        }
        self.touch();
    }

    /// `updateProject` for one field of the current project; a blank or long name is refused.
    pub fn update_project(&mut self, key: &str, value: Value) {
        let Some(id) = self.project.clone() else {
            return;
        };
        if self.generating() || (key == "name" && !value.as_str().is_some_and(valid_name)) {
            return;
        }
        let mut list = self.project_objects();
        let Some(p) = list
            .iter_mut()
            .find(|p| p["id"].as_str().is_some_and(|i| same(i, &id)))
        else {
            return;
        };
        if value.is_null() {
            if let Some(o) = p.as_object_mut() {
                o.remove(key);
            }
        } else {
            p[key] = value
        }
        self.set_list("projects", list);
        self.touch();
    }

    pub fn in_current_project(&self, task: &crate::store::Conversation) -> bool {
        match (self.project.as_deref(), task.project_id.as_deref()) {
            (None, None) => true,
            (Some(a), Some(b)) => same(a, b),
            _ => false,
        }
    }

    /// Imports can change the order and UUID case. Prefer the first task on ties.
    pub fn latest_task(&self, populated: bool) -> Option<&crate::store::Conversation> {
        self.ws
            .conversations
            .iter()
            .rev()
            .filter(|c| {
                c.agent == Some(true)
                    && (!populated || !c.messages.is_empty())
                    && self.in_current_project(c)
            })
            .max_by_key(|c| c.last_activity())
    }

    /// `chooseProject`: its latest task opens (else the home screen), with its profile.
    pub fn choose_project(&mut self, id: Option<String>) {
        if self.generating() {
            return;
        }
        self.stop_dictation();
        self.project = id.clone();
        match id.as_ref().and_then(|_| self.latest_task(false)) {
            Some(c) => {
                let c = c.id.clone();
                self.select(c)
            }
            None => self.new_chat(),
        }
        if let Some(profile) = self
            .current_project()
            .and_then(|p| p["profileID"].as_str().map(str::to_string))
        {
            self.apply_profile(&profile)
        }
    }

    /// `saveProfile`: the current model, context, instruction, sampling and JSON schema.
    pub fn save_profile(&mut self, name: &str) {
        let name = trimmed(name).to_string();
        let mut list = self.profile_objects();
        if self.generating() || !valid_name(&name) || list.len() >= 128 {
            return;
        }
        let sp = &self.sampling;
        let mut profile = json!({"id": crate::store::uuid(), "name": name, "systemPrompt": self.system_prompt.text, "temperature": sp.temperature,
            "topK": sp.top_k, "repetitionPenalty": sp.repetition_penalty, "contextLength": self.saved_context_length(),
            "responseSchema": self.ws.extra.get("responseSchema").and_then(Value::as_str).unwrap_or(""), "topP": sp.top_p, "presencePenalty": sp.presence_penalty});
        if let Some(m) = &self.ws.model {
            profile["model"] = json!(m)
        }
        list.push(profile);
        self.set_list("profiles", list);
        self.touch();
    }

    /// `applyProfile`: refused when out of range or while generating.
    pub fn apply_profile(&mut self, id: &str) {
        let Some(p) = self
            .profile_objects()
            .into_iter()
            .find(|p| p["id"].as_str().is_some_and(|i| same(i, id)))
        else {
            return;
        };
        let f = |k: &str| p.get(k).and_then(Value::as_f64);
        let (t, k, r, c) = (
            f("temperature").unwrap_or(f64::NAN),
            p["topK"].as_i64().unwrap_or(-1),
            f("repetitionPenalty").unwrap_or(f64::NAN),
            p["contextLength"].as_i64().unwrap_or(-1),
        );
        let (top_p, presence) = (
            f("topP").unwrap_or(1.0),
            f("presencePenalty").unwrap_or(0.0),
        );
        let valid = (0.0..=2.0).contains(&t)
            && (0..=10000).contains(&k)
            && (0.1..=4.0).contains(&r)
            && c >= 0
            && top_p.is_finite()
            && top_p > 0.0
            && top_p <= 1.0
            && (-2.0..=2.0).contains(&presence);
        if self.generating() || !valid {
            self.warning = Some(
                l(
                    "Profil invalide ou génération en cours.",
                    "Invalid profile or generation in progress.",
                )
                .into(),
            );
            return;
        }
        self.system_prompt = rune::TextEdit::new(p["systemPrompt"].as_str().unwrap_or(""));
        self.ws.extra.insert(
            "responseSchema".into(),
            json!(p["responseSchema"].as_str().unwrap_or("")),
        );
        if let Some(name) = p["model"]
            .as_str()
            .filter(|n| self.models.iter().any(|m| m.name == *n))
            .map(str::to_string)
        {
            let previous = self.saved_context_length();
            self.context_lengths.insert(name.clone(), c);
            if let Some(d) = &self.defaults {
                crate::prefs::save_context_length(d, &name, c)
            }
            if self.ws.model.as_deref() != Some(name.as_str()) {
                self.choose_model(&name)
            } else if previous != c {
                self.context_draft = rune::TextEdit::new(c.to_string());
                self.load_model();
            }
        }
        // Explicit project settings take priority over remembered model settings.
        let sp = &mut self.sampling;
        (
            sp.temperature,
            sp.top_k,
            sp.repetition_penalty,
            sp.top_p,
            sp.presence_penalty,
        ) = (t, k, r, top_p, presence);
        self.sync_sampling();
        if self.accel.mtp_enabled {
            self.set_mtp_enabled(false)
        }
        if self.accel.dflash_enabled {
            self.set_dflash_enabled(false, false)
        }
        self.touch();
    }

    /// `deleteProfile`: projects opening with it open with the current settings.
    pub fn delete_profile(&mut self, id: &str) {
        if self.generating() {
            return;
        }
        let list = self
            .profile_objects()
            .into_iter()
            .filter(|p| !p["id"].as_str().is_some_and(|i| same(i, id)))
            .collect();
        self.set_list("profiles", list);
        let mut projects = self.project_objects();
        for p in &mut projects {
            if p["profileID"].as_str().is_some_and(|i| same(i, id))
                && let Some(o) = p.as_object_mut()
            {
                o.remove("profileID");
            }
        }
        self.set_list("projects", projects);
        self.touch();
    }

    /// `documents`: the library.
    pub fn library(&self) -> Vec<Document> {
        self.list("documents")
            .iter()
            .filter_map(Document::from_json)
            .collect()
    }

    /// A project's documents (`documents.filter { $0.projectID == id }`).
    pub fn project_documents(&self, project: &str) -> Vec<Document> {
        self.library()
            .into_iter()
            .filter(|d| same(&d.project, project))
            .collect()
    }

    /// `removeLibraryDocument`.
    pub fn remove_document(&mut self, id: &str) {
        let docs = self
            .list("documents")
            .into_iter()
            .filter(|d| !d["id"].as_str().is_some_and(|i| same(i, id)))
            .collect();
        self.set_list("documents", docs);
        self.touch();
    }

    /// `chooseLibraryFiles(folder:)`: files or a folder imported for the current project, off
    /// the main thread.
    pub fn choose_library_files(&mut self, folder: bool) {
        if self.projects_page.importing.is_some() {
            return;
        }
        let Some(project) = self.project.clone() else {
            return;
        };
        let picked: Vec<PathBuf> = if folder {
            crate::macos::pick_folder("", false)
                .into_iter()
                .map(PathBuf::from)
                .collect()
        } else {
            crate::macos::pick_files(&[], true)
                .into_iter()
                .map(PathBuf::from)
                .collect()
        };
        if picked.is_empty() {
            return;
        }
        self.import_library(project, picked);
    }

    pub fn import_library(&mut self, project: String, urls: Vec<PathBuf>) {
        let existing = self.library();
        let (tx, rx) = std::sync::mpsc::channel();
        let p = project.clone();
        std::thread::spawn(move || {
            let _ = tx.send(import(&p, &urls, &existing));
        });
        self.projects_page.importing = Some((project, rx));
    }

    /// Takes a finished import: its documents join the library if the project still exists.
    pub fn poll_library(&mut self) {
        let Some((project, rx)) = &self.projects_page.importing else {
            return;
        };
        let (imported, failures) = match rx.try_recv() {
            Ok(r) => r,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => (vec![], vec![]),
        };
        let project = project.clone();
        self.projects_page.importing = None;
        if !self
            .project_objects()
            .iter()
            .any(|p| p["id"].as_str().is_some_and(|i| same(i, &project)))
        {
            return;
        }
        let mut docs = self.list("documents");
        docs.extend(imported.iter().map(Document::to_json));
        self.set_list("documents", docs);
        if !failures.is_empty() {
            self.warning = Some(failures.join("\n"))
        }
        self.touch();
        self.save_now();
    }

    /// The page's name and instructions fields follow the open project; their edits go to it
    /// (`updateProject`), a blank name staying in the field only.
    pub fn sync_project_fields(&mut self) {
        if self.page != crate::Page::Projects {
            self.projects_page.editing = None;
            return;
        }
        let current = self.current_project();
        let id = current
            .as_ref()
            .and_then(|p| p["id"].as_str())
            .map(str::to_string);
        if self.projects_page.editing != id {
            let get = |k: &str| {
                current
                    .as_ref()
                    .and_then(|p| p[k].as_str())
                    .unwrap_or_default()
                    .to_string()
            };
            self.projects_page.name = rune::TextEdit::new(get("name"));
            self.projects_page.instructions = rune::TextEdit::new(get("instructions"));
            self.projects_page.notes = rune::TextEdit::new(get("trellisNotes"));
            self.projects_page.editing = id;
            return;
        }
        let Some(p) = current else { return };
        let (name, instructions) = (
            self.projects_page.name.text.clone(),
            self.projects_page.instructions.text.clone(),
        );
        if p["name"].as_str() != Some(name.as_str()) && valid_name(&name) {
            self.update_project("name", json!(name))
        }
        if p["trellisNotes"].as_str().unwrap_or_default() != self.projects_page.notes.text {
            self.update_project("trellisNotes", json!(self.projects_page.notes.text));
        }
        if p["instructions"].as_str() != Some(instructions.as_str()) {
            self.update_project("instructions", json!(instructions))
        }
    }

    /// A link in an answer (`OpenURLAction`): `mlxl3-source://ID` shows the message's cited
    /// passage, http(s) opens in the browser, anything else is ignored.
    pub fn open_chat_link(&mut self, message: &str, url: &str) {
        let lower = url.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("mlxl3-source://") {
            let id = rest.split(['/', '?', '#']).next().unwrap_or_default();
            let m = self
                .ws
                .conversations
                .iter()
                .flat_map(|c| &c.messages)
                .find(|m| m.id == message);
            self.cited = m.and_then(|m| {
                crate::projects_view::message_sources(m)
                    .into_iter()
                    .find(|e| e.id.eq_ignore_ascii_case(id))
            });
        } else if lower.starts_with("http://") || lower.starts_with("https://") {
            crate::macos::open_url(url)
        }
    }

    /// The excerpts a question in `conversation` carries (`documentSearchWorker.search`).
    pub fn sources_for(&self, project: Option<&str>, question: &str) -> Vec<Excerpt> {
        let Some(project) = project else {
            return vec![];
        };
        let docs = self.project_documents(project);
        if docs.is_empty() {
            return vec![];
        }
        documents::search(question, &docs, 5)
    }
}

/// The import itself (`chooseLibraryFiles`' detached task): folders walked (4000 entries at
/// most, hidden files and links skipped), files read as chat attachments, a file already in
/// the project with the same text skipped, the library's limits kept, ten failures at most.
pub fn import(
    project: &str,
    urls: &[PathBuf],
    existing: &[Document],
) -> (Vec<Document>, Vec<String>) {
    let mut imported: Vec<Document> = vec![];
    let mut failures: Vec<String> = vec![];
    let cancel = AtomicBool::new(false);
    for url in urls {
        let mut paths: Vec<PathBuf> = vec![];
        if url.is_dir() {
            let mut visited = 0;
            let mut stack = vec![url.clone()];
            'walk: while let Some(dir) = stack.pop() {
                let Ok(entries) = std::fs::read_dir(&dir) else {
                    if dir == *url {
                        failures.push(format!(
                            "{}{}",
                            crate::attachment::file_name(url),
                            l(" : dossier illisible.", ": folder could not be read.")
                        ))
                    }
                    continue;
                };
                let mut entries: Vec<_> = entries.filter_map(Result::ok).collect();
                entries.sort_by_key(|e| e.file_name());
                for e in entries {
                    visited += 1;
                    if visited > 4000 {
                        failures.push(
                            l(
                                "Dossier limité à 4000 entrées.",
                                "Folder limited to 4000 entries.",
                            )
                            .into(),
                        );
                        break 'walk;
                    }
                    let name = e.file_name().to_string_lossy().to_string();
                    let Ok(kind) = e.file_type() else { continue };
                    if name.starts_with('.') || kind.is_symlink() {
                        continue;
                    }
                    if kind.is_dir() {
                        if !name.ends_with(".app") && !name.ends_with(".bundle") {
                            stack.push(e.path())
                        }
                    } else if kind.is_file() {
                        paths.push(e.path())
                    }
                }
            }
        } else {
            paths.push(url.clone())
        }
        let mut total: usize = existing.iter().chain(&imported).map(|d| d.text.len()).sum();
        paths.sort();
        for file in paths {
            if existing.len() + imported.len() >= documents::MAXIMUM_DOCUMENTS {
                failures.push(
                    l(
                        "Limite de 128 documents atteinte.",
                        "128 document limit reached.",
                    )
                    .into(),
                );
                break;
            }
            let batch = crate::attachment::load(std::slice::from_ref(&file), &[], false, &cancel);
            if let Some(a) = batch.attachments.into_iter().next() {
                let path = file.to_string_lossy().to_string();
                if existing.iter().any(|d| {
                    same(&d.project, project) && d.original_path == path && d.text == a.text
                }) || imported.iter().any(|d| d.original_path == path)
                {
                    continue;
                }
                if a.text.len() > documents::MAXIMUM_LIBRARY_BYTES - total {
                    failures.push(
                        l(
                            "Bibliothèque limitée à 16 Mio de texte.",
                            "Library limited to 16 MiB of text.",
                        )
                        .into(),
                    );
                    break;
                }
                total += a.text.len();
                imported.push(Document {
                    id: crate::store::uuid(),
                    project: project.into(),
                    file_name: a.file_name,
                    original_path: path,
                    text: a.text,
                });
            } else {
                failures.extend(batch.errors)
            }
        }
    }
    failures.truncate(10);
    (imported, failures)
}

#[cfg(test)]
#[path = "projects_tests.rs"]
mod tests;
