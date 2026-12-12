//! Agent Studio (`AgentStudioModel`, the state half of `AgentStudioView`): a task's files, its
//! versions, the diff to review and apply, its permissions. Every store call runs off the main
//! thread, as the app's `Task.detached` calls do, and comes back as a [`Message`].

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::State;
use crate::agent_store::{
    self as store, Checkpoint, Permissions, ProjectState, R, Store, TurnResult,
};
use crate::editor::{EditorSpec, PreviewSpec};
use crate::engine::Event;
use crate::i18n::{l, ls};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Preview,
    Code,
    Diff,
    History,
}

impl Tab {
    pub const ALL: [Tab; 4] = [Tab::Preview, Tab::Code, Tab::Diff, Tab::History];
    pub fn title(self) -> &'static str {
        match self {
            Tab::Preview => l("Aperçu", "Preview"),
            Tab::Code => "Code",
            Tab::Diff => "Diff",
            Tab::History => l("Historique", "History"),
        }
    }
    pub fn raw(self) -> &'static str {
        match self {
            Tab::Preview => "preview",
            Tab::Code => "code",
            Tab::Diff => "diff",
            Tab::History => "history",
        }
    }
}

/// What a navigation waits for when the file has unsaved edits (`navigate`).
#[derive(Clone, Debug, PartialEq)]
pub enum Nav {
    Close,
    ChooseFolder,
    Select(String),
    Revision(String),
    RevisionThenCode(String),
    Compare(String),
    AllChanges(bool),
    Review,
    Restore,
    Reload,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Confirm {
    Edits,
    Restore,
    Apply,
}

/// One opening of the studio (`StudioDocument`).
#[derive(Clone, Debug, PartialEq)]
pub struct Document {
    pub workspace: PathBuf,
    pub file: Option<PathBuf>,
    pub show_permissions: bool,
    pub turn: Option<TurnResult>,
}

/// A selection read off the main thread (`loadSelection`'s detached part).
#[derive(Clone, Debug, PartialEq)]
pub struct Loaded {
    pub paths: Vec<String>,
    pub path: String,
    pub data: Vec<u8>,
    pub exists: bool,
    pub diff: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Then {
    Open {
        turn: Option<TurnResult>,
        file: bool,
    },
    Reload,
    Mutation {
        save: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    Snapshot {
        doc: u64,
        result: Box<R<(ProjectState, Vec<Checkpoint>)>>,
        then: Then,
    },
    Selection {
        doc: u64,
        ticket: u64,
        result: R<Loaded>,
    },
    Mutated {
        doc: u64,
        result: R<()>,
        save: bool,
    },
    Permissions {
        doc: u64,
        result: R<()>,
        value: Permissions,
    },
    Exported {
        doc: u64,
        result: R<()>,
    },
    Materialized {
        doc: u64,
        key: String,
        result: R<PathBuf>,
    },
    /// The editor's text (`$model.code`), or ⌘S typed in it.
    Edited {
        doc: u64,
        text: String,
    },
    SaveKey {
        doc: u64,
    },
    /// The page is shown, or why it could not be.
    PreviewShown {
        doc: u64,
        key: String,
        error: Option<String>,
    },
}

pub struct Studio {
    pub doc: u64,
    pub document: Document,
    pub store: Option<Store>,
    pub state: ProjectState,
    pub versions: Vec<Checkpoint>,
    pub paths: Vec<String>,
    pub selected: String,
    pub revision: String,
    pub compare: String,
    pub saved_code: String,
    pub code: String,
    pub binary: bool,
    pub file_exists: bool,
    pub diff: String,
    pub tab: Tab,
    pub all_changes: bool,
    pub busy: bool,
    pub loading: bool,
    pub error: Option<String>,
    ticket: u64,
    /// A busy action ends with the selection it loads (the app awaits `loadSelection`).
    busy_ticket: Option<u64>,
    /// A save from « Enregistrer et continuer »: its navigation runs once the save is through.
    saving: bool,
    opening: bool,
    after_save: Option<Nav>,
    /// The history row's `if await selectRevision { tab = .code }`.
    code_after: Option<u64>,
    // View state (`@State` of `AgentStudioView`).
    pub permissions_open: bool,
    pub collapsed: BTreeSet<String>,
    pub confirm: Option<Confirm>,
    pub pending: Option<Nav>,
    pub hosts_draft: rune::TextEdit,
    pub hosts_editing: bool,
    /// The preview's `.task(id:)` and the copy it shows (`previewRoot`).
    pub preview_key: Option<String>,
    pub preview_root: Option<PathBuf>,
    /// `InlineHTMLPreview`'s state: the page shown, or its error.
    pub preview_shown: Option<String>,
    pub preview_error: Option<String>,
    pub native: crate::editor::Native,
}

impl Studio {
    pub fn new(doc: u64, document: Document) -> Studio {
        Studio {
            doc,
            document,
            store: None,
            state: ProjectState::default(),
            versions: Vec::new(),
            paths: Vec::new(),
            selected: String::new(),
            revision: String::new(),
            compare: String::new(),
            saved_code: String::new(),
            code: String::new(),
            binary: false,
            file_exists: false,
            diff: String::new(),
            tab: Tab::Code,
            all_changes: false,
            busy: false,
            loading: false,
            error: None,
            ticket: 0,
            busy_ticket: None,
            saving: false,
            opening: true,
            after_save: None,
            code_after: None,
            permissions_open: false,
            collapsed: BTreeSet::new(),
            confirm: None,
            pending: None,
            hosts_draft: rune::TextEdit::new(""),
            hosts_editing: false,
            preview_key: None,
            preview_root: None,
            preview_shown: None,
            preview_error: None,
            native: Default::default(),
        }
    }

    pub fn is_html(&self) -> bool {
        html(&self.selected)
    }
    pub fn is_current(&self) -> bool {
        !self.revision.is_empty() && Some(&self.revision) == self.versions.first().map(|v| &v.id)
    }
    pub fn editable(&self) -> bool {
        self.is_current() && self.file_exists && !self.binary && !self.loading
    }
    pub fn dirty(&self) -> bool {
        self.editable() && self.code != self.saved_code
    }
    pub fn can_apply(&self) -> bool {
        self.tab == Tab::Diff
            && self.all_changes
            && self.is_current()
            && Some(&self.compare) == self.state.baseline.as_ref()
            && !self.diff.is_empty()
            && !self.dirty()
    }
    pub fn direct(&self) -> bool {
        self.store.as_ref().is_some_and(|s| s.direct)
    }
    pub fn title(&self) -> String {
        if let Some(s) = &self.store
            && s.direct
        {
            return last_component(&s.workspace.to_string_lossy());
        }
        self.state
            .source
            .as_deref()
            .map(last_component)
            .unwrap_or_else(|| l("Dossier de la tâche", "Task workspace").into())
    }
    /// The tabs offered: Aperçu only for a readable HTML file.
    pub fn tabs(&self) -> Vec<Tab> {
        Tab::ALL
            .into_iter()
            .filter(|t| *t != Tab::Preview || self.is_html() && self.file_exists && !self.binary)
            .collect()
    }
    /// `subtitle`.
    pub fn subtitle(&self) -> String {
        let n = self.paths.len();
        let files = if n == 1 {
            l("1 fichier", "1 file").to_string()
        } else {
            ls(format!("{n} fichiers"), format!("{n} files"))
        };
        format!("Agent Studio · {files} · {}", self.state_words())
    }
    pub fn state_words(&self) -> &'static str {
        if self.dirty() {
            l("Modifications non enregistrées", "Unsaved changes")
        } else if self.is_current() {
            l("Copie de travail", "Working copy")
        } else {
            l(
                "Version historique · lecture seule",
                "Historical version · read only",
            )
        }
    }
    /// The status bar's line count: `components(separatedBy: "\n").count`.
    pub fn lines(&self) -> usize {
        self.code.split('\n').count()
    }
    pub fn version_title(&self, id: &str) -> Option<&str> {
        self.versions
            .iter()
            .find(|v| v.id == id)
            .map(|v| v.title.as_str())
    }
}

pub fn html(path: &str) -> bool {
    let ext = Path::new(path)
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    ext == "html" || ext == "htm"
}

/// `URL(fileURLWithPath:).lastPathComponent`.
fn last_component(path: &str) -> String {
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() {
        return if path.is_empty() {
            String::new()
        } else {
            "/".into()
        };
    }
    trimmed.rsplit('/').next().unwrap_or(trimmed).to_string()
}

/// The language the editor colours a file by (`pathExtension`).
pub fn extension(path: &str) -> String {
    Path::new(path)
        .extension()
        .map(|e| e.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// `StudioFileNode`: the paths as a tree, folders before nothing in particular, names in Swift's order.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub id: String,
    pub name: String,
    pub children: Option<Vec<Node>>,
}

pub fn tree(paths: &[String], prefix: &str) -> Vec<Node> {
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    for p in paths {
        let rest = p.get(prefix.len()..).unwrap_or("");
        let name = rest
            .split('/')
            .find(|s| !s.is_empty())
            .unwrap_or("")
            .to_string();
        match groups.iter_mut().find(|(n, _)| *n == name) {
            Some((_, v)) => v.push(p.clone()),
            None => groups.push((name, vec![p.clone()])),
        }
    }
    groups.sort_by(|a, b| store::swift_order(&a.0, &b.0));
    groups
        .into_iter()
        .map(|(name, members)| {
            let path = format!("{prefix}{name}");
            let children = if members.contains(&path) {
                None
            } else {
                Some(tree(&members, &format!("{path}/")))
            };
            Node {
                id: path,
                name,
                children,
            }
        })
        .collect()
}

/// `StudioFileNode.rows`: depth first, skipping what a closed folder holds.
pub fn rows<'a>(
    nodes: &'a [Node],
    collapsed: &BTreeSet<String>,
    depth: usize,
    out: &mut Vec<(&'a Node, usize)>,
) {
    for n in nodes {
        out.push((n, depth));
        if let Some(c) = &n.children
            && !collapsed.contains(&n.id)
        {
            rows(c, collapsed, depth + 1, out)
        }
    }
}

/// `StudioFileNode.icon`.
pub fn file_icon(path: &str) -> char {
    match extension(path).to_lowercase().as_str() {
        "html" | "htm" => crate::agent_studio_view::icon::GLOBE,
        "js" | "ts" | "py" | "swift" | "rs" | "css" | "json" => {
            crate::agent_studio_view::icon::CODE
        }
        _ => crate::agent_studio_view::icon::DOC,
    }
}

/// `AgentNetwork.parseHosts`: entries between commas and white space, lowercased, one trailing
/// dot dropped, kept when made of letters, marks, digits, `.`, `-` and `*` (at most 253
/// characters), each once, in order.
pub fn parse_hosts(text: &str) -> Vec<String> {
    use unicode_segmentation::UnicodeSegmentation;
    static ALLOWED: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"^[\p{L}\p{M}\p{N}.*-]+$").unwrap());
    let mut out: Vec<String> = Vec::new();
    for part in text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|p| !p.is_empty())
    {
        let mut entry = part.to_lowercase();
        if entry.ends_with('.') {
            entry.pop();
        }
        if entry.is_empty()
            || entry.graphemes(true).count() > 253
            || !ALLOWED.is_match(&entry)
            || out.contains(&entry)
        {
            continue;
        }
        out.push(entry);
    }
    out
}

// ---------------------------------------------------------------------------------------
// Actions and messages

fn spawn<T: Send + 'static>(
    s: &State,
    work: impl FnOnce() -> T + Send + 'static,
    message: impl FnOnce(T) -> Message + Send + 'static,
) {
    let inbox = s.inbox.clone();
    let run = move || {
        let out = work();
        if let Some(inbox) = inbox {
            inbox.push(Event::Studio(message(out)))
        }
    };
    std::thread::spawn(run);
}

static NEXT_DOC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl State {
    /// The store of the open task's folder (`agentStore`): its own copy with history beside
    /// it, or a user's folder with history in the app's data.
    pub fn agent_store(&self) -> Option<Store> {
        let c = self.conversation()?;
        let workspace = self.task_workspace()?;
        let metadata = c
            .agent_folder
            .as_ref()
            .and_then(|_| self.agent_task_directory(&c.id))
            .map(|d| d.join("studio"));
        Some(Store::new(&workspace, metadata.as_deref()))
    }

    /// `agentStore(for:)`: the selected task's store when it is that folder, else a task's own copy.
    pub(crate) fn agent_store_for(&self, workspace: &Path) -> Store {
        match self.agent_store() {
            Some(s) if s.workspace == store::standardize(workspace) => s,
            _ => Store::new(workspace, None),
        }
    }

    /// `studioDocument = StudioDocument(…)`, then `.task { model.open(…) }`.
    pub fn open_studio(
        &mut self,
        file: Option<PathBuf>,
        show_permissions: bool,
        turn: Option<TurnResult>,
    ) {
        if self.generating() || self.studio.as_ref().is_some_and(|s| s.busy) {
            return;
        }
        let Some(workspace) = self.task_workspace() else {
            return;
        };
        let doc = NEXT_DOC.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.close_studio();
        let value = self.agent_store_for(&workspace);
        let mut st = Studio::new(
            doc,
            Document {
                workspace: workspace.clone(),
                file: file.clone(),
                show_permissions,
                turn: turn.clone(),
            },
        );
        st.busy = true;
        st.tab = if file.as_deref().is_some_and(|f| html(&f.to_string_lossy())) {
            Tab::Preview
        } else {
            Tab::Code
        };
        if let Some(f) = &file {
            let full = store::standardize(f).to_string_lossy().into_owned();
            st.selected = full
                .get(value.workspace.to_string_lossy().len() + 1..)
                .unwrap_or("")
                .to_string();
        }
        st.store = Some(value.clone());
        self.studio = Some(st);
        let given = file.is_some();
        match turn {
            // Read the pinned pair even when it is older than the latest hundred history entries.
            Some(t) => spawn(
                self,
                move || value.state().and_then(|s| Ok((s, value.versions()?))),
                move |result| Message::Snapshot {
                    doc,
                    result: Box::new(result),
                    then: Then::Open {
                        turn: Some(t),
                        file: given,
                    },
                },
            ),
            None => self.refresh_snapshot(Then::Open {
                turn: None,
                file: given,
            }),
        }
    }

    pub fn close_studio(&mut self) {
        if let Some(st) = &mut self.studio {
            st.native.close()
        }
        self.studio = None;
    }

    fn refresh_snapshot(&mut self, then: Then) {
        let Some(st) = &self.studio else { return };
        let Some(value) = st.store.clone() else {
            return;
        };
        let doc = st.doc;
        spawn(
            self,
            move || {
                value.ensure_state()?;
                value.checkpoint("Workspace snapshot", false)?;
                Ok((value.state()?, value.versions()?))
            },
            move |result| Message::Snapshot {
                doc,
                result: Box::new(result),
                then,
            },
        );
    }

    /// `loadSelection`; `busy` ends with it when it is part of a busy action.
    fn load_selection(&mut self, ends_busy: bool) {
        let Some(st) = &mut self.studio else { return };
        let Some(value) = st.store.clone() else {
            return;
        };
        if st.revision.is_empty() {
            if ends_busy {
                self.end_busy()
            }
            return;
        }
        st.ticket += 1;
        let ticket = st.ticket;
        st.loading = true;
        st.file_exists = false;
        st.saved_code.clear();
        st.code.clear();
        st.diff.clear();
        st.error = None;
        st.busy_ticket = ends_busy.then_some(ticket);
        let (revision, compare, requested, all, doc) = (
            st.revision.clone(),
            st.compare.clone(),
            st.selected.clone(),
            st.all_changes,
            st.doc,
        );
        spawn(
            self,
            move || -> R<Loaded> {
                let current = value.paths(&revision)?;
                let before = value.paths(&compare)?;
                let mut paths: Vec<String> = current
                    .iter()
                    .chain(before.iter())
                    .cloned()
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                paths.sort_by(|a, b| store::swift_order(a, b));
                let path = if paths.contains(&requested) {
                    requested
                } else {
                    current
                        .first()
                        .or(paths.first())
                        .cloned()
                        .unwrap_or_default()
                };
                let exists = current.contains(&path);
                let data = if exists {
                    value.contents(&path, &revision)?
                } else {
                    Vec::new()
                };
                let diff = value.diff(
                    &compare,
                    &revision,
                    if all || path.is_empty() {
                        None
                    } else {
                        Some(&path)
                    },
                )?;
                Ok(Loaded {
                    paths,
                    path,
                    data,
                    exists,
                    diff,
                })
            },
            move |result| Message::Selection {
                doc,
                ticket,
                result,
            },
        );
    }

    fn end_busy(&mut self) {
        let Some(st) = &mut self.studio else { return };
        st.busy = false;
        st.busy_ticket = None;
        // `.task { await model.open(…); if showPermissions, model.error == nil { permissions = true } }`
        if std::mem::take(&mut st.opening) && st.document.show_permissions && st.error.is_none() {
            st.permissions_open = true;
            st.hosts_draft = rune::TextEdit::new(st.state.permissions.internet_hosts.join(", "));
        }
        if std::mem::take(&mut st.saving)
            && let Some(nav) = st.after_save.take()
        {
            self.studio_perform(nav)
        }
    }

    pub fn studio_receive(&mut self, m: Message) {
        let doc = match &m {
            Message::Snapshot { doc, .. }
            | Message::Selection { doc, .. }
            | Message::Mutated { doc, .. }
            | Message::Permissions { doc, .. }
            | Message::Exported { doc, .. }
            | Message::Materialized { doc, .. }
            | Message::Edited { doc, .. }
            | Message::SaveKey { doc }
            | Message::PreviewShown { doc, .. } => *doc,
        };
        // A closed or reopened studio drops what its predecessor asked for.
        if self.studio.as_ref().is_none_or(|s| s.doc != doc) {
            return;
        }
        match m {
            Message::Snapshot { result, then, .. } => self.snapshot_done(*result, then),
            Message::Selection { ticket, result, .. } => self.selection_done(ticket, result),
            Message::Mutated { result, save, .. } => match result {
                Ok(()) => self.refresh_snapshot(Then::Mutation { save }),
                Err(e) => self.fail_busy(e),
            },
            Message::Permissions { result, value, .. } => {
                let st = self.studio.as_mut().unwrap();
                st.busy = false;
                match result {
                    Ok(()) => st.state.permissions = value,
                    Err(e) => st.error = Some(e),
                }
            }
            Message::Exported { result, .. } => {
                let st = self.studio.as_mut().unwrap();
                st.busy = false;
                if let Err(e) = result {
                    st.error = Some(e)
                }
            }
            Message::Materialized { key, result, .. } => {
                let st = self.studio.as_mut().unwrap();
                if st.preview_key.as_deref() != Some(key.as_str()) {
                    return;
                }
                match result {
                    Ok(root) => st.preview_root = Some(root),
                    Err(e) => st.error = Some(e),
                }
            }
            Message::Edited { text, .. } => {
                let st = self.studio.as_mut().unwrap();
                if st.editable() && st.tab == Tab::Code {
                    st.code = text
                }
            }
            Message::SaveKey { .. } => {
                self.studio_save();
            }
            Message::PreviewShown { key, error, .. } => {
                let st = self.studio.as_mut().unwrap();
                if st.preview_shown.as_deref() == Some(key.as_str()) {
                    st.preview_error = error
                }
            }
        }
    }

    fn fail_busy(&mut self, e: String) {
        let st = self.studio.as_mut().unwrap();
        st.error = Some(e);
        st.busy = false;
        st.busy_ticket = None;
        st.saving = false;
        st.after_save = None;
        st.opening = false;
    }

    fn snapshot_done(&mut self, result: R<(ProjectState, Vec<Checkpoint>)>, then: Then) {
        let (state, versions) = match result {
            Ok(v) => v,
            Err(e) => return self.fail_busy(e),
        };
        let saving = matches!(then, Then::Mutation { save: true });
        let st = self.studio.as_mut().unwrap();
        st.state = state;
        st.versions = versions;
        match then {
            Then::Open {
                turn: Some(t),
                file,
            } => {
                st.revision = t.after.clone();
                st.compare = t.before.clone();
                if !file {
                    st.tab = Tab::Diff;
                    st.all_changes = true;
                    st.selected = t.files.first().map(|f| f.path.clone()).unwrap_or_default();
                }
            }
            Then::Open { turn: None, .. } | Then::Reload | Then::Mutation { .. } => {
                st.revision = st
                    .versions
                    .first()
                    .map(|v| v.id.clone())
                    .unwrap_or_default();
                st.compare = st
                    .state
                    .baseline
                    .clone()
                    .or_else(|| st.versions.get(1).map(|v| v.id.clone()))
                    .unwrap_or_else(|| st.revision.clone());
            }
        }
        st.saving = saving;
        self.load_selection(true);
    }

    fn selection_done(&mut self, ticket: u64, result: R<Loaded>) {
        let st = self.studio.as_mut().unwrap();
        if st.ticket == ticket {
            st.loading = false;
            match result {
                Ok(r) => {
                    st.paths = r.paths;
                    st.selected = r.path;
                    st.file_exists = r.exists;
                    st.diff = r.diff;
                    let text = store::editor_text(&r.data);
                    st.binary = text.is_none();
                    st.saved_code = text.unwrap_or_default();
                    st.code = st.saved_code.clone();
                    if st.tab == Tab::Preview && !st.is_html() {
                        st.tab = Tab::Code
                    }
                }
                Err(e) => st.error = Some(e),
            }
        }
        if st.code_after == Some(ticket) {
            st.code_after = None;
            st.tab = Tab::Code;
        }
        if st.busy_ticket == Some(ticket) {
            self.end_busy()
        }
    }

    fn studio_mut(&mut self) -> Option<&mut Studio> {
        self.studio.as_mut()
    }

    /// `reload`.
    pub fn studio_reload(&mut self) {
        let Some(st) = self.studio_mut() else { return };
        if st.store.is_none() || st.busy || st.dirty() {
            return;
        }
        st.busy = true;
        st.error = None;
        self.refresh_snapshot(Then::Reload);
    }

    pub fn studio_select(&mut self, path: &str) -> bool {
        let Some(st) = self.studio_mut() else {
            return false;
        };
        if st.dirty() || st.busy || !st.paths.iter().any(|p| p == path) {
            return false;
        }
        st.selected = path.to_string();
        st.all_changes = false;
        self.load_selection(false);
        true
    }

    pub fn studio_select_revision(&mut self, value: &str) -> bool {
        let Some(st) = self.studio_mut() else {
            return false;
        };
        if st.dirty() || st.busy || !st.versions.iter().any(|v| v.id == value) {
            return false;
        }
        st.revision = value.to_string();
        self.load_selection(false);
        true
    }

    pub fn studio_compare_with(&mut self, value: &str) {
        let Some(st) = self.studio_mut() else { return };
        if st.dirty() || st.busy || !st.versions.iter().any(|v| v.id == value) {
            return;
        }
        st.compare = value.to_string();
        self.load_selection(false);
    }

    pub fn studio_review(&mut self) {
        let Some(st) = self.studio_mut() else { return };
        if st.dirty() || st.busy {
            return;
        }
        let (Some(baseline), Some(latest)) = (
            st.state.baseline.clone(),
            st.versions.first().map(|v| v.id.clone()),
        ) else {
            return;
        };
        st.revision = latest;
        st.compare = baseline;
        st.all_changes = true;
        st.tab = Tab::Diff;
        self.load_selection(false);
    }

    pub fn studio_show_all_changes(&mut self, value: bool) {
        let Some(st) = self.studio_mut() else { return };
        if st.dirty() || st.busy {
            return;
        }
        st.all_changes = value;
        self.load_selection(false);
    }

    pub fn studio_discard_edits(&mut self) {
        if let Some(st) = self.studio_mut() {
            st.code = st.saved_code.clone()
        }
    }

    /// `mutate`: the action, then a fresh snapshot and selection, all while busy.
    fn studio_mutate(
        &mut self,
        save: bool,
        action: impl FnOnce(&Store) -> R<()> + Send + 'static,
    ) -> bool {
        let Some(st) = self.studio_mut() else {
            return false;
        };
        let Some(value) = st.store.clone() else {
            return false;
        };
        if st.busy {
            return false;
        }
        st.busy = true;
        st.error = None;
        let doc = st.doc;
        spawn(
            self,
            move || action(&value),
            move |result| Message::Mutated { doc, result, save },
        );
        true
    }

    /// `save`; true when it started.
    pub fn studio_save(&mut self) -> bool {
        let Some(st) = self.studio_mut() else {
            return false;
        };
        if st.store.is_none() || st.busy || !st.dirty() {
            return false;
        }
        let (path, text, revision) = (st.selected.clone(), st.code.clone(), st.revision.clone());
        self.studio_mutate(true, move |s| s.save_file(&path, &text, &revision))
    }

    pub fn studio_checkpoint(&mut self) {
        let Some(st) = self.studio_mut() else { return };
        if st.store.is_none() || st.dirty() {
            return;
        }
        self.studio_mutate(false, |s| s.checkpoint("Manual checkpoint", true).map(drop));
    }

    pub fn studio_restore(&mut self) {
        let Some(st) = self.studio_mut() else { return };
        if st.store.is_none() || st.dirty() || st.is_current() {
            return;
        }
        let value = st.revision.clone();
        self.studio_mutate(false, move |s| s.restore(&value));
    }

    pub fn studio_apply(&mut self) {
        let Some(st) = self.studio_mut() else { return };
        if st.store.is_none() || !st.can_apply() {
            return;
        }
        let value = st.revision.clone();
        self.studio_mutate(false, move |s| s.apply(&value));
    }

    pub fn studio_set_permissions(&mut self, value: Permissions) {
        let Some(st) = self.studio_mut() else { return };
        let Some(s) = st.store.clone() else { return };
        if st.busy {
            return;
        }
        st.busy = true;
        st.error = None;
        let doc = st.doc;
        let v = value.clone();
        spawn(
            self,
            move || s.set_permissions(v),
            move |result| Message::Permissions { doc, result, value },
        );
    }

    /// `permission(_:key:)`'s binding and the stepper's.
    pub fn studio_permissions(&mut self, change: impl FnOnce(&mut Permissions)) {
        let Some(st) = self.studio.as_ref() else {
            return;
        };
        let mut value = st.state.permissions.clone();
        change(&mut value);
        self.studio_set_permissions(value);
    }

    /// `commitHosts`.
    pub fn studio_commit_hosts(&mut self) {
        let Some(st) = self.studio_mut() else { return };
        st.hosts_editing = false;
        let hosts = parse_hosts(&st.hosts_draft.text);
        if hosts == st.state.permissions.internet_hosts {
            return;
        }
        st.hosts_draft = rune::TextEdit::new(hosts.join(", "));
        self.studio_permissions(move |p| p.internet_hosts = hosts);
    }

    pub fn studio_export_zip(&mut self, destination: PathBuf) {
        let Some(st) = self.studio_mut() else { return };
        let Some(s) = st.store.clone() else { return };
        if st.busy || st.dirty() || st.revision.is_empty() {
            return;
        }
        st.busy = true;
        st.error = None;
        let (doc, revision) = (st.doc, st.revision.clone());
        spawn(
            self,
            move || s.export_zip(&destination, &revision),
            move |result| Message::Exported { doc, result },
        );
    }

    /// `navigate`: unsaved edits ask first.
    pub fn studio_navigate(&mut self, nav: Nav) {
        let Some(st) = self.studio_mut() else { return };
        if st.dirty() {
            st.pending = Some(nav);
            st.confirm = Some(Confirm::Edits);
        } else {
            self.studio_perform(nav)
        }
    }

    pub fn studio_perform(&mut self, nav: Nav) {
        match nav {
            Nav::Close => self.close_studio(),
            Nav::ChooseFolder => {
                self.close_studio();
                self.choose_agent_folder();
            }
            Nav::Select(p) => {
                self.studio_select(&p);
            }
            Nav::Revision(v) => {
                self.studio_select_revision(&v);
            }
            Nav::RevisionThenCode(v) => {
                if self.studio_select_revision(&v)
                    && let Some(st) = self.studio_mut()
                {
                    // `loadSelection` returned without a request when there is no revision.
                    if st.loading {
                        st.code_after = Some(st.ticket)
                    } else {
                        st.tab = Tab::Code
                    }
                }
            }
            Nav::Compare(v) => self.studio_compare_with(&v),
            Nav::AllChanges(b) => self.studio_show_all_changes(b),
            Nav::Review => {
                let Some(st) = self.studio_mut() else { return };
                if st.can_apply() {
                    st.confirm = Some(Confirm::Apply)
                } else {
                    self.studio_review()
                }
            }
            Nav::Restore => {
                if let Some(st) = self.studio_mut() {
                    st.confirm = Some(Confirm::Restore)
                }
            }
            Nav::Reload => self.studio_reload(),
        }
    }

    /// The confirmation dialogs' buttons: 0 is the first (default) one; `None` cancels.
    pub fn studio_confirm(&mut self, choice: Option<usize>) {
        let Some(st) = self.studio_mut() else { return };
        let Some(which) = st.confirm.take() else {
            return;
        };
        match (which, choice) {
            (Confirm::Edits, Some(0)) => {
                let nav = st.pending.take();
                if self.studio_save()
                    && let Some(st) = self.studio_mut()
                {
                    st.after_save = nav
                }
            }
            (Confirm::Edits, Some(_)) => {
                let nav = st.pending.take();
                self.studio_discard_edits();
                if let Some(nav) = nav {
                    self.studio_perform(nav)
                }
            }
            (Confirm::Edits, None) => st.pending = None,
            (Confirm::Restore, Some(1))
                if st.file_exists && !st.selected.is_empty() && !st.is_current() && !st.dirty() =>
            {
                let (revision, path) = (st.revision.clone(), st.selected.clone());
                self.studio_mutate(false, move |s| s.restore_file(&revision, &path));
            }
            (Confirm::Restore, Some(0)) => self.studio_restore(),
            (Confirm::Apply, Some(_)) => self.studio_apply(),
            _ => {}
        }
    }

    pub fn studio_tab(&mut self, tab: Tab) {
        if let Some(st) = self.studio_mut() {
            st.tab = tab
        }
    }

    /// The preview's `.task(id: "\(selected)/\(revision)/\(loading)")`: alive only while the
    /// tab shows, it materializes the revision for the page to read its files from.
    pub fn studio_follow_preview(&mut self) {
        let Some(st) = self.studio.as_mut() else {
            return;
        };
        if st.tab != Tab::Preview || st.selected.is_empty() {
            st.preview_key = None;
            st.preview_root = None;
            return;
        }
        let key = format!("{}/{}/{}", st.selected, st.revision, st.loading);
        if st.preview_key.as_deref() == Some(key.as_str()) {
            return;
        }
        st.preview_key = Some(key.clone());
        st.preview_root = None;
        if !st.is_html() || !st.file_exists || st.binary || st.loading {
            return;
        }
        let Some(value) = st.store.clone() else {
            return;
        };
        let (doc, revision) = (st.doc, st.revision.clone());
        spawn(
            self,
            move || value.materialize(&revision),
            move |result| Message::Materialized { doc, key, result },
        );
    }

    /// The studio's Escape (`onExitCommand`): a dialog or the popover first.
    pub fn studio_escape(&mut self) -> bool {
        let Some(st) = self.studio_mut() else {
            return false;
        };
        if st.confirm.is_some() {
            self.studio_confirm(None);
            return true;
        }
        if st.permissions_open {
            st.permissions_open = false;
            if st.hosts_editing {
                self.studio_commit_hosts()
            }
            return true;
        }
        self.studio_navigate(Nav::Close);
        true
    }

    /// `studio.agentStudioBusy || model.busy` and generation: the studio's actions wait.
    pub fn studio_mutating(&self) -> bool {
        self.generating() || self.studio.as_ref().is_some_and(|s| s.busy)
    }

    pub fn choose_agent_folder(&mut self) {
        if let Some(f) = crate::macos::choose_folder(l("Choisir", "Choose")) {
            self.work_in_folder(Some(f))
        }
    }
}

// ---------------------------------------------------------------------------------------
// The native editor and page

/// What the editor shows, if it shows (`AgentStudioView.document`'s branches).
pub fn editor_spec(st: &Studio, mutating: bool) -> Option<EditorSpec> {
    if st.tab == Tab::History || st.selected.is_empty() || st.tab == Tab::Preview {
        return None;
    }
    if st.tab == Tab::Diff {
        if st.diff.is_empty() {
            return None;
        }
        return Some(EditorSpec {
            text: st.diff.clone(),
            language: "diff".into(),
            editable: false,
            diff: true,
            document: format!(
                "diff/{}/{}/{}/{}",
                st.selected, st.revision, st.compare, st.all_changes
            ),
        });
    }
    if st.binary || (!st.file_exists && !st.loading) {
        return None;
    }
    Some(EditorSpec {
        text: st.code.clone(),
        language: extension(&st.selected),
        editable: st.editable() && !mutating,
        diff: false,
        document: format!("{}/{}", st.selected, st.revision),
    })
}

/// The page shown in Aperçu: the saved file, from the materialized revision.
pub fn preview_spec(st: &Studio) -> Option<PreviewSpec> {
    if st.tab != Tab::Preview || st.selected.is_empty() {
        return None;
    }
    let root = st.preview_root.as_ref()?;
    Some(PreviewSpec {
        source: st.saved_code.clone(),
        workspace: root.to_string_lossy().into_owned(),
        file: root.join(&st.selected).to_string_lossy().into_owned(),
    })
}

/// ink, canvas, sidebar and quiet as sRGB components with alpha.
fn theme_colors(p: &crate::view::Palette) -> [f64; 16] {
    let mut out = [0.0; 16];
    for (i, c) in [p.ink, p.canvas, p.sidebar, p.quiet()]
        .into_iter()
        .enumerate()
    {
        let e = rune::color::extended_srgb_encode;
        out[i * 4..i * 4 + 4].copy_from_slice(&[
            e(c.r) as f64,
            e(c.g) as f64,
            e(c.b) as f64,
            c.a as f64,
        ]);
    }
    out
}

impl State {
    /// SwiftUI's `updateNSView` for the editor and the page, once the frame's events are in.
    pub fn studio_sync_native(&mut self) {
        let mutating = self.studio_mutating();
        let inbox = self.inbox.clone();
        let p = crate::view::palette(
            crate::view::DARK.load(std::sync::atomic::Ordering::Relaxed),
            self.look(),
        );
        let Some(st) = self.studio.as_mut() else {
            return;
        };
        let doc = st.doc;
        let spec = editor_spec(st, mutating);
        if spec.is_some() {
            crate::editor::register_mono()
        }
        st.native.editor(
            spec.as_ref(),
            inbox.as_ref(),
            doc,
            &theme_colors(&p),
            p.dark,
        );
        let page = preview_spec(st);
        let key = page.as_ref().map(crate::editor::preview_key);
        if key != st.preview_shown {
            st.preview_shown = key;
            st.preview_error = None;
        }
        st.native.preview(page.as_ref(), inbox.as_ref(), doc);
    }
}

#[cfg(test)]
#[path = "agent_studio_tests.rs"]
mod tests;

// ---------------------------------------------------------------------------------------
// Demo scenes: a studio with fixed contents, no store and no inbox, so nothing runs.

pub fn demo(s: &mut State, tab: Tab) {
    let workspace = PathBuf::from("/Users/demo/Projects/landing-page");
    let mut st = Studio::new(
        0,
        Document {
            workspace,
            file: None,
            show_permissions: false,
            turn: None,
        },
    );
    st.opening = false;
    st.paths = [
        "README.md",
        "index.html",
        "package.json",
        "src/app.js",
        "src/styles/main.css",
        "src/utils/format.js",
        "tests/app.test.js",
    ]
    .iter()
    .map(|p| p.to_string())
    .collect();
    let id = |c: char| c.to_string().repeat(40);
    st.versions = vec![
        Checkpoint {
            id: id('c'),
            date: 1_796_900_400.0,
            title: "Agent turn".into(),
        },
        Checkpoint {
            id: id('b'),
            date: 1_796_896_200.0,
            title: "Manual checkpoint".into(),
        },
        Checkpoint {
            id: id('a'),
            date: 1_796_892_000.0,
            title: "Workspace snapshot".into(),
        },
    ];
    st.revision = id('c');
    st.compare = id('b');
    st.selected = "src/app.js".into();
    st.file_exists = true;
    st.saved_code = "import { format } from './utils/format.js';\n\nexport function render(items) {\n  return items.map(format).join('\\n');\n}\n".into();
    st.code = st.saved_code.replace("join('\\n')", "join(', ')");
    st.diff = "--- a/src/app.js\n+++ b/src/app.js\n@@ -3,3 +3,3 @@\n export function render(items) {\n-  return items.map(String).join('\\n');\n+  return items.map(format).join('\\n');\n }\n".into();
    st.tab = tab;
    st.collapsed.insert("tests".into());
    s.studio = Some(st);
}
