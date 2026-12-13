//! Interactive, local workspace recovery. The rolling backup is separate from the
//! first-run snapshot and the undo point. Never repair on startup without consent.
use crate::{
    State,
    i18n::{l, ls},
    settings::button,
    store,
    view::{Palette, style},
};
use rune::{El, col, row, text};
use std::{
    fs,
    path::{Path, PathBuf},
};

const INITIAL: &str = "initial-v3";
const UNDO: &str = "before-restore";
const ROLLING: &str = "backup";

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(".");
    name.push(suffix);
    path.with_file_name(name)
}

fn read(path: &Path) -> Result<Option<Vec<u8>>, String> {
    match fs::symlink_metadata(path) {
        Ok(m) if !m.is_file() => Err(l(
            "Fichier d’historique non standard.",
            "Expected a regular history file.",
        )
        .into()),
        Ok(_) => fs::read(path).map(Some).map_err(|e| e.to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

fn hash(data: &[u8]) -> String {
    crate::macos::sha256_hex(data)
}

// The first snapshot is a separate file. A subsequent in-place edit must not change it.
pub fn preserve_initial(path: &Path, data: &[u8]) -> Result<(), String> {
    let dest = sibling(path, INITIAL);
    if dest.try_exists().map_err(|e| e.to_string())? {
        return Ok(());
    }
    let stage = sibling(path, &format!("stage-{}", store::uuid()));
    store::atomic_write(&stage, data).map_err(|e| e.to_string())?;
    let result = fs::hard_link(&stage, &dest);
    let _ = fs::remove_file(stage);
    match result {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

#[derive(Clone)]
struct CopyInfo {
    kind: &'static str,
    digest: String,
    date: String,
    conversations: usize,
    projects: usize,
    drafts: usize,
}

#[derive(Default)]
pub struct Dialog {
    copies: Vec<CopyInfo>,
    selected: Option<usize>,
    current: Option<String>,
    error: Option<String>,
    damaged: bool,
    locked: bool,
    external: Option<PathBuf>,
}

fn inspect(file: PathBuf, kind: &'static str) -> Option<CopyInfo> {
    let bytes = read(&file).ok()??;
    let ws = store::decode(&bytes).ok()?;
    let time = fs::metadata(&file)
        .ok()?
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    let date = store::iso8601(time.as_secs() as i64)
        .replace('T', " ")
        .replace('Z', " UTC");
    Some(CopyInfo {
        kind,
        digest: hash(&bytes),
        date,
        conversations: ws.conversations.len(),
        projects: ws
            .extra
            .get("projects")
            .and_then(|v| v.as_array())
            .map_or(0, Vec::len),
        drafts: store::drafts(&ws).ok()?.len()
            + usize::from(ws.extra.contains_key("trellisHomeDraft")),
    })
}

fn primary(path: &Path) -> Result<Option<Vec<u8>>, String> {
    let data = read(path)?;
    if let Some(raw) = data.as_deref()
        && let Ok(v) = serde_json::from_slice::<serde_json::Value>(raw)
        && v.get("version")
            .and_then(|v| v.as_u64())
            .is_some_and(|v| v > store::VERSION.into())
    {
        return Err(l(
            "Cet historique nécessite une version plus récente de Trellis.",
            "This history requires a newer version of Trellis.",
        )
        .into());
    }
    Ok(data)
}

impl Dialog {
    fn load(path: &Path) -> Self {
        let mut d = Self::default();
        match primary(path) {
            Err(e) => {
                d.error = Some(e);
                d.locked = true;
                return d;
            }
            Ok(data) => {
                d.current = data.as_deref().map(hash);
                d.damaged = data.as_deref().is_none_or(|b| store::decode(b).is_err());
            }
        }
        for kind in [ROLLING, INITIAL, UNDO] {
            if let Some(info) = inspect(sibling(path, kind), kind) {
                d.copies.push(info)
            }
        }
        d
    }
    fn choose_export(&mut self, file: PathBuf) {
        if self.locked {
            return;
        }
        self.selected = None;
        self.copies.retain(|c| c.kind != "export");
        self.external = None;
        if let Some(copy) = inspect(file.clone(), "export") {
            self.external = Some(file);
            self.selected = Some(self.copies.len());
            self.copies.push(copy);
            self.error = None;
        } else {
            self.error = Some(
                l(
                    "Ce fichier n’est pas une sauvegarde Trellis lisible.",
                    "This file is not a readable Trellis backup.",
                )
                .into(),
            );
        }
    }

    fn restore(&self, path: &Path) -> Result<(), String> {
        let changed = || {
            l(
                "Le fichier a changé. Fermez puis rouvrez la récupération.",
                "The file changed. Close and reopen recovery.",
            )
            .to_owned()
        };
        let copy = self
            .selected
            .and_then(|i| self.copies.get(i))
            .ok_or_else(changed)?;
        let source = if copy.kind == "export" {
            self.external.clone().ok_or_else(changed)?
        } else {
            sibling(path, copy.kind)
        };
        let bytes = read(&source)?.ok_or_else(changed)?;
        if hash(&bytes) != copy.digest {
            return Err(changed());
        }
        store::decode(&bytes)?;
        let previous = primary(path)?;
        if previous.as_deref().map(hash) != self.current {
            return Err(changed());
        }
        if let Some(old) = previous {
            if store::decode(&old).is_ok() {
                preserve_initial(path, &old)?;
                let undo = sibling(path, UNDO);
                // When undoing a restore, keep the requested source intact even on a failed write.
                let backup = if source == undo {
                    sibling(path, ROLLING)
                } else {
                    undo
                };
                store::atomic_write(&backup, &old).map_err(|e| e.to_string())?;
            } else {
                store::atomic_write(&sibling(path, &format!("damaged-{}", store::uuid())), &old)
                    .map_err(|e| e.to_string())?;
            }
        }
        store::atomic_write(path, &bytes).map_err(|e| e.to_string())
    }
}

pub fn startup(path: &Path, failed: bool) -> Option<Dialog> {
    if !failed
        && (path.exists()
            || ![INITIAL, ROLLING, UNDO]
                .iter()
                .any(|k| sibling(path, k).exists()))
    {
        return None;
    }
    let d = Dialog::load(path);
    (failed || !d.copies.is_empty()).then_some(d)
}

pub fn open(s: &mut State) {
    let Some(path) = s.path.clone() else { return };
    if busy(s) {
        return;
    }
    if (s.dirty_at.is_some() || s.save_incomplete) && !s.try_save_history() {
        return;
    }
    s.recovery = Some(Dialog::load(&path))
}

pub fn busy(s: &State) -> bool {
    s.generating()
        || s.server_holds_model()
        || s.importing_files()
        || s.updates.busy()
        || s.projects_page.importing.is_some()
        || s.image.running
        || s.lab.compare.running
        || s.quant.converting
        || s.studio.as_ref().is_some_and(|st| st.dirty() || st.busy)
}

pub fn close(s: &mut State) {
    s.recovery = None
}

fn confirm(s: &mut State) {
    if busy(s) || s.dirty_at.is_some() || s.save_incomplete {
        if let Some(d) = &mut s.recovery {
            d.error = Some(
                l(
                    "Fermez cette fenêtre et terminez les opérations en cours.",
                    "Close this window and finish pending work.",
                )
                .into(),
            )
        }
        return;
    }
    let (Some(d), Some(path)) = (&mut s.recovery, &s.path) else {
        return;
    };
    match d.restore(path) {
        Err(e) => d.error = Some(e),
        Ok(()) => {
            // will_terminate and Drop must not write the old workspace over the restored one.
            s.path = None;
            s.dirty_at = None;
            s.recovery = None;
            s.quit_requested = true;
        }
    }
}

fn title(kind: &str) -> &'static str {
    match kind {
        "export" => l("Sauvegarde choisie", "Selected backup"),
        INITIAL => l("Première sauvegarde v3", "First v3 backup"),
        UNDO => l("Avant la restauration", "Before restore"),
        _ => l("Sauvegarde précédente", "Previous save"),
    }
}

pub fn dialog(d: &Dialog, p: &Palette) -> El {
    let heading = l("Récupérer l’historique", "Recover history");
    let mut panel = col()
        .key("recovery-panel")
        .w_full()
        .max_w(530.)
        .max_h(520.)
        .padding(22.)
        .gap(14.)
        .radius(15.)
        .fill(p.canvas)
        .border(1., p.edge())
        .child(text(heading).font(style(18., 600.)).color(p.ink));
    let note = if d.locked {
        l(
            "Le fichier actuel reste intact.",
            "Your current file is unchanged.",
        )
    } else if d.copies.is_empty() {
        l(
            "Aucune copie locale valide. Conservez le fichier original et vérifiez vos sauvegardes externes.",
            "No valid local copy. Keep the original file and check your external backups.",
        )
    } else if d.damaged {
        l(
            "Historique absent ou illisible. Le fichier existant sera conservé.",
            "History is missing or unreadable. Any existing file will be preserved.",
        )
    } else {
        l(
            "Choisissez une copie. Les fichiers de vos dossiers restent inchangés.",
            "Choose a copy. Files in your folders stay unchanged.",
        )
    };
    panel = panel.child(
        text(note)
            .font(style(13., 400.))
            .color(p.secondary())
            .wrap(),
    );
    for (i, c) in d.copies.iter().enumerate() {
        let label = if c.kind == "export" {
            d.external
                .as_deref()
                .and_then(Path::file_name)
                .and_then(|n| n.to_str())
                .unwrap_or(title(c.kind))
        } else {
            title(c.kind)
        };
        let (n, j, k) = (c.conversations, c.projects, c.drafts);
        let counts = ls(
            format!("Conversations {n}   ·   Projets {j}   ·   Brouillons {k}"),
            format!("Conversations {n}   ·   Projects {j}   ·   Drafts {k}"),
        );
        panel = panel.child(
            crate::view::row_button(format!("recovery-{i}"), p, d.selected == Some(i), 8.)
                .w_full()
                .padding(10.)
                .label(label.to_owned())
                .focusable(true)
                .child(
                    col()
                        .w_full()
                        .gap(4.)
                        .child(
                            row()
                                .w_full()
                                .center_y()
                                .child(
                                    text(label.to_owned())
                                        .shrink()
                                        .truncate()
                                        .font(style(13., 600.))
                                        .color(p.ink)
                                        .grow(1.),
                                )
                                .child(
                                    text(c.date.clone())
                                        .font(style(11., 400.))
                                        .color(p.secondary()),
                                ),
                        )
                        .child(text(counts).font(style(12., 400.)).color(p.secondary())),
                )
                .on_press(move |s: &mut State| {
                    if let Some(d) = &mut s.recovery {
                        d.selected = Some(i);
                        d.error = None;
                    }
                }),
        );
    }
    if let Some(err) = &d.error {
        panel = panel.child(text(err.clone()).font(style(12., 500.)).color(p.ink).wrap())
    } else if let Some(c) = d.selected.and_then(|i| d.copies.get(i)) {
        let name = title(c.kind);
        panel=panel.child(text(ls(format!("« {name} » remplacera l’historique actuel. Rouvrez Trellis après la restauration."),format!("“{name}” will replace current history. Reopen Trellis after restoring."))).font(style(13.,500.)).color(p.ink).wrap());
    }
    let mut actions = row().w_full().gap(10.);
    if !d.locked {
        actions = actions.child(
            button("recovery-file", l("Autre fichier…", "Other file…"), None, p)
                .focusable(true)
                .on_press(|s: &mut State| {
                    if let Some(file) = crate::macos::pick_files(&[], false).into_iter().next()
                        && let Some(dialog) = &mut s.recovery
                    {
                        dialog.choose_export(file.into())
                    }
                }),
        );
    }
    actions = actions.child(rune::el().grow(1.)).child(
        button("recovery-close", l("Annuler", "Cancel"), None, p)
            .focusable(true)
            .on_press(close),
    );
    if !d.copies.is_empty() {
        actions = actions.child(
            button(
                "recovery-confirm",
                l("Restaurer et quitter", "Restore and quit"),
                None,
                p,
            )
            .focusable(true)
            .disabled(d.selected.is_none())
            .on_press(confirm),
        )
    }
    col()
        .key("recovery")
        .role("dialog")
        .label(heading)
        .modal(false, close)
        .absolute(0., 0.)
        .w_full()
        .h_full()
        .center()
        .padding(20.)
        .fill(rune::Color::BLACK.alpha(0.38))
        .child(panel.child(actions))
}

pub fn scene(s: &mut State) {
    crate::demo_workspace(s);
    let mut d = Dialog::default();
    for (kind, date, conversations) in [
        (ROLLING, "2026-12-13 00:01:06 UTC", 22),
        (INITIAL, "2026-12-10 15:10:00 UTC", 18),
        (UNDO, "2026-12-11 20:05:04 UTC", 21),
    ] {
        d.copies.push(CopyInfo {
            kind,
            digest: String::new(),
            date: date.into(),
            conversations,
            projects: 3,
            drafts: 2,
        });
    }
    d.selected = Some(0);
    s.recovery = Some(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn external_recovery_rechecks_both_files_before_writing() {
        let dir = std::env::temp_dir().join(format!("trellis-{}", store::uuid()));
        fs::create_dir(&dir).unwrap();
        let file = dir.join("conversations.json");
        let export = dir.join("export.json");
        fs::write(&file, b"{").unwrap();
        let mut d = Dialog::load(&file);
        d.choose_export(export.clone());
        assert!(d.error.is_some() && d.selected.is_none());
        let w = store::Workspace::default();
        store::export(&export, &w).unwrap();
        d.choose_export(export.clone());
        assert_eq!(d.selected, Some(0));
        fs::write(&file, b"new contents").unwrap();
        assert!(d.restore(&file).is_err());
        assert_eq!(fs::read(&file).unwrap(), b"new contents");
        let mut d = Dialog::load(&file);
        d.choose_export(export.clone());
        d.restore(&file).unwrap();
        assert_eq!(store::load(&file).unwrap(), Some(w));
        assert_eq!(fs::read(&file).unwrap(), fs::read(export).unwrap());
        fs::remove_dir_all(dir).unwrap();
    }
}
