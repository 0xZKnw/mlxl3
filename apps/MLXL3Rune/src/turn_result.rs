//! `AgentTurnResultRow`: under an Agent reply, the files it delivered (preview, save) and a link
//! to review its changes in Agent Studio. Results load on a thread (`turnResult`) and are kept
//! per task, exchange and reply.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rune::{El, col, el, row, text};

use crate::State;
use crate::agent_store::TurnResult;
use crate::engine::Event;
use crate::i18n::{l, ls};
use crate::view::{Palette, glyph, style};

#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    Loaded {
        key: String,
        result: Result<Option<TurnResult>, String>,
    },
    Prepared {
        key: String,
        result: Result<Option<PathBuf>, String>,
    },
}

#[derive(Default)]
pub struct Turns {
    /// None while loading.
    pub results: HashMap<String, Option<Result<Option<TurnResult>, String>>>,
    pub expanded: std::collections::HashSet<String>,
    /// The row and path being prepared (one at a time per row).
    pub pending: Option<(String, String)>,
    pub error: Option<String>,
    /// The copy shown in Quick Look, removed when the next one is made.
    pub preview: Option<PathBuf>,
}

pub fn key(workspace: &Path, user: &str, assistant: &str) -> String {
    format!("{}\n{user}\n{assistant}", workspace.display())
}

/// `AgentDeliverablePreview`: the file's bytes in a private folder of its own.
pub fn preview_copy(name: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    use std::os::unix::fs::DirBuilderExt;
    let dir = std::env::temp_dir().join(format!("mlxl3-deliverable-{}", crate::macos::uuid()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&dir)
        .map_err(|e| e.to_string())?;
    let url = dir.join(name);
    let written = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&url)
        .and_then(|mut f| std::io::Write::write_all(&mut f, bytes));
    if let Err(e) = written {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(e.to_string());
    }
    Ok(url)
}

/// `Data.write(to:options: .atomic)`: a sibling temporary file renamed over the destination.
fn write_atomic(to: &Path, bytes: &[u8]) -> Result<(), String> {
    let dir = to.parent().ok_or_else(crate::agent_store::write_denied)?;
    let tmp = dir.join(format!(".mlxl3-{}", crate::macos::uuid()));
    std::fs::write(&tmp, bytes)
        .and_then(|_| std::fs::rename(&tmp, to))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            e.to_string()
        })
}

fn remove_preview(path: &Path) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
}

impl State {
    /// Loads the results the visible Agent replies need (`.task(id:)`); called after each event batch.
    pub fn request_turn_results(&mut self) {
        let Some(workspace) = self.turn_workspace() else {
            return;
        };
        let Some(c) = self.conversation() else { return };
        let live = self.generating();
        let mut wanted = vec![];
        for (i, m) in c.messages.iter().enumerate() {
            if m.user() || i == 0 || !c.messages[i - 1].user() {
                continue;
            }
            if live && i + 1 == c.messages.len() {
                continue;
            }
            let k = key(&workspace, &c.messages[i - 1].id, &m.id);
            if !self.turns.results.contains_key(&k) {
                wanted.push((k, c.messages[i - 1].id.clone(), m.id.clone()))
            }
        }
        if wanted.is_empty() {
            return;
        }
        let store = self.agent_store_for(&workspace);
        for (k, user, assistant) in wanted {
            self.turns.results.insert(k.clone(), None);
            let (inbox, store) = (self.inbox.clone(), store.clone());
            std::thread::spawn(move || {
                let result = store.turn_result(&user, &assistant);
                if let Some(inbox) = inbox {
                    inbox.push(Event::Turn(Message::Loaded { key: k, result }))
                }
            });
        }
    }

    /// The workspace of an Agent task shown in Agent mode (`agentWorkspace`).
    pub fn turn_workspace(&self) -> Option<PathBuf> {
        let c = self.conversation()?;
        if self.mode != crate::Page::Agent || c.agent != Some(true) {
            return None;
        }
        self.task_workspace()
    }

    pub fn turn_receive(&mut self, m: Message) {
        match m {
            Message::Loaded { key, result } => {
                if self.turns.results.contains_key(&key) {
                    self.turns.results.insert(key, Some(result));
                }
            }
            Message::Prepared { key, result } => {
                if self.turns.pending.as_ref().map(|p| &p.0) != Some(&key) {
                    return;
                }
                self.turns.pending = None;
                match result {
                    Ok(Some(copy)) => {
                        if let Some(old) = self.turns.preview.replace(copy.clone()) {
                            remove_preview(&old)
                        }
                        crate::editor::quick_look(&copy);
                    }
                    Ok(None) => {}
                    Err(e) => self.turns.error = Some(e),
                }
            }
        }
    }

    /// `prepare(_:action:)`: the file's bytes from the turn's snapshot, then a preview or a save.
    pub fn turn_prepare(
        &mut self,
        row: &str,
        path: &str,
        result: &TurnResult,
        save_to: Option<PathBuf>,
    ) {
        if self.turns.pending.is_some() {
            return;
        }
        let Some(workspace) = self.turn_workspace() else {
            return;
        };
        let store = self.agent_store_for(&workspace);
        self.turns.pending = Some((row.to_string(), path.to_string()));
        let (inbox, key, path, result) = (
            self.inbox.clone(),
            row.to_string(),
            path.to_string(),
            result.clone(),
        );
        std::thread::spawn(move || {
            let out = store
                .deliverable_contents(&path, &result)
                .and_then(|bytes| match save_to {
                    Some(to) => write_atomic(&to, &bytes).map(|_| None),
                    None => preview_copy(&crate::svg::last_path_component(&path), &bytes).map(Some),
                });
            if let Some(inbox) = inbox {
                inbox.push(Event::Turn(Message::Prepared { key, result: out }))
            }
        });
    }
}

/// The row under a reply; nothing while loading, for a plain answer, or while the turn is saved.
pub fn row_view(s: &State, user: &str, assistant: &str, live: bool, p: &Palette) -> Option<El> {
    if live || s.studio_mutating() {
        return None;
    }
    let workspace = s.turn_workspace()?;
    let k = key(&workspace, user, assistant);
    match s.turns.results.get(&k)? {
        None | Some(Ok(None)) => None,
        Some(Ok(Some(r))) if r.files.is_empty() => None,
        Some(Err(e)) => Some(
            row()
                .gap(5.0)
                .items_center()
                .help(e.clone())
                .label(e.clone())
                .child(glyph(
                    crate::agent_studio_view::icon::WARNING,
                    10.0,
                    p.secondary(),
                ))
                .child(
                    text(l(
                        "Résultat du tour indisponible",
                        "Turn result unavailable",
                    ))
                    .font(style(10.0, 400.0))
                    .color(p.secondary()),
                ),
        ),
        Some(Ok(Some(r))) => Some(result_view(s, &k, r, p)),
    }
}

fn button(key: String, label: String, c: char, p: &Palette) -> El {
    row()
        .key(key)
        .role("button")
        .label(label.clone())
        .focusable(true)
        .gap(5.0)
        .items_center()
        .h(26.0)
        .px(9.0)
        .radius(7.0)
        .fill(p.c(0.045))
        .hover_fill(p.c(0.075))
        .press_fill(p.c(0.11))
        .child(glyph(c, 10.5, p.secondary()))
        .child(text(label).font(style(11.5, 500.0)).color(p.ink))
}

fn result_view(s: &State, k: &str, r: &TurnResult, p: &Palette) -> El {
    use crate::agent_studio_view::icon;
    let files: Vec<&crate::agent_store::TurnFile> = r.deliverable_files().collect();
    let open = s.turns.expanded.contains(k);
    let pending = s
        .turns
        .pending
        .as_ref()
        .filter(|(row, _)| row == k)
        .map(|(_, p)| p.as_str());
    let mut c = col().w_full().gap(6.0);
    if !files.is_empty() {
        let mut list = col()
            .w_full()
            .gap(1.0)
            .px(8.0)
            .py(3.0)
            .radius(9.0)
            .fill(p.panel())
            .border(0.5, p.edge());
        for f in files.iter().take(if open { files.len() } else { 3 }) {
            let path = f.path.clone();
            let name = crate::svg::last_path_component(&path);
            let mut names = col().gap(1.0).shrink().min_w(0.0).help(path.clone()).child(
                text(name.clone())
                    .font(style(12.0, 500.0))
                    .color(p.ink)
                    .truncate_middle(),
            );
            if let Some(cut) = path.rfind('/') {
                names = names.child(
                    text(path[..cut].to_string())
                        .font(style(10.5, 400.0))
                        .color(p.secondary())
                        .truncate_middle(),
                );
            }
            let mut line = row()
                .w_full()
                .gap(8.0)
                .items_center()
                .py(3.0)
                .child(glyph(icon::DOC, 11.0, p.secondary()))
                .child(names)
                .child(el().grow(1.0));
            if pending == Some(path.as_str()) {
                line = line.child(text("…").font(style(12.0, 500.0)).color(p.quiet()))
            }
            let (k1, p1, r1) = (k.to_string(), path.clone(), r.clone());
            let (k2, p2, r2, n2) = (k.to_string(), path.clone(), r.clone(), name.clone());
            line = line
                .child(
                    button(
                        format!("deliverable-preview-{k}-{path}"),
                        l("Aperçu", "Preview").into(),
                        icon::PREVIEW,
                        p,
                    )
                    .help(ls(format!("Aperçu de {path}"), format!("Preview {path}")))
                    .disabled(pending.is_some())
                    .on_press(move |s: &mut State| s.turn_prepare(&k1, &p1, &r1, None)),
                )
                .child(
                    button(
                        format!("deliverable-save-{k}-{path}"),
                        l("Enregistrer…", "Save…").into(),
                        crate::view::icon::DOWNLOAD,
                        p,
                    )
                    .help(ls(format!("Enregistrer {path}"), format!("Save {path}")))
                    .disabled(pending.is_some())
                    .on_press(move |s: &mut State| {
                        if let Some(to) = crate::macos::save_panel(&n2, None, "public.data") {
                            s.turn_prepare(&k2, &p2, &r2, Some(PathBuf::from(to)))
                        }
                    }),
                );
            list = list.child(line);
        }
        c = c.child(list);
    }
    let mut actions = row().gap(10.0).items_center();
    if let Some(doc) = &r.new_document {
        let (doc, r1) = (doc.clone(), r.clone());
        actions = actions.child(
            button(
                format!("turn-document-{k}"),
                l("Ouvrir dans Agent Studio", "Open in Agent Studio").into(),
                icon::DOC,
                p,
            )
            .on_press(move |s: &mut State| {
                let Some(w) = s.turn_workspace() else { return };
                s.open_studio(Some(w.join(&doc)), false, Some(r1.clone()));
            }),
        );
    }
    let count = r.files.len();
    let r2 = r.clone();
    actions = actions.child(
        button(
            format!("turn-review-{k}"),
            if count == 1 {
                l("Examiner 1 fichier", "Review 1 file").into()
            } else {
                ls(
                    format!("Examiner {count} fichiers"),
                    format!("Review {count} files"),
                )
            },
            icon::DIFF,
            p,
        )
        .help(l(
            "Afficher les modifications de cette réponse",
            "Show the changes made during this response",
        ))
        .on_press(move |s: &mut State| s.open_studio(None, false, Some(r2.clone()))),
    );
    if files.len() > 3 {
        let k3 = k.to_string();
        actions = actions.child(
            button(
                format!("turn-expand-{k}"),
                if open {
                    l("Réduire la liste", "Show fewer").into()
                } else {
                    ls(
                        format!("Afficher les {} fichiers", files.len()),
                        format!("Show all {} files", files.len()),
                    )
                },
                if open {
                    crate::view::icon::UP
                } else {
                    crate::view::icon::CHEVRON
                },
                p,
            )
            .on_press(move |s: &mut State| {
                if !s.turns.expanded.remove(&k3) {
                    s.turns.expanded.insert(k3.clone());
                }
            }),
        );
    }
    c.child(actions)
}

/// « Fichier indisponible »: the alert after a failed preview or save.
pub fn alert(s: &State, p: &Palette) -> Option<El> {
    let e = s.turns.error.clone()?;
    Some(
        el().absolute(0.0, 0.0)
            .w_full()
            .h_full()
            .fill(rune::Color::BLACK.alpha(0.25))
            .center()
            .child(
                col()
                    .w(320.0)
                    .px(18.0)
                    .py(18.0)
                    .gap(10.0)
                    .radius(12.0)
                    .fill(p.composer)
                    .border(0.5, p.edge())
                    .child(
                        text(l("Fichier indisponible", "File unavailable"))
                            .font(style(13.0, 600.0))
                            .color(p.ink),
                    )
                    .child(text(e).font(style(12.0, 400.0)).color(p.secondary()).wrap())
                    .child(
                        row().w_full().justify_end().child(
                            button(
                                "turn-alert-close".into(),
                                l("Fermer", "Close").into(),
                                crate::view::icon::CLOSE,
                                p,
                            )
                            .on_press(|s: &mut State| s.turns.error = None),
                        ),
                    ),
            ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_preview_copy_lives_in_its_own_private_folder() {
        use std::os::unix::fs::PermissionsExt;
        let a = preview_copy("x.txt", b"hello").unwrap();
        assert_eq!(std::fs::read(&a).unwrap(), b"hello");
        assert_eq!(
            std::fs::metadata(a.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        let b = preview_copy("x.txt", b"other").unwrap();
        assert_ne!(a.parent(), b.parent());
        remove_preview(&a);
        remove_preview(&b);
        assert!(!a.exists() && !b.exists());
    }
}
