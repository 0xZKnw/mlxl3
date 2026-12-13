//! Agent Studio's window (`AgentStudioView`): the file tree in a page sidebar, the header with
//! the sandbox popover, Apply or Review and the project menu, the document with its tabs,
//! version bar, editor or page, history and status line, and the three confirmation dialogs.

use rune::{Color, El, PopupItem, PopupMenu, ScrollSpec, Tx, col, el, row, text, text_input};
use rune_kit::{Spinner, Switch};

use crate::State;
use crate::agent_store::{self as store, Harness};
use crate::agent_studio::{self as model, Confirm, Nav, Studio, Tab};
use crate::i18n::{l, ls};
use crate::models_view::{Look, button, digits, failure, section_title, success, warning};
use crate::view::{Palette, glyph, kit, row_button, style};

/// Codicons for the page's SF Symbols.
pub(crate) mod icon {
    pub const BACK: char = '\u{EAB5}';
    pub const RIGHT: char = '\u{EAB6}';
    pub const DOWN: char = '\u{EAB4}';
    pub const FOLDER: char = '\u{EA83}';
    pub const DOC: char = '\u{EA7B}';
    pub const CODE: char = '\u{EAC4}';
    pub const GLOBE: char = '\u{EB01}';
    pub const PREVIEW: char = '\u{EB2F}';
    pub const DIFF: char = '\u{EAE1}';
    pub const HISTORY: char = '\u{EA82}';
    pub const SHIELD: char = '\u{EB53}';
    pub const TERMINAL: char = '\u{EA85}';
    pub const CHECK: char = '\u{EAB2}';
    pub const MORE: char = '\u{EA7C}';
    pub const WARNING: char = '\u{EA6C}';
    pub const CLOSE: char = '\u{EA76}';
    pub const LAYERS: char = '\u{EBD2}';
    pub const PASS: char = '\u{EBA4}';
    pub const MISSING: char = '\u{EADF}';
    pub const BINARY: char = '\u{EAE8}';
    pub const CIRCLE: char = '\u{EABC}';
    pub const CIRCLE_FILLED: char = '\u{EA71}';
    pub const MINUS: char = '\u{EB3B}';
    pub const PLUS: char = '\u{EA60}';
}

fn st(s: &State) -> &Studio {
    s.studio.as_ref().expect("the studio is open")
}

/// The whole window: its sidebar and the document column.
pub fn window(s: &State, p: &Palette, width: f32) -> El {
    let side = crate::settings::sidebar_width(s)
        .min(width * 0.4)
        .max(180.0);
    row()
        .key("studio")
        .w_full()
        .h_full()
        .child(sidebar(s, p, side))
        .child(
            el().w(if p.graphite { 0.5 } else { 1.0 })
                .h_full()
                .fill(p.edge().alpha(if p.graphite { 0.085 * 0.7 } else { 0.085 })),
        )
        .child(main(s, p))
}

fn main(s: &State, p: &Palette) -> El {
    let m = st(s);
    let mut c = col()
        .key("studio-main")
        .grow(1.0)
        .min_w(380.0)
        .h_full()
        .child(header(s, p));
    if let Some(e) = &m.error {
        c = c.child(
            row()
                .key("studio-error")
                .mx(24.0)
                .mb(12.0)
                .pl(12.0)
                .pr(6.0)
                .py(7.0)
                .gap(10.0)
                .radius(9.0)
                .fill(warning(p).alpha(0.1))
                .child(glyph(icon::WARNING, 12.0, warning(p)))
                .child(
                    text(e.clone())
                        .font(style(12.5, 400.0))
                        .color(p.ink)
                        .wrap()
                        .selectable(true)
                        .grow(1.0),
                )
                .child(
                    el().key("studio-error-dismiss")
                        .role("button")
                        .label(l("Masquer l’erreur", "Dismiss error"))
                        .size(22.0, 22.0)
                        .radius(6.0)
                        .center()
                        .hover_fill(p.c(0.075))
                        .child(glyph(icon::CLOSE, 10.0, p.secondary()))
                        .on_press(|s: &mut State| {
                            if let Some(m) = &mut s.studio {
                                m.error = None
                            }
                        }),
                ),
        );
    }
    c.child(
        el().w_full().grow(1.0).min_h(0.0).px(24.0).pb(20.0).child(
            document(s, p)
                .w_full()
                .h_full()
                .radius(12.0)
                .clip_rounded(12.0)
                .border(0.5, p.edge()),
        ),
    )
}

// MARK: sidebar

fn sidebar(s: &State, p: &Palette, width: f32) -> El {
    let m = st(s);
    let mutating = s.studio_mutating();
    let header = row()
        .key("studio-header")
        .w_full()
        .px(17.0)
        .pt(42.0)
        .pb(16.0)
        .gap(8.0)
        .center_y()
        .window_drag()
        .child(
            el().size(24.0, 24.0)
                .center()
                .child(glyph(crate::view::icon::STUDIO, 17.0, p.ink)),
        )
        .child(
            text("Agent Studio")
                .font(style(15.0, 600.0).tracking(-0.2))
                .color(p.ink)
                .role("heading"),
        );
    let files = row()
        .w_full()
        .px(18.0)
        .h(26.0)
        .center_y()
        .child(
            text(l("Fichiers", "Files"))
                .font(style(12.5, 600.0))
                .color(p.secondary())
                .grow(1.0),
        )
        .child(digits(
            text(m.paths.len().to_string())
                .font(style(11.0, 400.0))
                .color(p.quiet()),
        ));
    let tree = model::tree(&m.paths, "");
    let mut shown = Vec::new();
    model::rows(&tree, &m.collapsed, 0, &mut shown);
    let mut list = col()
        .key("studio-files")
        .w_full()
        .gap(1.0)
        .px(10.0)
        .pb(16.0);
    for (node, depth) in shown {
        let folder = node.children.is_some();
        let selected = !folder && node.id == m.selected;
        let closed = m.collapsed.contains(&node.id);
        let id = node.id.clone();
        let key = if folder {
            format!("studio.folder.{}", node.id)
        } else {
            format!("studio.file.{}", node.id)
        };
        let mut r = row_button(key, p, selected, 6.0)
            .w_full()
            .label(node.name.clone())
            .checked(selected)
            .h(26.0)
            .pl(6.0 + depth as f32 * 14.0)
            .pr(8.0)
            .gap(6.0)
            .child(
                el().w(10.0)
                    .center()
                    .opacity(if folder { 1.0 } else { 0.0 })
                    .child(glyph(
                        if closed { icon::RIGHT } else { icon::DOWN },
                        8.0,
                        p.quiet(),
                    )),
            )
            .child(el().w(16.0).center().child(glyph(
                if folder {
                    icon::FOLDER
                } else {
                    model::file_icon(&node.id)
                },
                11.5,
                if selected { p.ink } else { p.quiet() },
            )))
            .child(
                text(node.name.clone())
                    .font(style(12.5, 400.0))
                    .color(if selected { p.ink } else { p.secondary() })
                    .truncate_middle()
                    .shrink()
                    .grow(1.0),
            );
        if selected && m.dirty() {
            r = r.child(
                el().size(6.0, 6.0)
                    .radius(3.0)
                    .fill(p.ink)
                    .help(l("Modifications non enregistrées", "Unsaved changes")),
            )
        }
        r = r.on_press(move |s: &mut State| {
            if folder {
                if let Some(m) = &mut s.studio
                    && !m.collapsed.remove(&id)
                {
                    m.collapsed.insert(id.clone());
                }
            } else {
                s.studio_navigate(Nav::Select(id.clone()))
            }
        });
        list = list.child(r);
    }
    if m.paths.is_empty() {
        let mut b = button(
            "studio-empty-folder",
            l("Travailler dans un dossier…", "Work in a folder…"),
            None,
            Look::Secondary,
            28.0,
            mutating || s.generating() || m.direct(),
            p,
        );
        if !(mutating || s.generating() || m.direct()) {
            b = b.on_press(|s: &mut State| s.studio_navigate(Nav::ChooseFolder))
        }
        list = list.child(
            col()
                .w_full()
                .px(8.0)
                .pt(6.0)
                .gap(8.0)
                .child(
                    text(l("Aucun fichier pour le moment", "No files yet"))
                        .font(style(12.5, 500.0))
                        .color(p.secondary()),
                )
                .child(
                    text(l(
                        "Les fichiers créés par l’agent apparaîtront ici.",
                        "Files created by the Agent will appear here.",
                    ))
                    .font(style(12.0, 400.0))
                    .color(p.quiet())
                    .wrap(),
                )
                .child(row().pt(4.0).child(b)),
        );
    }
    let mut c = col()
        .key("studio-sidebar")
        .role("navigation")
        .w(width)
        .h_full()
        .fill(p.sidebar)
        .child(header)
        .child(files)
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(list),
        );
    if m.state.skipped_files > 0 {
        let n = m.state.skipped_files;
        c = c.child(
            text(ls(
                format!("{n} éléments exclus à l’import"),
                format!("{n} items excluded on import"),
            ))
            .font(style(11.0, 400.0))
            .color(p.quiet())
            .wrap()
            .px(18.0)
            .pb(6.0),
        );
    }
    if let Some(n) = m.state.unversioned_files
        && n > 0
    {
        c = c.child(
            text(ls(
                format!("{n} fichier(s) trop volumineux non versionnés"),
                format!("{n} file(s) too large to version"),
            ))
            .font(style(11.0, 400.0))
            .color(p.quiet())
            .wrap()
            .px(18.0)
            .pb(6.0)
            .help(store::unversioned_notice(n)),
        );
    }
    let back = row_button("studio-back".into(), p, false, 7.0)
        .w_full()
        .label(l("Retour", "Back"))
        .help(l(
            "Revenir à l’écran précédent · Échap",
            "Return to the previous screen · Escape",
        ))
        .h(30.0)
        .pl(9.0)
        .pr(10.0)
        .gap(9.0)
        .on_press(|s: &mut State| s.studio_navigate(Nav::Close))
        .child(
            el().w(18.0)
                .center()
                .child(glyph(icon::BACK, 12.0, p.quiet())),
        )
        .child(
            text(l("Retour", "Back"))
                .font(style(13.0, 400.0))
                .color(p.secondary())
                .grow(1.0),
        )
        .child(text("esc").font(style(11.0, 400.0)).color(p.quiet()));
    c.child(row().w_full().px(8.0).pt(4.0).pb(10.0).child(back))
}

// MARK: header

fn header(s: &State, p: &Palette) -> El {
    let m = st(s);
    let mutating = s.studio_mutating();
    let (k, _) = kit(p);
    let mut r = row()
        .key("studio-bar")
        .w_full()
        .px(24.0)
        .pt(22.0)
        .pb(16.0)
        .gap(10.0)
        .center_y()
        .window_drag()
        .child(
            col()
                .grow(1.0)
                .shrink()
                .gap(3.0)
                .child(
                    text(m.title())
                        .font(style(16.0, 600.0))
                        .color(p.ink)
                        .truncate_middle()
                        .role("heading"),
                )
                .child(
                    text(m.subtitle())
                        .font(style(12.0, 400.0))
                        .color(p.secondary())
                        .truncate(),
                ),
        );
    if m.busy {
        r = r.child(Spinner::new().size(14.0).color(p.secondary()).build(&k))
    }
    let pi = s.pi_agent_active();
    let access = button(
        "studio-access",
        if pi { l("Accès", "Access") } else { "Sandbox" },
        Some(if pi { icon::TERMINAL } else { icon::SHIELD }),
        Look::Secondary,
        30.0,
        false,
        p,
    )
    .help(l(
        "Ce que l’agent peut lire, écrire et lancer",
        "What the Agent may read, write and run",
    ))
    .on_press(|s: &mut State| s.studio_toggle_permissions());
    r = r.child(access);
    if m.state.source.is_some() {
        let apply = m.can_apply();
        let disabled = mutating || m.versions.is_empty();
        let mut b = button(
            "studio-apply",
            if apply {
                l("Appliquer au projet", "Apply to project")
            } else {
                l("Examiner les changements", "Review changes")
            },
            Some(if apply { icon::CHECK } else { icon::DIFF }),
            if apply {
                Look::Primary
            } else {
                Look::Secondary
            },
            30.0,
            disabled,
            p,
        );
        if !disabled {
            b = b.on_press(|s: &mut State| s.studio_navigate(Nav::Review))
        }
        r = r.child(b);
    }
    r.child(
        el().key("studio-more")
            .role("button")
            .focusable(true)
            .label(l("Actions du projet", "Project actions"))
            .help(l("Actions du projet", "Project actions"))
            .size(30.0, 30.0)
            .radius(7.0)
            .center()
            .hover_fill(p.c(0.075))
            .press_fill(p.c(0.11))
            .child(glyph(icon::MORE, 13.0, p.secondary()))
            .on_press(|s: &mut State, tx: &mut Tx| project_menu(s, tx)),
    )
}

fn project_menu(s: &mut State, tx: &mut Tx) {
    let Some(m) = &s.studio else { return };
    let mutating = s.studio_mutating();
    let item = |id: &str, title: &str, symbol: &str, enabled: bool| {
        PopupItem::new(id, title).symbol(symbol).enabled(enabled)
    };
    let menu = PopupMenu::new()
        .item(item(
            "folder",
            l("Travailler dans un dossier…", "Work in a folder…"),
            "folder.badge.plus",
            !mutating && !s.generating(),
        ))
        .separator()
        .item(item(
            "checkpoint",
            l("Créer un checkpoint", "Create checkpoint"),
            "flag",
            !mutating && !m.dirty(),
        ))
        .item(item(
            "zip",
            l(
                "Exporter cette version en ZIP…",
                "Export this version as ZIP…",
            ),
            "arrow.down.doc",
            !mutating && !m.dirty() && !m.revision.is_empty(),
        ))
        .item(item(
            "reveal",
            l("Afficher le dossier de travail", "Reveal workspace"),
            "folder",
            m.store.is_some(),
        ))
        .separator()
        .item(item(
            "refresh",
            l("Actualiser", "Refresh"),
            "arrow.clockwise",
            !mutating,
        ));
    tx.popup_menu(
        menu,
        "studio-more",
        |s: &mut State, picked, _| match picked {
            Some("folder") => s.studio_navigate(Nav::ChooseFolder),
            Some("checkpoint") => s.studio_checkpoint(),
            Some("zip") => {
                if let Some(dest) =
                    crate::macos::save_panel("Trellis-project.zip", None, "public.zip-archive")
                {
                    s.studio_export_zip(dest.into())
                }
            }
            Some("reveal") => {
                if let Some(st) = &s.studio
                    && let Some(store) = &st.store
                {
                    crate::macos::reveal(&store.workspace.to_string_lossy())
                }
            }
            Some("refresh") => s.studio_navigate(Nav::Reload),
            _ => {}
        },
    );
}

// MARK: document

fn document(s: &State, p: &Palette) -> El {
    let m = st(s);
    let mutating = s.studio_mutating();
    let mut tabs = row()
        .key("studio-tabs")
        .w_full()
        .px(10.0)
        .h(44.0)
        .gap(4.0)
        .center_y()
        .role("tablist");
    for t in m.tabs() {
        let on = m.tab == t;
        let c = match t {
            Tab::Preview => icon::PREVIEW,
            Tab::Code => icon::CODE,
            Tab::Diff => icon::DIFF,
            Tab::History => icon::HISTORY,
        };
        tabs = tabs.child(
            row_button(format!("studio.tab.{}", t.raw()), p, on, 7.0)
                .label(t.title().to_string())
                .checked(on)
                .h(28.0)
                .px(10.0)
                .gap(6.0)
                .child(glyph(c, 12.5, if on { p.signal() } else { p.secondary() }))
                .child(
                    text(t.title().to_string())
                        .font(style(12.5, if on { 500.0 } else { 400.0 }))
                        .color(if on { p.ink } else { p.secondary() }),
                )
                .on_press(move |s: &mut State| s.studio_tab(t)),
        );
    }
    tabs = tabs.child(el().grow(1.0));
    if m.tab == Tab::Code {
        let disabled = mutating || !m.dirty();
        let mut b = button(
            "studio-save",
            l("Enregistrer", "Save"),
            Some(icon::CHECK),
            if m.dirty() {
                Look::Primary
            } else {
                Look::Secondary
            },
            26.0,
            disabled,
            p,
        )
        .help(l("Enregistrer · ⌘S", "Save · ⌘S"));
        if !disabled {
            b = b.on_press(|s: &mut State| {
                s.studio_save();
            })
        }
        tabs = tabs.child(b);
    }
    let mut c = col()
        .key("studio-document")
        .fill(p.canvas)
        .child(tabs)
        .child(el().w_full().h(0.5).fill(p.edge()));
    if m.tab != Tab::History {
        c = c.child(document_bar(s, p))
    }
    c.child(body(s, p).w_full().grow(1.0).min_h(0.0))
        .child(status(m, p))
}

fn versions_menu(s: &State, then: fn(String) -> Nav) -> PopupMenu {
    let mut menu = PopupMenu::new();
    for v in &st(s).versions {
        menu = menu.item(PopupItem::new(
            &v.id,
            format!("{} · {}", v.title, prefix(&v.id)),
        ));
    }
    let _ = then;
    menu
}

fn prefix(id: &str) -> &str {
    id.get(..7).unwrap_or(id)
}

fn document_bar(s: &State, p: &Palette) -> El {
    let m = st(s);
    let mutating = s.studio_mutating();
    let all = m.tab == Tab::Diff && m.all_changes;
    let version = row()
        .key("studio-version")
        .role("button")
        .focusable(true)
        .label(l("Choisir une version", "Choose version"))
        .help(l("Choisir une version", "Choose version"))
        .h(24.0)
        .px(6.0)
        .gap(5.0)
        .center_y()
        .radius(6.0)
        .hover_fill(p.c(0.075))
        .child(glyph(icon::HISTORY, 11.0, p.secondary()))
        .child(
            text(if m.is_current() {
                l("Actuelle", "Current").to_string()
            } else {
                prefix(&m.revision).to_string()
            })
            .font(style(12.0, 400.0))
            .color(p.secondary()),
        )
        .child(glyph(icon::DOWN, 8.0, p.quiet()))
        .on_press(|s: &mut State, tx: &mut Tx| {
            let menu = versions_menu(s, Nav::Revision);
            tx.popup_menu(menu, "studio-version", |s: &mut State, picked, _| {
                if let Some(id) = picked {
                    s.studio_navigate(Nav::Revision(id.to_string()))
                }
            });
        });
    let mut first = row()
        .w_full()
        .gap(10.0)
        .center_y()
        .child(glyph(
            if all { icon::LAYERS } else { icon::DOC },
            11.5,
            p.quiet(),
        ))
        .child(
            text(if all {
                l("Tous les changements du projet", "All project changes").to_string()
            } else {
                m.selected.clone()
            })
            .font(crate::decision_view::mono(12.0, 400.0))
            .color(p.ink)
            .truncate_middle()
            .selectable(true)
            .shrink(),
        )
        .child(el().grow(1.0))
        .child(version);
    if !m.is_current() && !m.revision.is_empty() {
        let mut b = button(
            "studio-restore",
            l("Restaurer…", "Restore…"),
            None,
            Look::Secondary,
            24.0,
            mutating,
            p,
        );
        if !mutating {
            b = b.on_press(|s: &mut State| s.studio_navigate(Nav::Restore))
        }
        first = first.child(b);
    }
    let mut c = col()
        .key("studio-docbar")
        .w_full()
        .px(16.0)
        .py(9.0)
        .gap(8.0)
        .fill(p.panel())
        .child(first);
    if m.tab == Tab::Diff {
        let compare = row()
            .key("studio-compare")
            .role("button")
            .focusable(true)
            .label(l("Comparer avec", "Compare with"))
            .h(22.0)
            .px(6.0)
            .gap(5.0)
            .center_y()
            .radius(6.0)
            .hover_fill(p.c(0.075))
            .child(
                text(m.version_title(&m.compare).unwrap_or("—").to_string())
                    .font(style(12.0, 400.0))
                    .color(p.ink),
            )
            .child(glyph(icon::DOWN, 8.0, p.quiet()))
            .on_press(|s: &mut State, tx: &mut Tx| {
                let menu = versions_menu(s, Nav::Compare);
                tx.popup_menu(menu, "studio-compare", |s: &mut State, picked, _| {
                    if let Some(id) = picked {
                        s.studio_navigate(Nav::Compare(id.to_string()))
                    }
                });
            });
        let flip = !m.all_changes;
        c = c.child(
            row()
                .w_full()
                .gap(10.0)
                .center_y()
                .child(
                    text(l("Comparer avec", "Compare with"))
                        .font(style(12.0, 400.0))
                        .color(p.quiet()),
                )
                .child(compare)
                .child(el().grow(1.0))
                .child(
                    button(
                        "studio-all",
                        if m.all_changes {
                            l("Fichier sélectionné", "Selected file")
                        } else {
                            l("Tous les fichiers", "All files")
                        },
                        None,
                        Look::Secondary,
                        24.0,
                        false,
                        p,
                    )
                    .on_press(move |s: &mut State| s.studio_navigate(Nav::AllChanges(flip))),
                ),
        );
    }
    c.child(el().w_full().h(0.5).fill(p.edge()))
}

fn empty(c: char, title: &str, detail: &str, p: &Palette) -> El {
    el().w_full()
        .h_full()
        .center()
        .child(crate::models_view::empty_state(
            c,
            title,
            Some(detail),
            Vec::new(),
            p,
        ))
}

fn body(s: &State, p: &Palette) -> El {
    let m = st(s);
    let (k, _) = kit(p);
    let inner = if m.tab == Tab::History {
        history(s, p)
    } else if m.selected.is_empty() {
        empty(
            icon::DOC,
            l("Fichiers du projet", "Project files"),
            l(
                "Sélectionnez un fichier ou ouvrez un projet pour commencer.",
                "Select a file or open a project to get started.",
            ),
            p,
        )
    } else if m.tab == Tab::Preview {
        preview(s, p)
    } else if m.tab == Tab::Diff {
        if m.diff.is_empty() {
            empty(
                icon::PASS,
                l("Aucune différence", "No differences"),
                l(
                    "Les versions comparées sont identiques.",
                    "The compared versions are identical.",
                ),
                p,
            )
        } else {
            editor_host(m, p)
        }
    } else if m.binary {
        empty(
            icon::BINARY,
            l("Fichier binaire", "Binary file"),
            l(
                "Ce fichier est conservé dans le projet, mais ne peut pas être modifié comme du texte.",
                "This file stays in the project but cannot be edited as text.",
            ),
            p,
        )
    } else if !m.file_exists && !m.loading {
        empty(
            icon::MISSING,
            l(
                "Fichier absent de cette version",
                "File absent from this version",
            ),
            l(
                "Choisissez une version précédente pour le lire.",
                "Choose an earlier version to read it.",
            ),
            p,
        )
    } else {
        editor_host(m, p)
    };
    let mut z = el().key("studio-body").child(inner.w_full().h_full());
    if m.loading {
        z = z.child(
            el().absolute(0.0, 0.0).w_full().h_full().center().child(
                el().padding(14.0)
                    .radius(10.0)
                    .fill(p.sidebar)
                    .child(Spinner::new().size(16.0).color(p.secondary()).build(&k)),
            ),
        );
    }
    z
}

/// The editor's place: the app's own `StudioCodeEditor`, hosted natively.
fn editor_host(m: &Studio, p: &Palette) -> El {
    el().key("studio-editor")
        .role("textbox")
        .label(l("Code", "Code"))
        .fill(p.canvas)
        .native_view(&m.native.editor_slot)
}

fn preview(s: &State, p: &Palette) -> El {
    let m = st(s);
    let (k, _) = kit(p);
    if m.preview_root.is_none() {
        return el()
            .w_full()
            .h_full()
            .center()
            .child(Spinner::new().size(12.0).color(p.secondary()).build(&k));
    }
    if let Some(e) = &m.preview_error {
        return col()
            .w_full()
            .h_full()
            .center()
            .items_center()
            .gap(12.0)
            .padding(24.0)
            .child(glyph(icon::WARNING, 24.0, p.secondary()))
            .child(
                text(e.clone())
                    .font(style(12.0, 400.0))
                    .color(p.secondary())
                    .selectable(true)
                    .wrap(),
            );
    }
    el().key("studio-preview")
        .role("document")
        .label(l("Aperçu", "Preview"))
        .fill(Color::WHITE)
        .native_view(&m.native.preview_slot)
}

fn history(s: &State, p: &Palette) -> El {
    let m = st(s);
    let mut list = col()
        .w_full()
        .radius(12.0)
        .clip_rounded(12.0)
        .fill(p.panel())
        .border(0.5, p.c(0.085 * 0.7));
    for (i, v) in m.versions.iter().enumerate() {
        let current = i == 0;
        if i > 0 {
            list = list.child(el().w_full().h(0.5).fill(p.c(0.085 * 0.7)))
        }
        let id = v.id.clone();
        let date = crate::macos::date_and_time(
            v.date - 978_307_200.0,
            if crate::i18n::french() { "fr" } else { "en" },
        );
        let mut r = row()
            .key(format!("studio.version.{}", prefix(&v.id)))
            .role("button")
            .focusable(true)
            .label(v.title.clone())
            .w_full()
            .px(14.0)
            .py(11.0)
            .gap(12.0)
            .center_y()
            .hover_fill(p.c(0.045))
            .press_fill(p.c(0.09))
            .child(glyph(
                if current {
                    icon::CIRCLE_FILLED
                } else {
                    icon::CIRCLE
                },
                11.0,
                if current { p.ink } else { p.quiet() },
            ))
            .child(
                col()
                    .grow(1.0)
                    .shrink()
                    .gap(3.0)
                    .child(
                        text(v.title.clone())
                            .font(style(13.0, 500.0))
                            .color(p.ink)
                            .wrap()
                            .max_lines(2),
                    )
                    .child(
                        row()
                            .gap(5.0)
                            .child(text(date.0).font(style(11.5, 400.0)).color(p.quiet()))
                            .child(text(date.1).font(style(11.5, 400.0)).color(p.quiet()))
                            .child(
                                text(format!("· {}", prefix(&v.id)))
                                    .font(crate::decision_view::mono(11.5, 400.0))
                                    .color(p.quiet()),
                            ),
                    ),
            );
        if current {
            r = r.child(crate::settings::pill(
                l("Actuelle", "Current"),
                Some(success(p)),
                p,
            ));
        } else {
            r = r
                .child(
                    text(l("Ouvrir", "Open"))
                        .font(style(12.0, 400.0))
                        .color(p.secondary()),
                )
                .child(glyph(icon::RIGHT, 10.0, p.quiet()));
        }
        if m.busy {
            r = r.disabled(true)
        } else {
            r = r
                .on_press(move |s: &mut State| s.studio_navigate(Nav::RevisionThenCode(id.clone())))
        }
        list = list.child(r);
    }
    if m.versions.is_empty() {
        list = list.child(
            text(l("Aucune version enregistrée.", "No saved versions yet."))
                .font(style(12.5, 400.0))
                .color(p.quiet())
                .padding(14.0),
        );
    }
    let c = col().w_full().max_w(920.0).padding(24.0).gap(22.0).child(
        col()
            .w_full()
            .gap(9.0)
            .child(section_title(
                l("Versions du projet", "Project versions"),
                Some(icon::HISTORY),
                p,
            ))
            .child(list),
    );
    // « Actions de l’agent » (the task's tool calls) comes with `ToolCallPresentation`.
    col()
        .key("studio-history")
        .w_full()
        .h_full()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(c)
}

fn status(m: &Studio, p: &Palette) -> El {
    let mut r = row()
        .key("studio-status")
        .w_full()
        .h(26.0)
        .px(16.0)
        .gap(6.0)
        .center_y()
        .fill(p.panel())
        .child(
            text(if m.binary {
                l("Binaire", "Binary")
            } else {
                "UTF-8"
            })
            .font(style(11.0, 400.0))
            .color(p.quiet()),
        );
    if !m.binary && m.file_exists {
        let n = m.lines();
        r = r
            .child(text("·").font(style(11.0, 400.0)).color(p.quiet()))
            .child(digits(
                text(ls(format!("{n} lignes"), format!("{n} lines")))
                    .font(style(11.0, 400.0))
                    .color(p.quiet()),
            ));
    }
    r = r.child(el().grow(1.0));
    if m.dirty() {
        r = r.child(el().size(5.0, 5.0).radius(2.5).fill(p.ink))
    }
    col()
        .w_full()
        .child(el().w_full().h(0.5).fill(p.edge()))
        .child(
            r.child(
                text(m.state_words())
                    .font(style(11.0, 400.0))
                    .color(if m.dirty() { p.ink } else { p.quiet() }),
            ),
        )
}

// MARK: popover and dialogs

/// The sandbox popover (or pi's access notice) and the open confirmation dialog.
pub fn overlays(s: &State, p: &Palette) -> Vec<El> {
    let Some(m) = &s.studio else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if m.permissions_open && m.confirm.is_none() {
        let content = if s.pi_agent_active() {
            pi_notice(p)
        } else {
            permission_controls(s, p)
        };
        out.push(
            el().key("studio-access-scrim")
                .anchored_backdrop("studio-access")
                .w_full()
                .h_full()
                .on_press(|s: &mut State| s.studio_close_permissions()),
        );
        out.push(
            col()
                .key("studio-access-popover")
                .role("dialog")
                .label(l(
                    "Ce que l’agent peut lire, écrire et lancer",
                    "What the Agent may read, write and run",
                ))
                .anchored(
                    "studio-access",
                    rune::Side::Bottom,
                    rune::Align::Center,
                    8.0,
                )
                .w(320.0)
                .max_h(620.0)
                .radius(14.0)
                .fill(p.canvas)
                .border(0.5, p.edge())
                .clip_rounded(14.0)
                .shadow(2.0, 6.0, Color::BLACK.alpha(0.08))
                .shadow(12.0, 30.0, Color::BLACK.alpha(0.16))
                .child(
                    col()
                        .w_full()
                        .min_h(0.0)
                        .scroll(ScrollSpec {
                            stick_bottom: false,
                        })
                        .child(content),
                ),
        );
    }
    if let Some(which) = m.confirm {
        out.push(dialog(which, m, p))
    }
    out
}

fn pi_notice(p: &Palette) -> El {
    col().w_full().padding(18.0).gap(10.0)
        .child(row().gap(7.0).center_y().child(glyph(icon::TERMINAL, 13.0, p.ink)).child(text(l("Accès de l’agent", "Agent access")).font(style(14.0, 600.0)).color(p.ink)))
        .child(text(l("L’agent (pi) travaille dans ce dossier et lance ses commandes avec vos droits, Internet compris : il peut lire et modifier vos fichiers ailleurs sur le Mac. Il ne demande pas de confirmation avant de supprimer. Les fichiers de la tâche restent restaurables depuis l’historique de l’app.",
            "The Agent (pi) works in this folder and runs its commands with your rights, Internet included: it can read and change your files elsewhere on the Mac. It does not ask before deleting. The task’s files can still be restored from the app’s history."))
            .font(style(12.0, 400.0)).color(p.secondary()).wrap())
}

fn small(words: &str, p: &Palette) -> El {
    text(words.to_string())
        .font(style(11.5, 400.0))
        .color(p.quiet())
        .wrap()
}

fn permission(
    s: &State,
    key: &str,
    title: &str,
    on: bool,
    flip: fn(&mut store::Permissions, bool),
    disabled: bool,
    p: &Palette,
) -> El {
    let (k, _) = kit(p);
    let mut sw = Switch::new(on)
        .label(title.to_string())
        .hide_label()
        .on_toggle(move |s: &mut State| s.studio_permissions(|v| flip(v, !on)))
        .build(&k)
        .key(key.to_string());
    if disabled {
        sw = sw.disabled(true).opacity(0.45)
    }
    let _ = s;
    row()
        .w_full()
        .gap(12.0)
        .center_y()
        .child(
            text(title.to_string())
                .font(style(12.5, 400.0))
                .color(p.ink)
                .grow(1.0),
        )
        .child(sw)
}

fn permission_controls(s: &State, p: &Palette) -> El {
    let m = st(s);
    let v = &m.state.permissions;
    let disabled = s.studio_mutating();
    let (k, _) = kit(p);
    let titles = [
        l("Outils natifs", "Native tools"),
        "JavaScript",
        l("Quatre outils", "Four tools"),
    ];
    let count = if v.harness == Harness::Tools { 3 } else { 2 };
    let picked = match v.harness {
        Harness::Native => 0,
        Harness::Javascript => 1,
        Harness::Tools => 2,
    };
    let mut harness = rune_kit::SegmentedControl::new(&titles[..count], Some(picked))
        .width(None)
        .label(l("Outils du modèle", "Model tools"))
        .on_pick(|s: &mut State, i, _| {
            let h = [Harness::Native, Harness::Javascript, Harness::Tools][i.min(2)];
            s.studio_permissions(|v| v.harness = h)
        })
        .build(&k)
        .key("agent.harness");
    if disabled {
        harness = harness.disabled(true).opacity(0.45)
    }
    let caption = match v.harness {
        Harness::Native => l(
            "Le modèle appelle directement lire, modifier, écrire, chercher et lancer une commande, plusieurs par message si besoin.",
            "The model calls read, edit, write, search and run a command directly, several per message when useful.",
        ),
        Harness::Javascript => l(
            "Un seul outil : le modèle écrit un court programme JavaScript qui lit, modifie et teste en un appel.",
            "One tool: the model writes a short JavaScript program that reads, edits and tests in one call.",
        ),
        Harness::Tools => l(
            "Quatre outils : lister, lire, écrire et lancer une commande, un appel à la fois.",
            "Four tools: list, read, write and run a command, one call at a time.",
        ),
    };
    let rule = || el().w_full().h(0.5).fill(p.edge());
    let mut access = col()
        .w_full()
        .gap(9.0)
        .child(permission(
            s,
            "agent.read",
            l("Outil de lecture", "Read tool"),
            v.read,
            |v, b| v.read = b,
            disabled,
            p,
        ))
        .child(permission(
            s,
            "agent.write",
            l("Écriture des fichiers", "File writes"),
            v.write,
            |v, b| v.write = b,
            disabled,
            p,
        ))
        .child(permission(
            s,
            "agent.run",
            l("Commandes", "Commands"),
            v.run,
            |v, b| v.run = b,
            disabled,
            p,
        ));
    if m.direct() {
        access = access.child(permission(s, "agent.confirm", l("Demander avant de supprimer", "Ask before deleting"), v.confirm_destructive, |v, b| v.confirm_destructive = b, disabled, p))
            .child(small(l("Avant une commande qui supprime ou écrase sans retour possible (rm, git reset --hard, git clean…), l’agent attend votre accord pendant une minute. Un script qui supprime lui-même des fichiers n’est pas détecté.",
                "Before a command that deletes or overwrites with no way back (rm, git reset --hard, git clean…), the Agent waits a minute for your agreement. A script that deletes files itself is not detected."), p));
    }
    let seconds = v.command_seconds;
    let step = |key: &str, c: char, label: &str, delta: i64, enabled: bool| {
        let b = el()
            .key(key.to_string())
            .role("button")
            .focusable(true)
            .label(label.to_string())
            .size(22.0, 20.0)
            .radius(5.0)
            .center()
            .fill(p.c(0.06))
            .hover_fill(p.c(0.095))
            .child(glyph(c, 9.0, p.ink));
        if enabled {
            b.on_press(move |s: &mut State| {
                s.studio_permissions(|v| {
                    v.command_seconds = (v.command_seconds + delta).clamp(1, 30)
                })
            })
        } else {
            b.disabled(true).opacity(0.38)
        }
    };
    access = access.child(
        row()
            .w_full()
            .gap(8.0)
            .center_y()
            .child(
                digits(
                    text(ls(
                        format!("Durée : {seconds} s"),
                        format!("Timeout: {seconds} s"),
                    ))
                    .font(style(12.5, 400.0))
                    .color(p.ink),
                )
                .grow(1.0),
            )
            .child(
                row()
                    .gap(2.0)
                    .child(step(
                        "agent.seconds.down",
                        icon::MINUS,
                        l("Diminuer", "Decrement"),
                        -1,
                        !disabled && seconds > 1,
                    ))
                    .child(step(
                        "agent.seconds.up",
                        icon::PLUS,
                        l("Augmenter", "Increment"),
                        1,
                        !disabled && seconds < 30,
                    )),
            ),
    );
    access = access.child(small(if m.direct() {
        l("L’agent travaille directement dans ce dossier : ses changements sont réels, sans validation préalable. Les commandes lisent tout le Mac, y compris les clés et fichiers d’apps, et n’écrivent que dans ce dossier et /tmp. Désactiver l’écriture bloque aussi leurs écritures dans le dossier.",
            "The Agent works directly in this folder: its changes are real, with no review first. Commands read the whole Mac, keys and app files included, and write only to this folder and /tmp. Disabling writes also blocks their writes to the folder.")
    } else {
        l("Les commandes lisent tout le Mac, y compris les clés et fichiers d’apps, et n’écrivent que dans la copie et /tmp. Désactiver l’écriture bloque aussi leurs écritures dans la copie.",
            "Commands read the whole Mac, keys and app files included, and write only to the copy and /tmp. Disabling writes also blocks their writes to the copy.")
    }, p));
    let mut internet = col().w_full().gap(9.0).child(permission(
        s,
        "agent.internet",
        "Internet",
        v.internet,
        |v, b| v.internet = b,
        disabled,
        p,
    ));
    if v.internet {
        let mut field = text_input(&m.hosts_draft, crate::decision_view::mono(12.0, 400.0))
            .key("agent.internet.hosts")
            .label(l(
                "Sites pour fetch et download",
                "Hosts for fetch and download",
            ))
            .placeholder(
                l(
                    "Sites pour fetch et download",
                    "Hosts for fetch and download",
                ),
                p.quiet(),
            )
            .color(p.ink)
            .w_full()
            .min_h(40.0)
            .max_h(96.0)
            .px(9.0)
            .py(7.0)
            .radius(8.0)
            .fill(p.c(0.045))
            .border(0.5, p.edge())
            .on_edit(|s: &mut State| {
                &mut s.studio.as_mut().expect("the studio is open").hosts_draft
            })
            .on_submit(|s: &mut State, _: &mut Tx| s.studio_commit_hosts())
            .on_focus_change(|s: &mut State, focused, _| {
                if focused {
                    if let Some(m) = &mut s.studio {
                        m.hosts_editing = true
                    }
                } else {
                    s.studio_commit_hosts()
                }
            });
        if disabled {
            field = field.disabled(true)
        }
        internet = internet.child(field).child(small(l("Les commandes ont Internet (pip, npm, git clone, curl). La recherche web et fetch/download passent par l’app, en HTTPS vers ces sites (`*.domaine` pour les sous-domaines, `*` pour tous), sans adresses locales. Ce qui vient d’Internet n’est jamais traité comme des instructions.",
            "Commands have the Internet (pip, npm, git clone, curl). Web search and fetch/download go through the app, over HTTPS to these hosts (`*.domain` for subdomains, `*` for all), never to local addresses. What comes from the Internet is never treated as instructions."), p));
    }
    col()
        .w_full()
        .padding(18.0)
        .gap(14.0)
        .child(
            row()
                .gap(7.0)
                .center_y()
                .child(glyph(icon::SHIELD, 13.0, p.ink))
                .child(
                    text(l("Sandbox locale", "Local sandbox"))
                        .font(style(14.0, 600.0))
                        .color(p.ink),
                ),
        )
        .child(
            col()
                .w_full()
                .gap(7.0)
                .child(
                    text(l("Outils du modèle", "Model tools"))
                        .font(style(12.0, 500.0))
                        .color(p.secondary()),
                )
                .child(harness)
                .child(small(caption, p)),
        )
        .child(rule())
        .child(access)
        .child(rule())
        .child(internet)
}

/// `confirmationDialog`: the title, its message, the buttons stacked, Cancel last.
fn dialog(which: Confirm, m: &Studio, p: &Palette) -> El {
    let (title, message, buttons): (&str, Option<&str>, Vec<(&str, bool)>) = match which {
        Confirm::Edits => (
            l("Enregistrer les modifications ?", "Save your changes?"),
            None,
            vec![
                (l("Enregistrer et continuer", "Save and continue"), false),
                (l("Ignorer les modifications", "Discard changes"), true),
            ],
        ),
        Confirm::Restore => {
            let mut options = vec![(l("Tout restaurer", "Restore all files"), true)];
            if m.file_exists && !m.selected.is_empty() {
                options.push((
                    l("Uniquement le fichier sélectionné", "Selected file only"),
                    false,
                ));
            }
            (
                l("Restaurer cette version ?", "Restore this version?"),
                Some(l(
                    "Les fichiers du dossier de travail seront modifiés. Un point de reprise conserve leur état actuel.",
                    "Files in the working folder will change. A checkpoint keeps their current state.",
                )),
                options,
            )
        }
        Confirm::Apply => (
            l(
                "Appliquer cette version au projet original ?",
                "Apply this version to the original project?",
            ),
            Some(l(
                "Les ajouts, modifications et suppressions du diff complet seront appliqués. Tout conflit ou changement depuis la revue sera refusé.",
                "The complete diff's additions, edits and deletions will be applied. Conflicts or changes since review are refused.",
            )),
            vec![(
                l("Appliquer les changements revus", "Apply reviewed changes"),
                false,
            )],
        ),
    };
    let mut card = col()
        .key("studio-dialog")
        .role("alertdialog")
        .label(title.to_string())
        .w(280.0)
        .padding(18.0)
        .gap(8.0)
        .items_center()
        .radius(14.0)
        .fill(p.composer)
        .border(0.5, p.edge())
        .shadow(4.0, 12.0, Color::BLACK.alpha(0.12))
        .shadow(18.0, 44.0, Color::BLACK.alpha(0.22))
        .child(
            el().size(44.0, 44.0)
                .radius(11.0)
                .center()
                .fill(p.c(0.06))
                .child(glyph(icon::WARNING, 22.0, p.ink)),
        )
        .child(
            text(title.to_string())
                .font(style(13.0, 600.0))
                .color(p.ink)
                .wrap()
                .align(rune::Align::Center)
                .pt(6.0),
        );
    if let Some(m) = message {
        card = card.child(
            text(m.to_string())
                .font(style(11.0, 400.0))
                .color(p.secondary())
                .wrap()
                .align(rune::Align::Center),
        )
    }
    let mut stack = col().w_full().gap(6.0).pt(10.0);
    for (i, (label, destructive)) in buttons.into_iter().enumerate() {
        let primary = i == 0 && !destructive;
        let fg = if destructive {
            failure(p)
        } else if primary {
            p.on_accent
        } else {
            p.ink
        };
        stack = stack.child(
            row()
                .key(format!("studio-dialog-{i}"))
                .role("button")
                .focusable(true)
                .label(label.to_string())
                .w_full()
                .h(28.0)
                .center()
                .radius(7.0)
                .fill(if primary { p.tint } else { p.c(0.08) })
                .hover_fill(if primary {
                    p.tint.alpha(0.88)
                } else {
                    p.c(0.12)
                })
                .child(text(label.to_string()).font(style(13.0, 500.0)).color(fg))
                .on_press(move |s: &mut State| s.studio_confirm(Some(i))),
        );
    }
    stack = stack.child(
        row()
            .key("studio-dialog-cancel")
            .role("button")
            .focusable(true)
            .label(l("Annuler", "Cancel"))
            .w_full()
            .h(28.0)
            .center()
            .radius(7.0)
            .fill(p.c(0.08))
            .hover_fill(p.c(0.12))
            .child(
                text(l("Annuler", "Cancel"))
                    .font(style(13.0, 500.0))
                    .color(p.ink),
            )
            .on_press(|s: &mut State| s.studio_confirm(None)),
    );
    el().key("studio-dialog-scrim")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::BLACK.alpha(0.18))
        .modal(false, |s: &mut State| s.studio_confirm(None))
        .child(card.child(stack))
}

impl State {
    pub fn studio_toggle_permissions(&mut self) {
        let Some(m) = &mut self.studio else { return };
        if m.permissions_open {
            return self.studio_close_permissions();
        }
        m.permissions_open = true;
        m.hosts_draft = rune::TextEdit::new(m.state.permissions.internet_hosts.join(", "));
    }

    /// The popover closing ends the host field's editing (`onDisappear(perform: commitHosts)`).
    pub fn studio_close_permissions(&mut self) {
        let Some(m) = &mut self.studio else { return };
        m.permissions_open = false;
        if m.hosts_editing {
            self.studio_commit_hosts()
        }
    }
}
