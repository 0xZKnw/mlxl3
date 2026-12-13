//! `WorkspaceManagerView`: Projects, Documents and Profiles, with the passage sheet
//! (`DocumentSourceView`, its text; the PDF page view is not ported).

use rune::tok::TextStyle;
use rune::{El, PopupItem, PopupMenu, ScrollSpec, TextEdit, Tx, col, el, row, text, text_input};
use serde_json::{Value, json};

use crate::documents::{self, Excerpt};
use crate::i18n::l;
use crate::models_view::{Notice, notice};
use crate::settings::{button, quiet_button, section, setting};
use crate::view::{Palette, glyph, icon, row_button, style};
use crate::{Page, State};

const BACK: char = '\u{EAB5}';
const DOC: char = '\u{EA7B}';
const TRASH: char = '\u{EA81}';
const NEW_FILE: char = '\u{EA7F}';

fn field(
    edit: &TextEdit,
    key: &str,
    label: &str,
    width: f32,
    at: fn(&mut State) -> &mut TextEdit,
    p: &Palette,
) -> El {
    text_input(edit, style(13.0, 400.0))
        .key(key.to_string())
        .label(label.to_string())
        .placeholder(label.to_string(), p.quiet())
        .color(p.ink)
        .w(width)
        .px(10.0)
        .py(6.0)
        .radius(8.0)
        .fill(p.c(0.04))
        .border(0.5, p.edge())
        .single_line()
        .h(30.0)
        .on_edit(at)
}

fn primary(key: &str, label: &str, enabled: bool, act: fn(&mut State), p: &Palette) -> El {
    let b = row()
        .key(key.to_string())
        .role("button")
        .focusable(true)
        .label(label.to_string())
        .h(30.0)
        .px(14.0)
        .center_y()
        .radius(8.0)
        .fill(p.ink)
        .child(
            text(label.to_string())
                .font(style(13.0, 500.0))
                .color(p.canvas),
        );
    if enabled {
        b.on_press(move |s: &mut State| act(s))
    } else {
        b.disabled(true).opacity(0.4)
    }
}

fn empty(icon_: char, title: &str, detail: Option<&str>, p: &Palette) -> El {
    let mut c = col()
        .w_full()
        .items_center()
        .gap(8.0)
        .py(28.0)
        .px(20.0)
        .radius(14.0)
        .fill(p.c(0.03))
        .border(0.5, p.edge())
        .child(glyph(icon_, 20.0, p.quiet()))
        .child(
            text(title.to_string())
                .font(style(14.0, 600.0))
                .color(p.ink),
        );
    if let Some(d) = detail {
        c = c.child(
            text(d.to_string())
                .font(style(12.5, 400.0))
                .color(p.secondary())
                .wrap()
                .align(rune::Align::Center),
        )
    }
    c
}

fn name_of(v: &Value) -> String {
    v["name"].as_str().unwrap_or_default().to_string()
}

pub fn window(s: &State, p: &Palette) -> El {
    let titles = [
        l("Projets", "Projects"),
        l("Documents", "Documents"),
        l("Profils", "Profiles"),
    ];
    let icons = [icon::FOLDER, DOC, icon::SLIDERS];
    let mut nav = col().key("projects-nav").w_full().px(8.0).gap(1.0);
    for i in 0..3 {
        let on = s.projects_page.tab == i;
        let badge = match i {
            0 => s.project_objects().len(),
            2 => s.profile_objects().len(),
            _ => 0,
        };
        let mut r = crate::view::nav_row(format!("projects-tab-{i}"), icons[i], titles[i], on, p)
            .on_press(move |s: &mut State| s.projects_page.tab = i);
        if badge > 0 {
            r = r.child(
                text(badge.to_string())
                    .font(style(11.0, 500.0))
                    .color(p.quiet()),
            )
        }
        nav = nav.child(r);
    }
    let back = row_button("projects-back".into(), p, false, 7.0)
        .w_full()
        .label(l("Retour", "Back"))
        .h(30.0)
        .pl(9.0)
        .pr(10.0)
        .gap(9.0)
        .on_press(|s: &mut State| s.page = Page::Agent)
        .child(el().w(18.0).center().child(glyph(BACK, 12.0, p.quiet())))
        .child(
            text(l("Retour", "Back"))
                .font(style(13.0, 400.0))
                .color(p.secondary())
                .grow(1.0),
        )
        .child(text("esc").font(style(11.0, 400.0)).color(p.quiet()));
    let sidebar = col()
        .key("projects-sidebar")
        .role("navigation")
        .w(crate::settings::sidebar_width(s))
        .h_full()
        .fill(p.sidebar)
        .child(
            row()
                .w_full()
                .px(17.0)
                .pt(42.0)
                .pb(16.0)
                .gap(8.0)
                .center_y()
                .window_drag()
                .child(
                    text(l("Projets", "Projects"))
                        .font(style(15.0, 600.0).tracking(-0.2))
                        .color(p.ink),
                ),
        )
        .child(
            col()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(nav),
        )
        .child(row().w_full().px(8.0).pt(4.0).pb(10.0).child(back));
    let tab = s.projects_page.tab;
    let detail = match tab {
        1 => l("Documents du projet.", "Project documents."),
        2 => l(
            "Réglages de génération enregistrés.",
            "Saved generation settings.",
        ),
        _ => l(
            "Instructions et documents par projet.",
            "Instructions and documents by project.",
        ),
    };
    let mut body = col().w_full().gap(22.0).child(
        col()
            .gap(6.0)
            .child(
                text(titles[tab].to_string())
                    .font(style(27.0, 600.0).tracking(-0.48))
                    .color(p.ink),
            )
            .child(
                text(detail.to_string())
                    .font(style(13.5, 400.0))
                    .color(p.secondary())
                    .wrap(),
            ),
    );
    if s.generating() {
        body = body.child(notice(
            Notice::Info,
            l(
                "Les modifications seront disponibles à la fin de la génération.",
                "Editing becomes available when generation finishes.",
            ),
            p,
        ));
    }
    let mut content = match tab {
        1 => library(s, p),
        2 => profiles(s, p),
        _ => project(s, p),
    };
    if s.generating() {
        content = content.disabled(true)
    }
    body = body.child(content);
    let column = col()
        .key(format!("projects-column-{tab}"))
        .grow(1.0)
        .h_full()
        .min_w(0.0)
        .items_center()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(body.max_w(760.0).px(32.0).pt(42.0).pb(40.0));
    let mut w = row()
        .key("projects-window")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .child(sidebar)
        .child(el().w(0.5).h_full().fill(p.c(0.085 * 0.7)))
        .child(column);
    if let Some(source) = &s.projects_page.source {
        w = w.child(source_sheet(source, p, s.projects_page.search_mark.clone()))
    }
    w
}

fn picker(
    key: &'static str,
    label: &str,
    title: String,
    p: &Palette,
    open: impl Fn(&State) -> PopupMenu + 'static,
    pick: fn(&mut State, &str),
) -> El {
    row()
        .key(key)
        .role("button")
        .focusable(true)
        .label(label.to_string())
        .h(28.0)
        .px(10.0)
        .gap(6.0)
        .center_y()
        .radius(7.0)
        .fill(p.c(0.045))
        .border(0.5, p.edge())
        .max_w(240.0)
        .child(
            text(title)
                .font(style(13.0, 400.0))
                .color(p.ink)
                .truncate()
                .shrink(),
        )
        .child(glyph(icon::CHEVRON, 8.0, p.quiet()))
        .on_press(move |s: &mut State, tx: &mut Tx| {
            tx.popup_menu(open(s), key, move |s: &mut State, picked, _| {
                if let Some(id) = picked {
                    pick(s, id)
                }
            })
        })
}

fn project(s: &State, p: &Palette) -> El {
    let current = s.current_project();
    let active = picker(
        "project-active",
        l("Projet actif", "Active project"),
        current
            .as_ref()
            .map_or_else(|| l("Sans projet", "No project").to_string(), name_of),
        p,
        |s| {
            let mut m = PopupMenu::new().item(
                PopupItem::new("-", l("Sans projet", "No project")).checked(s.project.is_none()),
            );
            for v in s.project_objects() {
                let id = v["id"].as_str().unwrap_or_default().to_string();
                m = m.item(
                    PopupItem::new(id.clone(), name_of(&v))
                        .checked(s.project.as_deref() == Some(id.as_str())),
                );
            }
            m
        },
        |s, id| s.choose_project((id != "-").then(|| id.to_string())),
    );
    let blank = s.projects_page.project_name.text.trim().is_empty();
    let create = row()
        .gap(8.0)
        .center_y()
        .child(
            field(
                &s.projects_page.project_name,
                "project-new-name",
                l("Nom du nouveau projet", "New project name"),
                220.0,
                |s| &mut s.projects_page.project_name,
                p,
            )
            .on_submit(|s: &mut State, _: &mut Tx| create_project(s)),
        )
        .child(primary(
            "project-create",
            l("Créer", "Create"),
            !blank,
            create_project,
            p,
        ));
    let mut out = col().w_full().gap(22.0).child(section(
        l("Projet actif", "Active project"),
        icon::FOLDER,
        None,
        vec![
            setting(
                l("Projet actif", "Active project"),
                Some(l(
                    "Les nouvelles conversations y sont rangées.",
                    "New conversations are filed under it.",
                )),
                None,
                active,
                p,
            ),
            setting(l("Nouveau projet", "New project"), None, None, create, p),
        ],
        p,
    ));
    if let Some(project) = current {
        let id = project["id"].as_str().unwrap_or_default().to_string();
        let profile = project["profileID"].as_str().and_then(|pid| {
            s.profile_objects().into_iter().find(|v| {
                v["id"]
                    .as_str()
                    .is_some_and(|i| i.eq_ignore_ascii_case(pid))
            })
        });
        let profile_picker = picker(
            "project-profile",
            l("Profil à l’ouverture", "Profile on opening"),
            profile.as_ref().map_or_else(
                || l("Réglages actuels", "Current settings").to_string(),
                name_of,
            ),
            p,
            |s| {
                let current = s
                    .current_project()
                    .and_then(|v| v["profileID"].as_str().map(str::to_string));
                let mut m = PopupMenu::new().item(
                    PopupItem::new("-", l("Réglages actuels", "Current settings"))
                        .checked(current.is_none()),
                );
                for v in s.profile_objects() {
                    let id = v["id"].as_str().unwrap_or_default().to_string();
                    m = m.item(
                        PopupItem::new(id.clone(), name_of(&v))
                            .checked(current.as_deref() == Some(id.as_str())),
                    );
                }
                m
            },
            |s, id| s.update_project("profileID", if id == "-" { Value::Null } else { json!(id) }),
        );
        let remove = button("project-remove", l("Retirer", "Remove"), None, p)
            .focusable(true)
            .label(l("Retirer ce projet", "Remove this project").to_string())
            .on_press(move |s: &mut State| s.delete_project(&id));
        out = out.child(section(l("Instructions et profil", "Instructions and profile"), icon::COMMAND,
            Some(l("Retirer le projet conserve ses conversations dans « Sans projet ». Les extraits déjà cités restent dans l’historique.",
                "Removing a project keeps its conversations under No project. Previously cited excerpts remain in history.")), vec![
            setting(l("Nom", "Name"), None, None, field(&s.projects_page.name, "project-name", l("Nom", "Name"), 280.0, |s| &mut s.projects_page.name, p), p),
            col().w_full().gap(8.0)
                .child(text(l("Instructions propres à ce projet", "Instructions for this project")).font(style(13.0, 500.0)).color(p.ink))
                .child(text_input(&s.projects_page.instructions, style(13.0, 400.0)).key("project-instructions").label(l("Instructions propres à ce projet", "Instructions for this project").to_string())
                    .color(p.ink).w_full().min_h(120.0).padding(8.0).radius(8.0).fill(p.c(0.045)).border(0.5, p.edge())
                    .on_edit(|s: &mut State| &mut s.projects_page.instructions)),
            col().w_full().gap(6.)
                .child(text(l("Mémoire du projet", "Project memory")).font(style(13., 500.)).color(p.ink))
                .child(text(l("Une note par ligne. Jusqu’à trois notes liées à la question sont ajoutées au contexte de ce projet.", "One note per line. Up to three matching notes are added to this project’s context.")).font(style(12.,400.)).color(p.secondary()).wrap())
                .child(text_input(&s.projects_page.notes, style(13.,400.)).key("project-notes").label(l("Mémoire du projet","Project memory"))
                    .color(p.ink).w_full().min_h(85.).padding(8.).radius(8.).fill(p.c(0.045)).border(0.5,p.edge())
                    .on_edit(|s:&mut State| &mut s.projects_page.notes)),
            setting(l("Profil à l’ouverture", "Profile on opening"), None, None, profile_picker, p),
            setting(l("Retirer ce projet", "Remove this project"), None, None, remove, p),
        ], p));
    } else if s.project_objects().is_empty() {
        out = out.child(empty(
            icon::FOLDER,
            l("Aucun projet", "No projects yet"),
            Some(l(
                "Un projet regroupe des conversations, des instructions et des documents.",
                "A project groups conversations, instructions and documents.",
            )),
            p,
        ));
    }
    out
}

fn create_project(s: &mut State) {
    let name = s.projects_page.project_name.text.clone();
    if name.trim().is_empty() {
        return;
    }
    s.add_project(&name);
    s.projects_page.project_name = TextEdit::new("");
}

fn save_profile(s: &mut State) {
    let name = s.projects_page.profile_name.text.clone();
    if name.trim().is_empty() {
        return;
    }
    s.save_profile(&name);
    s.projects_page.profile_name = TextEdit::new("");
}

fn profiles(s: &State, p: &Palette) -> El {
    let blank = s.projects_page.profile_name.text.trim().is_empty();
    let save = row()
        .gap(8.0)
        .center_y()
        .child(
            field(
                &s.projects_page.profile_name,
                "profile-new-name",
                l("Nom du profil", "Profile name"),
                220.0,
                |s| &mut s.projects_page.profile_name,
                p,
            )
            .on_submit(|s: &mut State, _: &mut Tx| save_profile(s)),
        )
        .child(primary(
            "profile-save",
            l("Enregistrer", "Save"),
            !blank,
            save_profile,
            p,
        ));
    let mut out = col().w_full().gap(22.0).child(section(l("Nouveau profil", "New profile"), icon::PLUS,
        Some(l("Enregistrez le modèle, le contexte, l’instruction, l’échantillonnage et le schéma JSON actuels.",
            "Save the current model, context, instruction, sampling settings and JSON schema.")),
        vec![setting(l("Réglages actuels", "Current settings"), None, None, save, p)], p));
    let list = s.profile_objects();
    if list.is_empty() {
        out = out.child(empty(
            icon::SLIDERS,
            l("Aucun profil enregistré", "No saved profiles"),
            Some(l(
                "Nommez vos réglages actuels ci-dessus pour les réutiliser dans vos conversations.",
                "Name your current settings above to reuse them in conversations.",
            )),
            p,
        ));
    } else {
        let rows = list
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let (a, b) = (
                    v["id"].as_str().unwrap_or_default().to_string(),
                    v["id"].as_str().unwrap_or_default().to_string(),
                );
                let model = v["model"]
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| l("Modèle actuel", "Current model").into());
                setting(
                    &name_of(v),
                    Some(&model),
                    None,
                    row()
                        .gap(6.0)
                        .center_y()
                        .child(
                            button(
                                &format!("profile-apply-{i}"),
                                l("Appliquer", "Apply"),
                                None,
                                p,
                            )
                            .focusable(true)
                            .on_press(move |s: &mut State| s.apply_profile(&a)),
                        )
                        .child(
                            quiet_button(&format!("profile-delete-{i}"), "", Some(TRASH), p)
                                .focusable(true)
                                .label(l("Supprimer le profil", "Delete profile").to_string())
                                .help(l("Supprimer le profil", "Delete profile"))
                                .on_press(move |s: &mut State| s.delete_profile(&b)),
                        ),
                    p,
                )
            })
            .collect();
        out = out.child(section(
            l("Profils enregistrés", "Saved profiles"),
            icon::SLIDERS,
            None,
            rows,
            p,
        ));
    }
    out
}

fn library(s: &State, p: &Palette) -> El {
    let Some(project) = s.project.clone() else {
        return col()
            .w_full()
            .gap(12.0)
            .child(empty(
                icon::FOLDER,
                l("Choisissez un projet", "Choose a project"),
                Some(l(
                    "Les documents restent associés à leur projet.",
                    "Documents remain associated with their project.",
                )),
                p,
            ))
            .child(row().w_full().justify_center().child(primary(
                "documents-projects",
                l("Voir les projets", "View projects"),
                true,
                |s| s.projects_page.tab = 0,
                p,
            )));
    };
    let docs = s.project_documents(&project);
    let importing = s.projects_page.importing.is_some();
    let mut add = button(
        "documents-add-files",
        l("Ajouter des fichiers", "Add files"),
        Some(NEW_FILE),
        p,
    )
    .focusable(true);
    let mut folder = button(
        "documents-add-folder",
        l("Ajouter un dossier", "Add folder"),
        Some(icon::FOLDER_ADD),
        p,
    )
    .focusable(true);
    if importing {
        add = add.disabled(true).opacity(0.45);
        folder = folder.disabled(true).opacity(0.45)
    } else {
        add = add.on_press(|s: &mut State| s.choose_library_files(false));
        folder = folder.on_press(|s: &mut State| s.choose_library_files(true))
    }
    let mut bar = row().w_full().gap(8.0).center_y().child(add).child(folder);
    if importing {
        bar = bar.child(
            text(l("Import…", "Importing…"))
                .font(style(12.0, 400.0))
                .color(p.quiet()),
        )
    }
    bar = bar.child(el().grow(1.0)).child(
        text(format!("{} / {}", docs.len(), documents::MAXIMUM_DOCUMENTS))
            .font(style(12.0, 400.0))
            .color(p.quiet())
            .help(l(
                "Documents du projet, sur 128 au maximum",
                "Project documents, out of 128 at most",
            )),
    );
    let search = row()
        .w_full()
        .gap(7.0)
        .center_y()
        .px(10.0)
        .h(30.0)
        .radius(8.0)
        .fill(p.c(0.04))
        .border(0.5, p.edge())
        .child(glyph(icon::SEARCH, 12.0, p.quiet()))
        .child(
            text_input(&s.projects_page.query, style(13.0, 400.0))
                .key("documents-query")
                .label(l("Rechercher un passage…", "Find a passage…").to_string())
                .placeholder(
                    l("Rechercher un passage…", "Find a passage…").to_string(),
                    p.quiet(),
                )
                .color(p.ink)
                .single_line()
                .grow(1.0)
                .on_edit(|s: &mut State| &mut s.projects_page.query),
        );
    let mut out = col().w_full().gap(16.0).child(bar).child(search)
        .child(text(l("Recherche locale par mots. Les passages pertinents sont joints à chaque question ; vérifiez les citations dans la réponse.",
            "Local keyword search. Relevant passages accompany each question; verify the citations in the answer.")).font(style(12.0, 400.0)).color(p.quiet()).wrap());
    let query = s.projects_page.query.text.trim().to_string();
    if query.is_empty() {
        if docs.is_empty() {
            out = out.child(empty(
                DOC,
                l("Aucun document", "No documents yet"),
                Some(l(
                    "Ajoutez des fichiers pour que leurs passages accompagnent vos questions.",
                    "Add files so their passages accompany your questions.",
                )),
                p,
            ));
        } else {
            let mut list = col()
                .w_full()
                .px(14.0)
                .py(4.0)
                .radius(14.0)
                .fill(p.c(0.03))
                .border(0.5, p.edge());
            for (i, d) in docs.iter().enumerate() {
                let id = d.id.clone();
                list = list.child(
                    row()
                        .w_full()
                        .gap(9.0)
                        .py(6.0)
                        .center_y()
                        .child(el().w(18.0).center().child(glyph(DOC, 13.0, p.quiet())))
                        .child(
                            text(d.file_name.clone())
                                .font(style(13.0, 400.0))
                                .color(p.ink)
                                .truncate_middle()
                                .grow(1.0)
                                .shrink(),
                        )
                        .child(
                            quiet_button(&format!("document-remove-{i}"), "", Some(TRASH), p)
                                .focusable(true)
                                .label(
                                    l("Retirer de la bibliothèque", "Remove from library")
                                        .to_string(),
                                )
                                .help(l("Retirer de la bibliothèque", "Remove from library"))
                                .on_press(move |s: &mut State| s.remove_document(&id)),
                        ),
                );
            }
            out = out.child(list);
        }
    } else {
        let results = documents::search(&s.projects_page.query.text, &docs, 8);
        if results.is_empty() {
            out = out.child(empty(
                icon::SEARCH,
                l("Aucun passage correspondant.", "No matching passage."),
                None,
                p,
            ));
        } else {
            let mut list = col()
                .w_full()
                .radius(14.0)
                .fill(p.c(0.03))
                .border(0.5, p.edge());
            for (i, r) in results.into_iter().enumerate() {
                let shown = r.clone();
                list = list.child(
                    col()
                        .key(format!("passage-{i}"))
                        .role("button")
                        .focusable(true)
                        .label(r.label())
                        .w_full()
                        .gap(5.0)
                        .px(14.0)
                        .py(12.0)
                        .hover_fill(p.c(0.045))
                        .on_press(move |s: &mut State| s.projects_page.source = Some(shown.clone()))
                        .child(text(r.label()).font(style(13.0, 600.0)).color(p.ink))
                        .child(
                            text(r.text.trim().to_string())
                                .font(style(12.5, 400.0))
                                .color(p.secondary())
                                .wrap()
                                .max_lines(4),
                        ),
                );
            }
            out = out.child(list);
        }
    }
    out
}

/// `DocumentSourceView`: the excerpt as it was cited.
pub fn source_sheet(source: &Excerpt, p: &Palette, mark: Option<std::ops::Range<usize>>) -> El {
    let mut body = text(source.text.clone())
        .font(TextStyle::new(13.0, 400.0))
        .color(p.ink)
        .wrap()
        .selectable(true);
    if let Some(range) = mark
        .clone()
        .filter(|r| source.text.get(r.clone()).is_some())
    {
        body = body.text_highlight(
            rune::TextHighlight::new(range, p.tint.alpha(0.35)).key("document-match"),
        );
    }
    let panel = col()
        .key("source-sheet")
        .w(720.0)
        .h(560.0)
        .padding(24.0)
        .gap(14.0)
        .radius(14.0)
        .fill(p.canvas)
        .border(0.5, p.edge())
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text(source.label())
                        .font(style(13.0, 600.0))
                        .color(p.ink)
                        .grow(1.0)
                        .shrink()
                        .truncate(),
                )
                .child(
                    button("source-close", l("Fermer", "Close"), None, p)
                        .focusable(true)
                        .on_press(|s: &mut State| close_source(s)),
                ),
        )
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .key("source-scroll").child(body),
        )
        .child(
            text(if mark.is_some(){l("Résultat dans la copie importée.","Match in the imported copy.")} else {l(
                "Extrait conservé au moment de la réponse. Le fichier original peut avoir changé.",
                "Excerpt saved with the answer. The original file may have changed.",
            )})
            .font(style(12.0, 400.0))
            .color(p.quiet()),
        );
    el().key("source-scrim")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .fill(rune::Color::BLACK.alpha(0.28))
        .on_press(|s: &mut State| close_source(s))
        .child(
            row()
                .absolute(0.0, 0.0)
                .w_full()
                .h_full()
                .justify_center()
                .center_y()
                .child(panel.on_press(|_: &mut State| {})),
        )
}

fn close_source(s: &mut State) {
    s.projects_page.search_mark = None;
    s.projects_page.source = None;
    s.cited = None
}

/// The sources chips under a message (`message.sources`).
pub fn chips(sources: &[Excerpt], key: &str, p: &Palette) -> El {
    let mut r = row()
        .key(format!("sources-{key}"))
        .gap(6.0)
        .w_full()
        .flex_wrap();
    for (i, e) in sources.iter().enumerate() {
        let shown = e.clone();
        r = r.child(
            row()
                .key(format!("source-{key}-{i}"))
                .role("button")
                .focusable(true)
                .label(e.label())
                .h(26.0)
                .px(10.0)
                .gap(5.0)
                .center_y()
                .radius(13.0)
                .border(0.5, p.edge())
                .hover_fill(p.c(0.045))
                .on_press(move |s: &mut State| s.cited = Some(shown.clone()))
                .child(glyph(DOC, 11.0, p.secondary()))
                .child(
                    text(e.label())
                        .font(style(11.5, 500.0))
                        .color(p.ink)
                        .truncate(),
                ),
        );
    }
    r
}

/// A message's `sources`.
pub fn message_sources(m: &crate::store::Message) -> Vec<Excerpt> {
    Excerpt::list(m.extra.get("sources"))
}
