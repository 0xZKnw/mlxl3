//! The Decision page (`DecisionWorkspaceView` and its parts in `DecisionStudio.swift`).

type SecretToggle = (bool, fn(&mut State));

use rune::tok::TextStyle;
use rune::{
    El, Family, Pixels, PopupItem, PopupMenu, ScrollSpec, Span, TextEdit, Tx, col, el, row, text,
    text_input,
};
use rune_kit::{SegmentedControl, Spinner};
use serde_json::{Map, Value};

use crate::State;
use crate::decision::{self, Engine, Kind, MediaKind, Outcome, Tab, Target};
use crate::i18n::l;
use crate::models_view::{
    Look, Notice, button, card, digits, icon_button, notice, section_title, success,
};
use crate::view::{Palette, glyph, kit, style};

mod icon {
    pub const PLAY: char = '\u{EB2C}';
    pub const MIC: char = '\u{EC1C}';
    pub const STOP: char = '\u{EBA5}';
    pub const EYE: char = '\u{F0208}';
    pub const EYE_CLOSED: char = '\u{F0209}';
    pub const COPY: char = '\u{EBCC}';
    pub const SERVER: char = '\u{EB50}';
    pub const LINK: char = '\u{EB15}';
    pub const CHECK: char = '\u{EAB2}';
    pub const CLOSE: char = '\u{EA76}';
    pub const EJECT: char = '\u{F01EA}';
    pub const CLIP: char = '\u{F03E2}';
    pub const WAVE: char = '\u{F147D}';
    pub const PHOTO: char = '\u{F0976}';
    pub const MINUS: char = '\u{F0376}';
    pub const ADD: char = '\u{EA60}';
    pub const DOWN: char = '\u{EAB4}';
    pub const RIGHT: char = '\u{EAB6}';
    pub const DOWNLOAD: char = '\u{EBFC}';
    pub const CHECKLIST: char = '\u{EAB3}';
}

/// OpenMono at the bundled style `StudioFonts.style(for:)` picks: one step heavier, Regular
/// for light weights, Bold at most.
pub(crate) fn mono(size: f32, weight: f32) -> TextStyle {
    TextStyle::new(size, mono_weight(weight)).family(Family::Named("OpenMono"))
}

pub(crate) fn mono_weight(weight: f32) -> f32 {
    if weight < 350.0 {
        400.0
    } else if weight < 450.0 {
        500.0
    } else if weight < 550.0 {
        600.0
    } else {
        700.0
    }
}

/// The page: header, then the empty state or the model bar and the tab, then the error.
pub fn page(s: &State, p: &Palette) -> El {
    let d = &s.decision;
    let mut header = row().w_full().gap(16.0).center_y().child(
        col()
            .grow(1.0)
            .shrink()
            .gap(6.0)
            .child(
                text(l("Décision", "Decision"))
                    .font(style(26.0, 600.0).tracking(-0.5))
                    .color(p.ink)
                    .role("heading"),
            )
            .child(
                text(l(
                    "Réponses typées et calibrées en une passe, sans texte généré.",
                    "Typed, calibrated answers in one pass, with no generated text.",
                ))
                .font(style(13.5, 400.0))
                .color(p.secondary())
                .wrap(),
            ),
    );
    if !d.models.is_empty() {
        let pick = SegmentedControl::new(
            &["Playground", "Server"],
            Some(if d.tab == Tab::Server { 1 } else { 0 }),
        )
        .width(Some(200.0))
        .label(l("Vue", "View"))
        .on_pick(|s: &mut State, i, _| {
            s.decision_set_tab(if i == 1 { Tab::Server } else { Tab::Playground })
        })
        .build(&kit(p).0)
        .key("decision.tab");
        header = header.child(pick);
    }
    let mut c = col()
        .w_full()
        .max_w(900.0)
        .px(32.0)
        .pt(20.0)
        .pb(36.0)
        .gap(18.0)
        .child(header);
    if d.models.is_empty() {
        c = c.child(empty(p));
    } else {
        c = c.child(model_bar(s, p));
        c = c.child(if d.tab == Tab::Server {
            server(s, p)
        } else {
            playground(s, p)
        });
    }
    if let Some(e) = &d.error {
        c = c.child(notice(Notice::Error, e, p).key("decision.error"))
    }
    col()
        .key("decision-page")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .items_center()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(c)
}

/// `openRecommendedModel`: its Hugging Face page in Models, ready to download.
fn open_recommended(s: &mut State, i: usize) {
    let Some(m) = crate::models::FAMILIES
        .iter()
        .find(|(id, _)| *id == "Decision")
        .and_then(|(_, ms)| ms.get(i))
    else {
        return;
    };
    s.open_models();
    s.models_tab(crate::models::Tab::Hub);
    s.hub_open(m.id, Some(m.revision), m.preferred_variant);
}

fn choose_folder(s: &mut State) {
    if let Some(path) = crate::macos::pick_folder(l("Ajouter", "Add"), false) {
        s.decision_add_folder(&path);
    }
}

/// `DecisionEmptyView`.
fn empty(p: &Palette) -> El {
    let models = crate::models::FAMILIES
        .iter()
        .find(|(id, _)| *id == "Decision")
        .map(|(_, ms)| *ms)
        .unwrap_or(&[]);
    let mut cards = row().gap(12.0);
    for (i, m) in models.iter().enumerate() {
        let symbol = if m.symbol == "waveform" {
            icon::WAVE
        } else {
            icon::CHECKLIST
        };
        cards = cards.child(
            row()
                .key(format!("decision.download.{}", m.title))
                .role("button")
                .focusable(true)
                .label(format!("{} {}", l("Télécharger", "Download"), m.title))
                .help(format!("{}{}", l("Télécharger ", "Download "), m.id))
                .w(300.0)
                .padding(12.0)
                .gap(12.0)
                .center_y()
                .radius(12.0)
                .fill(p.c(0.03))
                .border(0.5, p.edge())
                .hover_fill(p.c(0.07))
                .press_fill(p.c(0.11))
                .child(
                    el().size(38.0, 38.0)
                        .center()
                        .radius(10.0)
                        .fill(p.c(0.055))
                        .child(glyph(symbol, 17.0, p.ink)),
                )
                .child(
                    col()
                        .gap(3.0)
                        .shrink()
                        .child(
                            text(m.title.to_string())
                                .font(style(14.0, 600.0))
                                .color(p.ink),
                        )
                        .child(
                            text(m.parameters.to_string())
                                .font(style(12.0, 400.0))
                                .color(p.secondary())
                                .truncate(),
                        ),
                )
                .child(el().grow(1.0).min_w(8.0))
                .child(glyph(icon::DOWNLOAD, 15.0, p.secondary()))
                .on_press(move |s: &mut State| open_recommended(s, i)),
        );
    }
    card(p, 18.0).radius(13.0).gap(14.0)
        .child(col().gap(4.0)
            .child(text(l("Aucun modèle de décision", "No decision model yet")).font(style(15.0, 600.0)).color(p.ink))
            .child(text(l("Téléchargez d1 depuis les modèles recommandés : il apparaîtra ici, prêt à charger.",
                "Download d1 from the recommended models: it will show up here, ready to load.")).font(style(12.5, 400.0)).color(p.secondary()).wrap()))
        .child(cards)
        .child(button("decision.add-folder", l("Ou ajouter un dossier EXL3 déjà sur ce Mac…", "Or add an EXL3 folder already on this Mac…"), None, Look::Quiet, 26.0, false, p)
            .on_press(choose_folder))
}

/// `DecisionModelBar`.
fn model_bar(s: &State, p: &Palette) -> El {
    let d = &s.decision;
    let selected = d.selected_model();
    let busy = d.running || d.server.active();
    let mut menu = row()
        .key("decision.model")
        .role("button")
        .focusable(true)
        .label(l("Modèle de décision", "Decision model"))
        .a11y_value(selected.map(|m| m.name.clone()).unwrap_or_default())
        .h(32.0)
        .px(12.0)
        .gap(8.0)
        .center_y()
        .radius(9.0)
        .fill(p.c(0.06))
        .border(0.5, p.c(0.085 * 0.6))
        .hover_fill(p.c(0.095))
        .press_fill(p.c(0.13))
        .child(glyph(
            if selected.is_some_and(|m| m.audio) {
                icon::WAVE
            } else {
                icon::PHOTO
            },
            13.0,
            p.accent(),
        ))
        .child(
            text(selected.map_or_else(
                || l("Choisir un modèle", "Choose a model").to_string(),
                |m| m.name.clone(),
            ))
            .font(style(13.0, 500.0))
            .color(p.ink)
            .truncate_middle()
            .shrink(),
        );
    if let Some(m) = selected {
        menu = menu.child(text(m.inputs()).font(style(12.0, 400.0)).color(p.quiet()))
    }
    menu = menu.child(glyph(icon::DOWN, 8.0, p.quiet()));
    if busy {
        menu = menu.disabled(true).opacity(0.38)
    } else {
        menu = menu.on_press(|s: &mut State, tx: &mut Tx| {
            let d = &s.decision;
            let mut m = PopupMenu::new();
            for (i, e) in d.models.iter().enumerate() {
                m = m.item(
                    PopupItem::new(format!("m{i}"), format!("{} · {}", e.name, e.inputs()))
                        .checked(Some(&e.path) == d.selected.as_ref()),
                );
            }
            m = m
                .separator()
                .item(PopupItem::new(
                    "download",
                    l(
                        "Télécharger d’autres modèles d1…",
                        "Download more d1 models…",
                    ),
                ))
                .item(PopupItem::new(
                    "add",
                    l("Ajouter un dossier…", "Add folder…"),
                ));
            if d.selected_model().is_some_and(|e| e.custom) {
                m = m.item(PopupItem::new(
                    "remove",
                    l(
                        "Retirer ce dossier de la liste",
                        "Remove this folder from the list",
                    ),
                ))
            }
            tx.popup_menu(
                m,
                "decision.model",
                |s: &mut State, picked, _| match picked {
                    Some("download") => open_recommended(s, 0),
                    Some("add") => choose_folder(s),
                    Some("remove") => {
                        if let Some(path) = s.decision.selected.clone() {
                            s.decision_remove_folder(&path)
                        }
                    }
                    Some(id) => {
                        if let Some(path) = id
                            .strip_prefix('m')
                            .and_then(|i| i.parse::<usize>().ok())
                            .and_then(|i| s.decision.models.get(i))
                            .map(|e| e.path.clone())
                        {
                            s.decision_select(Some(path))
                        }
                    }
                    None => {}
                },
            );
        });
    }
    let mut bar = row().w_full().gap(10.0).center_y().child(menu);
    let (k, _) = kit(p);
    match &d.engine {
        Engine::Loading => {
            bar = bar
                .child(Spinner::new().size(12.0).color(p.secondary()).build(&k))
                .child(
                    text(l("Chargement…", "Loading…"))
                        .font(style(12.0, 400.0))
                        .color(p.secondary()),
                );
        }
        Engine::Ready => {
            bar = bar
                .child(crate::settings::pill(
                    l("Chargé", "Loaded"),
                    Some(success(p)),
                    p,
                ))
                .child(
                    icon_button(
                        "decision.unload",
                        icon::EJECT,
                        l(
                            "Décharger le modèle et libérer la mémoire",
                            "Unload the model and free memory",
                        ),
                        d.running,
                        p,
                    )
                    .on_press(|s: &mut State| s.decision_unload()),
                );
        }
        Engine::Idle | Engine::Failed(_) => {
            if !d.server.active() {
                bar = bar.child(
                    button(
                        "decision.load",
                        l("Charger", "Load"),
                        Some(icon::DOWNLOAD),
                        Look::Secondary,
                        32.0,
                        d.selected.is_none(),
                        p,
                    )
                    .on_press(|s: &mut State| s.decision_load_selected()),
                );
            }
        }
    }
    let mut c = col().w_full().gap(6.0).child(bar.child(el().grow(1.0)));
    if let Engine::Failed(m) = &d.engine {
        c = c.child(notice(Notice::Error, m, p))
    }
    c
}

/// A section: its title and accessory on one line, then its content.
fn section(title: &str, accessory: El, content: Vec<El>, p: &Palette) -> El {
    let mut c = col().w_full().gap(10.0).child(
        row()
            .w_full()
            .center_y()
            .child(section_title(title, None, p))
            .child(el().grow(1.0))
            .child(accessory),
    );
    for e in content {
        c = c.child(e)
    }
    c
}

/// A borderless menu button (`.menuStyle(.borderlessButton)`).
fn menu_button(key: &str, label: &str, lead: Option<char>, p: &Palette) -> El {
    let mut b = row()
        .key(key.to_string())
        .role("button")
        .focusable(true)
        .label(label.to_string())
        .h(24.0)
        .px(6.0)
        .gap(5.0)
        .center_y()
        .radius(6.0)
        .hover_fill(p.c(0.07))
        .press_fill(p.c(0.11));
    if let Some(c) = lead {
        b = b.child(glyph(c, 10.0, p.secondary()))
    }
    b.child(
        text(label.to_string())
            .font(style(12.0, 500.0))
            .color(p.secondary()),
    )
    .child(glyph(icon::DOWN, 7.0, p.quiet()))
}

/// `StudioTextFieldStyle`: one line, a soft fill and a hairline.
pub(crate) fn field(edit: &TextEdit, placeholder: &str, font: TextStyle, p: &Palette) -> El {
    text_input(edit, font)
        .single_line()
        .align_y(rune::Align::Center)
        .label(placeholder.to_string())
        .placeholder(placeholder.to_string(), p.quiet())
        .color(p.ink)
        .h(26.0)
        .px(8.0)
        .radius(7.0)
        .fill(p.c(0.045))
        .border(0.5, p.edge())
}

type Lens = fn(&mut decision::Question) -> &mut TextEdit;

/// A question's field, bound by its id (the question may be gone when an edit arrives).
fn question_field(
    q: &decision::Question,
    lens: Lens,
    placeholder: &str,
    font: TextStyle,
    p: &Palette,
) -> El {
    let id = q.id.clone();
    let mut probe = q.clone();
    let edit = lens(&mut probe).clone();
    field(&edit, placeholder, font, p).on_edit_opt(rune::edit_access_opt(move |s: &mut State| {
        s.decision_question(&id).map(lens)
    }))
}

/// `DecisionPlaygroundView`.
fn playground(s: &State, p: &Palette) -> El {
    let d = &s.decision;
    let examples = menu_button("decision.examples", l("Exemples", "Examples"), None, p).on_press(
        |_: &mut State, tx: &mut Tx| {
            let mut m = PopupMenu::new();
            for (i, (title, _)) in decision::Draft::examples().iter().enumerate() {
                m = m.item(PopupItem::new(i.to_string(), *title))
            }
            tx.popup_menu(m, "decision.examples", |s: &mut State, picked, _| {
                if let Some(make) = picked
                    .and_then(|i| i.parse::<usize>().ok())
                    .and_then(|i| decision::Draft::examples().get(i).map(|e| e.1))
                {
                    s.decision_example(make())
                }
            });
        },
    );
    let editor = text_input(&d.draft.state, mono(13.0, 400.0))
        .key("decision.state")
        .label(l("État", "State"))
        .placeholder(
            l(
                "Texte ou JSON sur lequel décider (facultatif avec une image ou un son)",
                "Text or JSON to decide about (optional with a picture or a sound)",
            ),
            p.quiet(),
        )
        .color(p.ink)
        .w_full()
        .min_h(96.0)
        .padding(8.0)
        .radius(10.0)
        .fill(p.c(0.045))
        .border(0.5, p.edge())
        .on_edit(|s: &mut State| &mut s.decision.draft_mut().state);
    let input = section(
        l("Entrée", "Input"),
        examples,
        vec![editor, media_row(s, p)],
        p,
    );

    let add = menu_button(
        "decision.addQuestion",
        l("Ajouter", "Add"),
        Some(icon::ADD),
        p,
    )
    .on_press(|_: &mut State, tx: &mut Tx| {
        let mut m = PopupMenu::new();
        for (i, k) in Kind::ALL.iter().enumerate() {
            m = m.item(PopupItem::new(i.to_string(), k.title()))
        }
        tx.popup_menu(m, "decision.addQuestion", |s: &mut State, picked, _| {
            if let Some(k) = picked
                .and_then(|i| i.parse::<usize>().ok())
                .and_then(|i| Kind::ALL.get(i))
            {
                s.decision_add_question(*k)
            }
        });
    });
    let mut questions: Vec<El> = d
        .draft
        .questions
        .iter()
        .map(|q| question(s, q, p))
        .collect();
    if questions.is_empty() {
        questions.push(
            card(p, 14.0).radius(10.0).child(
                text(l(
                    "Ajoutez une question pour commencer.",
                    "Add a question to start.",
                ))
                .font(style(12.5, 400.0))
                .color(p.quiet()),
            ),
        );
    }
    let questions = section(l("Questions", "Questions"), add, questions, p);

    let mut run = row().gap(12.0).center_y().child(
        button(
            "decision.run",
            l("Décider", "Decide"),
            Some(icon::PLAY),
            Look::Primary,
            34.0,
            !s.decision_can_run(),
            p,
        )
        .help("⌘↩")
        .on_press(|s: &mut State| s.decision_run()),
    );
    if d.running {
        run = run.child(
            Spinner::new()
                .size(12.0)
                .color(p.secondary())
                .build(&kit(p).0),
        )
    }
    run = run.child(
        text(if d.server.active() {
            l(
                "Le serveur de décision utilise le modèle.",
                "The decision server is using the model.",
            )
        } else {
            l(
                "⌘↩ · le modèle se charge au besoin",
                "⌘↩ · loads the model if needed",
            )
        })
        .font(style(12.0, 400.0))
        .color(p.quiet()),
    );
    let mut c = col()
        .w_full()
        .gap(16.0)
        .child(input)
        .child(questions)
        .child(run);
    if let Some(o) = &d.outcome {
        c = c.child(results(s, o, p))
    }
    c
}

/// A picture's pixels, decoded once per path.
fn picture(path: &str, max_px: u32) -> Option<Pixels> {
    thread_local! { static CACHE: std::cell::RefCell<std::collections::HashMap<(String, u32), Option<Pixels>>> = Default::default(); }
    CACHE.with(|c| {
        c.borrow_mut()
            .entry((path.to_string(), max_px))
            .or_insert_with(|| {
                crate::macos::image_rgba(path, max_px)
                    .map(|(w, h, rgba)| Pixels::from_rgba(w, h, rgba))
            })
            .clone()
    })
}

/// The media chips, attach and record, and the JSON badge; files dropped here are imported.
fn media_row(s: &State, p: &Palette) -> El {
    let d = &s.decision;
    let mut r = row()
        .key("decision.media")
        .w_full()
        .gap(8.0)
        .center_y()
        .flex_wrap();
    for m in &d.draft.media {
        let thumb = match m.kind {
            MediaKind::Image => picture(&m.path, 64).map_or_else(
                || {
                    el().size(26.0, 26.0)
                        .center()
                        .child(glyph(icon::PHOTO, 12.0, p.secondary()))
                },
                |px| {
                    el().size(26.0, 26.0)
                        .radius(5.0)
                        .clip_rounded(5.0)
                        .pixels_fit(&px, rune::SurfaceFit::Fill)
                },
            ),
            MediaKind::Audio => {
                el().size(26.0, 26.0)
                    .center()
                    .child(glyph(icon::WAVE, 13.0, p.secondary()))
            }
        };
        let id = m.id.clone();
        r = r.child(
            row()
                .gap(6.0)
                .padding(5.0)
                .radius(8.0)
                .fill(p.c(0.055))
                .center_y()
                .child(thumb)
                .child(
                    text(m.label.clone())
                        .font(style(12.0, 400.0))
                        .color(p.ink)
                        .truncate()
                        .max_w(120.0),
                )
                .child(
                    el().key(format!("decision.media.remove.{}", m.id))
                        .role("button")
                        .focusable(true)
                        .label(format!("{}{}", l("Retirer ", "Remove "), m.label))
                        .help(l("Retirer", "Remove"))
                        .size(18.0, 18.0)
                        .center()
                        .radius(5.0)
                        .hover_fill(p.c(0.075))
                        .press_fill(p.c(0.11))
                        .child(glyph(icon::CLOSE, 9.0, p.secondary()))
                        .on_press(move |s: &mut State| {
                            s.decision.draft_mut().media.retain(|x| x.id != id)
                        }),
                ),
        );
    }
    r = r.child(button("decision.attach", l("Image ou son", "Picture or sound"), Some(icon::CLIP), Look::Quiet, 26.0, false, p)
        .help(l("PNG, JPEG, WebP… ou un clip audio de 5 min au plus (pas de vidéo). Glisser-déposer aussi.",
            "PNG, JPEG, WebP… or an audio clip up to 5 min (no video). Drag and drop works too."))
        .on_press(|s: &mut State| {
            let files = crate::macos::pick_files(&["public.image", "public.audio"], true);
            if !files.is_empty() { s.decision_import(&files, None) }
        }));
    let recording = d.recording == Some(Target::State);
    r = r.child(
        button(
            "decision.record",
            if recording {
                l("Arrêter", "Stop")
            } else {
                l("Enregistrer", "Record")
            },
            Some(if recording { icon::STOP } else { icon::MIC }),
            Look::Quiet,
            26.0,
            false,
            p,
        )
        .on_press(|s: &mut State| s.decision_toggle_recording(None)),
    );
    r = r.child(el().grow(1.0));
    if d.draft.state_is_json {
        r = r.child(
            el().h(20.0)
                .px(6.0)
                .center()
                .radius(5.0)
                .fill(p.c(0.07))
                .help(l(
                    "L’état est lu comme du JSON.",
                    "The state is read as JSON.",
                ))
                .child(text("JSON").font(style(11.0, 600.0)).color(p.quiet())),
        );
    }
    r.on_drop_files(|s: &mut State, paths: &[std::path::PathBuf], _: &mut Tx| {
        let files: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
        s.decision_import(&files, None);
    })
}

/// `DecisionQuestionEditor`.
fn question(s: &State, q: &decision::Question, p: &Palette) -> El {
    let id = q.id.clone();
    let kind = {
        let (id, current) = (id.clone(), q.kind);
        let anchor = format!("decision.kind.{id}");
        row()
            .key(anchor.clone())
            .role("button")
            .focusable(true)
            .label(l("Type", "Kind"))
            .a11y_value(q.kind.title())
            .h(26.0)
            .pl(9.0)
            .pr(6.0)
            .gap(6.0)
            .center_y()
            .radius(7.0)
            .fill(p.c(0.06))
            .border(0.5, p.c(0.10))
            .hover_fill(p.c(0.09))
            .press_fill(p.c(0.13))
            .child(text(q.kind.title()).font(style(12.5, 400.0)).color(p.ink))
            .child(glyph('\u{EB73}', 9.0, p.secondary()))
            .on_press(move |_: &mut State, tx: &mut Tx| {
                let mut m = PopupMenu::new();
                for (i, k) in Kind::ALL.iter().enumerate() {
                    m = m.item(PopupItem::new(i.to_string(), k.title()).checked(*k == current))
                }
                let id = id.clone();
                tx.popup_menu(m, anchor.as_str(), move |s: &mut State, picked, _| {
                    if let Some(k) = picked
                        .and_then(|i| i.parse::<usize>().ok())
                        .and_then(|i| Kind::ALL.get(i))
                        && let Some(q) = s.decision_question(&id)
                    {
                        q.kind = *k
                    }
                });
            })
    };
    let mut top = row()
        .w_full()
        .gap(8.0)
        .center_y()
        .child(
            question_field(q, |q| &mut q.name, l("nom", "name"), mono(12.0, 400.0), p)
                .w(110.0)
                .help(l(
                    "Nom de la réponse dans le JSON",
                    "Name of the answer in the JSON",
                )),
        )
        .child(kind);
    if let Some(spoken) = &q.spoken_path {
        let id = id.clone();
        top = top
            .child(
                row()
                    .gap(6.0)
                    .center_y()
                    .shrink()
                    .child(glyph(icon::WAVE, 12.0, p.secondary()))
                    .child(
                        text(
                            std::path::Path::new(spoken)
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default(),
                        )
                        .font(style(12.5, 400.0))
                        .color(p.ink)
                        .truncate(),
                    ),
            )
            .child(
                button(
                    &format!("decision.type.{id}"),
                    l("Écrire", "Type"),
                    None,
                    Look::Quiet,
                    26.0,
                    false,
                    p,
                )
                .on_press(move |s: &mut State| {
                    if let Some(q) = s.decision_question(&id) {
                        q.spoken_path = None
                    }
                }),
            )
            .child(el().grow(1.0));
    } else {
        top = top.child(
            question_field(
                q,
                |q| &mut q.instructions,
                l(
                    "Question, ex. « Le client demande-t-il un remboursement ? »",
                    "Question, e.g. “Is the customer asking for a refund?”",
                ),
                style(13.0, 400.0),
                p,
            )
            .grow(1.0),
        );
    }
    let recording = s.decision.recording == Some(Target::Question(id.clone()));
    let mic = {
        let (id, anchor) = (id.clone(), format!("decision.mic.{id}"));
        el().key(anchor.clone())
            .role("button")
            .focusable(true)
            .label(l(
                "Poser la question à voix haute (d1-Omni)",
                "Ask the question aloud (d1-Omni)",
            ))
            .help(l(
                "Poser la question à voix haute (d1-Omni)",
                "Ask the question aloud (d1-Omni)",
            ))
            .size(26.0, 26.0)
            .center()
            .radius(7.0)
            .hover_fill(p.c(0.07))
            .press_fill(p.c(0.11))
            .child(glyph(
                if recording { icon::STOP } else { icon::MIC },
                12.0,
                p.secondary(),
            ))
            .on_press(move |_: &mut State, tx: &mut Tx| {
                let m = PopupMenu::new()
                    .item(PopupItem::new("file", l("Fichier audio…", "Audio file…")))
                    .item(PopupItem::new(
                        "record",
                        if recording {
                            l("Arrêter l’enregistrement", "Stop recording")
                        } else {
                            l("Enregistrer", "Record")
                        },
                    ));
                let id = id.clone();
                tx.popup_menu(
                    m,
                    anchor.as_str(),
                    move |s: &mut State, picked, _| match picked {
                        Some("file") => {
                            let files = crate::macos::pick_files(&["public.audio"], false);
                            if !files.is_empty() {
                                s.decision_import(&files, Some(&id))
                            }
                        }
                        Some("record") => s.decision_toggle_recording(Some(id.clone())),
                        _ => {}
                    },
                );
            })
    };
    let remove = {
        let id = id.clone();
        icon_button(
            &format!("decision.remove.{id}"),
            icon::CLOSE,
            l("Supprimer la question", "Delete the question"),
            false,
            p,
        )
        .on_press(move |s: &mut State| s.decision.draft_mut().questions.retain(|q| q.id != id))
    };
    top = top.child(mic).child(remove);
    let mut c = card(p, 10.0)
        .radius(10.0)
        .gap(8.0)
        .key(format!("decision.question.{id}"))
        .child(top);
    if let Some(d) = details(q, p) {
        c = c.child(d)
    }
    c
}

/// A question's own settings, by kind.
fn details(q: &decision::Question, p: &Palette) -> Option<El> {
    let f =
        |lens: Lens, placeholder: &str| question_field(q, lens, placeholder, style(13.0, 400.0), p);
    Some(match q.kind {
        Kind::Noul => row()
            .w_full()
            .gap(8.0)
            .child(
                f(
                    |q| &mut q.yes_means,
                    l("Oui signifie… (facultatif)", "Yes means… (optional)"),
                )
                .grow(1.0),
            )
            .child(
                f(
                    |q| &mut q.no_means,
                    l("Non signifie… (facultatif)", "No means… (optional)"),
                )
                .grow(1.0),
            ),
        Kind::Choice | Kind::Multiple | Kind::Score => {
            let score = q.kind == Kind::Score;
            let mut c = col().w_full().gap(6.0);
            for o in &q.options {
                let (qid, oid) = (q.id.clone(), o.id.clone());
                let name = field(
                    &o.name,
                    if score {
                        l("niveau", "level")
                    } else {
                        l("option", "option")
                    },
                    style(13.0, 400.0),
                    p,
                )
                .w(150.0)
                .on_edit_opt(rune::edit_access_opt(move |s: &mut State| {
                    s.decision_question(&qid)
                        .and_then(|q| q.options.iter_mut().find(|o| o.id == oid))
                        .map(|o| &mut o.name)
                }));
                let mut r = row().w_full().gap(8.0).center_y().child(name);
                if !score {
                    let (qid, oid) = (q.id.clone(), o.id.clone());
                    r =
                        r.child(
                            field(
                                &o.detail,
                                l("description (facultatif)", "description (optional)"),
                                style(13.0, 400.0),
                                p,
                            )
                            .grow(1.0)
                            .on_edit_opt(rune::edit_access_opt(move |s: &mut State| {
                                s.decision_question(&qid)
                                    .and_then(|q| q.options.iter_mut().find(|o| o.id == oid))
                                    .map(|o| &mut o.detail)
                            })),
                        );
                } else {
                    r = r.child(el().grow(1.0))
                }
                let (qid, oid) = (q.id.clone(), o.id.clone());
                r = r.child(
                    icon_button(
                        &format!("decision.option.remove.{}", o.id),
                        icon::MINUS,
                        l("Retirer", "Remove"),
                        false,
                        p,
                    )
                    .on_press(move |s: &mut State| {
                        if let Some(q) = s.decision_question(&qid) {
                            q.options.retain(|o| o.id != oid)
                        }
                    }),
                );
                c = c.child(r);
            }
            let qid = q.id.clone();
            c.child(
                button(
                    &format!("decision.option.add.{}", q.id),
                    if score {
                        l("Niveau (du plus bas au plus haut)", "Level (lowest first)")
                    } else {
                        l("Option", "Option")
                    },
                    Some(icon::ADD),
                    Look::Quiet,
                    26.0,
                    false,
                    p,
                )
                .on_press(move |s: &mut State| {
                    if let Some(q) = s.decision_question(&qid) {
                        q.options.push(decision::Opt::new("", ""))
                    }
                }),
            )
        }
        Kind::Number => {
            row().child(f(|q| &mut q.unit, l("Unité (facultatif)", "Unit (optional)")).w(200.0))
        }
        Kind::Estimate => row()
            .w_full()
            .gap(8.0)
            .child(f(|q| &mut q.low, l("min", "low")).w(80.0))
            .child(f(|q| &mut q.high, l("max", "high")).w(80.0))
            .child(
                f(
                    |q| &mut q.step,
                    l("pas (vide : 128 valeurs)", "step (empty: 128 values)"),
                )
                .w(190.0),
            )
            .child(f(|q| &mut q.unit, l("unité", "unit")).w(90.0)),
        Kind::Boxes => row().child(
            f(
                |q| &mut q.max_boxes,
                l("Au plus (1–16, facultatif)", "At most (1–16, optional)"),
            )
            .w(200.0),
        ),
        Kind::Text | Kind::Date | Kind::Box => return None,
    })
}

/// `DecisionResultsView`.
fn results(s: &State, o: &Outcome, p: &Palette) -> El {
    let d = &s.decision;
    let usage = format!(
        "{} {}{}",
        o.input_tokens,
        l("tokens lus · 0 généré · ", "tokens read · 0 generated · "),
        decision::c_format("%.0f ms", o.elapsed_ms)
    );
    let title = row()
        .w_full()
        .center_y()
        .child(section_title(l("Réponses", "Answers"), None, p))
        .child(el().grow(1.0))
        .child(digits(text(usage).font(style(12.0, 400.0)).color(p.quiet())).key("decision.usage"));
    let state = (!d.draft.state_is_json).then_some(d.draft.state.text.as_str());
    let mut body = card(p, 16.0).gap(14.0);
    for name in &o.order {
        if let Some(Value::Object(a)) = o.answers.get(name) {
            body = body.child(answer(name, a, state, p))
        }
    }
    let pictures: Vec<&decision::Media> = d
        .draft
        .media
        .iter()
        .filter(|m| m.kind == MediaKind::Image)
        .collect();
    let boxes = decision::boxes(o);
    if pictures.len() == 1
        && !boxes.is_empty()
        && let Some(px) = picture(&pictures[0].path, 840)
    {
        let (w, h) = px.size();
        let scale = (420.0 / w as f32).min(320.0 / h as f32);
        let (fw, fh) = (w as f32 * scale, h as f32 * scale);
        let mut frame = el().size(fw, fh).pixels(&px);
        for b in boxes {
            frame = frame.child(
                el().absolute(b[0] as f32 * fw, b[1] as f32 * fh)
                    .size(
                        ((b[2] - b[0]) as f32 * fw).max(0.0),
                        ((b[3] - b[1]) as f32 * fh).max(0.0),
                    )
                    .border(2.0, rune::color::hex("#FFD60A").unwrap()),
            );
        }
        body = body.child(frame);
    }
    let open = d.show_raw;
    let mut raw = col().w_full().gap(6.0).child(
        row()
            .key("decision.raw")
            .role("button")
            .focusable(true)
            .label(l("JSON brut", "Raw JSON"))
            .checked(open)
            .gap(6.0)
            .center_y()
            .child(glyph(
                if open { icon::DOWN } else { icon::RIGHT },
                9.0,
                p.secondary(),
            ))
            .child(
                text(l("JSON brut", "Raw JSON"))
                    .font(style(12.5, 500.0))
                    .color(p.secondary()),
            )
            .on_press(|s: &mut State| s.decision.show_raw = !s.decision.show_raw),
    );
    if open {
        raw = raw.child(
            text(o.raw.clone())
                .font(mono(11.5, 400.0))
                .color(p.ink)
                .selectable(true)
                .wrap()
                .w_full(),
        )
    }
    body = body.child(raw);
    col().w_full().gap(9.0).child(title).child(body)
}

/// One bar: its label, a capsule and the percentage.
fn bar(label: &str, value: f64, strong: bool, p: &Palette) -> El {
    let v = value.clamp(0.0, 1.0) as f32;
    row()
        .w_full()
        .gap(8.0)
        .center_y()
        .child(
            text(label.to_string())
                .font(style(12.5, if strong { 500.0 } else { 400.0 }))
                .color(if strong { p.ink } else { p.secondary() })
                .truncate()
                .w(150.0),
        )
        .child(
            el().grow(1.0)
                .h(8.0)
                .radius(4.0)
                .fill(p.c(0.07))
                .clip_rounded(4.0)
                .child(
                    el().w_frac(v)
                        .min_w(2.0)
                        .h_full()
                        .radius(4.0)
                        .fill(p.accent().alpha(if strong { 0.85 } else { 0.35 })),
                ),
        )
        .child(
            digits(
                text(decision::percent(value))
                    .font(style(12.0, 400.0))
                    .color(if strong { p.ink } else { p.secondary() }),
            )
            .w(64.0)
            .align(rune::Align::End),
        )
        .role("progressbar")
        .label(label.to_string())
        .a11y_value(decision::percent(value))
}

/// `DecisionAnswerRow`.
fn answer(name: &str, a: &Map<String, Value>, state: Option<&str>, p: &Palette) -> El {
    let headline = decision::headline(a);
    let mut c = col().w_full().gap(6.0).child(
        row()
            .gap(8.0)
            .center_y()
            .child(
                text(name.to_string())
                    .font(mono(12.5, 600.0))
                    .color(p.secondary()),
            )
            .child(
                text(headline.clone())
                    .font(style(14.0, 600.0))
                    .color(p.ink)
                    .wrap()
                    .shrink(),
            ),
    );
    let f = |k: &str| a.get(k).and_then(decision::double);
    match a.get("type").and_then(Value::as_str) {
        Some("noul") => c = c.child(bar(l("oui", "yes"), f("noul").unwrap_or(0.0), true, p)),
        Some("choice" | "score") => {
            let chosen = decision::chosen(a);
            for (label, v) in decision::probabilities(a) {
                c = c.child(bar(
                    &label,
                    v,
                    chosen.contains(&label) || label == headline,
                    p,
                ))
            }
        }
        Some("text" | "number" | "date") => {
            if let Some(found) = f("found") {
                c = c.child(bar(l("trouvé", "found"), found, found >= 0.5, p))
            }
            let span = a
                .get("span")
                .and_then(Value::as_array)
                .filter(|s| s.len() == 2)
                .and_then(|s| Some((decision::int(&s[0])?, decision::int(&s[1])?)));
            if let (Some(state), Some(span)) = (state, span) {
                let (excerpt, range) = decision::excerpt(state, span);
                let hit = Span::new(range.start, range.end).weight(700.0).color(p.ink);
                let mut hit = hit;
                hit.bg = Some(rune::color::hex("#FFD60A").unwrap().alpha(0.35));
                c = c.child(
                    text(excerpt)
                        .font(style(12.0, 400.0))
                        .color(p.secondary())
                        .wrap()
                        .max_lines(3)
                        .spans(vec![hit]),
                );
            }
        }
        Some("box" | "boxes") => {
            if let Some(found) = f("found") {
                c = c.child(bar(l("présent", "present"), found, found >= 0.5, p))
            }
            if let Some(presence) = a
                .get("presence")
                .and_then(Value::as_array)
                .and_then(|v| v.iter().map(decision::double).collect::<Option<Vec<f64>>>())
            {
                for (i, v) in presence.iter().take(6).enumerate() {
                    c = c.child(bar(&format!("≥ {}", i + 1), *v, *v >= 0.5, p))
                }
            }
        }
        _ => {}
    }
    c
}

// MARK: Server (`DecisionServerView`)

fn server(s: &State, p: &Palette) -> El {
    let d = &s.decision;
    let sv = &d.server;
    let status = if sv.running {
        l("En ligne", "Online")
    } else if sv.busy {
        l("Chargement / arrêt…", "Loading / stopping…")
    } else {
        l("Arrêté", "Stopped")
    };
    let (k, _) = kit(p);
    let mut pill = row()
        .h(24.0)
        .px(10.0)
        .gap(7.0)
        .center_y()
        .radius(12.0)
        .fill(p.c(0.05));
    pill = if sv.busy && !sv.running {
        pill.child(Spinner::new().size(9.0).color(p.secondary()).build(&k))
    } else {
        pill.child(el().size(7.0, 7.0).radius(3.5).fill(if sv.running {
            success(p)
        } else {
            p.quiet()
        }))
    };
    pill = pill.child(text(status).font(style(12.0, 500.0)).color(p.secondary()));
    let mut access = SegmentedControl::new(
        &[l("Ce Mac", "This Mac"), l("Réseau local", "Local network")],
        Some(usize::from(d.network)),
    )
    .width(Some(220.0))
    .label(l("Accès", "Access"))
    .on_pick(|s: &mut State, i, _| s.decision_set_network(i == 1))
    .build(&k)
    .key("decision.server.access");
    let mut port = field(&d.port, "8100", mono(12.5, 400.0), p)
        .w(90.0)
        .label(l("Port local", "Local port"))
        .on_edit(|s: &mut State| &mut s.decision.port);
    if sv.active() {
        access = access.disabled(true).opacity(0.45);
        port = port.disabled(true).opacity(0.45)
    }
    let config = crate::settings::section(
        l(
            "API HTTP locale : POST /v1/decide",
            "Local HTTP API: POST /v1/decide",
        ),
        icon::SERVER,
        Some(l(
            "Le serveur charge le modèle de décision à la place du Playground et du modèle de chat. Les médias y passent en data: URL (pas de chemins locaux).",
            "The server loads the decision model in place of the Playground and the chat model. Media travel as data: URLs (no local paths).",
        )),
        vec![
            crate::settings::setting(l("État", "Status"), None, None, pill, p),
            crate::settings::setting(
                l("Accès", "Access"),
                Some(if d.network {
                    l(
                        "Accessible sur le réseau avec la clé API. HTTP n’est pas chiffré.",
                        "Accessible on your network with the API key. HTTP is not encrypted.",
                    )
                } else {
                    l("Uniquement depuis ce Mac.", "From this Mac only.")
                }),
                None,
                access,
                p,
            ),
            crate::settings::setting(
                l("Port local", "Local port"),
                Some("1024–65535"),
                None,
                port,
                p,
            ),
        ],
        p,
    );
    let active = sv.active();
    let toggle = button(
        "decision.server.toggle",
        if active {
            l("Arrêter", "Stop")
        } else {
            l("Démarrer", "Start")
        },
        Some(if active { icon::STOP } else { icon::PLAY }),
        if active {
            Look::Secondary
        } else {
            Look::Primary
        },
        34.0,
        !active && (d.selected.is_none() || d.valid_port().is_none()),
        p,
    )
    .on_press(|s: &mut State| {
        if s.decision.server.active() {
            s.decision.server.stop()
        } else {
            s.decision_start_server()
        }
    });
    let mut actions = row().w_full().gap(12.0).center_y().child(toggle);
    if sv.busy {
        actions = actions.child(Spinner::new().size(12.0).color(p.secondary()).build(&k))
    }
    let mut c = col().w_full().gap(18.0).child(config).child(actions);
    if let (Some(port), true) = (sv.port, sv.running) {
        let base = format!("http://127.0.0.1:{port}");
        let mut rows = vec![copy_field(
            s,
            "decision",
            "URL",
            &format!("{base}/v1/decide"),
            None,
            None,
            p,
        )];
        if let Some(key) = &sv.api_key {
            rows.push(copy_field(
                s,
                "decision",
                l("Clé API", "API key"),
                key,
                None,
                Some((d.key_revealed, |s: &mut State| {
                    s.decision.key_revealed = !s.decision.key_revealed
                })),
                p,
            ));
            rows.push(crate::settings::setting(
                l("Requête curl", "curl request"),
                Some(l(
                    "Avec l’entrée et les questions du Playground.",
                    "With the Playground’s input and questions.",
                )),
                None,
                button(
                    "decision.curl",
                    l("Copier une requête curl", "Copy a curl request"),
                    None,
                    Look::Secondary,
                    30.0,
                    false,
                    p,
                )
                .on_press(|s: &mut State, tx: &mut Tx| {
                    if let Some(command) = s.decision_curl() {
                        tx.copy(command)
                    }
                }),
                p,
            ));
        }
        rows.push(col().w_full().gap(6.0)
            .child(text("GET /health · GET /v1/models · GET /v1/capabilities · POST /v1/decide").font(mono(11.5, 400.0)).color(p.secondary()).selectable(true).wrap())
            .child(text(l("Corps : {\"state\": …, \"questions\": {nom: question}, \"media\": [{\"type\": \"image\"|\"audio\", \"url\": \"data:…\"}]}. Une nouvelle clé est générée à chaque démarrage.",
                "Body: {\"state\": …, \"questions\": {name: question}, \"media\": [{\"type\": \"image\"|\"audio\", \"url\": \"data:…\"}]}. A new key is generated at each start."))
                .font(style(12.0, 400.0)).color(p.quiet()).selectable(true).wrap()));
        c = c.child(crate::settings::section(
            l("Connexion", "Connection"),
            icon::LINK,
            d.network.then_some(l(
                "Depuis un autre appareil, remplacez 127.0.0.1 par l’adresse réseau de ce Mac.",
                "From another device, replace 127.0.0.1 with this Mac’s network address.",
            )),
            rows,
            p,
        ));
    }
    if let Some(e) = &sv.error {
        c = c.child(notice(Notice::Error, e, p))
    }
    if !sv.log.is_empty() {
        let open = d.show_log;
        let mut log = col().w_full().gap(8.0).child(
            row()
                .key("decision.server.log")
                .role("button")
                .focusable(true)
                .label(l("Journal du serveur", "Server log"))
                .checked(open)
                .gap(6.0)
                .center_y()
                .child(glyph(
                    if open { icon::DOWN } else { icon::RIGHT },
                    9.0,
                    p.secondary(),
                ))
                .child(
                    text(l("Journal du serveur", "Server log"))
                        .font(style(12.5, 500.0))
                        .color(p.secondary()),
                )
                .on_press(|s: &mut State| s.decision.show_log = !s.decision.show_log),
        );
        if open {
            log = log.child(
                card(p, 12.0)
                    .max_h(220.0)
                    .scroll(ScrollSpec {
                        stick_bottom: false,
                    })
                    .child(
                        text(sv.log.clone())
                            .font(mono(11.5, 400.0))
                            .color(p.ink)
                            .selectable(true)
                            .wrap()
                            .w_full(),
                    ),
            );
        }
        c = c.child(log);
    }
    c
}

/// `StudioCopyField`: a value shown (or `shown` in its place) or masked when `secret` gives
/// whether it is revealed and how to flip it; Copy always copies `value` (Copied for 1.4 s).
pub(crate) fn copy_field(
    s: &State,
    prefix: &str,
    label: &str,
    value: &str,
    shown: Option<&str>,
    secret: Option<SecretToggle>,
    p: &Palette,
) -> El {
    let key = format!("{prefix}.copy.{label}");
    let copied = s
        .copied
        .as_ref()
        .is_some_and(|(k, until)| *k == key && s.clock < *until);
    let printed = match secret {
        Some((false, _)) => "•".repeat(value.chars().count().clamp(8, 28)),
        _ => shown.unwrap_or(value).to_string(),
    };
    let mut words = text(printed)
        .font(mono(12.5, 400.0))
        .color(p.ink)
        .selectable(true);
    // One line for a secret, up to three otherwise (`lineLimit(secret ? 1 : 3)`, middle cut).
    words = if secret.is_some() {
        words.truncate_middle()
    } else {
        words.wrap().max_lines(3)
    };
    let mut r = row().w_full().gap(8.0).center_y().child(
        col()
            .grow(1.0)
            .shrink()
            .gap(4.0)
            .child(
                text(label.to_string())
                    .font(style(11.5, 500.0))
                    .color(p.secondary()),
            )
            .child(words),
    );
    if let Some((revealed, flip)) = secret {
        r = r.child(
            icon_button(
                &format!("{prefix}.key.reveal"),
                if revealed {
                    icon::EYE_CLOSED
                } else {
                    icon::EYE
                },
                if revealed {
                    l("Masquer", "Hide")
                } else {
                    l("Afficher", "Show")
                },
                false,
                p,
            )
            .on_press(move |s: &mut State| flip(s)),
        );
    }
    let value = value.to_string();
    r.child(
        button(
            &key,
            if copied {
                l("Copié", "Copied")
            } else {
                l("Copier", "Copy")
            },
            Some(if copied { icon::CHECK } else { icon::COPY }),
            Look::Secondary,
            30.0,
            false,
            p,
        )
        .label(format!("{}{label}", l("Copier ", "Copy ")))
        .on_press(move |s: &mut State, tx: &mut Tx| {
            tx.copy(value.clone());
            s.copied = Some((key.clone(), s.clock + 1.4));
            tx.wake_after(std::time::Duration::from_millis(1450));
        }),
    )
}
