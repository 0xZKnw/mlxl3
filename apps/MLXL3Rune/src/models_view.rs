//! The Models page, after `ModelManager.swift` (`ModelManagerView`, `HubBrowserView`,
//! `PendingDownloadsView`), `DownloadProgressCard.swift`, `ModelCardView.swift`,
//! `ModelAdviceView` and `ModelStorageView.swift`: a full-window page with its own sidebar
//! (library, Hugging Face, Quantization Studio, storage, Back) and the downloads button.

use rune::{Color, El, PopupItem, PopupMenu, ScrollSpec, Tx, col, el, row, text, text_input};
use rune_kit::{Markdown, Spinner};

use crate::State;
use crate::i18n::{l, ls};
use crate::models::{self, DownloadStatus, Install, Recommended, Tab};
use crate::storage::{Item, Kind, Removal};
use crate::view::{Palette, glyph, kit, row_button, srgb, style};

/// Codicons for the SF Symbols of the page.
mod icon {
    pub const STACK: char = '\u{EBD2}';
    pub const SEARCH: char = '\u{EA6D}';
    pub const SLIDERS: char = '\u{EB52}';
    pub const DRIVE: char = '\u{EACE}';
    pub const DOWNLOAD: char = '\u{EBFC}';
    pub const CPU: char = '\u{EC19}';
    pub const BACK: char = '\u{EAB5}';
    pub const REFRESH: char = '\u{EB37}';
    pub const FOLDER_ADD: char = '\u{EA80}';
    pub const FOLDER: char = '\u{EA83}';
    pub const CUBE: char = '\u{EA8C}';
    pub const CHECKLIST: char = '\u{EAB3}';
    pub const MORE: char = '\u{EA7C}';
    pub const PAUSE_CIRCLE: char = '\u{EAD1}';
    pub const PAUSE: char = '\u{EAD1}';
    pub const TRASH: char = '\u{EA81}';
    pub const LOCK: char = '\u{EA75}';
    pub const ARROW_DOWN: char = '\u{EA9A}';
    pub const RIGHT: char = '\u{EAB6}';
    pub const DOWN: char = '\u{EAB4}';
    pub const SPARKLE: char = '\u{EC10}';
    pub const EXTERNAL: char = '\u{EB14}';
    pub const DOC: char = '\u{EA7B}';
    pub const INFO: char = '\u{EA74}';
    pub const WARNING: char = '\u{EA6C}';
    pub const ERROR: char = '\u{EA87}';
    pub const PASS: char = '\u{EBA4}';
    pub const PACKAGE: char = '\u{EB29}';
    pub const LINE_TO: char = '\u{F01A}';
    pub const PULSE: char = '\u{EB31}';
    pub const IMAGE: char = '\u{F0976}';
    pub const BOLT: char = '\u{EA86}';
    pub const SYNC: char = '\u{EA77}';
    pub const SHIELD: char = '\u{EB53}';
    pub const LAYERS: char = '\u{EBD2}';
    pub const MINUS: char = '\u{EB3B}';
    pub const PLUS: char = '\u{EA60}';
}

/// The SF Symbol of a recommended card.
fn symbol(name: &str) -> char {
    match name {
        "waveform.path" | "waveform" => icon::PULSE,
        "photo" => icon::IMAGE,
        "checklist.checked" => icon::CHECKLIST,
        "sparkle" | "sparkles" => icon::SPARKLE,
        "shield.lefthalf.filled" => icon::SHIELD,
        "square.stack.3d.up" => icon::LAYERS,
        "bolt" => icon::BOLT,
        "repeat" => icon::SYNC,
        "cpu" => icon::CPU,
        _ => icon::CUBE,
    }
}

fn hex(v: u32) -> Color {
    rune::color::hex(&format!("#{v:06x}")).unwrap()
}
pub(crate) fn success(p: &Palette) -> Color {
    if p.dark { hex(0x7CC498) } else { hex(0x2C6A48) }
}
pub(crate) fn warning(p: &Palette) -> Color {
    if p.dark { hex(0xE5A562) } else { hex(0x8F5411) }
}
pub(crate) fn failure(p: &Palette) -> Color {
    if p.dark { hex(0xEC7A72) } else { hex(0xB8342C) }
}
pub(crate) fn orange(p: &Palette) -> Color {
    if p.dark {
        srgb(1.0, 0.62, 0.04)
    } else {
        srgb(1.0, 0.58, 0.0)
    }
}
fn hairline(p: &Palette) -> El {
    el().w_full().h(0.5).fill(p.c(0.085 * 0.7))
}
pub(crate) fn digits(t: El) -> El {
    t.font_features([(*b"tnum", 1)])
}

/// The whole window while Models is open; `width` is the window's.
pub fn window(s: &State, p: &Palette, width: f32) -> El {
    let sidebar = crate::settings::sidebar_width(s);
    let column = (width - sidebar - 0.5).min(880.0);
    let content = match s.lib.tab {
        Tab::Library => library(s, p),
        Tab::Hub => hub(s, p, column - 64.0),
        Tab::Quantize => col()
            .key("quantize-scroll")
            .w_full()
            .h_full()
            .min_h(0.0)
            .scroll(ScrollSpec {
                stick_bottom: false,
            })
            .child(
                col()
                    .w_full()
                    .px(32.0)
                    .pt(40.0)
                    .pb(36.0)
                    .child(crate::quantize::page(s, p)),
            ),
        Tab::Storage => storage(s, p, column),
    };
    row()
        .key("models-window")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .child(page_sidebar(s, p, sidebar))
        .child(el().w(0.5).h_full().fill(p.c(0.085 * 0.7)))
        .child(
            row()
                .grow(1.0)
                .h_full()
                .min_h(0.0)
                .justify_center()
                .window_drag()
                .child(
                    col()
                        .key(format!("models-tab-{:?}", s.lib.tab))
                        .w_full()
                        .max_w(column.max(0.0))
                        .h_full()
                        .min_h(0.0)
                        .child(content),
                ),
        )
}

fn nav_row(
    key: &str,
    c: char,
    title: &str,
    selected: bool,
    badge: Option<String>,
    p: &Palette,
) -> El {
    let mut r = crate::view::nav_row(key.to_string(), c, title, selected, p);
    if let Some(b) = badge {
        r = r.child(digits(text(b).font(style(11.0, 400.0)).color(p.quiet())))
    }
    r
}

fn page_sidebar(s: &State, p: &Palette, width: f32) -> El {
    let header = row()
        .key("models-header")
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
                .child(glyph(icon::STACK, 17.0, p.ink)),
        )
        .child(
            text(l("Modèles", "Models"))
                .font(style(15.0, 600.0).tracking(-0.2))
                .color(p.ink)
                .grow(1.0),
        )
        .child(downloads_button(s, p));
    let tab = s.lib.tab;
    let count = (!s.models.is_empty()).then(|| s.models.len().to_string());
    let nav = col()
        .key("models-nav")
        .role("tablist")
        .label(l("Modèles", "Models"))
        .w_full()
        .px(8.0)
        .gap(1.0)
        .child(
            nav_row(
                "models-library",
                icon::STACK,
                l("Ma bibliothèque", "My library"),
                tab == Tab::Library,
                count,
                p,
            )
            .on_press(|s: &mut State| s.models_tab(Tab::Library)),
        )
        .child(
            nav_row(
                "models-hub",
                icon::SEARCH,
                "Hugging Face",
                tab == Tab::Hub,
                None,
                p,
            )
            .on_press(|s: &mut State| s.models_tab(Tab::Hub)),
        )
        .child(
            nav_row(
                "models-quantize",
                icon::SLIDERS,
                "Quantization Studio",
                tab == Tab::Quantize,
                None,
                p,
            )
            .on_press(|s: &mut State| s.models_tab(Tab::Quantize)),
        );
    let total: i64 = s.models.iter().map(|m| m.size_bytes).sum();
    let storage = col().w_full().px(8.0).child(
        nav_row(
            "models.storage",
            icon::DRIVE,
            l("Stockage", "Storage"),
            tab == Tab::Storage,
            (!s.models.is_empty()).then(|| models::byte_count(total)),
            p,
        )
        .on_press(|s: &mut State| s.open_storage(None)),
    );
    let back = row_button("models-back".into(), p, false, 7.0)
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
        .on_press(|s: &mut State| s.close_models())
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
    col()
        .key("models-sidebar")
        .role("navigation")
        .w(width)
        .h_full()
        .fill(p.sidebar)
        .child(header)
        .child(nav)
        .child(el().grow(1.0))
        .child(storage)
        .child(row().w_full().px(8.0).pt(4.0).pb(10.0).child(back))
}

// MARK: shared controls (`StudioPageKit`)

/// `StudioPageHeader`: the Graphite display title, its purpose, the page's actions.
fn header(title: &str, detail: &str, trailing: Vec<El>, p: &Palette) -> El {
    let mut r = row().w_full().gap(16.0).center_y().child(
        col()
            .grow(1.0)
            .shrink()
            .gap(6.0)
            .child(
                text(title.to_string())
                    .font(style(26.0, 550.0).tracking(-0.6))
                    .color(p.ink)
                    .role("heading"),
            )
            .child(
                text(detail.to_string())
                    .font(style(13.5, 400.0))
                    .color(p.secondary())
                    .wrap(),
            ),
    );
    for t in trailing {
        r = r.child(t)
    }
    r
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Look {
    Secondary,
    Primary,
    Destructive,
    Quiet,
}

/// `.buttonStyle(.studio(kind, height:))`.
pub(crate) fn button(
    key: &str,
    label: &str,
    lead: Option<char>,
    look: Look,
    height: f32,
    disabled: bool,
    p: &Palette,
) -> El {
    let (fg, fill, hover, press) = match look {
        Look::Primary => (
            p.on_accent.alpha(0.92),
            p.ink,
            p.ink.alpha(0.88),
            p.ink.alpha(0.72),
        ),
        Look::Destructive => (
            failure(p),
            failure(p).alpha(0.09),
            failure(p).alpha(0.15),
            failure(p).alpha(0.2),
        ),
        Look::Secondary => (p.ink, p.c(0.06), p.c(0.095), p.c(0.13)),
        Look::Quiet => (p.secondary(), p.c(0.0), p.c(0.07), p.c(0.11)),
    };
    let mut b = row()
        .key(key.to_string())
        .role("button")
        .focusable(true)
        .label(label.to_string())
        .h(height)
        .px(12.0)
        .gap(6.0)
        .center_y()
        .radius(8.0)
        .fill(fill)
        .hover_fill(hover)
        .press_fill(press);
    if look == Look::Secondary {
        b = b.border(0.5, p.c(0.085 * 0.6))
    }
    if let Some(c) = lead {
        b = b.child(glyph(c, 11.0, fg))
    }
    b = b.child(text(label.to_string()).font(style(12.5, 500.0)).color(fg));
    if disabled {
        b.disabled(true).opacity(0.38)
    } else {
        b
    }
}

/// `StudioIconButton`.
pub(crate) fn icon_button(key: &str, c: char, label: &str, disabled: bool, p: &Palette) -> El {
    let b = el()
        .key(key.to_string())
        .role("button")
        .focusable(true)
        .label(label.to_string())
        .help(label.to_string())
        .size(28.0, 28.0)
        .center()
        .radius(7.0)
        .hover_fill(p.c(0.045))
        .press_fill(p.c(0.11))
        .child(glyph(c, 12.5, p.secondary()));
    if disabled {
        b.disabled(true).opacity(0.45)
    } else {
        b
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Notice {
    Info,
    Success,
    Warning,
    Error,
}

/// `StudioNotice`.
pub(crate) fn notice(kind: Notice, words: &str, p: &Palette) -> El {
    let (c, color) = match kind {
        Notice::Info => (icon::INFO, p.secondary()),
        Notice::Success => (icon::PASS, success(p)),
        Notice::Warning => (icon::WARNING, warning(p)),
        Notice::Error => (icon::ERROR, failure(p)),
    };
    let info = matches!(kind, Notice::Info);
    row()
        .w_full()
        .gap(9.0)
        .px(12.0)
        .py(10.0)
        .radius(9.0)
        .fill(color.alpha(if info { 0.06 } else { 0.1 }))
        .child(glyph(c, 12.0, color))
        .child(
            text(words.to_string())
                .font(style(12.5, 400.0))
                .color(if info { p.secondary() } else { p.ink })
                .wrap()
                .selectable(true)
                .grow(1.0),
        )
}

/// `.studioCard(padding:)`.
pub(crate) fn card(p: &Palette, padding: f32) -> El {
    col()
        .w_full()
        .padding(padding)
        .radius(12.0)
        .fill(p.surface())
        .border(1., p.edge())
}

/// `StudioSectionTitle`.
pub(crate) fn section_title(title: &str, c: Option<char>, p: &Palette) -> El {
    let mut r = row().gap(7.0).px(2.0).center_y().role("heading");
    if let Some(c) = c {
        r = r.child(el().w(16.0).center().child(glyph(c, 12.0, p.quiet())))
    }
    r.child(
        text(title.to_string())
            .font(style(13.0, 600.0))
            .color(p.ink),
    )
}

/// `StudioEmptyState`.
pub(crate) fn empty_state(
    c: char,
    title: &str,
    detail: Option<&str>,
    actions: Vec<El>,
    p: &Palette,
) -> El {
    let mut v = col()
        .w_full()
        .items_center()
        .px(24.0)
        .py(34.0)
        .child(
            el().size(44.0, 44.0)
                .center()
                .radius(12.0)
                .fill(p.c(0.055))
                .child(glyph(c, 19.0, p.secondary())),
        )
        .child(
            text(title.to_string())
                .font(style(15.0, 600.0))
                .color(p.ink)
                .pt(14.0),
        );
    if let Some(d) = detail {
        v = v.child(
            text(d.to_string())
                .font(style(12.5, 400.0))
                .color(p.secondary())
                .wrap()
                .max_w(360.0)
                .pt(5.0),
        )
    }
    if !actions.is_empty() {
        let mut a = row().gap(8.0).pt(16.0);
        for b in actions {
            a = a.child(b)
        }
        v = v.child(a);
    }
    v
}

fn progress_bar(fraction: f64, p: &Palette) -> El {
    let f = fraction.clamp(0.0, 1.0) as f32;
    el().role("progressbar")
        .label(l("Progression du téléchargement", "Download progress"))
        .a11y_value(models::percent(fraction))
        .w_full()
        .h(4.0)
        .radius(2.0)
        .fill(p.c(0.1))
        .clip_rounded(2.0)
        .child(el().w_frac(f).h_full().radius(2.0).fill(p.accent()))
}

/// A `Picker` in its menu style: the value and ⌃⌄, a native menu on press.
fn picker(
    key: &str,
    label: &str,
    value: String,
    items: Vec<(String, String, bool)>,
    pick: fn(&mut State, &str),
    p: &Palette,
) -> El {
    let anchor = key.to_string();
    row()
        .key(key.to_string())
        .role("button")
        .focusable(true)
        .label(label.to_string())
        .a11y_value(value.clone())
        .h(24.0)
        .pl(9.0)
        .pr(6.0)
        .gap(6.0)
        .center_y()
        .radius(6.0)
        .fill(p.c(0.06))
        .border(0.5, p.c(0.10))
        .hover_fill(p.c(0.09))
        .press_fill(p.c(0.13))
        .child(
            text(value)
                .font(style(13.0, 400.0))
                .color(p.ink)
                .truncate_middle()
                .shrink(),
        )
        .child(glyph('\u{EB73}', 9.0, p.secondary()))
        .on_press(move |_: &mut State, tx: &mut Tx| {
            let mut menu = PopupMenu::new();
            for (id, title, on) in &items {
                menu = menu.item(PopupItem::new(id.clone(), title.clone()).checked(*on))
            }
            tx.popup_menu(menu, anchor.as_str(), move |s: &mut State, picked, _| {
                if let Some(id) = picked {
                    pick(s, id)
                }
            });
        })
}

// MARK: library (`ModelManagerView.installed`)

fn library(s: &State, p: &Palette) -> El {
    let working = s.library_working();
    let mut list = col().w_full().gap(10.0);
    for job in &s.lib.pending {
        list = list.child(pending_row(s, job, p))
    }
    if s.models.is_empty() {
        list = list.child(crate::first_model::suggestions(p));
        list = list.child(
            row().w_full().pt(8.0).child(
                button(
                    "browse-hub",
                    l("Parcourir Hugging Face", "Browse Hugging Face"),
                    None,
                    Look::Secondary,
                    30.0,
                    working,
                    p,
                )
                .on_press(|s: &mut State| s.models_tab(Tab::Hub)),
            ),
        );
    }
    if !s.models.is_empty() {
        let mut group = card(p, 0.).px(14.);
        for (i, m) in s.models.iter().enumerate() {
            if i != 0 {
                group = group.child(el().w_full().h(1.).fill(p.edge()));
            }
            group = group.child(model_row(s, i, m, working, p));
        }
        list = list.child(group);
    }
    let mut page = col()
        .w_full()
        .h_full()
        .min_h(0.0)
        .px(32.0)
        .pt(40.0)
        .pb(24.0)
        .gap(18.0)
        .child(header(
            l("Ma bibliothèque", "My library"),
            l("Modèles sur ce Mac.", "Models on this Mac."),
            vec![
                button(
                    "import-folder",
                    l("Importer un dossier", "Import folder"),
                    Some(icon::FOLDER_ADD),
                    Look::Secondary,
                    30.0,
                    working,
                    p,
                )
                .on_press(|s: &mut State| s.import_model_folder(None)),
                icon_button(
                    "refresh-library",
                    icon::REFRESH,
                    l("Actualiser", "Refresh"),
                    false,
                    p,
                )
                .on_press(|s: &mut State| s.refresh_models_with(false)),
            ],
            p,
        ));
    match &s.lib.install {
        Install::Idle => {}
        Install::Working(t) => page = page.child(notice(Notice::Info, t, p)),
        Install::Succeeded(t) => page = page.child(notice(Notice::Success, t, p)),
        Install::Failed(t) => page = page.child(notice(Notice::Warning, t, p)),
    }
    if let Some(e) = &s.models_error {
        page = page.child(notice(Notice::Warning, e, p))
    }
    page.child(
        col()
            .key("library-list")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .scroll(ScrollSpec {
                stick_bottom: false,
            })
            .child(list),
    )
}

fn row_icon(c: char, color: Color, p: &Palette) -> El {
    el().size(38.0, 38.0)
        .center()
        .radius(10.0)
        .fill(p.c(0.055))
        .child(glyph(c, 17.0, color))
}

fn model_row(s: &State, i: usize, m: &crate::engine::LocalModel, working: bool, p: &Palette) -> El {
    let loaded = matches!(&s.engine, crate::EngineState::Ready { model, .. } if *model == m.name);
    let decision = s.is_decision_model(m);
    let kind = if decision {
        l("DÉCISION · ", "DECISION · ")
    } else {
        ""
    };
    let bits = m.bits.map_or("—".to_string(), |b| format!("{b:.2} BPW"));
    let format = if m.format.is_empty() {
        "EXL3"
    } else {
        crate::model_format::canonical(&m.format).unwrap_or(&m.format)
    };
    let line = format!(
        "{kind}{} · {format} · {bits} · {}",
        m.model_type.replace('_', " ").to_uppercase(),
        m.size
    );
    let mut name_row = row().gap(8.0).center_y().child(
        text(m.label())
            .help(m.name.clone())
            .font(style(14.0, 500.0))
            .color(p.ink)
            .truncate_middle()
            .selectable(true)
            .shrink(),
    );
    if loaded {
        name_row = name_row.child(
            row()
                .h(24.0)
                .px(10.0)
                .gap(7.0)
                .center_y()
                .radius(12.0)
                .fill(p.c(0.05))
                .child(el().size(7.0, 7.0).radius(3.5).fill(success(p)))
                .child(
                    text(l("Chargé", "Loaded"))
                        .font(style(12.0, 500.0))
                        .color(p.secondary()),
                ),
        );
    }
    let mut r = row()
        .key(format!("model-{i}"))
        .w_full()
        .gap(13.0)
        .center_y()
        .child(row_icon(
            if decision {
                icon::CHECKLIST
            } else {
                icon::CUBE
            },
            if loaded { p.signal() } else { p.secondary() },
            p,
        ))
        .child(
            col()
                .grow(1.0)
                .shrink()
                .gap(4.0)
                .child(name_row)
                .child(digits(
                    text(line)
                        .font(style(12.0, 400.0))
                        .color(p.quiet())
                        .truncate(),
                )),
        );
    let name = m.name.clone();
    if decision {
        r = r.child(
            button(
                &format!("open-decision-{i}"),
                l("Décision", "Decision"),
                Some(icon::CHECKLIST),
                Look::Secondary,
                30.0,
                working,
                p,
            )
            .on_press(move |s: &mut State| s.open_in_decision(&name)),
        );
    } else if !loaded {
        r = r.child(
            button(
                &format!("load-{i}"),
                l("Charger", "Load"),
                None,
                Look::Secondary,
                30.0,
                working,
                p,
            )
            .on_press(move |s: &mut State| s.choose_model(&name)),
        );
    }
    let (name, path, anchor) = (m.name.clone(), m.path.clone(), format!("model-menu-{i}"));
    let blocked = s.removal_blocked();
    r = r.child(
        el().key(anchor.clone())
            .role("button")
            .focusable(true)
            .label(ls(
                format!("Actions pour {}", m.name),
                format!("Actions for {}", m.name),
            ))
            .help(l("Actions du modèle", "Model actions"))
            .size(28.0, 28.0)
            .center()
            .radius(7.0)
            .hover_fill(p.c(0.045))
            .press_fill(p.c(0.11))
            .child(glyph(icon::MORE, 13.0, p.ink))
            .on_press(move |_: &mut State, tx: &mut Tx| {
                let menu = PopupMenu::new()
                    .item(PopupItem::new(
                        "finder",
                        l("Afficher dans Finder", "Show in Finder"),
                    ))
                    .item(
                        PopupItem::new("relocate", l("Relocaliser", "Locate folder"))
                            .enabled(!working),
                    )
                    .separator()
                    .item(
                        PopupItem::new(
                            "remove",
                            l("Examiner le retrait du modèle…", "Review model removal…"),
                        )
                        .enabled(!blocked),
                    );
                let (name, path) = (name.clone(), path.clone());
                tx.popup_menu(
                    menu,
                    anchor.as_str(),
                    move |s: &mut State, picked, _| match picked {
                        Some("finder") => reveal(&path),
                        Some("relocate") => s.import_model_folder(Some(name.clone())),
                        Some("remove") => s.open_storage(Some(models::Focus::Model(name.clone()))),
                        _ => {}
                    },
                );
            }),
    );
    let (name, path) = (m.name.clone(), m.path.clone());
    r.py(15.).on_secondary_press(
        move |_: &mut State, press: rune::PointerPress, tx: &mut Tx| {
            let menu = PopupMenu::new()
                .item(PopupItem::new(
                    "finder",
                    l("Afficher dans Finder", "Show in Finder"),
                ))
                .item(
                    PopupItem::new(
                        "remove",
                        l("Examiner le retrait du modèle…", "Review model removal…"),
                    )
                    .enabled(!blocked),
                );
            let (name, path) = (name.clone(), path.clone());
            tx.popup_menu(menu, press, move |s: &mut State, picked, _| match picked {
                Some("finder") => reveal(&path),
                Some("remove") => s.open_storage(Some(models::Focus::Model(name.clone()))),
                _ => {}
            });
        },
    )
}

fn reveal(path: &str) {
    #[cfg(target_os = "macos")]
    crate::macos::reveal(path);
}

/// `PendingDownloadsView`: an interrupted download, to resume or review.
fn pending_row(s: &State, job: &models::PendingDownload, p: &Palette) -> El {
    let (id, review) = (job.id.clone(), job.id.clone());
    let blocked =
        s.storage_has_active_work() || s.lib.install.working() || s.lib.discarding.is_some();
    card(p, 14.0).key(format!("pending-{}", job.id)).child(
        row()
            .w_full()
            .gap(12.0)
            .center_y()
            .child(row_icon(icon::PAUSE_CIRCLE, warning(p), p))
            .child(
                col()
                    .grow(1.0)
                    .shrink()
                    .gap(4.0)
                    .child(
                        text(job.repo.clone())
                            .font(style(13.0, 500.0))
                            .color(p.ink)
                            .wrap()
                            .max_lines(2),
                    )
                    .child(digits(
                        text(format!(
                            "{} · {}",
                            models::byte_count(job.retained_bytes),
                            l("interrompu", "interrupted")
                        ))
                        .font(style(12.0, 400.0))
                        .color(p.quiet()),
                    )),
            )
            .child(
                button(
                    &format!("resume-{}", job.id),
                    l("Reprendre", "Resume"),
                    None,
                    Look::Primary,
                    30.0,
                    s.lib.downloading.is_some(),
                    p,
                )
                .on_press(move |s: &mut State| s.hub_resume(&id)),
            )
            .child(
                icon_button(
                    &format!("review-{}", job.id),
                    icon::TRASH,
                    l("Examiner les fichiers partiels…", "Review partial files…"),
                    blocked,
                    p,
                )
                .on_press(move |s: &mut State| {
                    s.open_storage(Some(models::Focus::Download(review.clone())))
                }),
            ),
    )
}

// MARK: Hugging Face (`HubBrowserView`)

fn hub(s: &State, p: &Palette, width: f32) -> El {
    let lib = &s.lib;
    let mut page = col()
        .w_full()
        .h_full()
        .min_h(0.0)
        .px(32.0)
        .pt(40.0)
        .pb(24.0)
        .gap(16.0);
    if let Some(detail) = &lib.detail {
        page = page.child(
            col()
                .key("hub-detail")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(details(s, detail, p)),
        );
    } else {
        page = page.child(header(
            "Hugging Face",
            l(
                "Modèles à treillis et téléchargements.",
                "Trellis-quantized models and downloads.",
            ),
            vec![
                icon_button(
                    "hub-refresh",
                    icon::REFRESH,
                    l("Actualiser", "Refresh"),
                    false,
                    p,
                )
                .on_press(|s: &mut State| s.hub_refresh()),
            ],
            p,
        ));
        let (k, _) = kit(p);
        let mut field = row()
            .w_full()
            .gap(9.0)
            .center_y()
            .h(30.0)
            .px(10.0)
            .radius(8.0)
            .fill(p.c(0.045))
            .border(0.5, p.edge())
            .help(l(
                "Rechercher par nom ou auteur/dépôt.",
                "Search by name or owner/repository.",
            ))
            .child(glyph(icon::SEARCH, 13.0, p.quiet()))
            .child(
                text_input(&lib.query, style(13.0, 400.0))
                    .key("hub-search")
                    .label(l("Rechercher sur Hugging Face…", "Search Hugging Face…"))
                    .single_line()
                    .placeholder(
                        l("Rechercher sur Hugging Face…", "Search Hugging Face…"),
                        p.quiet(),
                    )
                    .color(p.ink)
                    .grow(1.0)
                    .on_edit(|s: &mut State| &mut s.lib.query)
                    .on_submit(|s: &mut State, _: &mut Tx| s.hub_search()),
            );
        if lib.searching {
            field = field.child(Spinner::new().size(12.0).color(p.secondary()).build(&k))
        }
        field = field.child(
            el().h(20.0)
                .px(6.0)
                .center()
                .radius(5.0)
                .fill(p.c(0.07))
                .child(
                    text("EXL3 · QTIP · GLQ · EXLR8 · FITQ")
                        .font(style(11.0, 600.0))
                        .color(p.quiet()),
                ),
        );
        page = page.child(field);
        let mut list = col().w_full();
        if lib.query.text.trim().is_empty() {
            list = list.child(recommended(p, width).pb(24.0));
            if !lib.results.is_empty() {
                list =
                    list.child(section_title(l("Tous les modèles", "All models"), None, p).pb(9.0))
            }
        }
        if !lib.results.is_empty() {
            let mut rows = card(p, 0.0).clip_rounded(12.0);
            for (i, m) in lib.results.iter().enumerate() {
                if i > 0 {
                    rows = rows.child(hairline(p))
                }
                rows = rows.child(result_row(i, m, p));
            }
            list = list.child(rows);
        }
        if lib.results.is_empty() && !lib.searching && lib.error.is_none() {
            list = list.child(empty_state(
                icon::SEARCH,
                l("Aucun résultat", "No results"),
                Some(l(
                    "Aucun résultat. Essayez un autre nom ou un dépôt exact.",
                    "No results. Try another name or an exact repository.",
                )),
                Vec::new(),
                p,
            ));
        }
        if lib.results.len() >= 60 {
            list = list.child(
                row().w_full().justify_center().pt(12.0).child(
                    button(
                        "hub-more",
                        l("Afficher plus de résultats", "Show more results"),
                        None,
                        Look::Secondary,
                        30.0,
                        lib.searching || lib.results.len() >= 600,
                        p,
                    )
                    .on_press(|s: &mut State| s.hub_more_results()),
                ),
            );
        }
        page = page.child(
            col()
                .key("hub-list")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(list),
        );
    }
    if let Some(e) = &lib.error {
        page = page.child(notice(Notice::Warning, e, p))
    }
    let mut out = el().w_full().h_full().child(page);
    if lib.loading_detail {
        let (k, _) = kit(p);
        out = out.child(
            row()
                .absolute(0.0, 0.0)
                .w_full()
                .h_full()
                .justify_center()
                .center_y()
                .child(
                    el().padding(20.0)
                        .radius(12.0)
                        .fill(p.canvas)
                        .child(Spinner::new().size(18.0).color(p.secondary()).build(&k)),
                ),
        );
    }
    out
}

fn result_row(i: usize, m: &models::HubModel, p: &Palette) -> El {
    let name = m.id.rsplit('/').next().unwrap_or(&m.id).to_string();
    let owner = m.id.split('/').next().unwrap_or_default().to_string();
    let id = m.id.clone();
    let mut r = row()
        .key(format!("hub-result-{i}"))
        .role("button")
        .focusable(true)
        .label(m.id.clone())
        .w_full()
        .gap(14.0)
        .center_y()
        .py(12.0)
        .px(14.0)
        .hover_fill(p.c(0.045))
        .press_fill(p.c(0.11))
        .child(
            col()
                .grow(1.0)
                .shrink()
                .gap(4.0)
                .child(
                    text(name)
                        .font(style(13.0, 500.0))
                        .color(p.ink)
                        .wrap()
                        .max_lines(2),
                )
                .child(text(owner).font(style(12.0, 400.0)).color(p.quiet())),
        );
    if m.gated {
        r = r.child(
            el().help(l("Accès restreint", "Gated repository"))
                .child(glyph(icon::LOCK, 11.0, p.quiet())),
        )
    }
    r.child(
        row()
            .gap(4.0)
            .center_y()
            .child(glyph(icon::ARROW_DOWN, 11.0, p.quiet()))
            .child(digits(
                text(models::count(m.downloads))
                    .font(style(12.0, 400.0))
                    .color(p.quiet()),
            )),
    )
    .child(glyph(icon::RIGHT, 10.0, p.quiet()))
    .on_press(move |s: &mut State| s.hub_open(&id, None, None))
}

/// The recommended families, in square cards on an adaptive grid (minimum 170, spacing 12).
fn recommended(p: &Palette, width: f32) -> El {
    let columns = (((width + 12.0) / 182.0).floor() as usize).max(1);
    let side = ((width - 12.0 * (columns as f32 - 1.0)) / columns as f32).max(170.0);
    let mut out = col().w_full().gap(12.0).child(section_title(
        l("Recommandés", "Recommended"),
        Some(icon::SPARKLE),
        p,
    ));
    for (family, list) in models::FAMILIES {
        let mut grid = col().w_full().gap(12.0);
        for chunk in list.chunks(columns) {
            let mut line = row().w_full().gap(12.0);
            for m in chunk {
                line = line.child(recommended_card(m, side, p))
            }
            grid = grid.child(line);
        }
        out = out.child(
            col()
                .w_full()
                .gap(9.0)
                .pt(8.0)
                .child(
                    text(family.to_string())
                        .font(style(12.0, 500.0))
                        .color(p.quiet()),
                )
                .child(grid),
        );
    }
    out
}

fn recommended_card(m: &'static Recommended, side: f32, p: &Palette) -> El {
    col()
        .key(format!("rec-{}", m.id))
        .role("button")
        .focusable(true)
        .label(format!("{} {}", m.title, m.parameters))
        .help(m.id.to_string())
        .size(side, side)
        .padding(16.0)
        .gap(9.0)
        .radius(12.0)
        .fill(p.panel())
        .border(0.5, p.c(0.085 * 0.7))
        .hover_fill(p.c(0.075))
        .press_fill(p.c(0.11))
        .child(
            row()
                .w_full()
                .center_y()
                .child(glyph(symbol(m.symbol), 21.0, p.accent()))
                .child(el().grow(1.0))
                .child(text(m.format).font(style(11.0, 600.0)).color(p.quiet())),
        )
        .child(el().grow(1.0).min_h(6.0))
        .child(
            text(m.title.to_string())
                .font(style(17.0, 600.0))
                .color(p.ink)
                .truncate(),
        )
        .child(
            text(m.parameters.to_string())
                .font(style(13.0, 500.0))
                .color(p.ink)
                .wrap(),
        )
        .child(
            text(m.quantization.to_string())
                .font(style(12.0, 400.0))
                .color(p.secondary())
                .wrap(),
        )
        .child(
            row()
                .w_full()
                .pt(3.0)
                .center_y()
                .child(
                    text(l("Voir le modèle", "View model"))
                        .font(style(12.0, 400.0))
                        .color(p.quiet()),
                )
                .child(el().grow(1.0))
                .child(glyph(icon::EXTERNAL, 12.0, p.quiet())),
        )
        .on_press(move |s: &mut State| s.hub_open(m.id, Some(m.revision), m.preferred_variant))
}

fn details(s: &State, detail: &models::HubDetails, p: &Palette) -> El {
    let lib = &s.lib;
    let url = format!("https://huggingface.co/{}", detail.id);
    let mut out = col()
        .w_full()
        .gap(15.0)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    button(
                        "hub-back",
                        l("Recherche", "Search"),
                        Some(icon::BACK),
                        Look::Quiet,
                        26.0,
                        false,
                        p,
                    )
                    .on_press(|s: &mut State| s.hub_back()),
                )
                .child(el().grow(1.0))
                .child(
                    text("Hugging Face ↗")
                        .key("hub-link")
                        .role("link")
                        .focusable(true)
                        .font(style(12.0, 500.0))
                        .color(p.secondary())
                        .on_press(move |_: &mut State| open_url(&url)),
                ),
        )
        .child(
            text(detail.id.clone())
                .font(style(16.0, 600.0))
                .color(p.ink)
                .wrap()
                .max_lines(2)
                .selectable(true),
        );
    // Version, quantization and variant on the left; the size and Download on the right.
    let revisions: Vec<String> = std::iter::once(detail.revision.clone())
        .chain(
            detail
                .branches
                .iter()
                .filter(|b| **b != detail.revision)
                .cloned(),
        )
        .collect();
    let revision_title = |r: &str| {
        if r.len() == 40 {
            format!("{}{}", l("Révision ", "Revision "), &r[..8])
        } else {
            r.to_string()
        }
    };
    let mut left = col()
        .gap(6.0)
        .child(
            text(l("Version", "Version"))
                .font(style(13.0, 600.0))
                .color(p.ink),
        )
        .child(picker(
            "hub-revision",
            l("Révision ou branche", "Revision or branch"),
            revision_title(&detail.revision),
            revisions
                .iter()
                .map(|r| (r.clone(), revision_title(r), *r == detail.revision))
                .collect(),
            |s, r| {
                if let Some(id) = s.lib.detail.as_ref().map(|d| d.id.clone()) {
                    s.hub_open(&id, Some(r), None)
                }
            },
            p,
        ));
    let choices = models::recommended_choices(&detail.id);
    if choices.len() > 1 {
        let current = choices
            .iter()
            .find(|c| c.id == detail.id)
            .map_or(detail.id.clone(), |c| c.label.to_string());
        left = left.child(
            row()
                .gap(8.0)
                .center_y()
                .child(
                    text(l("Quantification", "Quantization"))
                        .font(style(13.0, 400.0))
                        .color(p.ink),
                )
                .child(picker(
                    "hub-quantization",
                    l("Quantification", "Quantization"),
                    current,
                    choices
                        .iter()
                        .map(|c| (c.id.to_string(), c.label.to_string(), c.id == detail.id))
                        .collect(),
                    |s, id| s.hub_choose(id),
                    p,
                )),
        );
    }
    if detail.variants.len() > 1 {
        let current = lib
            .selected_variant()
            .map_or(String::new(), |v| v.label.clone());
        left = left.child(
            row()
                .gap(8.0)
                .center_y()
                .child(
                    text(l("Variante", "Variant"))
                        .font(style(13.0, 400.0))
                        .color(p.ink),
                )
                .child(picker(
                    "hub-variant",
                    l("Variante", "Variant"),
                    current,
                    detail
                        .variants
                        .iter()
                        .map(|v| (v.id.clone(), v.label.clone(), v.id == lib.variant_id))
                        .collect(),
                    |s, id| s.lib.variant_id = id.to_string(),
                    p,
                )),
        );
    }
    let mut right = col().gap(6.0).items_end();
    if let Some(v) = lib.selected_variant() {
        right = right
            .child(digits(
                text(models::byte_count(v.size_bytes))
                    .font(style(16.0, 600.0))
                    .color(p.ink),
            ))
            .child(
                text(l("à télécharger", "to download"))
                    .font(style(12.0, 400.0))
                    .color(p.quiet()),
            );
    }
    let blocked = lib
        .selected_variant()
        // Recheck disk space on click, even when the last estimate was too low.
        .is_none_or(|v| v.refusal(None).is_some())
        || lib.downloading.is_some()
        || lib.loading_detail;
    out = out.child(
        card(p, 14.0).child(
            row()
                .w_full()
                .gap(14.0)
                .child(left)
                .child(el().grow(1.0))
                .child(right)
                .child(
                    button(
                        "hub-download",
                        if !blocked
                            && lib
                                .selected_variant()
                                .is_some_and(|v| v.refusal(lib.free_disk).is_some())
                        {
                            l("Réessayer", "Retry")
                        } else {
                            l("Télécharger", "Download")
                        },
                        Some(icon::LINE_TO),
                        Look::Primary,
                        36.0,
                        blocked,
                        p,
                    )
                    .on_press(|s: &mut State| s.hub_download()),
                ),
        ),
    );
    if let Some(v) = lib.selected_variant() {
        if let Some(reason) = v.refusal(lib.free_disk) {
            out = out.child(notice(Notice::Warning, reason, p));
        }
        let plan = models::advice(v.size_bytes, v.preview.as_ref(), lib.advice_context);
        let flash = v.preview.as_ref().and_then(|p| p.model_type.as_deref()) == Some("qwen4_exp");
        let nano = detail.id == models::NEMO;
        let mut checks = vec![];
        if let Some(free) = lib.free_disk {
            let bytes = models::byte_count(free.min(i64::MAX as u64) as i64);
            checks.push(ls(
                format!("{bytes} libres sur le disque"),
                format!("{bytes} free on disk"),
            ));
        }
        if !flash && !nano && plan.weights > 0 {
            let bytes = models::byte_count(plan.weights);
            checks.push(if plan.cache.is_some() {
                ls(
                    format!("Poids et cache estimés à {bytes}"),
                    format!("Estimated weights and cache {bytes}"),
                )
            } else {
                ls(
                    format!("Poids seuls {bytes} · cache inconnu"),
                    format!("Weights only {bytes} · cache unknown"),
                )
            });
        }
        if !checks.is_empty() {
            out = out.child(
                text(checks.join("  ·  "))
                    .font(style(12., 400.))
                    .color(p.secondary())
                    .wrap(),
            );
        }
        if nano {
            out = out.child(text(l(
                "Aperçu expérimental · Chat texte uniquement, jusqu’à 131 072 tokens avec le moteur compatible, réponse comprise. Les experts sont lus à la demande sur SSD. Testé sur Mac M5 avec 24 Go de mémoire.",
                "Experimental preview · Text chat only, up to 131,072 tokens with a compatible engine, including history and reply. Experts are read from SSD on demand. Tested on a Mac M5 with 24 GB of memory.",
            )).font(style(12.0, 400.0)).color(p.secondary()).wrap());
        } else if flash {
            out = out.child(text(l(
                "Flash Next utilise le streaming SSD : la taille du téléchargement n’est pas la RAM requise. Le moteur charge les experts à la demande dans un cache borné ; l’empreinte dépend du contexte et de la mémoire disponible.",
                "Flash Next uses SSD streaming: download size is not the required RAM. The engine loads experts on demand into a bounded cache; memory use depends on context and available memory.")).font(style(12.0, 400.0)).color(p.secondary()).wrap());
        } else {
            out = out.child(advice(s, v.size_bytes, v.preview.as_ref(), p));
        }
    }
    if s.lib.linked_repo.as_deref() == Some(detail.id.as_str()) {
        out = out.child(notice(Notice::Info, l(
            "Ouvert depuis un lien Trellis (Hugging Face). Vérifiez la variante et sa taille : rien n’est téléchargé avant votre clic sur Télécharger.",
            "Opened from a Trellis link (Hugging Face). Check the variant and its size: nothing downloads until you click Download."), p).key("hub-link-notice"));
    }
    if detail.variants.is_empty() {
        out = out.child(notice(Notice::Warning, l(
            "Aucun checkpoint à treillis complet sur cette révision. Essayez une branche BPW. Les poids ambigus partageant un même descripteur ne sont pas mélangés.",
            "No complete trellis-quantized checkpoint at this revision. Try a BPW branch. Ambiguous weights sharing one descriptor are not mixed."), p));
    }
    if detail.gated {
        out = out.child(notice(Notice::Warning, l(
            "Dépôt à accès restreint : acceptez sa licence sur Hugging Face et connectez votre compte dans les Réglages.",
            "Gated repository: accept its license on Hugging Face and sign in in Settings."), p));
    }
    out.child(section_title(
        l("Fiche du modèle", "Model card"),
        Some(icon::DOC),
        p,
    ))
    .child(model_card(detail, p))
    .child(
        text(l(
            "La compatibilité dépend du format et de l’architecture du modèle.",
            "Compatibility depends on the checkpoint format and model architecture.",
        ))
        .font(style(12.0, 400.0))
        .color(p.quiet())
        .wrap(),
    )
}

fn open_url(url: &str) {
    #[cfg(target_os = "macos")]
    crate::macos::open_url(url);
}

/// `ModelCardView`: the README without its metadata, drawn as Markdown; links leave for the
/// browser, resolved against the repository at its commit.
fn model_card(detail: &models::HubDetails, p: &Palette) -> El {
    let quiet = |w: &str| {
        text(w.to_string())
            .font(style(13.0, 400.0))
            .color(p.secondary())
            .wrap()
    };
    let Some(base) = models::card_base_url(&detail.id, &detail.commit) else {
        return quiet(l(
            "Impossible d’afficher la fiche du modèle.",
            "Unable to display the model card.",
        ));
    };
    let source = if detail.readme.is_empty() {
        l("Aucun README disponible.", "No README available.").to_string()
    } else {
        detail.readme.clone()
    };
    if source.len() > models::CARD_MAXIMUM_BYTES {
        return quiet(l(
            "Impossible d’afficher la fiche du modèle.",
            "Unable to display the model card.",
        ));
    }
    let (k, md) = kit(p);
    col()
        .key(format!("card-{}-{}", detail.id, detail.commit))
        .w_full()
        .padding(4.0)
        .child(
            Markdown::new(models::card_content(&source))
                .style(md)
                .selectable(true)
                .on_link(move |_: &mut State, href: &str| {
                    if let Some(url) = models::card_link(href, &base) {
                        open_url(&url)
                    }
                })
                .build(&k),
        )
        .cache()
}

/// `ModelAdviceView`: a disclosure with the planned context and the memory estimate.
fn advice(s: &State, size: i64, preview: Option<&models::HubModelPreview>, p: &Palette) -> El {
    let a = models::advice(size, preview, s.lib.advice_context);
    let fit = models::fit(a.weights, models::physical_memory());
    let font = style(10.0, 400.0);
    let (mark, support) = match preview {
        Some(v) if v.architecture_supported => (
            icon::PASS,
            l("architecture reconnue", "recognized architecture"),
        ),
        Some(_) => (icon::WARNING, l("non prise en charge", "unsupported")),
        None => (icon::INFO, l("à vérifier", "check support")),
    };
    let open = s.lib.advice_open;
    let label = row()
        .key("advice")
        .role("button")
        .focusable(true)
        .checked(open)
        .label(l("Estimation mémoire", "Memory estimate"))
        .w_full()
        .gap(10.0)
        .center_y()
        .child(glyph(
            if open { icon::DOWN } else { icon::RIGHT },
            8.0,
            p.secondary(),
        ))
        .child(
            row()
                .gap(5.0)
                .center_y()
                .child(glyph(mark, 10.0, p.ink))
                .child(
                    text(
                        preview
                            .and_then(|v| v.model_type.clone())
                            .unwrap_or_else(|| {
                                l("Architecture inconnue", "Unknown architecture").into()
                            }),
                    )
                    .font(font)
                    .color(p.ink),
                ),
        )
        .child(text(support).font(font).color(p.secondary()))
        .child(el().grow(1.0))
        .child(
            text(l("Estimation mémoire", "Memory estimate"))
                .font(font)
                .color(p.secondary()),
        )
        .on_press(|s: &mut State| s.lib.advice_open = !s.lib.advice_open);
    let mut body = col()
        .w_full()
        .padding(10.0)
        .radius(8.0)
        .fill(p.c(0.045))
        .child(label);
    if open {
        let cap = (i64::MAX / 2) as f64;
        let mut lines = col().w_full().gap(7.0).pt(10.0).child(
            row()
                .gap(8.0)
                .center_y()
                .child(
                    text(ls(
                        format!("Contexte prévu : {} tokens", a.tokens),
                        format!("Planned context: {} tokens", a.tokens),
                    ))
                    .font(font)
                    .color(p.ink),
                )
                .child(step(
                    "advice-less",
                    icon::MINUS,
                    s.lib.advice_context <= 512,
                    |s| s.lib.advice_context = s.lib.advice_context.saturating_sub(512).max(512),
                    p,
                ))
                .child(step(
                    "advice-more",
                    icon::PLUS,
                    s.lib.advice_context >= 131_072,
                    |s| s.lib.advice_context = (s.lib.advice_context + 512).min(131_072),
                    p,
                )),
        );
        match a.cache {
            Some(cache) => {
                if size > 0 {
                    lines = lines.child(
                        text(format!(
                            "{}{}",
                            l(
                                "Poids + cache théorique : ",
                                "Weights + theoretical cache: "
                            ),
                            models::byte_count(a.estimate.min(cap) as i64)
                        ))
                        .font(font)
                        .color(p.ink),
                    )
                }
                lines = lines.child(
                    text(format!(
                        "{}{}",
                        l(
                            "Cache KV FP16 et état récurrent : ",
                            "FP16 KV cache and recurrent state: "
                        ),
                        models::byte_count(cache.min(cap) as i64)
                    ))
                    .font(font)
                    .color(p.ink),
                );
            }
            None => {
                lines = lines.child(
                    text(l(
                        "Cache pour cette architecture : non estimé avant chargement.",
                        "Cache for this architecture: not estimated before loading.",
                    ))
                    .font(font)
                    .color(p.ink),
                )
            }
        }
        lines = lines.child(row().gap(5.0).child(glyph(if fit == models::Fit::Comfortable { icon::PASS } else { icon::INFO }, 10.0, p.ink))
                .child(text(models::fit_message(fit)).font(font).color(p.ink).wrap().grow(1.0)))
            .child(text(l(
                "Estimation, pas une garantie : buffers, cache de préfixe, MTP, arrondis d’allocation et macOS s’ajoutent. La disposition exacte des poids sera vérifiée au chargement. Comparez la taille et le BPW des variantes ; leur qualité n’est pas mesurée ici.",
                "Estimate, not a guarantee: buffers, prefix cache, MTP, allocation rounding and macOS add memory. Exact weight layout is checked on load. Compare variant sizes and BPW; quality is not measured here.")).font(font).color(p.secondary()).wrap());
        body = body.child(lines);
    }
    body
}

/// One half of a `Stepper`.
fn step(key: &str, c: char, disabled: bool, f: fn(&mut State), p: &Palette) -> El {
    let b = el()
        .key(key.to_string())
        .role("button")
        .focusable(true)
        .label(key.to_string())
        .size(20.0, 18.0)
        .center()
        .radius(5.0)
        .fill(p.c(0.07))
        .hover_fill(p.c(0.1))
        .press_fill(p.c(0.14))
        .child(glyph(c, 9.0, p.ink))
        .on_press(move |s: &mut State| f(s));
    if disabled {
        b.disabled(true).opacity(0.38)
    } else {
        b
    }
}

// MARK: downloads (`DownloadNotificationButton`, `DownloadProgressCard`)

pub(crate) fn downloads_button(s: &State, p: &Palette) -> El {
    let lib = &s.lib;
    let mut b = el()
        .key("downloads")
        .role("button")
        .focusable(true)
        .label(l("Téléchargements", "Downloads"))
        .help(l("Téléchargements", "Downloads"))
        .a11y_value(models::status_description(lib))
        .size(30.0, 30.0)
        .center()
        .radius(8.0)
        .hover_fill(p.c(0.075))
        .press_fill(p.c(0.11))
        .child(glyph(icon::DOWNLOAD, 13.0, p.secondary()))
        .on_press(|s: &mut State| {
            if s.page != crate::Page::Models {
                s.open_models()
            }
            s.lib.downloads_open = !s.lib.downloads_open;
        });
    if s.page == crate::Page::Models && lib.downloads_open {
        b = b.fill(p.c(0.075))
    }
    if lib.status != DownloadStatus::Idle {
        b = b.child(el().absolute(22.0, 2.0).size(6.0, 6.0).radius(3.0).fill(
            if lib.status == DownloadStatus::Failed {
                orange(p)
            } else {
                p.accent()
            },
        ));
    }
    b
}

/// The downloads popover and the removal confirmation, over the page.
pub fn overlays(s: &State, p: &Palette) -> Vec<El> {
    let mut out = Vec::new();
    if s.lib.downloads_open {
        let mut body = col().w(330.0).padding(18.0).gap(16.0).child(
            text(l("Téléchargements", "Downloads"))
                .font(style(14.0, 600.0))
                .color(p.ink),
        );
        body = body.child(match &s.lib.last_repo {
            Some(repo) => progress_card(s, repo, p),
            None => text(l(
                "Aucun téléchargement en cours",
                "No downloads in progress",
            ))
            .font(style(12.0, 400.0))
            .color(p.secondary()),
        });
        out.push(
            el().key("downloads-scrim")
                .anchored_backdrop("downloads")
                .w_full()
                .h_full()
                .on_press(|s: &mut State| s.lib.downloads_open = false),
        );
        out.push(
            col()
                .key("downloads-popover")
                .role("dialog")
                .label(l("Téléchargements", "Downloads"))
                .anchored("downloads", rune::Side::Bottom, rune::Align::Start, 6.0)
                .radius(14.0)
                .fill(p.canvas)
                .border(0.5, p.edge())
                .clip_rounded(14.0)
                .shadow(2.0, 6.0, Color::BLACK.alpha(0.08))
                .shadow(12.0, 30.0, Color::BLACK.alpha(0.16))
                .child(body),
        );
    }
    if let Some(r) = &s.storage.requested {
        let removal = r.clone();
        out.push(
            el().key("removal-scrim")
                .absolute(0.0, 0.0)
                .w_full()
                .h_full()
                .fill(Color::BLACK.alpha(0.28))
                .on_press(|s: &mut State| s.storage.requested = None),
        );
        out.push(
            row()
                .key("removal-center")
                .absolute(0.0, 0.0)
                .w_full()
                .h_full()
                .justify_center()
                .center_y()
                .child(
                    col()
                        .key("removal-alert")
                        .role("alertdialog")
                        .label(r.title())
                        .w(300.0)
                        .padding(20.0)
                        .gap(14.0)
                        .radius(14.0)
                        .fill(p.canvas)
                        .border(0.5, p.edge())
                        .shadow(12.0, 30.0, Color::BLACK.alpha(0.2))
                        .child(text(r.title()).font(style(14.0, 600.0)).color(p.ink).wrap())
                        .child(
                            text(r.message())
                                .font(style(12.5, 400.0))
                                .color(p.secondary())
                                .wrap(),
                        )
                        .child(
                            row()
                                .w_full()
                                .gap(8.0)
                                .child(el().grow(1.0))
                                .child(
                                    button(
                                        "removal-cancel",
                                        l("Annuler", "Cancel"),
                                        None,
                                        Look::Secondary,
                                        28.0,
                                        false,
                                        p,
                                    )
                                    .on_press(|s: &mut State| s.storage.requested = None),
                                )
                                .child(
                                    button(
                                        "removal-confirm",
                                        r.title(),
                                        None,
                                        Look::Destructive,
                                        28.0,
                                        false,
                                        p,
                                    )
                                    .on_press(
                                        move |s: &mut State| {
                                            s.storage.requested = None;
                                            s.storage_remove(removal.clone());
                                        },
                                    ),
                                ),
                        ),
                ),
        );
    }
    out
}

fn progress_card(s: &State, repo: &str, p: &Palette) -> El {
    let lib = &s.lib;
    let (k, _) = kit(p);
    let active = lib.status == DownloadStatus::Transferring;
    let failed = lib.status == DownloadStatus::Failed;
    let mark = match lib.status {
        DownloadStatus::Complete => icon::PASS,
        DownloadStatus::Failed => icon::ERROR,
        _ => icon::PACKAGE,
    };
    let mut top = row()
        .w_full()
        .gap(10.0)
        .child(el().size(20.0, 22.0).center().child(glyph(
            mark,
            16.0,
            if failed { orange(p) } else { p.secondary() },
        )))
        .child(
            col()
                .grow(1.0)
                .shrink()
                .gap(3.0)
                .child(
                    text(repo.rsplit('/').next().unwrap_or(repo).to_string())
                        .font(style(12.0, 600.0))
                        .color(p.ink)
                        .truncate_middle()
                        .max_lines(2),
                )
                .child(
                    text(models::card_title(lib))
                        .font(style(11.0, 400.0))
                        .color(p.secondary()),
                ),
        );
    let job = lib
        .pending
        .iter()
        .find(|j| j.repo == repo)
        .map(|j| j.id.clone());
    if active {
        top = top.child(
            el().key("download-pause")
                .role("button")
                .focusable(true)
                .label(l("Suspendre le téléchargement", "Pause download"))
                .help(l("Suspendre le téléchargement", "Pause download"))
                .size(28.0, 28.0)
                .center()
                .radius(8.0)
                .hover_fill(p.c(0.075))
                .press_fill(p.c(0.11))
                .child(glyph(icon::PAUSE, 12.0, p.ink))
                .on_press(|s: &mut State| s.hub_pause()),
        );
    } else if matches!(lib.status, DownloadStatus::Paused | DownloadStatus::Failed)
        && let Some(id) = job
    {
        top = top.child(
            button(
                "download-resume",
                l("Reprendre", "Resume"),
                None,
                Look::Secondary,
                22.0,
                false,
                p,
            )
            .on_press(move |s: &mut State| s.hub_resume(&id)),
        );
    }
    let mut card = col().w_full().gap(12.0).child(top);
    if let Some(fraction) = lib.progress.fraction() {
        let total = if lib.progress.total > 0.0 {
            models::volume(lib.progress.total)
        } else {
            "—".into()
        };
        card = card.child(progress_bar(fraction, p)).child(
            row()
                .w_full()
                .child(digits(
                    text(format!(
                        "{} / {total}",
                        models::volume(lib.progress.completed)
                    ))
                    .font(style(11.0, 400.0))
                    .color(p.secondary()),
                ))
                .child(el().grow(1.0))
                .child(digits(
                    text(models::percent(fraction))
                        .font(style(11.0, 400.0))
                        .color(p.secondary()),
                )),
        );
    } else if active {
        card = card.child(Spinner::new().size(12.0).color(p.secondary()).build(&k));
    }
    if active
        && lib.progress.phase == models::Phase::Download
        && let Some(rate) = lib.progress.bytes_per_second
    {
        card = card.child(digits(
            text(format!(
                "{} {}",
                models::number(rate / 1_000_000.0, 1),
                l("Mo/s", "MB/s")
            ))
            .font(style(11.0, 400.0))
            .color(p.secondary()),
        ));
    }
    if let Some(m) = &lib.message
        && lib.status != DownloadStatus::Complete
    {
        card = card.child(
            text(m.clone())
                .font(style(11.0, 400.0))
                .color(if failed { orange(p) } else { p.secondary() })
                .wrap()
                .selectable(true),
        );
    }
    card
}

// MARK: storage (`ModelStorageView`)

fn storage(s: &State, p: &Palette, column: f32) -> El {
    let st = &s.storage;
    let narrow = column < 610.0;
    let (k, _) = kit(p);
    let mut page = col()
        .w_full()
        .px(if narrow { 24.0 } else { 32.0 })
        .pt(40.0)
        .pb(36.0)
        .gap(20.0)
        .child(header(
            l("Stockage des modèles", "Model storage"),
            l(
                "Ce que les modèles occupent sur le disque, et ce qu’un retrait libérerait.",
                "What models take on disk, and what a removal would free.",
            ),
            vec![
                icon_button(
                    "storage-refresh",
                    icon::REFRESH,
                    l("Actualiser le stockage", "Refresh storage"),
                    st.loading,
                    p,
                )
                .on_press(|s: &mut State| {
                    s.storage.error = None;
                    s.storage_refresh()
                }),
            ],
            p,
        ));
    if let Some(e) = &st.error {
        page = page.child(notice(Notice::Error, e, p))
    }
    if let Some(inv) = &st.inventory {
        page = page.child(summary(inv, p));
        let duplicates = inv.possible_duplicates(&s.models);
        let partial = inv
            .items
            .iter()
            .filter(|i| i.kind == Kind::PartialDownload)
            .count();
        if partial > 0 || !duplicates.is_empty() || !inv.unregistered.is_empty() {
            let mut review = col().w_full().gap(8.).child(section_title(
                l("À vérifier", "Review storage"),
                None,
                p,
            ));
            let detail = |s: String| text(s).font(style(12., 400.)).color(p.secondary()).wrap();
            if partial > 0 {
                review=review.child(detail(ls(format!("Téléchargements interrompus ({partial}). Reprenez-les dans Activité ou supprimez les fichiers partiels ci-dessous."),format!("Interrupted downloads ({partial}). Resume in Activity or remove partial files below."))));
            }
            for pair in duplicates {
                review = review.child(detail(ls(
                    format!("Doublon possible · {pair}"),
                    format!("Possible duplicate · {pair}"),
                )));
            }
            for (i, path) in inv.unregistered.iter().enumerate() {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                let folder = path.to_string_lossy().to_string();
                review = review.child(
                    row()
                        .w_full()
                        .center_y()
                        .gap(8.)
                        .child(
                            detail(ls(
                                format!("Dossier hors bibliothèque · {name}"),
                                format!("Folder outside library · {name}"),
                            ))
                            .grow(1.)
                            .shrink(),
                        )
                        .child(
                            crate::settings::button(
                                &format!("orphan-{i}"),
                                l("Voir dans le Finder", "Show in Finder"),
                                None,
                                p,
                            )
                            .on_press(move |_: &mut State| crate::macos::reveal_selecting(&folder)),
                        ),
                );
            }
            page = page.child(card(p, 14.).child(review));
        }
        if inv.items.is_empty() {
            page = page.child(card(p, 0.0).child(empty_state(
                icon::DRIVE,
                l(
                    "Aucun fichier de modèle recensé sur ce Mac.",
                    "No model files found on this Mac.",
                ),
                None,
                Vec::new(),
                p,
            )));
        } else {
            for kind in Kind::ORDER {
                let items: Vec<&Item> = inv.items.iter().filter(|i| i.kind == kind).collect();
                if !items.is_empty() {
                    page = page.child(section(s, kind, &items, narrow, p))
                }
            }
        }
    } else if st.loading {
        page = page.child(
            row()
                .gap(10.0)
                .center_y()
                .child(Spinner::new().size(12.0).color(p.secondary()).build(&k))
                .child(
                    text(l("Analyse des dossiers…", "Scanning folders…"))
                        .font(style(12.5, 400.0))
                        .color(p.secondary()),
                ),
        );
    }
    col()
        .key("storage")
        .w_full()
        .h_full()
        .min_h(0.0)
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(page)
}

fn bytes(v: i64) -> String {
    if v == 0 {
        l("0 octet", "0 bytes").into()
    } else {
        models::byte_count(v)
    }
}

fn summary(inv: &crate::storage::Inventory, p: &Palette) -> El {
    let mut c = card(p, 18.0)
        .radius(13.0)
        .gap(5.0)
        .role("group")
        .child(
            text(l("Espace utilisé", "Space used"))
                .font(style(12.0, 500.0))
                .color(p.secondary()),
        )
        .child(digits(
            text(bytes(inv.total_bytes))
                .font(style(36.0, 600.0).tracking(-0.6))
                .color(p.ink),
        ))
        .child(
            text(if inv.shared_bytes > 0 {
                ls(
                    format!("sur le disque, dont {} partagés", bytes(inv.shared_bytes)),
                    format!("on disk, including {} shared", bytes(inv.shared_bytes)),
                )
            } else {
                l("sur le disque", "on disk").into()
            })
            .font(style(13.0, 400.0))
            .color(p.secondary()),
        );
    if inv.total_bytes > 0 && inv.shared_bytes > 0 {
        let f = (inv.shared_bytes as f64 / inv.total_bytes as f64).min(1.0) as f32;
        c = c.child(
            el().pt(2.0).child(
                el().w(225.0)
                    .h(4.0)
                    .radius(2.0)
                    .fill(p.c(0.085))
                    .clip_rounded(2.0)
                    .child(
                        el().w_frac(f)
                            .h_full()
                            .radius(2.0)
                            .fill(p.accent().alpha(0.8)),
                    ),
            ),
        );
    }
    c
}

fn section(s: &State, kind: Kind, items: &[&Item], narrow: bool, p: &Palette) -> El {
    let (title, c) = match kind {
        Kind::ManagedModel => (l("Modèles installés", "Installed models"), icon::PACKAGE),
        Kind::ExternalModel => (l("Dossiers externes", "External folders"), icon::FOLDER),
        Kind::PartialDownload => (
            l("Téléchargements interrompus", "Interrupted downloads"),
            icon::DOWNLOAD,
        ),
        Kind::SharedCache => (l("Cache partagé", "Shared cache"), icon::LAYERS),
    };
    let mut list = card(p, 0.0).clip_rounded(12.0);
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            list = list.child(hairline(p))
        }
        list = list.child(storage_row(s, item, narrow, p));
    }
    col()
        .w_full()
        .gap(9.0)
        .child(section_title(title, Some(c), p))
        .child(list)
}

fn storage_row(s: &State, item: &Item, narrow: bool, p: &Palette) -> El {
    let selected = s.storage.selected.as_ref() == Some(&item.id);
    let id = item.id.clone();
    let mut words = col().grow(1.0).shrink().gap(4.0).child(
        text(
            item.registry_name
                .as_deref()
                .map_or_else(|| item.name.clone(), |name| s.model_label(name)),
        )
        .help(item.name.clone())
        .font(style(13.0, 500.0))
        .color(p.ink)
        .wrap()
        .max_lines(2),
    );
    if narrow || !item.can_remove_files {
        words = words.child(
            text(if item.complete {
                bytes(item.allocated_bytes)
            } else {
                l("Taille incomplète", "Size incomplete").into()
            })
            .font(style(12.0, 400.0))
            .color(p.quiet()),
        );
    }
    let mut head = row_button(format!("storage.row.{}", item.id), p, selected, 0.0)
        .w_full()
        .label(item.name.clone())
        .a11y_value(
            if selected {
                l("Détails affichés", "Details shown")
            } else {
                ""
            }
            .to_string(),
        )
        .gap(10.0)
        .py(11.0)
        .px(14.0)
        .child(words);
    if item.can_remove_files {
        head = head.child(
            col()
                .gap(2.0)
                .items_end()
                .child(digits(
                    text(bytes(item.reclaimable_bytes))
                        .font(style(13.0, 500.0))
                        .color(p.ink),
                ))
                .child(
                    text(l("récupérables (est.)", "recoverable (est.)"))
                        .font(style(12.0, 400.0))
                        .color(p.quiet()),
                ),
        );
    }
    head = head
        .child(glyph(
            if selected { icon::DOWN } else { icon::RIGHT },
            9.5,
            p.quiet(),
        ))
        .on_press(move |s: &mut State| {
            s.storage.selected = if s.storage.selected.as_ref() == Some(&id) {
                None
            } else {
                Some(id.clone())
            };
            s.storage.error = None
        });
    let mut out = col()
        .key(format!("storage-row-{}", item.id))
        .w_full()
        .child(head);
    if selected {
        out = out.child(storage_details(s, item, p))
    }
    out
}

fn storage_details(s: &State, item: &Item, p: &Palette) -> El {
    let font = style(12.5, 400.0);
    let path = item.path.clone();
    let shown = match std::env::var("HOME") {
        Ok(h) if !h.is_empty() && (item.path == h || item.path.starts_with(&format!("{h}/"))) => {
            format!("~{}", &item.path[h.len()..])
        }
        _ => item.path.clone(),
    };
    let mut d = col().w_full().gap(8.0).px(14.0).pt(4.0).pb(14.0).child(
        row()
            .key(format!("storage-reveal-{}", item.id))
            .role("link")
            .focusable(true)
            .label(format!(
                "{}, {}",
                l("Afficher dans le Finder", "Show in Finder"),
                item.path
            ))
            .help(item.path.clone())
            .gap(5.0)
            .center_y()
            .child(glyph(icon::FOLDER, 12.0, p.secondary()))
            .child(
                text(shown)
                    .font(style(12.0, 400.0))
                    .color(p.secondary())
                    .truncate_middle()
                    .shrink(),
            )
            .child(glyph(icon::EXTERNAL, 9.0, p.secondary()))
            .on_press(move |_: &mut State| reveal(&path)),
    );
    let line = |w: String| text(w).font(font).color(p.secondary()).wrap();
    if item.can_remove_files {
        d = d.child(line(ls(
            format!("{} sur le disque", bytes(item.allocated_bytes)),
            format!("{} on disk", bytes(item.allocated_bytes)),
        )))
    }
    if item.shared_bytes > 0 {
        let owners = item.other_owners.join(", ");
        let b = bytes(item.shared_bytes);
        d = d.child(line(if owners.is_empty() {
            ls(
                format!("{b} partagés avec d’autres fichiers."),
                format!("{b} shared with other files."),
            )
        } else {
            ls(
                format!("{b} partagés avec {owners}."),
                format!("{b} shared with {owners}."),
            )
        }));
    }
    let note = match item.kind {
        Kind::ExternalModel => Some(l(
            "Ce dossier est géré en dehors de Studio.",
            "This folder is managed outside Studio.",
        )),
        Kind::SharedCache => Some(l(
            "Ce cache peut être utilisé par d’autres applications.",
            "Other apps may use this cache.",
        )),
        _ if !item.can_remove_files => Some(l(
            "Studio ne peut pas retirer ces fichiers en toute sécurité.",
            "Studio cannot safely remove these files.",
        )),
        Kind::ManagedModel => Some(l(
            "L’espace estimé sera libéré après vidage de la Corbeille.",
            "The estimated space becomes available after emptying Trash.",
        )),
        _ => None,
    };
    if let Some(n) = note {
        d = d.child(line(n.to_string()))
    }
    let busy = s.storage_busy();
    let mut actions = row().gap(10.0).pt(3.0).flex_wrap();
    if item.can_remove_files {
        let removal = Removal {
            item: item.clone(),
            files: true,
        };
        actions = actions.child(
            button(
                "storage.removeFiles",
                &format!("{}…", removal.title()),
                None,
                Look::Destructive,
                30.0,
                busy,
                p,
            )
            .on_press(move |s: &mut State| s.storage.requested = Some(removal.clone())),
        );
    }
    if item.registry_name.is_some() {
        let removal = Removal {
            item: item.clone(),
            files: false,
        };
        actions = actions.child(
            button(
                "storage.unregister",
                &format!("{}…", removal.title()),
                None,
                Look::Secondary,
                30.0,
                busy,
                p,
            )
            .on_press(move |s: &mut State| s.storage.requested = Some(removal.clone())),
        );
    }
    d.child(actions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_model_cards_keep_the_quantization_and_download_controls_in_view() {
        for width in [820.0, 920.0, 1320.0] {
            let mut state = State::default();
            crate::scene_models_detail(&mut state);
            let detail = state.lib.detail.as_mut().unwrap();
            detail.readme = format!(
                "| Model | Size |\n|---|---|\n| {} | 12 GB |",
                "WideColumn".repeat(40)
            );
            let mut runtime = rune::Runtime::new(
                state,
                |s, cx| {
                    window(
                        s,
                        &crate::view::palette(s.dark, s.look()),
                        cx.window_size().0,
                    )
                },
                (width, 840.0),
                rune::Env::default(),
            );
            runtime.frame(0.0);
            let elements = runtime.elements();
            for key in ["hub-quantization", "hub-download"] {
                let control = elements
                    .iter()
                    .find(|e| e.key.as_deref() == Some(key))
                    .unwrap();
                let [x, y, w, h] = control.rect;
                assert!(
                    x >= 0.0 && y >= 0.0 && w > 0.0 && h > 0.0 && x + w <= width && y + h <= 840.0,
                    "{key} at {:?} outside the {width}-point window",
                    control.rect
                );
            }
        }
    }
}
