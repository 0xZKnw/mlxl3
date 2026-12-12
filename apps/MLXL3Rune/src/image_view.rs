//! The Images page, after `ImageGenerationView.swift` and `ImageHistoryView.swift`: a
//! full-window page with its own sidebar (Generate, Image to SVG, History; the model, its
//! variant, installation and settings; Back), the preview and composer with the edit
//! reference, and the saved pictures with their detail.

use std::collections::HashMap;
use std::sync::Mutex;

use rune::{
    El, Pixels, PopupItem, PopupMenu, ScrollSpec, SurfaceFit, Tx, col, el, row, text, text_input,
};
use rune_kit::{SegmentedControl, Spinner, Switch};

use crate::State;
use crate::decision_view::{field, mono};
use crate::i18n::l;
use crate::image::{Availability, EDIT_SIZE, Tab};
use crate::image_store::{Record, Size, Variant};
use crate::models_view::{
    Look, Notice, button, card, digits, failure, icon_button, notice, section_title, success,
    warning,
};
use crate::view::{Palette, glyph, kit, row_button, style};

pub(crate) mod icon {
    pub const WAND: char = '\u{EBCF}';
    pub const VECTOR: char = '\u{F0559}';
    pub const HISTORY: char = '\u{EA82}';
    pub const BACK: char = '\u{EAB5}';
    pub const FOLDER: char = '\u{EA83}';
    pub const CHECK: char = '\u{EBB3}';
    pub const DOWNLOAD: char = '\u{EA9A}';
    pub const LOCK: char = '\u{EA75}';
    pub const DICE: char = '\u{F01CE}';
    pub const PHOTO: char = '\u{F0976}';
    pub const PHOTO_ADD: char = '\u{F0976}';
    pub const CLOSE: char = '\u{EA76}';
    pub const REFRESH: char = '\u{EB37}';
    pub const SAVE: char = '\u{EA9A}';
    pub const DOWNLOAD_LINE: char = '\u{EA78}';
    pub const REUSE: char = '\u{EAE2}';
    pub const UP_DOWN: char = '\u{EB6E}';
    pub const MINUS: char = '\u{EB3B}';
    pub const PLUS: char = '\u{EA60}';
}

/// The bundled example (`studio-image21-m5.png`).
const EXAMPLE: &[u8] = include_bytes!("../../../docs/images/studio-image21-m5.png");

// MARK: pictures, decoded off the main thread

type Decoded = Option<(u32, u32, Vec<u8>)>;
/// Decodes finished on their threads, waiting for the next frame.
static FINISHED: Mutex<Vec<(String, Decoded)>> = Mutex::new(Vec::new());
/// The pictures kept for drawing: the grid's visible tiles and the opened ones fit well within.
const KEPT: usize = 160;

enum Slot {
    Pending,
    Ready(Option<Pixels>),
}
#[derive(Default)]
struct Cache {
    slots: HashMap<String, Slot>,
    order: std::collections::VecDeque<String>,
}
thread_local! { static CACHE: std::cell::RefCell<Cache> = Default::default(); }

pub(crate) enum Source {
    File(String),
    Bytes(Vec<u8>),
}

/// Decodes finished so far: a memoized view that draws pictures redraws when it changes.
pub(crate) static DECODED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A picture's pixels at most `max` px, or None while it decodes (Some(None): unreadable). The
/// oldest pictures beyond `KEPT` are dropped and decoded again if they are drawn again.
pub(crate) fn picture(
    s: &State,
    key: String,
    source: impl FnOnce() -> Source,
    max: i64,
) -> Option<Option<Pixels>> {
    let key = format!("{key}@{max}");
    CACHE.with(|c| {
        let mut c = c.borrow_mut();
        for (k, decoded) in FINISHED.lock().unwrap().drain(..) {
            // A decode whose slot was dropped meanwhile is not kept.
            if let Some(slot @ Slot::Pending) = c.slots.get_mut(&k) {
                *slot = Slot::Ready(decoded.map(|(w, h, rgba)| Pixels::from_rgba(w, h, rgba)))
            }
        }
        match c.slots.get(&key) {
            Some(Slot::Ready(px)) => return Some(px.clone()),
            Some(Slot::Pending) => return None,
            None => {}
        }
        c.slots.insert(key.clone(), Slot::Pending);
        c.order.push_back(key.clone());
        while c.order.len() > KEPT
            && let Some(old) = c.order.pop_front()
        {
            c.slots.remove(&old);
        }
        let (source, inbox) = (source(), s.inbox.clone());
        std::thread::spawn(move || {
            let decoded = match &source {
                Source::File(p) => crate::macos::imageio::thumbnail_rgba(Some(p), None, max),
                Source::Bytes(b) => crate::macos::imageio::thumbnail_rgba(None, Some(b), max),
            };
            FINISHED.lock().unwrap().push((key, decoded));
            DECODED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Some(i) = inbox {
                i.push(crate::engine::Event::Image(crate::image::Message {
                    out: crate::image::Out::Decoded,
                }))
            }
        });
        None
    })
}

fn digest(bytes: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

/// `StudioMetrics.storage`-like sizes in the page: bytes, MB with one digit, GB with two.
pub fn storage(bytes: i64) -> String {
    if bytes < 1_000_000 {
        return format!(
            "{}{}",
            crate::macos::format_number(bytes as f64, 0),
            l(" o", " B")
        );
    }
    if bytes < 1_000_000_000 {
        return format!(
            "{}{}",
            crate::macos::format_number(bytes as f64 / 1_000_000.0, 1),
            l(" Mo", " MB")
        );
    }
    format!(
        "{}{}",
        crate::macos::format_number(bytes as f64 / 1_000_000_000.0, 2),
        l(" Go", " GB")
    )
}

// MARK: the page

/// The whole window while Images is open; `width` is the window's.
pub fn window(s: &State, p: &Palette, (width, height): (f32, f32)) -> El {
    let sidebar = crate::settings::sidebar_width(s);
    let content = match s.image.tab {
        Tab::History => history(s, p, width - sidebar - 0.5, height),
        Tab::Svg => crate::svg_view::pane(s, p),
        Tab::Generate => generator(s, p),
    };
    row()
        .key("images-window")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .child(page_sidebar(s, p, sidebar))
        .child(el().w(0.5).h_full().fill(p.c(0.085 * 0.7)))
        .child(
            el().key(format!("images-tab-{:?}", s.image.tab))
                .grow(1.0)
                .h_full()
                .min_h(0.0)
                .window_drag()
                .child(content),
        )
}

fn nav_row(
    key: &str,
    c: char,
    title: &str,
    selected: bool,
    busy: bool,
    tab: Tab,
    p: &Palette,
) -> El {
    let mut r = row_button(key.to_string(), p, selected, 7.0)
        .w_full()
        .label(title.to_string())
        .checked(selected)
        .h(28.0)
        .pl(9.0)
        .pr(10.0)
        .gap(9.0)
        .on_press(move |s: &mut State| s.image_tab(tab))
        .child(el().w(18.0).center().child(glyph(
            c,
            13.0,
            if selected { p.ink } else { p.quiet() },
        )))
        .child(
            text(title.to_string())
                .font(style(13.0, if selected { 500.0 } else { 400.0 }))
                .color(if selected { p.ink } else { p.secondary() })
                .grow(1.0)
                .truncate(),
        );
    if busy {
        r = r.child(digits(text("…").font(style(11.0, 400.0)).color(p.quiet())))
    }
    r
}

pub(crate) fn hairline(p: &Palette) -> El {
    el().w_full().h(0.5).fill(p.edge())
}

fn page_sidebar(s: &State, p: &Palette, width: f32) -> El {
    let im = &s.image;
    let header = row()
        .key("images-header")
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
                .child(glyph(icon::PHOTO, 17.0, p.ink)),
        )
        .child(
            text(l("Images", "Images"))
                .font(style(15.0, 600.0).tracking(-0.2))
                .color(p.ink)
                .role("heading"),
        );
    let nav = col()
        .key("images-nav")
        .role("tablist")
        .label("Images")
        .w_full()
        .px(8.0)
        .gap(1.0)
        .pb(16.0)
        .child(nav_row(
            "images.create",
            icon::WAND,
            l("Générer", "Generate"),
            im.tab == Tab::Generate,
            im.running,
            Tab::Generate,
            p,
        ))
        .child(nav_row(
            "images.svg",
            icon::VECTOR,
            l("Image vers SVG", "Image to SVG"),
            im.tab == Tab::Svg,
            s.svg.running,
            Tab::Svg,
            p,
        ))
        .child(nav_row(
            "images.history",
            icon::HISTORY,
            l("Historique", "History"),
            im.tab == Tab::History,
            false,
            Tab::History,
            p,
        ));
    let mut c = col()
        .key("images-sidebar")
        .role("navigation")
        .w(width)
        .h_full()
        .fill(p.sidebar)
        .child(header)
        .child(nav);
    if im.tab != Tab::History {
        let inner = if im.tab == Tab::Svg {
            crate::svg_view::settings(s, p)
        } else {
            col()
                .w_full()
                .gap(20.0)
                .child(model_picker(s, p))
                .child(hairline(p))
                .child(settings(s, p))
        };
        c = c.child(
            col()
                .key("images-settings")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .px(18.0)
                .pb(12.0)
                .child(inner),
        );
    } else {
        c = c.child(el().grow(1.0));
    }
    let back = row_button("images-back".into(), p, false, 7.0)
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
        .on_press(|s: &mut State| s.image_back())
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

pub(crate) fn small(words: &str, size: f32, color: rune::Color) -> El {
    text(words.to_string())
        .font(style(size, 400.0))
        .color(color)
        .wrap()
}

fn model_picker(s: &State, p: &Palette) -> El {
    let im = &s.image;
    let locked = im.running || im.is_downloading() || im.reference_importing;
    let mut variant = SegmentedControl::new(
        &["Turbo", "Base"],
        Some(if im.variant == Variant::Turbo { 0 } else { 1 }),
    )
    .width(None)
    .label(l("Version du modèle", "Model variant"))
    .on_pick(|s: &mut State, i, _| {
        s.image_select_variant(if i == 0 {
            Variant::Turbo
        } else {
            Variant::Base
        })
    })
    .build(&kit(p).0)
    .key("images.variant");
    if locked {
        variant = variant.disabled(true).opacity(0.45)
    }
    let mut c = col()
        .w_full()
        .gap(8.0)
        .child(
            text(l("Modèle", "Model"))
                .font(style(12.5, 600.0))
                .color(p.secondary()),
        )
        .child(text("Qwen-Image-2.1").font(style(14.0, 600.0)).color(p.ink))
        .child(variant)
        .child(small(
            if im.variant == Variant::Turbo {
                l(
                    "Recommandé pour générer rapidement, en 8 étapes.",
                    "Recommended for fast generation in 8 steps.",
                )
            } else {
                l(
                    "De 2 à 50 étapes pour ajuster le rendu ou recréer une image Base.",
                    "Choose 2 to 50 steps to adjust the result or recreate a Base image.",
                )
            },
            12.0,
            p.secondary(),
        ));
    for e in installation(s, p) {
        c = c.child(e)
    }
    if let Some(e) = &im.folder_error {
        c = c.child(small(e, 10.0, warning(p)))
    }
    if !im.is_downloading() && im.availability != Availability::Checking {
        let mut b = row()
            .key("images.model")
            .role("button")
            .focusable(true)
            .label(l("Choisir un dossier local…", "Choose a local folder…"))
            .gap(6.0)
            .center_y()
            .child(glyph(icon::FOLDER, 11.0, p.secondary()))
            .child(
                text(l("Choisir un dossier local…", "Choose a local folder…"))
                    .font(style(12.0, 400.0))
                    .color(p.secondary()),
            )
            .on_press(|s: &mut State| {
                if let Some(path) = crate::macos::pick_folder("", false) {
                    s.image_select_folder(path.into())
                }
            });
        if im.running {
            b = b.disabled(true).opacity(0.45)
        }
        c = c.child(b);
    }
    c
}

fn installation(s: &State, p: &Palette) -> Vec<El> {
    let im = &s.image;
    let download = |title: &str, bytes: i64| {
        let label = if bytes > 0 {
            format!("{title} · {}", storage(bytes))
        } else {
            title.to_string()
        };
        button(
            "images.download",
            &label,
            Some(icon::DOWNLOAD),
            Look::Primary,
            30.0,
            im.running,
            p,
        )
        .label(format!("{title} {}", im.variant.title()))
        .on_press(|s: &mut State| s.image_download())
    };
    match &im.availability {
        Availability::Checking => vec![small(
            l("Recherche sur ce Mac…", "Checking this Mac…"),
            10.0,
            p.secondary(),
        )],
        Availability::Installed(path) => vec![
            row()
                .key("images.installed")
                .gap(5.0)
                .center_y()
                .help(path.display().to_string())
                .child(glyph(icon::CHECK, 11.0, success(p)))
                .child(
                    text(l("Installé sur ce Mac", "Installed on this Mac"))
                        .font(style(12.0, 500.0))
                        .color(success(p)),
                ),
        ],
        Availability::Downloading { completed, total } => {
            let fraction = *completed as f32 / (*total).max(1) as f32;
            let mut v = col()
                .w_full()
                .gap(5.0)
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .child(
                            text(l("Téléchargement", "Downloading"))
                                .font(style(10.0, 400.0))
                                .color(p.secondary())
                                .grow(1.0),
                        )
                        .child(
                            el().key("images.cancelDownload")
                                .role("button")
                                .focusable(true)
                                .label(l("Annuler", "Cancel"))
                                .child(
                                    text(l("Annuler", "Cancel"))
                                        .font(style(10.0, 400.0))
                                        .color(p.accent()),
                                )
                                .on_press(|s: &mut State| s.image_cancel_download()),
                        ),
                )
                .child(
                    el().role("progressbar")
                        .w_full()
                        .h(4.0)
                        .radius(2.0)
                        .fill(p.c(0.1))
                        .clip_rounded(2.0)
                        .child(
                            el().w_frac(fraction.clamp(0.0, 1.0))
                                .h_full()
                                .radius(2.0)
                                .fill(p.accent()),
                        ),
                );
            if *total > 0 {
                v = v.child(
                    text(format!("{} / {}", storage(*completed), storage(*total)))
                        .font(style(10.0, 400.0))
                        .color(p.secondary()),
                )
            }
            vec![v]
        }
        Availability::Missing(bytes) => vec![download(l("Télécharger", "Download"), *bytes)],
        Availability::Paused(bytes) => vec![download(l("Reprendre", "Resume"), *bytes)],
        Availability::Failed(message, bytes) => vec![
            small(message, 10.0, warning(p)).selectable(true),
            download(l("Réessayer", "Retry"), *bytes),
        ],
    }
}

fn settings(s: &State, p: &Palette) -> El {
    let im = &s.image;
    let mut c = col()
        .w_full()
        .gap(10.0)
        .child(
            text(l("Réglages", "Settings"))
                .font(style(12.5, 600.0))
                .color(p.secondary()),
        )
        .child(
            text(l("Taille de l’image (px)", "Image size (px)"))
                .font(style(12.5, 400.0))
                .color(p.ink),
        );
    if im.editing() {
        c = c.child(
            row()
                .key("images.editSize")
                .gap(6.0)
                .center_y()
                .child(glyph(icon::LOCK, 11.0, p.secondary()))
                .child(digits(
                    text(format!("{EDIT_SIZE} × {EDIT_SIZE} px"))
                        .font(style(12.0, 400.0))
                        .color(p.secondary()),
                )),
        );
    } else {
        let current = im.size;
        c = c.child(
            row()
                .key("images.size")
                .role("button")
                .focusable(true)
                .label(l("Taille de l’image", "Image size"))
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
                    text(current.label())
                        .font(style(13.0, 400.0))
                        .color(p.ink)
                        .grow(1.0),
                )
                .child(glyph(icon::UP_DOWN, 9.0, p.secondary()))
                .on_press(move |_: &mut State, tx: &mut Tx| {
                    let mut menu = PopupMenu::new();
                    for (i, size) in Size::PRESETS.iter().enumerate() {
                        menu = menu.item(
                            PopupItem::new(i.to_string(), size.label()).checked(*size == current),
                        )
                    }
                    tx.popup_menu(menu, "images.size", |s: &mut State, picked, _| {
                        if let Some(size) = picked
                            .and_then(|i| i.parse::<usize>().ok())
                            .and_then(|i| Size::PRESETS.get(i))
                            && !s.image.running
                        {
                            s.image.size = *size
                        }
                    });
                }),
        );
        if im.offers_low_memory(im.size) {
            let help = if im.variant == Variant::Turbo {
                l(
                    "Réduit la mémoire utilisée lors du décodage final de l’image.",
                    "Uses less memory during the final image decode.",
                )
            } else {
                l(
                    "Réduit la mémoire utilisée et peut allonger la génération.",
                    "Uses less memory and may take longer to generate.",
                )
            };
            c = c.child(
                row()
                    .key("images.lowMemory")
                    .w_full()
                    .gap(8.0)
                    .center_y()
                    .help(help)
                    .child(
                        text(l("Réduire la mémoire", "Reduce memory use"))
                            .font(style(12.5, 400.0))
                            .color(p.ink)
                            .grow(1.0),
                    )
                    .child(
                        Switch::new(im.low_memory())
                            .label(l("Réduire la mémoire", "Reduce memory use"))
                            .hide_label()
                            .on_toggle(|s: &mut State| {
                                let on = !s.image.low_memory();
                                s.image.set_low_memory(on)
                            })
                            .build(&kit(p).0),
                    ),
            );
        }
    }
    if im.variant == Variant::Base && !im.editing() {
        let steps = im.steps();
        let stepper = |key: &str, c: char, label: &str, delta: i64, enabled: bool| {
            let b = el()
                .key(key.to_string())
                .role("button")
                .focusable(true)
                .label(label.to_string())
                .size(22.0, 20.0)
                .center()
                .radius(5.0)
                .fill(p.c(0.06))
                .hover_fill(p.c(0.09))
                .press_fill(p.c(0.13))
                .child(glyph(c, 9.0, p.ink))
                .on_press(move |s: &mut State| {
                    s.image.base_steps = (s.image.base_steps + delta).clamp(2, 50)
                });
            if enabled {
                b
            } else {
                b.disabled(true).opacity(0.38)
            }
        };
        c = c.child(
            row()
                .key("images.steps")
                .w_full()
                .py(4.0)
                .gap(8.0)
                .center_y()
                .child(
                    digits(
                        text(crate::i18n::ls(
                            format!("{steps} étapes"),
                            format!("{steps} steps"),
                        ))
                        .font(style(12.5, 400.0))
                        .color(p.ink),
                    )
                    .grow(1.0),
                )
                .child(
                    row()
                        .gap(2.0)
                        .child(stepper(
                            "images.steps.down",
                            icon::MINUS,
                            l("Moins d’étapes", "Fewer steps"),
                            -1,
                            steps > 2,
                        ))
                        .child(stepper(
                            "images.steps.up",
                            icon::PLUS,
                            l("Plus d’étapes", "More steps"),
                            1,
                            steps < 50,
                        )),
                ),
        );
    }
    c = c
        .child(
            text(l("Graine", "Seed"))
                .font(style(12.5, 400.0))
                .color(p.ink),
        )
        .child(
            row()
                .w_full()
                .gap(6.0)
                .center_y()
                .child(
                    field(&im.seed_text, l("Graine", "Seed"), mono(12.0, 400.0), p)
                        .key("images.seed")
                        .grow(1.0)
                        .on_edit(|s: &mut State| &mut s.image.seed_text),
                )
                .child(
                    icon_button(
                        "images.seed.new",
                        icon::DICE,
                        l("Nouvelle graine", "New seed"),
                        false,
                        p,
                    )
                    .on_press(|s: &mut State| {
                        let seed = rand_seed();
                        s.image.set_seed(seed)
                    }),
                ),
        );
    if im.running {
        c.disabled(true).opacity(0.45)
    } else {
        c
    }
}

fn rand_seed() -> u32 {
    let mut b = [0u8; 4];
    // SAFETY: arc4random_buf fills the buffer.
    unsafe { libc::arc4random_buf(b.as_mut_ptr().cast(), 4) };
    u32::from_ne_bytes(b)
}

/// `StudioPageHeader`.
pub(crate) fn page_header(title: &str, detail: &str, trailing: Vec<El>, p: &Palette) -> El {
    let mut r = row().w_full().gap(16.0).center_y().child(
        col()
            .grow(1.0)
            .shrink()
            .gap(6.0)
            .child(
                text(title.to_string())
                    .font(style(27.0, 600.0).tracking(-0.48))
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

fn preview_title(s: &State) -> &'static str {
    let im = &s.image;
    if im.running {
        return if im.editing() {
            l("Retouche en cours", "Editing")
        } else {
            l("Génération en cours", "Generating")
        };
    }
    if let Some(r) = &im.result {
        return if r.is_edit {
            l("Image retouchée", "Edited image")
        } else {
            l("Image générée", "Generated image")
        };
    }
    if im.reference.is_some() {
        return l("Image d’origine", "Original image");
    }
    if im.editing() {
        l("Aperçu", "Preview")
    } else {
        l("Exemple du modèle Base", "Base model example")
    }
}

fn generator(s: &State, p: &Palette) -> El {
    let im = &s.image;
    let column = col()
        .key("images.generator")
        .w_full()
        .max_w(960.0)
        .h_full()
        .px(32.0)
        .pt(40.0)
        .pb(24.0)
        .gap(16.0)
        .child(page_header(
            if im.editing() {
                l("Retoucher une image", "Edit an image")
            } else {
                l("Générer une image", "Generate an image")
            },
            l(
                "Qwen-Image-2.1, entièrement sur ce Mac.",
                "Qwen-Image-2.1, entirely on this Mac.",
            ),
            vec![],
            p,
        ))
        .child(preview(s, p))
        .child(composer(s, p));
    row()
        .key("images.drop")
        .w_full()
        .h_full()
        .justify_center()
        .child(column)
        .on_drop_files(|s: &mut State, paths: &[std::path::PathBuf], _: &mut Tx| {
            s.image.drop_targeted = false;
            s.image_accept_drop(paths);
        })
        .on_drop_hover(|s: &mut State, over, _| {
            s.image.drop_targeted = over && s.image.can_import_reference()
        })
}

fn preview(s: &State, p: &Palette) -> El {
    let im = &s.image;
    let mut head = row().w_full().h(26.0).center_y().child(
        text(preview_title(s))
            .font(style(12.5, 500.0))
            .color(p.secondary())
            .grow(1.0),
    );
    if !im.running
        && let Some(out) = &im.result
    {
        head = head.child(match &out.saved {
            Some(path) => {
                let path = path.display().to_string();
                button(
                    "images.reveal",
                    l("Afficher le PNG", "Show PNG"),
                    Some(icon::FOLDER),
                    Look::Secondary,
                    26.0,
                    false,
                    p,
                )
                .on_press(move |_: &mut State| crate::macos::reveal_selecting(&path))
            }
            None => button(
                "images.savePNG",
                l("Enregistrer…", "Save…"),
                Some(icon::SAVE),
                Look::Secondary,
                26.0,
                false,
                p,
            )
            .on_press(|s: &mut State| s.image_save_result()),
        });
    }
    let mut frame = el()
        .key("images.preview")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .center()
        .radius(12.0)
        .fill(p.panel())
        .border(0.5, p.c(0.085 * 0.7))
        .clip_rounded(12.0);
    let label = if im.result.is_some() || im.editing() {
        preview_title(s)
    } else {
        l(
            "Exemple généré avec Qwen Image, une théière bleue",
            "Qwen Image example of a blue teapot",
        )
    };
    let shown = if im.running {
        None
    } else if let Some(r) = &im.result {
        Some(picture(
            s,
            format!("result:{}", r.id),
            || Source::Bytes(r.png.clone()),
            1600,
        ))
    } else if im.editing() {
        im.reference.as_ref().map(|r| {
            picture(
                s,
                format!("ref:{}", digest(&r.png)),
                || Source::Bytes(r.png.clone()),
                1600,
            )
        })
    } else {
        Some(picture(
            s,
            "example".into(),
            || Source::Bytes(EXAMPLE.to_vec()),
            1600,
        ))
    };
    frame = if im.running {
        frame.child(
            col()
                .gap(12.0)
                .items_center()
                .child(
                    Spinner::new()
                        .size(12.0)
                        .color(p.secondary())
                        .build(&kit(p).0),
                )
                .child(
                    text(im.status.clone())
                        .font(style(12.5, 400.0))
                        .color(p.secondary()),
                ),
        )
    } else {
        match shown {
            Some(Some(Some(px))) => frame.child(
                el().w_full()
                    .h_full()
                    .role("img")
                    .label(label.to_string())
                    .pixels_fit(&px, SurfaceFit::Fit),
            ),
            Some(None) => frame,
            _ => frame.child(glyph(icon::PHOTO, 26.0, p.quiet())),
        }
    };
    col()
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(10.0)
        .child(head)
        .child(frame)
}

fn reference_tile(s: &State, p: &Palette) -> El {
    let im = &s.image;
    let thumb = el()
        .size(32.0, 32.0)
        .center()
        .radius(6.0)
        .fill(p.panel())
        .clip_rounded(6.0);
    let thumb = if im.reference_importing {
        thumb.child(
            Spinner::new()
                .size(10.0)
                .color(p.secondary())
                .build(&kit(p).0),
        )
    } else if let Some(r) = &im.reference {
        match picture(
            s,
            format!("ref:{}", digest(&r.png)),
            || Source::Bytes(r.png.clone()),
            64,
        ) {
            Some(Some(px)) => thumb.child(el().w_full().h_full().pixels_fit(&px, SurfaceFit::Fit)),
            _ => thumb,
        }
    } else {
        thumb.child(glyph(icon::PHOTO_ADD, 15.0, p.secondary()))
    };
    let hint = if im.reference_importing {
        l("Importation…", "Importing…")
    } else if im.variant == Variant::Base {
        l("Retouche à 512 px avec Turbo.", "512 px edits use Turbo.")
    } else if im.reference.is_some() {
        l("Retouche · 512 px", "Edit · 512 px")
    } else {
        l(
            "Glisse une image pour la retoucher.",
            "Drop an image to edit it.",
        )
    };
    let name = im.reference.as_ref().map_or_else(
        || l("Image de référence", "Reference image").to_string(),
        |r| r.name.clone(),
    );
    let mut r = row().w_full().gap(9.0).center_y().child(thumb).child(
        col()
            .grow(1.0)
            .shrink()
            .gap(2.0)
            .child(text(name).font(style(12.0, 600.0)).color(p.ink).truncate())
            .child(
                text(hint)
                    .font(style(11.5, 400.0))
                    .color(p.secondary())
                    .wrap()
                    .max_lines(2),
            ),
    );
    if im.variant == Variant::Base {
        r = r.child(
            button(
                "images.referenceTurbo",
                l("Utiliser Turbo", "Use Turbo"),
                None,
                Look::Secondary,
                26.0,
                im.running || im.is_downloading(),
                p,
            )
            .on_press(|s: &mut State| s.image_select_variant(Variant::Turbo)),
        );
    } else {
        let (title, label) = if im.reference.is_none() {
            (
                l("Choisir…", "Choose…"),
                l("Choisir une image de référence", "Choose a reference image"),
            )
        } else {
            (
                l("Remplacer…", "Replace…"),
                l(
                    "Remplacer l’image de référence",
                    "Replace the reference image",
                ),
            )
        };
        r = r.child(
            button(
                "images.referenceChoose",
                title,
                None,
                Look::Secondary,
                26.0,
                !im.can_import_reference(),
                p,
            )
            .label(label)
            .help(l(
                "Choisir une image de référence",
                "Choose a reference image",
            ))
            .on_press(|s: &mut State| {
                if !s.image.can_import_reference() {
                    return;
                }
                let picked = crate::macos::pick_files(&["public.image"], false);
                s.image_accept_drop(
                    &picked
                        .into_iter()
                        .map(std::path::PathBuf::from)
                        .collect::<Vec<_>>(),
                );
            }),
        );
    }
    if im.editing() {
        r = r.child(
            icon_button(
                "images.referenceRemove",
                icon::CLOSE,
                l("Retirer la référence", "Remove reference"),
                im.running,
                p,
            )
            .on_press(|s: &mut State| s.image.remove_reference()),
        );
    }
    let mut c = col()
        .key("images.reference")
        .w_full()
        .gap(5.0)
        .px(9.0)
        .py(5.0)
        .radius(9.0)
        .fill(p.panel())
        .border(
            if im.drop_targeted { 1.5 } else { 0.5 },
            if im.drop_targeted {
                p.accent()
            } else {
                p.edge()
            },
        )
        .child(r);
    if let Some(e) = &im.reference_error {
        c = c.child(small(e, 10.0, failure(p)).selectable(true))
    }
    c
}

fn composer(s: &State, p: &Palette) -> El {
    let im = &s.image;
    let mut prompt = text_input(&im.prompt, style(14.0, 400.0))
        .key("images.prompt")
        .label(l("Prompt", "Prompt"))
        .placeholder(
            if im.editing() {
                l("Décris ce qui doit changer…", "Describe what to change…")
            } else {
                l(
                    "Décris l’image à générer…",
                    "Describe the image to generate…",
                )
            },
            p.quiet(),
        )
        .color(p.ink)
        .w_full()
        .min_h(38.0)
        .max_h(80.0)
        .on_edit(|s: &mut State| &mut s.image.prompt)
        .on_submit(|s: &mut State, _: &mut Tx| {
            if s.image.can_start() {
                s.image_generate()
            }
        });
    if im.running {
        prompt = prompt.disabled(true)
    }
    let mut c = col()
        .key("images.composer")
        .w_full()
        .gap(8.0)
        .padding(14.0)
        .radius(14.0)
        .fill(p.composer.alpha(0.9))
        .border(0.5, p.edge())
        .child(reference_tile(s, p))
        .child(prompt);
    if let Some(e) = &im.error {
        c = c.child(
            text(e.clone())
                .font(style(12.5, 400.0))
                .color(failure(p))
                .wrap()
                .max_lines(3)
                .selectable(true)
                .help(e.clone()),
        );
    } else if !im.running && !im.status.is_empty() {
        c = c.child(
            text(im.status.clone())
                .font(style(12.5, 400.0))
                .color(p.secondary()),
        );
    }
    let hint = if im.editing() {
        l(
            "Les composants de vision sont téléchargés à la première retouche.",
            "Vision components download on the first edit.",
        )
    } else {
        l(
            "Environ 5 Go de composants partagés au premier lancement.",
            "First use downloads about 5 GB of shared components.",
        )
    };
    let action = if im.running {
        button(
            "images.cancel",
            l("Annuler", "Cancel"),
            None,
            Look::Secondary,
            30.0,
            im.finalizing,
            p,
        )
        .on_press(|s: &mut State| s.image_cancel())
    } else {
        let title = if im.editing() {
            l("Retoucher", "Edit")
        } else {
            l("Générer", "Generate")
        };
        button(
            "images.generate",
            title,
            Some(icon::WAND),
            Look::Primary,
            30.0,
            !im.can_start(),
            p,
        )
        .help(if im.editing() {
            l("Retoucher · ⌘↩", "Edit · ⌘↩")
        } else {
            l("Générer · ⌘↩", "Generate · ⌘↩")
        })
        .on_press(|s: &mut State| {
            if s.image.can_start() {
                s.image_generate()
            }
        })
    };
    c.child(
        row()
            .w_full()
            .gap(12.0)
            .center_y()
            .child(
                text(hint)
                    .font(style(12.0, 400.0))
                    .color(p.quiet())
                    .grow(1.0)
                    .wrap(),
            )
            .child(action),
    )
}

// MARK: history (`ImageHistoryView`)

fn date(r: &Record) -> String {
    crate::macos::abbreviated_date(
        r.created_at,
        if crate::i18n::french() { "fr" } else { "en" },
    )
}
fn title(r: &Record) -> String {
    r.prompt
        .clone()
        .unwrap_or_else(|| l("Image générée", "Generated image").to_string())
}

/// A saved picture, decoded at `max` px (`SavedImagePreview`).
fn saved_preview(s: &State, r: &Record, max: i64, fill: bool, p: &Palette) -> El {
    let path = r.file.display().to_string();
    let base = el().w_full().h_full().center().fill(p.panel());
    match picture(
        s,
        format!("file:{path}"),
        || Source::File(path.clone()),
        max,
    ) {
        Some(Some(px)) => base.child(el().w_full().h_full().pixels_fit(
            &px,
            if fill {
                SurfaceFit::Fill
            } else {
                SurfaceFit::Fit
            },
        )),
        Some(None) => base.child(
            row()
                .gap(6.0)
                .center_y()
                .child(glyph(icon::PHOTO, 11.0, p.secondary()))
                .child(
                    text(l("Aperçu indisponible", "Preview unavailable"))
                        .font(style(12.0, 400.0))
                        .color(p.secondary()),
                ),
        ),
        None => base.child(
            Spinner::new()
                .size(10.0)
                .color(p.secondary())
                .build(&kit(p).0),
        ),
    }
}

fn history(s: &State, p: &Palette, available: f32, viewport: f32) -> El {
    let im = &s.image;
    let inset = if available < 600.0 { 24.0 } else { 36.0 };
    let width = (available - 2.0 * inset).clamp(0.0, 960.0);
    let mut c = col().w(width).pt(40.0).pb(36.0).gap(20.0);
    if let Some(e) = &im.history_error {
        c = c.child(notice(Notice::Error, e, p))
    }
    let selected = im
        .selected
        .as_ref()
        .and_then(|sel| im.history.iter().find(|r| &r.file == sel));
    c = match selected {
        Some(r) => detail(s, r, width, viewport, c, p),
        None => library(s, width, c, p),
    };
    col()
        .key(format!("images.history.scroll.{}", im.selected.is_some()))
        .w_full()
        .h_full()
        .min_h(0.0)
        .items_center()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(c)
}

fn library(s: &State, width: f32, mut c: El, p: &Palette) -> El {
    let im = &s.image;
    c = c.child(page_header(
        l("Historique des images", "Image history"),
        l(
            "Les images enregistrées sur ce Mac, les plus récentes d’abord.",
            "Pictures saved on this Mac, newest first.",
        ),
        vec![
            icon_button(
                "images.history.refresh",
                icon::REFRESH,
                l("Actualiser l’historique", "Refresh history"),
                im.loading_history,
                p,
            )
            .on_press(|s: &mut State| s.image_refresh_history()),
        ],
        p,
    ));
    if im.history.is_empty() {
        if im.loading_history {
            return c.child(
                row()
                    .gap(10.0)
                    .center_y()
                    .child(
                        Spinner::new()
                            .size(10.0)
                            .color(p.secondary())
                            .build(&kit(p).0),
                    )
                    .child(
                        text(l("Chargement des images…", "Loading images…"))
                            .font(style(12.5, 400.0))
                            .color(p.secondary()),
                    ),
            );
        }
        if im.history_error.is_none() {
            return c.child(card(p, 0.0).child(crate::models_view::empty_state(icon::PHOTO, l("Aucune image générée", "No images yet"),
                Some(l("Activez l’enregistrement automatique dans Réglages → Confidentialité pour retrouver vos prochaines images ici.",
                    "Turn on automatic saving in Settings → Privacy to keep new images here.")),
                vec![button("images.history.create", l("Créer une image", "Create an image"), None, Look::Primary, 30.0, false, p)
                    .on_press(|s: &mut State| s.image_tab(Tab::Generate))], p)));
        }
        return c;
    }
    // `GridItem(.adaptive(minimum: min(width, 168), maximum: 260), spacing: 18)`.
    let minimum = width.min(168.0);
    let n = (((width + 18.0) / (minimum + 18.0)).floor() as usize).max(1);
    let tile = ((width - 18.0 * (n as f32 - 1.0)) / n as f32).min(260.0);
    let mut grid = col().w_full().gap(24.0);
    for chunk in im.history.chunks(n) {
        let mut line = row().w_full().gap(18.0).items_start();
        for r in chunk {
            let file = r.file.clone();
            line = line.child(
                col()
                    .key(format!("images.history.item.{}", r.name()))
                    .role("button")
                    .focusable(true)
                    .label(title(r))
                    .a11y_value(date(r))
                    .w(tile)
                    .gap(5.0)
                    .on_press(move |s: &mut State| s.image.selected = Some(file.clone()))
                    .child(
                        el().size(tile, tile)
                            .radius(10.0)
                            .clip_rounded(10.0)
                            .border(0.5, p.c(0.085 * 0.7))
                            .mb(3.0)
                            .child(saved_preview(s, r, 520, true, p)),
                    )
                    .child(
                        text(title(r))
                            .font(style(13.0, 500.0))
                            .color(p.ink)
                            .wrap()
                            .max_lines(2),
                    )
                    .child(text(date(r)).font(style(12.0, 400.0)).color(p.quiet())),
            );
        }
        grid = grid.child(line);
    }
    c.child(grid)
}

fn setting(label: &str, value: String, numeric: bool, p: &Palette) -> El {
    let v = text(value)
        .font(style(12.5, 400.0))
        .color(p.ink)
        .selectable(true)
        .grow(1.0)
        .wrap();
    row()
        .w_full()
        .gap(14.0)
        .child(
            text(label.to_string())
                .font(style(12.5, 400.0))
                .color(p.secondary())
                .w(78.0),
        )
        .child(if numeric { digits(v) } else { v })
}

fn detail(s: &State, r: &Record, width: f32, viewport: f32, c: El, p: &Palette) -> El {
    let im = &s.image;
    let back = button(
        "images.history.back",
        l("Liste des images", "All images"),
        Some(icon::BACK),
        Look::Quiet,
        26.0,
        false,
        p,
    )
    .on_press(|s: &mut State| s.image.selected = None);
    let record = r.clone();
    let download = button(
        "images.history.download",
        l("Télécharger le PNG", "Download PNG"),
        Some(icon::DOWNLOAD_LINE),
        Look::Primary,
        30.0,
        false,
        p,
    )
    .on_press(move |_: &mut State| export(&record));
    let header = page_header(
        if r.is_edit {
            l("Image retouchée", "Edited image")
        } else {
            l("Image générée", "Generated image")
        },
        &date(r),
        vec![download],
        p,
    );
    let wide = width >= 640.0;
    let info_width = (width * 0.34).min(285.0);
    let artwork_width = if wide {
        width - info_width - 24.0
    } else {
        width
    };
    let native = artwork_width * r.height as f32 / r.width.max(1) as f32;
    let limit = if wide {
        (viewport - 175.0).max(140.0)
    } else {
        (viewport * 0.30).max(150.0)
    };
    let artwork = el()
        .key("images.history.artwork")
        .role("img")
        .label(l("Aperçu de l’image générée", "Generated image preview"))
        .w(artwork_width)
        .h(native.min(limit).max(80.0))
        .radius(12.0)
        .clip_rounded(12.0)
        .border(0.5, p.c(0.085 * 0.7))
        .child(saved_preview(s, r, 1600, false, p));
    let mut prompt = col().w_full().gap(6.0);
    prompt = match &r.prompt {
        Some(t) => prompt
            .child(section_title(l("Prompt", "Prompt"), None, p))
            .child(
                text(t.clone())
                    .font(style(13.0, 400.0))
                    .color(p.ink)
                    .wrap()
                    .selectable(true),
            ),
        None => prompt.child(
            text(l("Prompt non enregistré", "Prompt unavailable"))
                .font(style(13.0, 400.0))
                .color(p.secondary()),
        ),
    };
    let mut grid = col().w_full().gap(7.0);
    if let Some(m) = &r.model_name {
        grid = grid.child(setting(l("Modèle", "Model"), m.clone(), false, p))
    }
    if let Some(v) = r.variant {
        grid = grid.child(setting(l("Version", "Variant"), v.title().into(), false, p))
    }
    grid = grid.child(setting(
        l("Dimensions", "Dimensions"),
        format!("{} × {} px", r.width, r.height),
        true,
        p,
    ));
    if let Some(steps) = r.steps {
        grid = grid.child(setting(l("Étapes", "Steps"), steps.to_string(), true, p))
    }
    if let Some(seed) = r.seed {
        grid = grid.child(setting(l("Graine", "Seed"), seed.to_string(), true, p))
    }
    let mut info = col().gap(16.0).child(prompt).child(hairline(p)).child(
        col()
            .w_full()
            .gap(8.0)
            .child(section_title(l("Réglages", "Settings"), None, p))
            .child(grid),
    );
    let size = Size {
        width: r.width,
        height: r.height,
    };
    if let (Some(_), Some(variant), Some(steps), Some(_)) = (&r.prompt, r.variant, r.steps, r.seed)
        && Size::PRESETS.contains(&size)
        && variant.step_range().contains(&steps)
    {
        let record = r.clone();
        info = info.child(
            row().child(
                button(
                    "images.history.reuse",
                    l("Réutiliser les réglages", "Reuse settings"),
                    Some(icon::REUSE),
                    Look::Secondary,
                    30.0,
                    im.running || im.is_downloading(),
                    p,
                )
                .on_press(move |s: &mut State| s.image_reuse(&record)),
            ),
        );
    }
    let path = r.file.display().to_string();
    info = info.child(
        row().child(
            button(
                "images.history.reveal",
                l("Afficher le PNG", "Show PNG"),
                Some(icon::FOLDER),
                Look::Secondary,
                30.0,
                false,
                p,
            )
            .on_press(move |_: &mut State| crate::macos::reveal_selecting(&path)),
        ),
    );
    let body = if wide {
        row().w_full().gap(24.0).items_start().child(artwork).child(
            info.w(info_width)
                .padding(16.0)
                .radius(12.0)
                .fill(p.panel()),
        )
    } else {
        col().w_full().gap(20.0).child(artwork).child(info.w_full())
    };
    c.child(row().child(back)).child(header).child(body)
}

/// `presentImageSavePanel` for a saved picture, in Downloads.
fn export(r: &Record) {
    let name = r
        .seed
        .map_or_else(|| r.name(), |seed| format!("Image-{seed}.png"));
    let Some(dest) =
        crate::macos::save_png_panel(&name, crate::macos::downloads_directory().as_deref())
    else {
        return;
    };
    if let Err(e) = r.export(std::path::Path::new(&dest)) {
        crate::macos::alert(&e)
    }
}

impl State {
    /// `Enregistrer…` for an unsaved result.
    pub fn image_save_result(&mut self) {
        let Some(out) = &self.image.result else {
            return;
        };
        let Some(dest) = crate::macos::save_png_panel(&format!("Image-{}.png", out.seed), None)
        else {
            return;
        };
        if let Err(e) = crate::image_store::write_atomic(std::path::Path::new(&dest), &out.png) {
            crate::macos::alert(&e)
        }
    }
}
