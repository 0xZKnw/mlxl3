//! The acceleration controls, after `MTPSettingsContent.swift`, `DSparkSettingsContent.swift`,
//! `DFlashSettingsContent.swift` and `MTPTuningControls.swift`: the header's MTP / DFlash2
//! badges and their popovers, and the same settings as inspector cards.

use rune::{Color, El, ScrollSpec, col, el, row, text};
use rune_kit::{Kit, SegmentedControl, Spinner, Switch};

use crate::accel::{Popover, Row, mode_label, winner};
use crate::i18n::{l, ls};
use crate::view::{Palette, glyph, kit, setting_card, srgb, style};
use crate::{Page, State};

const BOLT: char = '\u{F0241}';
const SPEED: char = '\u{F04C5}';
const LOCK: char = '\u{EA75}';
const DOWN: char = '\u{EBFC}';
const FOLDER: char = '\u{EA83}';
const CLOSE: char = '\u{EA76}';
const OPEN: char = '\u{EAB4}';
const CLOSED: char = '\u{EAB6}';

/// SwiftUI's `.orange` and `.red`.
fn orange(p: &Palette) -> Color {
    if p.dark {
        srgb(1.0, 0.624, 0.039)
    } else {
        srgb(1.0, 0.584, 0.0)
    }
}
fn red(p: &Palette) -> Color {
    if p.dark {
        srgb(1.0, 0.271, 0.227)
    } else {
        srgb(1.0, 0.231, 0.188)
    }
}

fn key(which: Popover) -> &'static str {
    match which {
        Popover::Mtp => "toolbar.mtp",
        Popover::DSpark => "toolbar.dspark",
        Popover::DFlash => "toolbar.dflash",
    }
}

/// `WorkspaceControlStyle`: a capsule, ink, 5.5 % when its popover is open, 9 % hovered, 14 % pressed.
pub fn workspace_control(key: &str, selected: bool, p: &Palette) -> El {
    row()
        .key(key.to_string())
        .role("button")
        .focusable(true)
        .h(30.0)
        .radius(15.0)
        .fill(if selected {
            p.c(0.055)
        } else {
            Color::TRANSPARENT
        })
        .hover_fill(p.c(0.09))
        .press_fill(p.c(0.14))
}

fn dim(e: El, disabled: bool) -> El {
    if disabled {
        e.disabled(true).opacity(0.32)
    } else {
        e
    }
}

/// One badge: « MTP On », with a spinner while it prepares.
#[allow(clippy::too_many_arguments)]
fn badge(
    s: &State,
    p: &Palette,
    k: &Kit,
    which: Popover,
    title: &str,
    value: &str,
    color: Color,
    busy: bool,
    help: &str,
    label: &str,
    status: &str,
) -> El {
    let mut r = workspace_control(key(which), s.accel.open == Some(which), p)
        .px(8.0)
        .gap(5.0)
        .center_y()
        .help(format!("{help} · {status}"))
        .label(label.to_string())
        .a11y_value(status.to_string());
    if busy {
        r = r.child(Spinner::new().size(10.0).color(p.secondary()).build(k))
    }
    let off = value == "Off";
    r = r.child(
        text(title.to_string())
            .font(style(11.5, 500.0))
            .color(if off { p.secondary() } else { p.ink }),
    );
    let indicator = if off {
        el().size(6.0, 6.0).radius(3.0).border(1.0, p.quiet())
    } else {
        text(value.to_string())
            .font(style(10.0, 500.0))
            .color(color)
    };
    r.child(indicator).on_press(move |s: &mut State| {
        s.accel.open = if s.accel.open == Some(which) {
            None
        } else {
            Some(which)
        }
    })
}

/// The header's acceleration badges, in the app's order and conditions.
pub fn toolbar_controls(s: &State, p: &Palette) -> Vec<El> {
    if s.page == Page::Decision {
        return Vec::new();
    }
    let (k, _) = kit(p);
    let a = &s.accel;
    let mut out = Vec::new();
    if s.mtp_visible() {
        let awaiting_server = s.pi.load.is_some() && a.mtp_remembered;
        let busy = a.mtp_downloading || s.tuning_mtp() || awaiting_server;
        let value = if a.mtp_error.is_some() {
            "!"
        } else if !a.mtp_remembered {
            "Off"
        } else if awaiting_server {
            "…"
        } else if a.mtp_enabled && !busy {
            "On"
        } else {
            "Auto"
        };
        let status = if a.mtp_error.is_some() {
            l("Erreur", "Error")
        } else if busy {
            l("En cours", "In progress")
        } else if !a.mtp_remembered {
            l("Désactivé", "Off")
        } else if a.mtp_enabled {
            l("Activé", "On")
        } else {
            l("En attente", "Pending")
        };
        let color = if a.mtp_error.is_some() {
            orange(p)
        } else if a.mtp_remembered {
            p.tint
        } else {
            p.quiet()
        };
        out.push(dim(
            badge(
                s,
                p,
                &k,
                Popover::Mtp,
                "MTP",
                value,
                color,
                busy,
                l(
                    "Accélération MTP · activation mémorisée par modèle",
                    "MTP acceleration · remembered per model",
                ),
                l("Réglages MTP", "MTP settings"),
                status,
            ),
            !s.mtp_available() && !s.tuning_mtp(),
        ));
    }
    if s.dspark_visible() {
        let on = a.dspark_enabled;
        out.push(badge(
            s,
            p,
            &k,
            Popover::DSpark,
            "DFlash2",
            if on { "On" } else { "Off" },
            if on { p.tint } else { p.quiet() },
            false,
            l(
                "Accélération DFlash2 · choix mémorisé",
                "DFlash2 acceleration · remembered",
            ),
            l("Réglages DFlash2", "DFlash2 settings"),
            if on {
                l("Activé", "On")
            } else {
                l("Désactivé", "Off")
            },
        ));
    }
    if s.dflash_available() {
        let on = a.dflash_enabled || a.dflash_downloading;
        let value = if a.dflash_error.is_some() {
            "!"
        } else if on {
            "On"
        } else {
            "Off"
        };
        let busy = a.dflash_downloading || s.tuning_dflash();
        let status = if a.dflash_error.is_some() {
            l("Erreur", "Error")
        } else if busy {
            l("En cours", "In progress")
        } else if a.dflash_enabled {
            l("Activé", "On")
        } else {
            l("Désactivé", "Off")
        };
        let color = if a.dflash_error.is_some() {
            orange(p)
        } else if on {
            p.tint
        } else {
            p.quiet()
        };
        out.push(badge(
            s,
            p,
            &k,
            Popover::DFlash,
            "DFlash2",
            value,
            color,
            busy,
            l(
                "Accélération DFlash2 · réglage mémorisé par modèle",
                "DFlash2 acceleration · remembered per model",
            ),
            l("Réglages DFlash2", "DFlash2 settings"),
            status,
        ));
    }
    out
}

/// The open badge's popover (360 wide, at most 540 tall), attached under it; a press outside closes it.
pub fn popovers(s: &State, p: &Palette) -> Vec<El> {
    let Some(which) = s.accel.open else {
        return Vec::new();
    };
    // The badge went away (a model without it): nothing to attach to.
    let visible = match which {
        Popover::Mtp => s.mtp_visible(),
        Popover::DSpark => s.dspark_visible(),
        Popover::DFlash => s.dflash_available(),
    };
    if !visible || s.page == Page::Decision {
        return Vec::new();
    }
    let (k, _) = kit(p);
    let content = match which {
        Popover::Mtp => mtp_settings(s, p, &k),
        Popover::DSpark => dspark_settings(s, p, &k),
        Popover::DFlash => dflash_settings(s, p, &k),
    };
    let header = row()
        .w_full()
        .gap(8.0)
        .center_y()
        .child(glyph(BOLT, 16.0, p.ink))
        .child(
            text(l("Accélération", "Acceleration"))
                .font(style(18.0, 600.0))
                .color(p.ink),
        )
        .child(el().grow(1.0))
        .child(
            row()
                .key("accel-close")
                .role("button")
                .focusable(true)
                .label(l("Fermer", "Close"))
                .size(24.0, 24.0)
                .center()
                .radius(6.0)
                .hover_fill(p.c(0.075))
                .press_fill(p.c(0.11))
                .child(glyph(CLOSE, 11.0, p.secondary()))
                .on_press(|s: &mut State| s.accel.open = None),
        );
    vec![
        el().key("accel-scrim")
            .anchored_backdrop(key(which))
            .w_full()
            .h_full()
            .on_press(|s: &mut State| s.accel.open = None),
        col()
            .key("accel-popover")
            .role("dialog")
            .label(l("Accélération", "Acceleration"))
            .anchored(key(which), rune::Side::Bottom, rune::Align::End, 8.0)
            .w(360.0)
            .max_h(540.0)
            .radius(18.0)
            .fill(p.canvas)
            .border(0.5, p.edge())
            .clip_rounded(18.0)
            .shadow(2.0, 6.0, Color::BLACK.alpha(0.08))
            .shadow(12.0, 30.0, Color::BLACK.alpha(0.16))
            .child(
                col()
                    .w_full()
                    .min_h(0.0)
                    .scroll(ScrollSpec {
                        stick_bottom: false,
                    })
                    .child(
                        col()
                            .w_full()
                            .padding(20.0)
                            .gap(18.0)
                            .child(header)
                            .child(content),
                    ),
            ),
    ]
}

/// The inspector's acceleration cards, after « Échantillonnage ».
pub fn inspector_cards(s: &State, p: &Palette, k: &Kit) -> Vec<El> {
    let a = &s.accel;
    let mut out = Vec::new();
    if s.mtp_available() || a.mtp_remembered || a.mtp_downloading {
        out.push(setting_card(
            p,
            l("Accélération MTP", "MTP acceleration"),
            BOLT,
            mtp_settings(s, p, k),
        ));
    }
    if s.dspark_visible() {
        out.push(setting_card(
            p,
            l("Accélération DFlash2", "DFlash2 acceleration"),
            BOLT,
            dspark_settings(s, p, k),
        ));
    }
    if s.dflash_available() || a.dflash_enabled || a.dflash_downloading {
        out.push(setting_card(
            p,
            l("Accélération DFlash2", "DFlash2 acceleration"),
            BOLT,
            dflash_settings(s, p, k),
        ));
    }
    out
}

/// The sampling card's lock line (`samplingLocked`).
pub fn sampling_lock(s: &State, p: &Palette) -> Option<El> {
    if !s.sampling_locked() {
        return None;
    }
    let mode = if s.dflash_applicable() && s.accel.caps.dflash_sampling_supported != Some(true) {
        "DFlash2"
    } else {
        "MTP"
    };
    let words = ls(
        format!("{mode} utilise le mode greedy. Désactive {mode} pour modifier ces paramètres."),
        format!("{mode} uses greedy sampling. Disable {mode} to change these settings."),
    );
    Some(
        row()
            .w_full()
            .gap(6.0)
            .pt(13.0)
            .child(glyph(LOCK, 11.0, p.quiet()))
            .child(
                text(words)
                    .font(style(12.0, 400.0))
                    .color(p.quiet())
                    .wrap()
                    .grow(1.0),
            ),
    )
}

// MARK: shared pieces

fn toggle(
    key: &str,
    title: &str,
    on: bool,
    disabled: bool,
    help: &str,
    flip: fn(&mut State, bool),
    (p, k): (&Palette, &Kit),
) -> El {
    let switch = Switch::new(on)
        .label(title.to_string())
        .hide_label()
        .on_toggle(move |s: &mut State| flip(s, !on))
        .build(k)
        .key(key.to_string());
    dim(
        row()
            .w_full()
            .gap(12.0)
            .center_y()
            .help(help.to_string())
            .child(
                text(title.to_string())
                    .font(style(13.0, 600.0))
                    .color(p.ink)
                    .grow(1.0),
            )
            .child(switch),
        disabled,
    )
}

fn status(key: &str, words: String, p: &Palette) -> El {
    text(words)
        .key(key.to_string())
        .font(style(11.0, 400.0))
        .color(p.secondary())
        .wrap()
}

fn divider(p: &Palette) -> El {
    el().w_full().h(0.5).fill(p.c(0.1))
}

/// `ProgressView(value:total:)` in the window's tint, a small spinner while the size is unknown.
fn progress(completed: f64, total: f64, p: &Palette, k: &Kit) -> El {
    if total <= 0.0 {
        return Spinner::new().size(16.0).color(p.secondary()).build(k);
    }
    let fraction = (completed / total).clamp(0.0, 1.0) as f32;
    let fill = if p.tint.a > 0.0 { p.tint } else { p.accent() };
    el().role("progressbar")
        .a11y_value(format!("{} %", (fraction * 100.0).round()))
        .w_full()
        .h(4.0)
        .radius(2.0)
        .fill(p.c(0.1))
        .clip_rounded(2.0)
        .child(el().w_frac(fraction).h_full().radius(2.0).fill(fill))
}

/// A macOS push button.
fn push(key: &str, label: &str, disabled: bool, p: &Palette) -> El {
    dim(
        row()
            .key(key.to_string())
            .role("button")
            .focusable(true)
            .label(label.to_string())
            .h(24.0)
            .px(9.0)
            .center()
            .radius(6.0)
            .fill(p.c(0.075))
            .hover_fill(p.c(0.11))
            .press_fill(p.c(0.14))
            .border(0.5, p.edge())
            .child(
                text(label.to_string())
                    .font(style(13.0, 400.0))
                    .color(p.ink),
            ),
        disabled,
    )
}

/// `GlassPillButtonStyle` / `StudioControlStyle(emphasized: true)`.
fn pill(key: &str, label: &str, disabled: bool, p: &Palette) -> El {
    dim(
        row()
            .key(key.to_string())
            .role("button")
            .focusable(true)
            .label(label.to_string())
            .h(26.0)
            .px(10.0)
            .center()
            .radius(6.0)
            .fill(p.c(0.055))
            .hover_fill(p.c(0.075))
            .press_fill(p.c(0.11))
            .child(
                text(label.to_string())
                    .font(style(12.0, 500.0))
                    .color(p.ink),
            ),
        disabled,
    )
}

/// `StudioToolbarStyle` with an icon, 32 tall: Tune and the draft actions.
fn toolbar_button(key: &str, label: &str, c: char, disabled: bool, p: &Palette) -> El {
    dim(
        row()
            .key(key.to_string())
            .role("button")
            .focusable(true)
            .label(label.to_string())
            .h(32.0)
            .px(12.0)
            .gap(6.0)
            .center_y()
            .radius(9.0)
            .fill(p.c(0.05))
            .hover_fill(p.c(0.075))
            .press_fill(p.c(0.11))
            .child(glyph(c, 11.0, p.ink))
            .child(
                text(label.to_string())
                    .font(style(12.0, 500.0))
                    .color(p.ink),
            ),
        disabled,
    )
}

fn disclosure(
    key: &str,
    title: &str,
    open: bool,
    flip: fn(&mut State),
    body: El,
    p: &Palette,
) -> El {
    let mut c = col().w_full().gap(6.0).child(
        row()
            .key(key.to_string())
            .role("button")
            .focusable(true)
            .checked(open)
            .label(title.to_string())
            .gap(5.0)
            .center_y()
            .child(glyph(if open { OPEN } else { CLOSED }, 9.0, p.secondary()))
            .child(
                text(title.to_string())
                    .font(style(10.5, 400.0))
                    .color(p.ink),
            )
            .on_press(move |s: &mut State| flip(s)),
    );
    if open {
        c = c.child(body.pl(14.0).key("disclosure-body"))
    }
    c
}

fn small(words: String, size: f32, color: Color) -> El {
    text(words).font(style(size, 400.0)).color(color).wrap()
}

// MARK: MTP

fn mtp_settings(s: &State, p: &Palette, k: &Kit) -> El {
    let a = &s.accel;
    let ready = matches!(s.engine, crate::EngineState::Ready { .. });
    let help = if a.caps.mtp_sampling_supported == Some(true) {
        l(
            "Choix mémorisé par modèle. MTP garde tes réglages d'échantillonnage (température, top-k, top-p) : le modèle cible vérifie les propositions par échantillonnage spéculatif exact, le texte suit la même loi que sans MTP.",
            "Remembered per model. MTP keeps your sampling settings (temperature, top-k, top-p): the target model verifies proposals by exact speculative sampling, so text follows the same distribution as without MTP.",
        )
    } else {
        l(
            "Choix mémorisé par modèle. Avec ce moteur, MTP utilise le décodage déterministe et vérifie les propositions avec le modèle cible.",
            "Remembered per model. With this engine, MTP uses deterministic decoding and verifies proposals with the target model.",
        )
    };
    let mut c = col()
        .w_full()
        .gap(12.0)
        .child(toggle(
            "mtp-switch",
            l("Activer MTP", "Enable MTP"),
            a.mtp_remembered,
            s.generating() || !ready,
            help,
            |s, on| s.set_mtp_enabled(on),
            (p, k),
        ))
        .child(status("mtp-state", s.mtp_status(), p));
    if a.mtp_downloading {
        c = c.child(progress(a.mtp_progress.0, a.mtp_progress.1, p, k).key("mtp-progress"))
    }
    if let Some(error) = &a.mtp_error {
        c = c
            .child(
                small(error.clone(), 10.0, red(p))
                    .selectable(true)
                    .key("mtp-error"),
            )
            .child(
                push(
                    "mtp-retry",
                    l("Réessayer l’activation", "Retry activation"),
                    s.generating() || a.mtp_downloading || !ready,
                    p,
                )
                .on_press(|s: &mut State| s.set_mtp_enabled(true)),
            );
    }
    c = c
        .child(divider(p).key("mtp-divider"))
        .child(tuning(s, p, k, false).key("mtp-tuning"));
    if !s.mtp_uses_checkpoint() {
        let mut body = col().w_full().gap(6.0).child(
            push(
                "mtp-choose-head",
                l("Choisir une tête compatible…", "Choose a matching head…"),
                a.mtp_downloading || s.generating(),
                p,
            )
            .on_press(|s: &mut State| {
                if let Some(path) = crate::macos::pick_folder(
                    l("Utiliser cette tête MTP", "Use this MTP head"),
                    false,
                ) {
                    s.choose_mtp_head(path)
                }
            }),
        );
        if !a.mtp_head_path.is_empty() {
            body = body.child(
                small(a.mtp_head_path.clone(), 10.0, p.quiet())
                    .selectable(true)
                    .key("mtp-head-path"),
            )
        }
        c = c.child(disclosure(
            "mtp-advanced",
            l("Tête MTP · options avancées", "MTP head · advanced options"),
            a.advanced_mtp,
            |s| s.accel.advanced_mtp = !s.accel.advanced_mtp,
            body,
            p,
        ));
    }
    c
}

// MARK: DSpark

fn dspark_settings(s: &State, p: &Palette, k: &Kit) -> El {
    let a = &s.accel;
    let ready = matches!(s.engine, crate::EngineState::Ready { .. });
    let mut c = col().w_full().gap(12.0)
        .child(toggle("dspark-switch", l("Activer DFlash2", "Enable DFlash2"), a.dspark_enabled || a.dspark_downloading, s.generating(),
            l("Choix mémorisé. Le modèle cible vérifie chaque proposition du brouillon : le texte suit exactement sa loi d'échantillonnage.",
                "Remembered. The target model verifies every draft proposal, so the text follows its sampling law exactly."),
            |s, on| s.set_dspark_enabled(on), (p, k)))
        .child(status("dspark-state", s.dspark_status(), p));
    if let Some(latest) = s.dspark_latest_text() {
        c = c.child(small(latest, 11.0, p.secondary()).key("dspark-latest"))
    }
    if a.dspark_downloading {
        c = c.child(progress(a.dspark_progress.0, a.dspark_progress.1, p, k).key("dspark-drafter-progress"))
            .child(small(l("Téléchargement du brouillon DFlash2 (≈ 1 Go). Les réponses restent normales en attendant ; coupe l'interrupteur pour annuler.",
                "Downloading the DFlash2 drafter (≈ 1 GB). Answers decode normally meanwhile; turn the switch off to cancel.").into(), 11.0, p.secondary()));
    }
    if let Some(error) = &a.dspark_error {
        c = c
            .child(small(error.clone(), 11.0, orange(p)).key("dspark-drafter-error"))
            .child(dim(
                row()
                    .key("dspark-retry")
                    .role("button")
                    .focusable(true)
                    .label(l("Réessayer le téléchargement", "Retry the download"))
                    .h(26.0)
                    .px(10.0)
                    .center()
                    .radius(6.0)
                    .hover_fill(p.c(0.075))
                    .press_fill(p.c(0.11))
                    .child(
                        text(l("Réessayer le téléchargement", "Retry the download"))
                            .font(style(12.0, 500.0))
                            .color(p.secondary()),
                    )
                    .on_press(|s: &mut State| s.retry_dspark_drafter()),
                s.generating() || !ready,
            ));
    }
    c.child(divider(p)).child(small(if a.caps.dspark_default == Some(true) {
        l("Brouillon DFlash2 téléchargé une fois pour ce modèle. La largeur des blocs suit l'acceptation pour ne pas ralentir le décodage.",
            "DFlash2 drafter downloaded once for this model. The block width follows the acceptance so decoding is not slowed down.")
    } else {
        l("Le brouillon DFlash2 (≈ 1 Go) se télécharge une fois pour ce modèle ; l'accélération s'active dès qu'il est installé.",
            "The DFlash2 drafter (≈ 1 GB) is downloaded once for this model; the acceleration turns on as soon as it is installed.")
    }.into(), 12.0, p.quiet()))
}

// MARK: DFlash2

fn dflash_settings(s: &State, p: &Palette, k: &Kit) -> El {
    let a = &s.accel;
    let ready = matches!(s.engine, crate::EngineState::Ready { .. });
    let available = s.dflash_available();
    let on = a.dflash_enabled || a.dflash_downloading;
    let mut c = col().w_full().gap(12.0)
        .child(toggle("dflash-switch", l("Activer DFlash2", "Enable DFlash2"), on, s.generating() || (!on && (!available || !ready)),
            l("Choix mémorisé. DFlash2 utilise le décodage déterministe et vérifie chaque proposition avec le modèle cible.",
                "Remembered. DFlash2 uses deterministic decoding and verifies every proposal with the target model."),
            |s, on| s.set_dflash_enabled(on, false), (p, k)))
        .child(status("dflash-state", s.dflash_status(), p));
    if a.dflash_downloading {
        c = c
            .child(progress(a.dflash_progress.0, a.dflash_progress.1, p, k).key("dflash-progress"))
            .child(
                row().key("dflash-cancel-row").child(
                    pill(
                        "dflash-cancel",
                        l("Annuler la préparation", "Cancel preparation"),
                        false,
                        p,
                    )
                    .on_press(|s: &mut State| s.set_dflash_enabled(false, false)),
                ),
            );
    }
    if let Some(error) = &a.dflash_error {
        c = c.child(
            small(error.clone(), 10.0, red(p))
                .selectable(true)
                .key("dflash-error"),
        );
        if !s.flash_next() && !(a.dflash_enabled && a.dflash_active == Some(true)) {
            c = c.child(
                push(
                    "dflash-retry",
                    l("Réessayer l’activation", "Retry activation"),
                    s.generating() || a.dflash_downloading || !available || !ready,
                    p,
                )
                .on_press(|s: &mut State| s.set_dflash_enabled(true, false)),
            );
        }
    }
    c = c
        .child(divider(p).key("dflash-divider"))
        .child(dim(tuning(s, p, k, true), !available).key("dflash-tuning"));
    let actions = draft_actions(s, p);
    if s.flash_next() {
        c = c.child(actions)
    } else {
        c = c.child(disclosure(
            "dflash-advanced",
            l(
                "Draft DFlash2 · options avancées",
                "DFlash2 draft · advanced options",
            ),
            a.advanced_dflash,
            |s| s.accel.advanced_dflash = !s.accel.advanced_dflash,
            actions.pt(6.0),
            p,
        ));
    }
    c
}

fn draft_actions(s: &State, p: &Palette) -> El {
    let a = &s.accel;
    let ready = matches!(s.engine, crate::EngineState::Ready { .. });
    let available = s.dflash_available();
    let flash = s.flash_next();
    let title = if !flash && s.dflash_draft_is_qwen38_dense() {
        l(
            "Télécharger le draft Qwen3.8-27B",
            "Download the Qwen3.8-27B draft",
        )
    } else {
        l(
            "Télécharger le draft compatible",
            "Download the compatible draft",
        )
    };
    let note = if flash {
        l(
            "Draft Flash Next : environ 1,2 Go. Chaque token est vérifié par la cible.",
            "Flash Next draft: about 1.2 GB. The target verifies every token.",
        )
    } else if s.dflash_draft_is_qwen38_dense() {
        l(
            "Draft incoai/Qwen3.8-27B-Splash : environ 1 Go, version épinglée et vérifiée. Chaque token est vérifié par la cible.",
            "incoai/Qwen3.8-27B-Splash draft: about 1 GB, pinned and verified. The target verifies every token.",
        )
    } else {
        l(
            "Un clic prépare le draft adapté au modèle actif. Chaque token est vérifié par la cible.",
            "One click prepares the draft matching the active model. The target verifies every token.",
        )
    };
    let mut c = col()
        .w_full()
        .gap(8.0)
        .child(
            row().child(
                toolbar_button(
                    "dflash.download",
                    title,
                    DOWN,
                    !available || !ready || s.generating() || a.dflash_downloading,
                    p,
                )
                .on_press(|s: &mut State| s.download_compatible_dflash_draft()),
            ),
        )
        .child(small(note.into(), 9.5, p.quiet()))
        .child(
            row().child(
                toolbar_button(
                    "dflash-choose",
                    l("Choisir un draft local…", "Choose a local draft…"),
                    FOLDER,
                    !available || s.generating() || a.dflash_downloading,
                    p,
                )
                .on_press(|s: &mut State| {
                    if let Some(path) =
                        crate::macos::pick_folder(l("Utiliser ce draft", "Use this draft"), false)
                    {
                        s.choose_dflash_draft(path)
                    }
                }),
            ),
        );
    if !a.dflash_draft_path.is_empty() {
        c = c.child(
            small(a.dflash_draft_path.clone(), 10.0, p.quiet())
                .selectable(true)
                .key("dflash-draft-path"),
        )
    }
    c
}

// MARK: depth and saved Tune (`MTPTuningControls`)

fn tuning(s: &State, p: &Palette, k: &Kit, dflash: bool) -> El {
    let a = &s.accel;
    let enabled = if dflash {
        a.dflash_enabled
    } else {
        a.mtp_enabled
    };
    let rows: &[Row] = if dflash { &a.dflash_rows } else { &a.mtp_rows };
    let depth = if dflash { a.dflash_mode } else { a.mtp_depth };
    let supported = if dflash {
        a.caps.dflash_tune_supported
    } else {
        a.caps.mtp_tune_supported
    };
    let artifact = if dflash {
        &a.dflash_draft_path
    } else {
        &a.mtp_head_path
    };
    let flash = s.flash_next();
    let mut c = col().w_full().gap(12.0);
    if enabled {
        let max = if dflash { 3 } else { a.caps.mtp_max_depth };
        let titles: Vec<String> = (1..=max)
            .map(|d| {
                if dflash {
                    mode_label(d, true)
                } else if d == 1 {
                    l("1 token", "1 token").into()
                } else {
                    format!("{d} tokens")
                }
            })
            .collect();
        let picker = SegmentedControl::new(&titles, Some((depth - 1).clamp(0, max - 1) as usize))
            .width(None)
            .label(l("Profondeur", "Depth"))
            .on_pick(move |s: &mut State, i, _| {
                if dflash {
                    s.set_dflash_mode(i as i64 + 1)
                } else {
                    s.set_mtp_depth(i as i64 + 1)
                }
            })
            .build(k)
            .key(if dflash { "dflash-depth" } else { "mtp-depth" });
        c = c.child(
            col()
                .w_full()
                .gap(8.0)
                .child(
                    text(l("Profondeur", "Depth"))
                        .font(style(11.0, 500.0))
                        .color(p.secondary()),
                )
                .child(dim(picker, s.generating()))
                .key("tune-depth"),
        );
    }
    let running = s.accel.tune.as_ref().filter(|t| t.dflash == dflash);
    if let Some(t) = running {
        let fill = if p.tint.a > 0.0 { p.tint } else { p.accent() };
        c = c
            .child(
                row()
                    .w_full()
                    .center_y()
                    .key("tune-running")
                    .child(
                        text(t.status.clone())
                            .key(if dflash {
                                "dflash-tune-status"
                            } else {
                                "mtp-tune-status"
                            })
                            .font(style(11.0, 500.0))
                            .color(p.ink)
                            .grow(1.0)
                            .wrap(),
                    )
                    .child(
                        pill(
                            if dflash {
                                "dflash-tune-stop"
                            } else {
                                "mtp-tune-stop"
                            },
                            l("Arrêter", "Stop"),
                            false,
                            p,
                        )
                        .on_press(|s: &mut State| s.cancel_tuning()),
                    ),
            )
            .child(
                el().key("tune-progress")
                    .role("progressbar")
                    .a11y_value(format!("{} %", (t.progress * 100.0).round()))
                    .w_full()
                    .h(4.0)
                    .radius(2.0)
                    .fill(p.c(0.1))
                    .clip_rounded(2.0)
                    .child(
                        el().w_frac(t.progress as f32)
                            .h_full()
                            .radius(2.0)
                            .fill(fill),
                    ),
            )
            .child(
                small(
                    if dflash {
                        "Baseline → Auto → 2 → 7 · ↔".into()
                    } else {
                        l(
                            "Baseline → MTP1 → MTP2 → MTP3 · puis ordre inversé",
                            "Baseline → MTP1 → MTP2 → MTP3 · then reverse order",
                        )
                        .into()
                    },
                    9.0,
                    p.quiet(),
                )
                .key("tune-order"),
            );
    } else if !dflash || !flash || supported {
        let can = if dflash {
            s.can_tune_dflash()
        } else {
            s.can_tune_mtp()
        };
        c = c.child(
            row()
                .child(
                    toolbar_button(
                        if dflash { "dflash-tune" } else { "mtp-tune" },
                        l("Comparer les vitesses", "Compare speeds"),
                        SPEED,
                        !can,
                        p,
                    )
                    .on_press(move |s: &mut State| {
                        if dflash {
                            s.tune_dflash()
                        } else {
                            s.tune_mtp()
                        }
                    }),
                )
                .key("tune-button"),
        );
    }
    if !rows.is_empty() && running.is_none() {
        let best = winner(rows);
        let max_tps = rows
            .iter()
            .map(|r| r.decode_tps)
            .filter(|v| v.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        let max_tps = if max_tps.is_finite() { max_tps } else { 1.0 };
        let mut list = col()
            .w_full()
            .gap(9.0)
            .padding(12.0)
            .radius(10.0)
            .fill(p.c(0.025));
        for r in rows {
            let is_best = Some(r.depth) == best;
            let mut head = row()
                .w_full()
                .gap(6.0)
                .center_y()
                .child(text(r.label(dflash)).font(style(10.0, 600.0)).color(p.ink));
            if is_best {
                head = head.child(
                    text(l("MEILLEUR", "BEST"))
                        .font(style(8.0, 700.0))
                        .color(p.tint),
                )
            }
            head = head.child(el().grow(1.0)).child(
                text(format!("{:.1} tok/s", r.decode_tps))
                    .font(style(10.0, 500.0))
                    .font_features([(*b"tnum", 1)])
                    .color(if r.score().is_none() {
                        p.quiet()
                    } else {
                        p.ink
                    }),
            );
            let f = (r.decode_tps / max_tps.max(1.0)).clamp(0.0, 1.0) as f32;
            let bar = row()
                .w_full()
                .h(3.0)
                .radius(1.5)
                .fill(p.c(0.05))
                .clip_rounded(1.5)
                .child(
                    el().h_full()
                        .grow(f.max(1e-4))
                        .radius(1.5)
                        .fill(if is_best { p.tint } else { p.c(0.22) }),
                )
                .child(el().h_full().grow((1.0 - f).max(1e-4)));
            let mut item = col().w_full().gap(4.0).child(head).child(bar);
            if r.reason.is_none()
                && let Some(tie) = r.near_ties.as_ref().and_then(|t| t.first())
            {
                item = item.child(small(
                    ls(
                        format!("Quasi-égalité acceptée · écart {:.3}", tie.gap),
                        format!("Near tie accepted · gap {:.3}", tie.gap),
                    ),
                    9.0,
                    p.quiet(),
                ));
            }
            if let Some(reason) = &r.reason {
                item = item.child(small(
                    match reason.as_str() {
                        "zero_acceptance" => {
                            l("Aucune proposition acceptée", "No proposals accepted")
                        }
                        "target_mismatch" => l(
                            "Sortie différente de la baseline",
                            "Output differs from baseline",
                        ),
                        _ => l("Mesure insuffisante", "Insufficient measurement"),
                    }
                    .into(),
                    9.0,
                    p.quiet(),
                ));
            }
            list = list.child(item);
        }
        c = c.child(list.key("tune-rows"));
        if rows.iter().any(|r| r.sampled == Some(true)) {
            c = c.child(
                small(
                    l(
                        "Mesuré avec tes réglages d’échantillonnage.",
                        "Measured with your sampling settings.",
                    )
                    .into(),
                    9.5,
                    p.quiet(),
                )
                .key("tune-sampled"),
            );
        }
        let saved = if enabled {
            mode_label(depth, dflash)
        } else {
            "Baseline".into()
        };
        c = c.child(
            text(format!(
                "{}{saved}",
                l("Réglage enregistré : ", "Saved setting: ")
            ))
            .font(style(10.0, 500.0))
            .color(p.tint)
            .key("tune-saved"),
        );
        if best == Some(0) {
            let mode = if dflash { "DFlash2" } else { "MTP" };
            c = c.child(small(ls(format!("Baseline retenue : aucun gain {mode} supérieur à 3 % mesuré sur ce test. Le résultat peut varier selon le prompt et les conditions du Mac."),
                format!("Baseline retained: no {mode} gain above 3% measured in this test. Results can vary with the prompt and Mac conditions.")), 9.5, p.quiet()).key("tune-baseline"));
        }
    }
    let footer = if dflash && flash && !supported {
        l(
            "Les modes Auto, 2 et 7 restent sélectionnables. Tune n’est pas disponible pour Flash Next.",
            "Auto, 2 and 7 remain selectable. Tune is not available for Flash Next.",
        )
    } else if !dflash && flash {
        l(
            "Flash Next utilise MTP1. Chaque proposition est vérifiée par le modèle cible.",
            "Flash Next uses MTP1. The target verifies every proposal.",
        )
    } else if !dflash && s.mtp_builtin() && supported {
        l(
            "La tête MTP fait partie du modèle. « Comparer les vitesses » mesure Baseline et MTP1 à 3 sur deux prompts locaux et enregistre le plus rapide pour ce modèle et ce Mac.",
            "The MTP head is part of the model. “Compare speeds” measures Baseline and MTP1 to 3 on two local prompts and saves the fastest for this model and Mac.",
        )
    } else if !dflash && s.mtp_builtin() {
        l(
            "La tête MTP fait partie du modèle. Chaque proposition est vérifiée par le modèle cible.",
            "The MTP head is part of the model. The target verifies every proposal.",
        )
    } else if supported {
        if artifact.is_empty() {
            l(
                "Active le mode une fois pour préparer le draft, puis lance Tune.",
                "Enable the mode once to prepare the draft, then run Tune.",
            )
        } else {
            l(
                "Deux prompts locaux, sans outils. Le meilleur mode est enregistré pour ce modèle et ce Mac. Baseline si le gain ne dépasse pas 3 %.",
                "Two local prompts, without tools. The best mode is saved for this model and Mac. Baseline if the gain is within 3%.",
            )
        }
    } else {
        l(
            "Mets le moteur à jour puis recharge le modèle pour utiliser Tune.",
            "Update the engine and reload the model to use Tune.",
        )
    };
    c.child(small(footer.into(), 9.5, p.quiet()))
}
