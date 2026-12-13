//! A small subset of the pinned catalogue. Opening a choice always goes via
//! model details, which gets actual download and cache estimates from the hub.
use crate::{
    State,
    i18n::{l, ls},
    models::{self, Tab},
    view::{Palette, glyph, icon, row_button, style},
};
use rune::{El, col, row, text};

const SMALL: &str = "0xzknw/LFM3-1.7B-EXL3-4bpw";
const FULL: &str = "0xzknw/LFM3-1.7B-EXL3-8bpw";
const VISION: &str = "0xzknw/LFM3-VL-2B-EXL3-8bpw";
const LARGE: &str = "0xzknw/LFM2.5-24B-A2B-EXL3-4bpw";
const QWEN: &str = "Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB";

fn choices(gib: u64) -> [(&'static str, &'static str, &'static str); 3] {
    [
        (l("Rapide", "Fast"), "LFM3 · 1.7B · 4 bpw", SMALL),
        (l("Équilibré", "Balanced"), "LFM3 · 1.7B · 8 bpw", FULL),
        if gib >= 24 {
            (l("Puissant", "Powerful"), "Qwen4 · 35B A3B · 2 bpw", QWEN)
        } else if gib >= 20 {
            (l("Puissant", "Powerful"), "LFM2.5 · 24B A2B · 4 bpw", LARGE)
        } else {
            (l("Vision", "Vision"), "LFM3 VL · 2B · 8 bpw", VISION)
        },
    ]
}

fn pin(id: &str) -> Option<&'static str> {
    for (_, models) in models::FAMILIES {
        for m in *models {
            if m.id == id {
                return Some(m.revision);
            }
            if let Some(c) = m.choices.iter().find(|c| c.id == id) {
                return Some(c.revision);
            }
        }
    }
    None
}

fn hardware() -> (String, u64) {
    static HARDWARE: std::sync::OnceLock<(String, u64)> = std::sync::OnceLock::new();
    let (chip, gib) = HARDWARE.get_or_init(|| {
        (
            crate::macos::gpu_name().unwrap_or_else(|| "Mac".into()),
            models::physical_memory() >> 30,
        )
    });
    (
        if *gib == 0 {
            chip.clone()
        } else {
            ls(format!("{chip} · {gib} Gio"), format!("{chip} · {gib} GiB"))
        },
        *gib,
    )
}

fn details(s: &mut State, id: &str, revision: &str) {
    if s.page != crate::Page::Models {
        s.open_models();
    }
    s.lib.tab = Tab::Hub;
    s.lib.detail = None;
    s.hub_open(id, Some(revision), None);
}

pub fn welcome(p: &Palette) -> El {
    let (machine, gib) = hardware();
    let index = crate::guidance::starter(gib, crate::profiles::under_pressure());
    let (_, name, id) = choices(gib)[index];
    let why = match index {
        0 => l("Faible empreinte mémoire", "Low memory use"),
        1 => l("Pour les tâches courantes", "For everyday tasks"),
        _ => l("Pour le code et les projets", "For coding and projects"),
    };
    let Some(revision) = pin(id) else {
        return col();
    };
    col()
        .w_full()
        .gap(8.)
        .pb(20.)
        .child(
            text(ls(
                format!("Conseillé pour ce Mac · {machine}"),
                format!("Recommended for this Mac · {machine}"),
            ))
            .font(style(13., 500.))
            .color(p.secondary()),
        )
        .child(
            row_button("starter-details".into(), p, false, 12.)
                .label(format!("{name} · {why}"))
                .w_full()
                .h(68.)
                .px(16.)
                .gap(10.)
                .fill(p.signal().alpha(0.08))
                .hover_fill(p.signal().alpha(0.13))
                .child(glyph(icon::CHIP, 17., p.signal()))
                .child(
                    col()
                        .grow(1.)
                        .shrink()
                        .gap(3.)
                        .child(text(name).font(style(15., 600.)).color(p.ink).truncate())
                        .child(
                            text(why)
                                .font(style(12., 400.))
                                .color(p.secondary())
                                .truncate(),
                        ),
                )
                .child(
                    text(l("Voir la fiche", "View model"))
                        .font(style(13., 500.))
                        .color(p.signal()),
                )
                .child(glyph(icon::RIGHT, 11., p.signal()))
                .on_press(move |s: &mut State| details(s, id, revision)),
        )
}

pub fn suggestions(p: &Palette) -> El {
    let (machine, gib) = hardware();
    let title = ls(
        format!("Pour ce Mac · {machine}"),
        format!("For this Mac · {machine}"),
    );
    let mut list = col()
        .key("first-model")
        .w_full()
        .gap(4.)
        .pt(8.)
        .child(text(title).font(style(14., 600.)).color(p.ink))
        .child(
            text(l(
                "Ouvrez une fiche pour vérifier la mémoire et le téléchargement.",
                "Open a model to check memory and download size.",
            ))
            .font(style(12., 400.))
            .color(p.secondary())
            .wrap()
            .pb(6.),
        );
    for (i, (goal, name, id)) in choices(gib).into_iter().enumerate() {
        let Some(revision) = pin(id) else { continue };
        list = list.child(
            row_button(format!("first-model-{i}"), p, false, 8.)
                .label(format!("{goal} · {name}"))
                .w_full()
                .h(48.)
                .px(12.)
                .gap(10.)
                .fill(p.c(0.035))
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .gap(10.)
                        .child(text(goal).font(style(13., 600.)).color(p.ink).w(88.))
                        .child(
                            text(name)
                                .font(style(12.5, 400.))
                                .color(p.secondary())
                                .grow(1.)
                                .wrap(),
                        )
                        .child(text("›").font(style(18., 400.)).color(p.quiet())),
                )
                .on_press(move |s: &mut State| {
                    details(s, id, revision);
                }),
        );
    }
    list
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn small_macs_only_get_small_pins() {
        for gib in [0, 8, 16, 19, 20, 23, 24, 128] {
            let rows = choices(gib);
            for (_, _, id) in rows {
                assert_eq!(pin(id).unwrap().len(), 40)
            }
            assert_eq!(
                rows[2].2,
                if gib < 20 {
                    VISION
                } else if gib < 24 {
                    LARGE
                } else {
                    QWEN
                }
            );
        }
    }
}

#[cfg(test)]
mod hardware_matrix {
    use super::*;
    #[test]
    fn recommended_models_are_pinned_at_memory_boundaries() {
        for (ram, expected) in [
            (0, SMALL),
            (8, SMALL),
            (11, SMALL),
            (12, FULL),
            (16, FULL),
            (20, FULL),
            (23, FULL),
            (24, QWEN),
            (64, QWEN),
        ] {
            for pressure in [false, true] {
                let id = choices(ram)[crate::guidance::starter(ram, pressure)].2;
                assert_eq!(id, if pressure { SMALL } else { expected });
                let rev = pin(id).expect("recommendation missing from the catalog");
                assert!(
                    rev.len() == 40 && rev.bytes().all(|c| c.is_ascii_hexdigit()),
                    "{id} {rev}"
                );
            }
        }
    }
}
