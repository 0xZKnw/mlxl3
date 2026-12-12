//! A small subset of the pinned catalogue. Opening a choice always goes via
//! model details, which gets actual download and cache estimates from the hub.
use crate::{
    State,
    i18n::{l, ls},
    models::{self, Tab},
    view::{Palette, row_button, style},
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

pub fn suggestions(p: &Palette) -> El {
    let gib = models::physical_memory() >> 30;
    let title = if gib > 0 {
        ls(
            format!("Pour ce Mac · {gib} Gio de mémoire"),
            format!("For this Mac · {gib} GiB memory"),
        )
    } else {
        l("Premier modèle", "First model").to_string()
    };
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
                    s.lib.tab = Tab::Hub;
                    s.lib.detail = None;
                    s.hub_open(id, Some(revision), None);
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
