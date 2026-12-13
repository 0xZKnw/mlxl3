//! Images › Image vers SVG: the sidebar block (`SVGVectorizeSettings`) and the page
//! (`SVGVectorizePane`): source image, the code or drawing being written, the result and its
//! export, the composer.

use rune::{El, ScrollSpec, SurfaceFit, Tx, col, el, row, text};
use rune_kit::{SegmentedControl, Spinner};
use unicode_segmentation::UnicodeSegmentation;

use crate::State;
use crate::decision_view::mono;
use crate::i18n::l;
use crate::image_view::{Source, hairline, icon, page_header, picture, small};
use crate::models_view::{Look, button, digits, failure, success, warning};
use crate::svg::{self, Availability, Style};
use crate::view::{Palette, glyph, kit, style};

mod glyphs {
    pub const EYE: char = '\u{F0208}';
    pub const CODE: char = '\u{EAC4}';
    pub const COPY: char = '\u{EBCC}';
}

fn byte_count(bytes: i64) -> String {
    crate::macos::format_byte_count(bytes)
}

/// `SVGVectorizeSettings`: the model's installation and the decoding style.
pub fn settings(s: &State, p: &Palette) -> El {
    let v = &s.svg;
    let mut model = col()
        .w_full()
        .gap(8.0)
        .child(
            text(l("Modèle", "Model"))
                .font(style(12.5, 600.0))
                .color(p.secondary()),
        )
        .child(
            text("Unlimited-SVG · EXL3 8 bpw")
                .font(style(12.5, 400.0))
                .color(p.ink),
        );
    for e in installation(s, p) {
        model = model.child(e)
    }
    let mut picker = SegmentedControl::new(
        &[Style::Graphic.title(), Style::Photo.title()],
        Some(if v.style == Style::Photo { 1 } else { 0 }),
    )
    .width(None)
    .label(l("Style d’image", "Image style"))
    .on_pick(|s: &mut State, i, _| {
        if !s.svg.running {
            s.svg.style = if i == 1 { Style::Photo } else { Style::Graphic }
        }
    })
    .build(&kit(p).0)
    .key("svg.style");
    if v.running {
        picker = picker.disabled(true).opacity(0.45)
    }
    let style_block = col()
        .w_full()
        .gap(8.0)
        .child(
            text(l("Style d’image", "Image style"))
                .font(style(12.5, 600.0))
                .color(p.secondary()),
        )
        .child(picker)
        .child(small(
            if v.style == Style::Photo {
                l(
                    "Échantillonnage à 0,6 : plus fidèle sur les photos.",
                    "Sampling at 0.6: better on photos.",
                )
            } else {
                l(
                    "Décodage glouton : icônes, logos, illustrations, graphiques.",
                    "Greedy decoding: icons, logos, illustrations, charts.",
                )
            },
            11.5,
            p.quiet(),
        ));
    col()
        .key("svg.settings")
        .w_full()
        .gap(20.0)
        .child(model)
        .child(hairline(p))
        .child(style_block)
}

fn installation(s: &State, p: &Palette) -> Vec<El> {
    let v = &s.svg;
    let download = |title: &str| {
        let label = format!("{title} · {}", byte_count(svg::total_bytes()));
        button(
            "svg.download",
            &label,
            Some(icon::DOWNLOAD),
            Look::Primary,
            30.0,
            v.running,
            p,
        )
        .on_press(|s: &mut State| s.svg_download())
    };
    match &v.availability {
        Availability::Checking => vec![small(
            l("Recherche sur ce Mac…", "Checking this Mac…"),
            10.0,
            p.secondary(),
        )],
        Availability::Installed(path) => vec![
            row()
                .key("svg.installed")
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
        Availability::Downloading(completed, total) => {
            let fraction = *completed as f32 / (*total).max(1) as f32;
            vec![
                col()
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
                                el().key("svg.cancelDownload")
                                    .role("button")
                                    .focusable(true)
                                    .label(l("Annuler", "Cancel"))
                                    .child(
                                        text(l("Annuler", "Cancel"))
                                            .font(style(10.0, 400.0))
                                            .color(p.accent()),
                                    )
                                    .on_press(|s: &mut State| s.svg_cancel_download()),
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
                    )
                    .child(digits(
                        text(format!(
                            "{} / {}",
                            byte_count(*completed),
                            byte_count(*total)
                        ))
                        .font(style(10.0, 400.0))
                        .color(p.secondary()),
                    )),
            ]
        }
        Availability::Missing => vec![download(l("Télécharger", "Download"))],
        Availability::Failed(message) => vec![
            small(message, 10.0, warning(p)).selectable(true),
            download(l("Réessayer", "Retry")),
        ],
    }
}

/// `SVGVectorizePane`.
pub fn pane(s: &State, p: &Palette) -> El {
    let v = &s.svg;
    let result_title = if v.shows_code {
        l("Code SVG", "SVG code")
    } else {
        l("Résultat SVG", "SVG result")
    };
    let column = col()
        .key("svg.pane")
        .w_full()
        .max_w(1100.0)
        .h_full()
        .px(32.0)
        .pt(40.0)
        .pb(24.0)
        .gap(16.0)
        .child(page_header(
            l("Image vers SVG", "Image to SVG"),
            l(
                "Unlimited-SVG vectorise une image en SVG éditable, entièrement sur ce Mac.",
                "Unlimited-SVG turns an image into editable SVG, entirely on this Mac.",
            ),
            vec![],
            p,
        ))
        .child(
            row()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .gap(12.0)
                .child(panel(
                    s,
                    "svg.source",
                    l("Image source", "Source image"),
                    vec![],
                    source_content(s, p),
                    p,
                ))
                .child(panel(
                    s,
                    "svg.result",
                    result_title,
                    result_actions(s, p),
                    result_content(s, p),
                    p,
                )),
        )
        .child(composer(s, p));
    row()
        .key("svg.drop")
        .w_full()
        .h_full()
        .justify_center()
        .child(column)
        .on_drop_files(|s: &mut State, paths: &[std::path::PathBuf], _: &mut Tx| {
            s.svg.drop_targeted = false;
            s.svg_accept(paths);
        })
        .on_drop_hover(|s: &mut State, over, _| s.svg.drop_targeted = over && !s.svg.running)
}

fn panel(s: &State, key: &str, title: &str, trailing: Vec<El>, content: El, p: &Palette) -> El {
    let mut head = row().w_full().h(26.0).gap(6.0).center_y().child(
        text(title.to_string())
            .font(style(12.5, 500.0))
            .color(p.secondary())
            .grow(1.0),
    );
    for t in trailing {
        head = head.child(t)
    }
    let targeted = s.svg.drop_targeted;
    let frame = el()
        .key(key.to_string())
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .center()
        .radius(12.0)
        .fill(p.panel())
        .clip_rounded(12.0)
        .border(
            if targeted { 1.5 } else { 0.5 },
            if targeted {
                p.accent()
            } else {
                p.c(0.085 * 0.7)
            },
        )
        .child(content);
    col()
        .w_full()
        .grow(1.0)
        .h_full()
        .min_w(0.0)
        .gap(10.0)
        .child(head)
        .child(frame)
}

fn source_content(s: &State, p: &Palette) -> El {
    let Some(source) = &s.svg.source else {
        return col()
            .gap(10.0)
            .items_center()
            .child(glyph(icon::PHOTO_ADD, 26.0, p.quiet()))
            .child(
                text(l("Glisse une image ici", "Drop an image here"))
                    .font(style(12.5, 400.0))
                    .color(p.secondary()),
            );
    };
    let path = source.display().to_string();
    match picture(
        s,
        format!("svg-source:{path}"),
        || Source::File(path.clone()),
        1400,
    ) {
        Some(Some(px)) => el().w_full().h_full().padding(12.0).child(
            el().w_full()
                .h_full()
                .role("img")
                .label(l("Image source", "Source image"))
                .pixels_fit(&px, SurfaceFit::Fit),
        ),
        // `NSImage(contentsOf:)` gave nothing: the drop prompt stays.
        Some(None) => col()
            .gap(10.0)
            .items_center()
            .child(glyph(icon::PHOTO_ADD, 26.0, p.quiet()))
            .child(
                text(l("Glisse une image ici", "Drop an image here"))
                    .font(style(12.5, 400.0))
                    .color(p.secondary()),
            ),
        None => Spinner::new()
            .size(10.0)
            .color(p.secondary())
            .build(&kit(p).0),
    }
}

/// The last `count` Characters of a text (`String(text.suffix(count))`).
fn suffix(words: &str, count: usize) -> String {
    let starts: Vec<usize> = words.grapheme_indices(true).map(|(i, _)| i).collect();
    if starts.len() <= count {
        return words.to_string();
    }
    words[starts[starts.len() - count]..].to_string()
}

fn code(words: String, key: &str, p: &Palette) -> El {
    col()
        .key(key.to_string())
        .w_full()
        .h_full()
        .min_h(0.0)
        .scroll(ScrollSpec { stick_bottom: true })
        .child(
            text(words)
                .font(mono(11.0, 400.0))
                .color(p.secondary())
                .wrap()
                .selectable(true)
                .w_full(),
        )
}

fn scribble(p: &Palette) -> El {
    el().w_full()
        .h_full()
        .center()
        .child(glyph(icon::VECTOR, 26.0, p.quiet()))
}

fn result_content(s: &State, p: &Palette) -> El {
    let v = &s.svg;
    if v.running {
        let mut head = row()
            .w_full()
            .gap(8.0)
            .center_y()
            .child(
                Spinner::new()
                    .size(10.0)
                    .color(p.secondary())
                    .build(&kit(p).0),
            )
            .child(
                text(v.status.clone())
                    .font(style(12.5, 400.0))
                    .color(p.secondary())
                    .grow(1.0),
            );
        if v.generated_tokens > 0 {
            head = head.child(digits(
                text(format!("{} tokens", v.generated_tokens))
                    .font(style(12.5, 400.0))
                    .color(p.quiet()),
            ))
        }
        // Before the first shape (the model writes its <defs> first) the code being written is shown.
        let body = if v.shows_code || (v.live_preview.is_none() && !v.live_text.is_empty()) {
            code(suffix(&v.live_text, 6000), "svg.liveCode", p)
        } else if let Some(px) = &v.live_preview {
            el().key("svg.livePreview")
                .w_full()
                .h_full()
                .role("img")
                .label(l("SVG en cours d’écriture", "SVG being written"))
                .pixels_fit(px, SurfaceFit::Fit)
        } else {
            scribble(p)
        };
        return col()
            .w_full()
            .h_full()
            .padding(14.0)
            .gap(10.0)
            .child(head)
            .child(el().w_full().grow(1.0).min_h(0.0).child(body));
    }
    let Some(result) = &v.result else {
        return scribble(p);
    };
    if v.shows_code {
        return el()
            .w_full()
            .h_full()
            .padding(14.0)
            .child(code(result.svg.clone(), "svg.code", p));
    }
    match &v.result_preview {
        Some(Some(px)) => el().w_full().h_full().padding(12.0).child(
            el().w_full()
                .h_full()
                .role("img")
                .label(l("Rendu du SVG", "Rendered SVG"))
                .pixels_fit(px, SurfaceFit::Fit),
        ),
        _ => el().w_full().h_full().center().child(
            text(l(
                "Aperçu indisponible : affiche le code.",
                "Preview unavailable: show the code.",
            ))
            .font(style(12.5, 400.0))
            .color(p.secondary()),
        ),
    }
}

fn result_actions(s: &State, p: &Palette) -> Vec<El> {
    let v = &s.svg;
    let mut actions = Vec::new();
    if v.running || v.result.is_some() {
        let (title, c) = if v.shows_code {
            (l("Aperçu", "Preview"), glyphs::EYE)
        } else {
            (l("Code", "Code"), glyphs::CODE)
        };
        actions.push(
            button(
                "svg.toggleCode",
                title,
                Some(c),
                Look::Secondary,
                26.0,
                false,
                p,
            )
            .on_press(|s: &mut State| s.svg.shows_code = !s.svg.shows_code),
        );
    }
    if let Some(result) = &v.result
        && !v.running
    {
        let svg = result.svg.clone();
        actions.push(
            button(
                "svg.copy",
                l("Copier", "Copy"),
                Some(glyphs::COPY),
                Look::Secondary,
                26.0,
                false,
                p,
            )
            .on_press(move |_: &mut State, tx: &mut Tx| tx.copy(svg.clone())),
        );
        actions.push(
            button(
                "svg.save",
                l("Enregistrer…", "Save…"),
                Some(icon::SAVE),
                Look::Secondary,
                26.0,
                false,
                p,
            )
            .help(result.filename())
            .on_press(|s: &mut State| s.svg_save()),
        );
    }
    actions
}

/// `chooseImage()`: an open panel for one image.
pub fn choose_image(s: &mut State) {
    if s.svg.running {
        return;
    }
    let picked = crate::macos::pick_files(&["public.image"], false);
    s.svg_accept(
        &picked
            .into_iter()
            .map(std::path::PathBuf::from)
            .collect::<Vec<_>>(),
    );
}

fn composer(s: &State, p: &Palette) -> El {
    let v = &s.svg;
    let choose = button(
        "svg.choose",
        if v.source.is_none() {
            l("Choisir une image…", "Choose an image…")
        } else {
            l("Remplacer…", "Replace…")
        },
        None,
        Look::Secondary,
        30.0,
        v.running,
        p,
    )
    .on_press(|s: &mut State| choose_image(s));
    let line = if let Some(e) = &v.error {
        text(e.clone())
            .font(style(12.5, 400.0))
            .color(failure(p))
            .wrap()
            .max_lines(3)
            .selectable(true)
            .help(e.clone())
    } else if let (Some(r), false) = (&v.result, v.running) {
        digits(
            text(r.summary())
                .font(style(12.5, 400.0))
                .color(p.secondary()),
        )
    } else {
        let words = v.source.as_ref().map_or_else(
            || {
                l(
                    "PNG, JPEG, HEIC… Une image par conversion.",
                    "PNG, JPEG, HEIC… One image per conversion.",
                )
                .to_string()
            },
            |s| svg::last_path_component(&s.display().to_string()),
        );
        text(words)
            .font(style(12.5, 400.0))
            .color(p.quiet())
            .truncate_middle()
    };
    let action = if v.running {
        button(
            "svg.cancel",
            l("Annuler", "Cancel"),
            None,
            Look::Secondary,
            30.0,
            false,
            p,
        )
        .on_press(|s: &mut State| s.svg_cancel())
    } else {
        button(
            "svg.run",
            l("Vectoriser", "Vectorize"),
            Some(icon::VECTOR),
            Look::Primary,
            30.0,
            !v.can_run(),
            p,
        )
        .help(l("Vectoriser · ⌘↩", "Vectorize · ⌘↩"))
        .on_press(|s: &mut State| s.svg_run())
    };
    row()
        .key("svg.composer")
        .w_full()
        .gap(12.0)
        .center_y()
        .padding(14.0)
        .radius(14.0)
        .fill(p.composer.alpha(0.9))
        .border(0.5, p.edge())
        .child(choose)
        .child(col().grow(1.0).shrink().min_w(0.0).child(line))
        .child(action)
}
