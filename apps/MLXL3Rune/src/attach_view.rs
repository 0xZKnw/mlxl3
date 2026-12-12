//! The composer's attachments as `ComposerView` and `ChatAttachmentView` draw them: chips
//! (a picture's thumbnail, else the file's icon and name), the import line with Cancel, the
//! import error, the preview popover, and the dictation control (`ComposerVoiceControl`).

use rune::{Color, El, SurfaceFit, Tx, col, el, row, text};

use crate::State;
use crate::attachment::ChatAttachment;
use crate::i18n::{l, ls};
use crate::image_view::{Source, picture};
use crate::view::{Palette, glyph, icon, srgb, style};

fn orange(p: &Palette) -> Color {
    if p.dark {
        srgb(1.0, 0.62, 0.04)
    } else {
        srgb(1.0, 0.58, 0.0)
    }
}

/// A picture's frame: the largest that fits `max` with its proportions (`scaledToFit`, small
/// pictures grown too, as `min(maxWidth / w, maxHeight / h)`).
pub fn fitted((w, h): (u32, u32), (mw, mh): (f32, f32)) -> (f32, f32) {
    if w == 0 || h == 0 {
        return (mw, mh);
    }
    let scale = (mw / w as f32).min(mh / h as f32);
    (w as f32 * scale, h as f32 * scale)
}

fn preview_title(a: &ChatAttachment) -> &'static str {
    if a.image.is_some() {
        l("Afficher l’image", "Preview image")
    } else if a.is_audio_transcript() {
        l("Afficher la transcription", "Preview transcript")
    } else {
        l("Afficher le texte extrait", "Preview extracted text")
    }
}

/// The thumbnail of a picture attachment, decoded off the main thread.
fn thumbnail(s: &State, a: &ChatAttachment, max: (f32, f32)) -> El {
    let data = a.image.as_ref().map(|i| i.data.clone()).unwrap_or_default();
    match picture(
        s,
        format!("attachment-{}", a.id),
        move || Source::Bytes(data),
        (max.0.max(max.1) * 2.0) as i64,
    ) {
        Some(Some(px)) => {
            let (w, h) = fitted(px.size(), max);
            el().size(w, h).radius(8.0).pixels_fit(&px, SurfaceFit::Fit)
        }
        Some(None) => el().size(max.0, max.1).radius(8.0),
        None => el().size(max.0 * 0.75, max.1 * 0.75).radius(8.0),
    }
}

/// `ChatAttachmentView`; `removable` in the composer (with its remove button).
pub fn chip(s: &State, a: &ChatAttachment, removable: bool, key: String, p: &Palette) -> El {
    let id = a.id.clone();
    let name = a.file_name.clone();
    let mut button = row()
        .key(key.clone())
        .role("button")
        .label(name.clone())
        .help(preview_title(a))
        .focusable(true)
        .center_y()
        .on_press(move |s: &mut State| s.attach.preview = Some(id.clone()));
    if a.image.is_some() {
        let max = if removable {
            (96.0, 72.0)
        } else {
            (240.0, 180.0)
        };
        button = button.child(thumbnail(s, a, max));
    } else {
        let (c, color) = if a.is_audio_transcript() {
            crate::nerd::named("audio")
        } else {
            crate::nerd::file(&a.file_name)
        }
        .map(|(c, rgb)| {
            let [r, g, b] = crate::nerd::color(rgb, p.dark);
            (c, srgb(r, g, b))
        })
        .unwrap_or(('\u{EA7B}', p.secondary()));
        button = button
            .gap(6.0)
            .shrink()
            .min_w(0.0)
            .child(glyph(c, 16.0, color))
            .child(
                text(name.clone())
                    .font(style(11.0, 400.0))
                    .color(p.secondary())
                    .truncate_middle()
                    .shrink(),
            );
    }
    let remove = |p: &Palette, id: String, name: &str, picture: bool| {
        let b = el()
            .key(format!("remove-{id}"))
            .role("button")
            .label(ls(format!("Retirer {name}"), format!("Remove {name}")))
            .help(l("Retirer le fichier", "Remove file"))
            .focusable(true)
            .center()
            .disabled(s.composer_busy() || s.importing_files())
            .on_press(move |s: &mut State| s.remove_chat_attachment(&id));
        if picture {
            b.size(22.0, 22.0)
                .radius(11.0)
                .fill(Color::BLACK.alpha(0.65))
                .child(glyph(icon::CLOSE, 9.0, Color::WHITE))
        } else {
            b.size(14.0, 14.0)
                .child(glyph(icon::CLOSE, 9.0, p.secondary()))
        }
    };
    if a.image.is_some() {
        let mut frame = el().key(format!("chip-{key}")).child(button);
        if removable {
            frame = frame.child(row().pin(None, Some(4.0), Some(4.0), None).child(remove(
                p,
                a.id.clone(),
                &name,
                true,
            )))
        }
        return frame;
    }
    let mut c = row()
        .key(format!("chip-{key}"))
        .gap(8.0)
        .center_y()
        .px(11.0)
        .py(8.0)
        .radius(8.0)
        .fill(p.c(0.06))
        .max_w(260.0)
        .child(button);
    if removable {
        c = c.child(remove(p, a.id.clone(), &name, false))
    }
    c
}

/// The rows above the composer's field: the chips, the import line, the import error.
pub fn composer_rows(s: &State, p: &Palette) -> Vec<El> {
    let mut rows = Vec::new();
    let pending = s.pending_attachments();
    if !pending.is_empty() {
        let mut strip = row().gap(8.0).center_y();
        for a in pending {
            strip = strip.child(chip(s, a, true, format!("attachment-{}", a.id), p))
        }
        rows.push(
            el().key("composer-attachments")
                .w_full()
                .px(18.0)
                .pt(14.0)
                .scroll_x()
                .child(strip),
        );
    }
    if s.importing_files() {
        let (k, _) = crate::view::kit(p);
        rows.push(
            row()
                .key("composer-importing")
                .w_full()
                .px(18.0)
                .pt(12.0)
                .gap(8.0)
                .center_y()
                .child(
                    rune_kit::Spinner::new()
                        .size(10.0)
                        .color(p.secondary())
                        .build(&k),
                )
                .child(
                    text(if s.transcribing_files() {
                        l(
                            "Transcription audio locale…",
                            "Transcribing audio on device…",
                        )
                    } else {
                        l("Lecture des fichiers…", "Reading files…")
                    })
                    .font(style(11.0, 400.0))
                    .color(p.secondary()),
                )
                .child(el().grow(1.0))
                .child(
                    el().key("cancel-import")
                        .role("button")
                        .label(l("Annuler", "Cancel"))
                        .focusable(true)
                        .child(
                            text(l("Annuler", "Cancel"))
                                .font(style(11.0, 400.0))
                                .color(p.secondary()),
                        )
                        .on_press(|s: &mut State| s.cancel_chat_file_import()),
                ),
        );
    }
    if let Some(error) = s.attachment_error() {
        rows.push(
            row()
                .key("composer-import-error")
                .w_full()
                .px(18.0)
                .pt(12.0)
                .gap(8.0)
                .items_start()
                .child(glyph('\u{EA6C}', 11.0, orange(p)))
                .child(
                    text(error.clone())
                        .font(style(11.0, 400.0))
                        .color(orange(p))
                        .wrap()
                        .selectable(true)
                        .grow(1.0)
                        .shrink(),
                )
                .child(
                    el().key("dismiss-import-error")
                        .role("button")
                        .label(l("Fermer l’erreur d’import", "Dismiss import error"))
                        .focusable(true)
                        .child(glyph(icon::CLOSE, 11.0, orange(p)))
                        .on_press(|s: &mut State| s.dismiss_attachment_error()),
                ),
        );
    }
    rows
}

/// A sent message's attachments, above its bubble.
pub fn message_chips(s: &State, m: &crate::store::Message, p: &Palette) -> Vec<El> {
    crate::attach_state::message_attachments(m)
        .iter()
        .map(|a| chip(s, a, false, format!("message-attachment-{}", a.id), p))
        .collect()
}

/// The open chip's preview (`.popover`, 500 × 360).
pub fn preview_popover(s: &State, p: &Palette) -> Vec<El> {
    let Some(id) = s.attach.preview.clone() else {
        return Vec::new();
    };
    let found = s
        .pending_attachments()
        .iter()
        .find(|a| a.id == id)
        .map(|a| (a.clone(), format!("attachment-{id}")))
        .or_else(|| {
            s.conversation()
                .and_then(|c| {
                    c.messages
                        .iter()
                        .flat_map(crate::attach_state::message_attachments)
                        .find(|a| a.id == id)
                })
                .map(|a| (a, format!("message-attachment-{id}")))
        });
    let Some((a, anchor)) = found else {
        return Vec::new();
    };
    let mut body = col().gap(12.0).w_full().h_full().child(
        text(a.file_name.clone())
            .font(style(13.0, 600.0))
            .color(p.ink)
            .truncate_middle(),
    );
    if a.is_audio_transcript() {
        body = body.child(
            text(l("Transcription locale", "On-device transcript"))
                .font(style(11.0, 400.0))
                .color(p.secondary()),
        )
    }
    body = if a.image.is_some() {
        let data = a.image.as_ref().map(|i| i.data.clone()).unwrap_or_default();
        match picture(
            s,
            format!("attachment-preview-{}", a.id),
            move || Source::Bytes(data),
            1000,
        ) {
            Some(Some(px)) => body.child(
                el().w_full()
                    .grow(1.0)
                    .min_h(0.0)
                    .role("img")
                    .label(a.file_name.clone())
                    .pixels_fit(&px, SurfaceFit::Fit),
            ),
            _ => body.child(el().grow(1.0)),
        }
    } else {
        body.child(
            el().key("attachment-preview-text")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(Default::default())
                .child(
                    text(a.text.clone())
                        .font(
                            rune::tok::TextStyle::new(12.0, 400.0)
                                .family(rune::Family::Named("OpenMono")),
                        )
                        .color(p.ink)
                        .wrap()
                        .selectable(true)
                        .w_full(),
                ),
        )
    };
    vec![
        el().key("attachment-preview-scrim")
            .anchored_backdrop(&anchor)
            .w_full()
            .h_full()
            .on_press(|s: &mut State| s.attach.preview = None),
        col()
            .key("attachment-preview")
            .role("dialog")
            .label(a.file_name.clone())
            .anchored(&anchor, rune::Side::Top, rune::Align::Start, 8.0)
            .size(500.0, 360.0)
            .padding(18.0)
            .radius(12.0)
            .fill(p.canvas)
            .border(0.5, p.edge())
            .shadow(2.0, 6.0, Color::BLACK.alpha(0.08))
            .shadow(12.0, 30.0, Color::BLACK.alpha(0.16))
            .child(body),
    ]
}

/// `ComposerVoiceControl`: dictate or stop, the start's progress, the last error.
pub fn voice_control(s: &State, p: &Palette) -> El {
    let active = s.voice.recording || s.voice.starting;
    let label = if active {
        l("Arrêter la dictée", "Stop dictation")
    } else {
        l("Dicter", "Dictate")
    };
    let color = if s.voice.recording {
        srgb(1.0, 0.23, 0.19)
    } else {
        p.secondary()
    };
    let mut r = row().key("voice").gap(6.0).center_y().child(
        el().key("dictate")
            .role("button")
            .label(label)
            .help(s.dictation_help())
            .focusable(true)
            .size(28.0, 28.0)
            .radius(7.0)
            .center()
            .hover_fill(p.c(0.075))
            .disabled(s.generating())
            .child(glyph(
                if s.voice.recording {
                    '\u{F147D}'
                } else {
                    '\u{EC12}'
                },
                13.0,
                color,
            ))
            .on_press(|s: &mut State| s.toggle_dictation()),
    );
    if s.voice.starting {
        let (k, _) = crate::view::kit(p);
        r = r.child(
            rune_kit::Spinner::new()
                .size(10.0)
                .color(p.secondary())
                .build(&k),
        );
    }
    if let Some(e) = &s.voice.error {
        r = r.child(
            text(e.clone())
                .font(style(13.0, 400.0))
                .color(orange(p))
                .max_lines(2)
                .max_w(180.0)
                .wrap(),
        );
    }
    r
}

/// The composer's paste: pictures and image files become attachments (`ComposerPasteMonitor`);
/// anything else is the field's. Returns whether the paste was taken.
pub fn paste(s: &mut State, content: &rune::ClipboardContent, _: &mut Tx) -> bool {
    let has_image = content.image().is_some()
        || content.files().iter().any(|f| {
            let ext =
                crate::svg::path_extension(&crate::svg::last_path_component(&f.to_string_lossy()));
            !ext.is_empty() && crate::macos::conforms(&ext, "public.image")
        });
    if !has_image || (s.composer_busy()) {
        return false;
    }
    // The pasteboard as AppKit holds it (a JPEG stays a JPEG); the hook's PNG when it is gone.
    let pasted = crate::macos::pasteboard_image().or_else(|| {
        content
            .image()
            .map(|i| crate::attach_state::Pasted::Data(i.png().to_vec()))
    });
    let Some(pasted) = pasted else { return false };
    s.import_pasted(pasted);
    true
}
