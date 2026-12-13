//! A local overview of operations already owned by the workspace.
use crate::{
    EngineState, State,
    guidance::Goal,
    i18n::l,
    models,
    settings::button,
    view::{Palette, style},
};
use rune::{El, ScrollSpec, Tx, col, el, row, text};
use std::time::Duration;

#[derive(Default)]
pub struct Activity {
    pub open: bool,
    pub pressure: bool,
    next_sample: f64,
    copied: bool,
}

pub fn open(s: &mut State) {
    if s.recovery.is_some() {
        return;
    }
    crate::search::close(s);
    s.activity.open = true;
    s.activity.copied = false;
    s.activity.next_sample = 0.;
}

pub fn close(s: &mut State) {
    s.activity.open = false;
}

fn update_pressure(s: &mut State, pressure: bool) -> bool {
    if pressure == s.activity.pressure {
        return false;
    }
    s.activity.pressure = pressure;
    if pressure {
        if s.auto_tune_active() {
            s.cancel_tuning();
        }
    } else {
        s.schedule_auto_tune(None);
    }
    true
}

pub fn poll(s: &mut State, now: f64, tx: &mut Tx) -> bool {
    if s.accel.dry_run {
        return false;
    }
    if !s.activity.open && s.ready_info().is_none() {
        s.activity.next_sample = 0.;
        return std::mem::take(&mut s.activity.pressure);
    }
    let mut changed = false;
    if now >= s.activity.next_sample {
        let pressure = crate::profiles::under_pressure();
        changed = update_pressure(s, pressure);
        s.activity.next_sample = now + 10.;
    }
    tx.wake_after(Duration::from_secs_f64(
        (s.activity.next_sample - now).clamp(0.1, 10.),
    ));
    changed
}

/// Only fixed codes leave this view. The original error may contain paths or credentials.
pub(crate) fn diagnosis(error: &str) -> (&'static str, &'static str) {
    let lower = error.to_ascii_lowercase();
    let has = |terms: &[&str]| terms.iter().any(|t| lower.contains(t));
    if has(&["no space", "disk full", "enospc", "espace disque"]) {
        (
            "disk",
            l(
                "Disque plein. Vérifiez les téléchargements partiels dans Stockage.",
                "Disk full. Review partial downloads in Storage.",
            ),
        )
    } else if has(&[
        "out of memory",
        "allocat",
        "memory pressure",
        "mémoire",
        "insufficient memory",
        "working set",
    ]) {
        (
            "memory",
            l(
                "Mémoire insuffisante. Réduisez le contexte ou choisissez une variante plus légère.",
                "Low memory. Reduce context or choose a smaller variant.",
            ),
        )
    } else if has(&["checksum", "digest", "sha256", "truncated", "corrupt"]) {
        (
            "integrity",
            l(
                "Poids incomplets ou altérés. Vérifiez les fichiers de la révision avant de réessayer.",
                "Incomplete or damaged weights. Check the revision files before retrying.",
            ),
        )
    } else if has(&[
        "unsupported",
        "not supported",
        "incompatible",
        "unknown architecture",
        "non pris en charge",
    ]) {
        (
            "format",
            l(
                "Format non pris en charge. Vérifiez la famille et la quantification dans Modèles.",
                "Unsupported format. Check family and quantization in Models.",
            ),
        )
    } else if has(&["tokenizer", "chat_template"]) {
        (
            "tokenizer",
            l(
                "Vérifiez le tokenizer et le modèle de conversation de cette révision.",
                "Check the tokenizer and chat template for this revision.",
            ),
        )
    } else if has(&["missing", "not found", "no such file", "introuvable"]) {
        (
            "missing",
            l(
                "Fichiers manquants. Vérifiez le dossier ou reprenez le téléchargement.",
                "Missing files. Check the folder or resume the download.",
            ),
        )
    } else if has(&["timed out", "timeout", "délai"]) {
        (
            "timeout",
            l(
                "Délai dépassé. Fermez les tâches lourdes puis rechargez le modèle.",
                "Timed out. Close demanding tasks and reload the model.",
            ),
        )
    } else {
        (
            "unknown",
            l(
                "Chargement interrompu. Consultez le diagnostic et vérifiez le modèle sélectionné.",
                "Loading failed. Review diagnostics and check the selected model.",
            ),
        )
    }
}

// Construct the report from an allow-list. Even error strings can include user data.
fn report(s: &State) -> String {
    serde_json::json!({
        "version":env!("CARGO_PKG_VERSION"),"platform":std::env::consts::OS,
        "architecture":std::env::consts::ARCH,
        "ram_gib":models::physical_memory() >> 30, "memory_pressure":s.activity.pressure,
        "engine":match s.engine {EngineState::Idle=>"idle", EngineState::Loading(_)=>"loading",
                EngineState::Ready{..}=>"ready", EngineState::Failed(_)=>"failed"},
        "load_issue": if let EngineState::Failed(e)=&s.engine{Some(diagnosis(e).0)}else{None},
        "context_limit":s.context_limit(), "generation":s.active.is_some(),
        "mtp":s.accel.mtp_enabled,"dflash":s.accel.dflash_enabled,
        "tuning":s.tuning(),"download":s.lib.downloading.is_some(),
        "download_failed":s.lib.status == models::DownloadStatus::Failed,
        "save_incomplete":s.save_incomplete, "warning":s.warning.is_some()
    })
    .to_string()
}

fn entry(title: &str, detail: impl Into<String>, action: Option<El>, p: &Palette) -> El {
    row()
        .w_full()
        .center_y()
        .gap(12.)
        .py(9.)
        .child(
            col()
                .grow(1.)
                .shrink()
                .min_w(0.)
                .gap(4.)
                .child(text(title.to_owned()).font(style(13., 500.)).color(p.ink))
                .child(
                    text(detail.into())
                        .font(style(12., 400.))
                        .color(p.secondary())
                        .wrap(),
                ),
        )
        .children(action)
}

fn percent(v: Option<f64>) -> String {
    v.filter(|v| v.is_finite())
        .map(|v| format!("{:.0} %", 100. * v.clamp(0., 1.)))
        .unwrap_or_else(|| l("En cours", "In progress").into())
}

pub fn busy(s: &State) -> bool {
    s.active.is_some()
        || s.lib.downloading.is_some()
        || s.quant.converting
        || s.image.running
        || s.lab.compare.running
        || s.tuning()
        || matches!(s.engine, EngineState::Loading(_))
}

fn reduction(s: &State) -> Option<u64> {
    let (limit, _) = s.profile_plan(Goal::Battery)?;
    let blocked = s.generating()
        || s.server_holds_model()
        || s.accel.mtp_downloading
        || s.tuning()
        || s.lab.compare.running
        || s.image.running
        || s.quant.converting;
    let current = s
        .context_limit()
        .and_then(|n| i64::try_from(n).ok())
        .unwrap_or_else(|| s.saved_context_length());
    crate::guidance::can_reduce(blocked, current, limit).then_some(limit)
}

pub fn dialog(s: &State, p: &Palette) -> El {
    let stop = l("Arrêter", "Stop");
    let mut tasks = col().w_full();
    if let EngineState::Failed(e) = &s.engine {
        let (kind, detail) = diagnosis(e);
        let disk = kind == "disk";
        let action = if disk {
            l("Stockage", "Storage")
        } else {
            l("Modèles", "Models")
        };
        tasks = tasks.child(entry(
            l("Échec du chargement", "Load failed"),
            detail,
            Some(
                button("diagnose-open", action, None, p).on_press(move |s: &mut State| {
                    close(s);
                    s.open_models();
                    if disk {
                        s.open_storage(None)
                    }
                }),
            ),
            p,
        ));
    }
    if let Some(active) = &s.active {
        tasks = tasks.child(entry(
            if s.planning(active) { "Plan" } else { "Agent" },
            format!(
                "{} · {:.0} s",
                s.context_label(),
                (s.clock - active.started).max(0.)
            ),
            Some(button("activity-stop", stop, None, p).on_press(State::stop)),
            p,
        ));
    } else if matches!(s.engine, EngineState::Loading(_)) {
        tasks = tasks.child(entry(
            l("Modèle", "Model"),
            l("Chargement…", "Loading…"),
            None,
            p,
        ));
    }
    if s.lib.downloading.is_some() {
        tasks = tasks.child(entry(
            l("Téléchargement", "Download"),
            models::status_description(&s.lib),
            Some(button("activity-pause", "Pause", None, p).on_press(State::hub_pause)),
            p,
        ));
    }
    if s.lib.downloading.is_none() && !s.lib.install.working() {
        for job in &s.lib.pending {
            let id = job.id.clone();
            tasks = tasks.child(entry(
                l("Téléchargement en attente", "Pending download"),
                job.repo.clone(),
                Some(
                    button(
                        &format!("activity-resume-{id}"),
                        l("Reprendre", "Resume"),
                        None,
                        p,
                    )
                    .disabled(s.lib.discarding.is_some())
                    .on_press(move |s: &mut State| s.hub_resume(&id)),
                ),
                p,
            ));
        }
    }
    if s.quant.converting {
        tasks = tasks.child(entry(
            l("Conversion", "Conversion"),
            percent(s.quant.progress),
            Some(button("activity-convert", stop, None, p).on_press(State::quantize_cancel)),
            p,
        ));
    }
    if s.image.running {
        tasks = tasks.child(entry(
            "Image",
            s.image.status.clone(),
            Some(
                button("activity-image", stop, None, p)
                    .disabled(s.image.finalizing)
                    .on_press(State::image_cancel),
            ),
            p,
        ));
    }
    if s.lab.compare.running {
        let c = &s.lab.compare;
        tasks = tasks.child(entry(
            l("Comparaison", "Comparison"),
            format!("{} / {}", (c.current + 1).min(c.runs.len()), c.runs.len()),
            Some(
                button("activity-compare", stop, None, p)
                    .disabled(c.cancelled)
                    .on_press(State::compare_cancel),
            ),
            p,
        ));
    }
    if let Some(t) = &s.accel.tune {
        tasks = tasks.child(entry(
            if t.dflash { "DFlash" } else { "MTP" },
            percent(Some(t.progress)),
            Some(
                button("activity-tune", stop, None, p)
                    .disabled(t.cancel_requested)
                    .on_press(State::cancel_tuning),
            ),
            p,
        ));
    }
    if !busy(s) && s.lib.pending.is_empty() && !matches!(s.engine, EngineState::Failed(_)) {
        tasks = tasks.child(
            text(l("Aucune tâche en cours", "No active tasks"))
                .font(style(13., 400.))
                .color(p.secondary())
                .py(14.),
        );
    }
    let ram = models::physical_memory() >> 30;
    let mut detail = format!(
        "{ram} GiB · {}",
        if s.activity.pressure {
            l("Pression élevée", "High pressure")
        } else {
            l("Pression normale", "Normal pressure")
        }
    );
    let lower = reduction(s).map(|limit| {
        detail.push_str(&format!(
            "\n{} {limit} · MTP off\n{}",
            l(
                "Batterie · recharger avec un contexte de",
                "Battery · reload with context"
            ),
            l(
                "Économiseur activé · déchargement après 1 min",
                "Memory saver on · unload after 1 min"
            )
        ));
        button("activity-reduce", l("Alléger", "Reduce"), None, p).on_press(|s: &mut State| {
            if reduction(s).is_some() {
                s.apply_profile_goal(Goal::Battery)
            }
        })
    });
    let mut list = col()
        .key("activity-scroll")
        .w_full()
        .min_h(0.)
        .shrink()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(tasks)
        .child(el().w_full().h(1.).fill(p.edge()))
        .child(entry(l("Mémoire", "Memory"), detail, lower, p));
    if s.ready_info().is_some() && !s.tuning() {
        let dflash = s.accel.dflash_enabled;
        let caption = if dflash { "DFlash" } else { "MTP" };
        let can = if dflash {
            s.can_tune_dflash()
        } else {
            s.can_tune_mtp()
        };
        let rows = if dflash {
            &s.accel.dflash_rows
        } else {
            &s.accel.mtp_rows
        };
        let status = if let Some(depth) = crate::accel::winner(rows) {
            format!(
                "{} · {}",
                l("Meilleure mesure", "Best measurement"),
                crate::accel::mode_label(depth, dflash)
            )
        } else if can {
            l(
                "Mesurer et enregistrer le meilleur réglage",
                "Measure and save the best setting",
            )
            .into()
        } else {
            l(
                "Mesure indisponible pour cette configuration",
                "Measurement unavailable for this configuration",
            )
            .into()
        };
        list = list.child(entry(
            caption,
            status,
            can.then(|| {
                button("activity-calibrate", l("Calibrer", "Calibrate"), None, p).on_press(
                    |s: &mut State| {
                        if s.accel.dflash_enabled {
                            s.tune_dflash()
                        } else {
                            s.tune_mtp()
                        }
                    },
                )
            }),
            p,
        ));
    }
    let notifications = button(
        "activity-notify",
        if s.prefs.notify {
            l("Désactiver", "Turn off")
        } else {
            l("Activer", "Turn on")
        },
        None,
        p,
    )
    .on_press(|s: &mut State| s.set_completion_notifications(!s.prefs.notify));
    list = list
        .child(entry(
            "Notifications",
            s.notifications.status.as_deref().unwrap_or(l(
                "Fin de tâche en arrière-plan",
                "Tasks completed in the background",
            )),
            Some(notifications),
            p,
        ))
        .child(entry(
            "Diagnostic",
            l(
                "État technique sans messages, noms de modèles ni chemins. Aucun envoi.",
                "Technical status without messages, model names or paths. Nothing is sent.",
            ),
            Some(
                button(
                    "activity-copy",
                    if s.activity.copied {
                        l("Copié", "Copied")
                    } else {
                        l("Copier", "Copy")
                    },
                    None,
                    p,
                )
                .on_press(|s: &mut State, tx: &mut Tx| {
                    tx.copy(report(s));
                    s.activity.copied = true;
                }),
            ),
            p,
        ));
    let title = l("Activité", "Activity");
    let panel = col()
        .w_full()
        .max_w(510.)
        .max_h(476.)
        .padding(20.)
        .radius(15.)
        .fill(p.composer)
        .border(1., p.edge())
        .gap(9.)
        .child(
            row()
                .w_full()
                .center_y()
                .child(text(title).font(style(18., 500.)).color(p.ink))
                .child(el().grow(1.))
                .child(
                    text("⌘ ⇧ J")
                        .font(style(11., 400.))
                        .color(p.quiet())
                        .mr(14.),
                )
                .child(button("activity-close", l("Fermer", "Close"), None, p).on_press(close)),
        )
        .child(list);
    col()
        .key("activity")
        .role("dialog")
        .label(title)
        .modal(false, close)
        .transition(rune::Transition::offset(0., 6.).combined(rune::Transition::opacity()))
        .transition_motion(
            rune::Curve::tween(0.16, rune::Easing::EASE_OUT),
            rune::Curve::tween(0.10, rune::Easing::EASE_OUT),
        )
        .absolute(0., 0.)
        .w_full()
        .h_full()
        .center()
        .fill(rune::Color::BLACK.alpha(0.38))
        .child(el().absolute(0., 0.).w_full().h_full().on_press(close))
        .child(panel)
}

#[test]
fn beta12_diagnostic_has_no_untrusted_strings() {
    let mut s = State::default();
    s.draft = rune::TextEdit::new("private");
    s.warning = Some("private/token".into());
    s.engine = EngineState::Failed("/Users/private".into());
    let data = report(&s);
    assert!(!data.contains("private"));
    let json: serde_json::Value = serde_json::from_str(&data).unwrap();
    assert_eq!(json["engine"], "failed");
    assert_eq!(json["warning"], true);
}

#[test]
fn diagnostic_categories_do_not_export_error_details() {
    for (error, kind) in [
        ("Out of memory", "memory"),
        ("missing tokenizer", "tokenizer"),
        ("failed checksum", "integrity"),
        ("unsupported codec", "format"),
        ("no space left", "disk"),
        ("not found", "missing"),
        ("timeout", "timeout"),
        ("other", "unknown"),
    ] {
        let mut s = State::default();
        s.engine = EngineState::Failed(format!("{error} /private/example"));
        let data = report(&s);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&data).unwrap()["load_issue"],
            kind
        );
        assert!(!data.contains("/private"));
    }
}

#[test]
fn pressure_stops_only_background_calibration() {
    for automatic in [false, true] {
        let mut s = State::default();
        crate::scene_tune(&mut s);
        s.demo_tune(false, automatic);
        assert!(s.tuning());
        assert!(update_pressure(&mut s, true));
        assert_eq!(s.tuning(), !automatic);
        assert!(!update_pressure(&mut s, true));
        assert!(update_pressure(&mut s, false));
        assert!(s.ready_info().is_some());
    }
}
