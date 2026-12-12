//! The Lab (`LabWorkspaceView.swift`, `LabDetails.swift`, `LabImageUsageView.swift`): usage per
//! period, the recent generations with their benchmark card, this Mac, and image counts. The
//! ledger and samples live in the workspace file as the app writes them (`labUsage`,
//! `labSamples`); a finished turn records itself (`StudioModel`'s `complete` handler).

use std::collections::HashSet;

use rune::{El, ScrollSpec, col, el, row, text};
use serde_json::{Value, json};

use crate::benchmark::{self, Card};
use crate::i18n::{l, ls};
use crate::image_store::UsageSummary;
use crate::lab_usage::{self as usage, Ledger, Period, Sample};
use crate::models_view::{Look, button, card, empty_state, section_title};
use crate::store::grouped;
use crate::view::{Palette, glyph, row_button, style};
use crate::{Page, State};

mod icon {
    pub const USAGE: char = '\u{F0128}';
    pub const IMAGES: char = '\u{F0976}';
    pub const COMPARE: char = '\u{EB56}';
    pub const GENERATIONS: char = '\u{EA82}';
    pub const HARDWARE: char = '\u{F0379}';
    pub const BACK: char = '\u{EAB5}';
    pub const RIGHT: char = '\u{EAB6}';
    pub const DOWN: char = '\u{EAB4}';
    pub const CALENDAR: char = '\u{EAB0}';
    pub const EXPORT: char = '\u{EBAC}';
    pub const CARD: char = '\u{F0976}';
    pub const CPU: char = '\u{EC19}';
    pub const BOX: char = '\u{EB29}';
    pub const PULSE: char = '\u{EB2A}';
    pub const UP: char = '\u{F005C}';
    pub const DOWN_RIGHT: char = '\u{F0043}';
    pub const FLAT: char = '\u{F0054}';
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabPage {
    Usage,
    Images,
    Compare,
    Generations,
    Hardware,
}

impl LabPage {
    pub const ALL: [LabPage; 5] = [
        LabPage::Usage,
        LabPage::Images,
        LabPage::Compare,
        LabPage::Generations,
        LabPage::Hardware,
    ];
    pub fn raw(self) -> &'static str {
        match self {
            LabPage::Usage => "usage",
            LabPage::Images => "images",
            LabPage::Compare => "compare",
            LabPage::Generations => "generations",
            LabPage::Hardware => "hardware",
        }
    }
    fn title(self) -> &'static str {
        match self {
            LabPage::Usage => l("Utilisation", "Usage"),
            LabPage::Images => "Images",
            LabPage::Compare => l("Comparer", "Compare"),
            LabPage::Generations => l("Générations", "Generations"),
            LabPage::Hardware => l("Ce Mac", "This Mac"),
        }
    }
    fn heading(self) -> &'static str {
        match self {
            LabPage::Images => l("Images générées", "Generated images"),
            LabPage::Compare => l("Comparer les réponses", "Compare responses"),
            _ => self.title(),
        }
    }
    fn detail(self) -> &'static str {
        match self {
            LabPage::Usage => l(
                "Tokens, débit et modèles utilisés sur ce Mac.",
                "Tokens, speed and models used on this Mac.",
            ),
            LabPage::Images => "Qwen-Image-2.1",
            LabPage::Compare => l(
                "Un même prompt avec deux modèles ou deux cibles de réflexion.",
                "One shared prompt with two models or two thinking targets.",
            ),
            LabPage::Generations => l(
                "Le détail mesuré de chaque réponse récente.",
                "The measured detail of each recent reply.",
            ),
            LabPage::Hardware => l(
                "Le matériel, les logiciels et la mémoire en ce moment.",
                "Hardware, software and memory right now.",
            ),
        }
    }
    fn icon(self) -> char {
        match self {
            LabPage::Usage => icon::USAGE,
            LabPage::Images => icon::IMAGES,
            LabPage::Compare => icon::COMPARE,
            LabPage::Generations => icon::GENERATIONS,
            LabPage::Hardware => icon::HARDWARE,
        }
    }
}

fn period_title(p: Period) -> &'static str {
    match p {
        Period::Today => l("Aujourd’hui", "Today"),
        Period::SevenDays => l("7 jours", "7 days"),
        Period::ThirtyDays => l("30 jours", "30 days"),
        Period::AllTime => l("Depuis le début", "All time"),
    }
}

pub struct Lab {
    pub ledger: Ledger,
    /// The retained detailed samples, as the app encodes them (`LabSample`), oldest first.
    pub samples: Vec<Value>,
    pub page: LabPage,
    pub period: Period,
    pub model: Option<String>,
    pub limit: usize,
    pub expanded: HashSet<String>,
    pub hovered: Option<usize>,
    pub images: Option<Result<UsageSummary, String>>,
    pub card: Option<Card>,
    pub card_png: Option<Result<Vec<u8>, String>>,
    pub card_status: Option<String>,
    pub card_serial: u64,
    /// The card the headless renderer draws alone (`--scene benchmark-card`).
    pub card_only: Option<Card>,
    /// A fixed "today" for scenes and tests.
    pub today: Option<i64>,
    pub compare: crate::lab_compare::Compare,
}

impl Default for Lab {
    fn default() -> Self {
        Lab {
            ledger: Ledger::default(),
            samples: vec![],
            page: LabPage::Usage,
            period: Period::ThirtyDays,
            model: None,
            limit: 12,
            expanded: HashSet::new(),
            hovered: None,
            images: None,
            card: None,
            card_png: None,
            card_status: None,
            card_serial: 0,
            card_only: None,
            today: None,
            compare: Default::default(),
        }
    }
}

/// Foundation's `.iso8601` dates: `2026-12-10T09:30:00Z` or with a `±hh:mm` offset.
pub fn parse_iso8601(t: &str) -> Option<f64> {
    let b = t.as_bytes();
    if b.len() < 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
    {
        return None;
    }
    let n = |r: std::ops::Range<usize>| t.get(r)?.parse::<i64>().ok();
    let (y, m, d, hh, mm, ss) = (
        n(0..4)?,
        n(5..7)?,
        n(8..10)?,
        n(11..13)?,
        n(14..16)?,
        n(17..19)?,
    );
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) || hh > 23 || mm > 59 || ss > 60 {
        return None;
    }
    let offset = match &t[19..] {
        "Z" => 0,
        o if o.len() == 6 && (o.starts_with('+') || o.starts_with('-')) && &o[3..4] == ":" => {
            let v = o[1..3].parse::<i64>().ok()? * 3600 + o[4..6].parse::<i64>().ok()? * 60;
            if o.starts_with('-') { -v } else { v }
        }
        _ => return None,
    };
    // Howard Hinnant's days_from_civil.
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some((days * 86_400 + hh * 3600 + mm * 60 + ss - offset) as f64)
}

/// The ledger's view of a saved `LabSample`.
pub fn sample_of(v: &Value) -> Option<Sample> {
    Some(Sample {
        id: v.get("id")?.as_str()?.to_string(),
        day: v.get("localDay").and_then(Value::as_i64),
        epoch: parse_iso8601(v.get("date")?.as_str()?)?,
        model: v.get("model")?.as_str()?.to_string(),
        stats: usage::Stats::from_json(v.get("stats")?)?,
    })
}

fn decode_rate(s: &Sample) -> Option<f64> {
    usage::Decode::measurement(&s.stats).map(|d| d.average)
}

// Numbers in the app's language: grouped digits, a decimal comma in French.

pub(crate) fn decimal(v: f64, min: usize, max: usize) -> String {
    let english = benchmark::decimal(v, min, max);
    if !crate::i18n::french() {
        return english;
    }
    english.replace(',', "\u{202F}").replace('.', ",")
}

/// `formattedShare`: 0 to 1 fraction digits, with the tiny and almost-whole cases spelled out.
pub fn share(fraction: f64) -> String {
    let pct = |f: f64| {
        let n = decimal(f * 100.0, 0, 1);
        if crate::i18n::french() {
            format!("{n}\u{202F}%")
        } else {
            format!("{n}%")
        }
    };
    if fraction > 0.0 && fraction < 0.001 {
        return format!("< {}", pct(0.001));
    }
    if fraction > 0.999 && fraction < 1.0 {
        return format!("> {}", pct(0.999));
    }
    pct(fraction)
}

/// `change(current:previous:)`.
pub fn change(current: i64, previous: Option<i64>) -> Option<f64> {
    let p = previous.filter(|p| *p > 0)?;
    (current >= 0).then(|| (current as f64 - p as f64) / p as f64)
}

fn duration(seconds: f64) -> String {
    if seconds < 1.0 {
        if seconds < 0.001 {
            return "< 1 ms".into();
        }
        return format!("{} ms", decimal(seconds * 1000.0, 0, 0));
    }
    format!("{} s", decimal(seconds, 0, 2))
}

fn generations(n: i64) -> String {
    if n == 1 {
        l("1 génération", "1 generation").into()
    } else {
        ls(
            format!("{} générations", grouped(n)),
            format!("{} generations", grouped(n)),
        )
    }
}

fn bytes(v: Option<u64>) -> String {
    v.map(|b| crate::macos::format_memory(b.min(i64::MAX as u64) as i64))
        .unwrap_or_else(|| "—".into())
}

fn language() -> &'static str {
    if crate::i18n::french() { "fr" } else { "en" }
}

pub(crate) fn output_color(p: &Palette) -> rune::Color {
    rune::color::hex(if p.dark { "#9abca5" } else { "#426d57" }).unwrap()
}

impl State {
    /// `restoreLab(from:)`: the saved ledger (speeds backfilled once) and the valid samples.
    pub fn lab_restore(&mut self) {
        let saved: Vec<Value> = self
            .ws
            .extra
            .get("labSamples")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let parsed: Vec<(Value, Sample)> = saved
            .into_iter()
            .filter_map(|v| sample_of(&v).map(|s| (v, s)))
            .collect();
        let samples: Vec<Sample> = parsed.iter().map(|(_, s)| s.clone()).collect();
        self.lab.ledger = match self.ws.extra.get("labUsage").and_then(Ledger::from_json) {
            Some(mut ledger) => {
                ledger.backfill_decode(&samples);
                ledger
            }
            None => Ledger::from_samples(&samples),
        };
        let mut seen = HashSet::new();
        let kept: Vec<Value> = parsed
            .into_iter()
            .filter(|(_, s)| s.valid() && seen.insert(s.id.to_uppercase()))
            .map(|(mut v, s)| {
                if v.get("localDay").is_none_or(Value::is_null)
                    && let Some(d) = usage::local_day(s.epoch)
                {
                    v["localDay"] = json!(d)
                }
                v
            })
            .collect();
        self.lab.samples = kept[kept.len().saturating_sub(usage::MAX_SAMPLES)..].to_vec();
    }

    fn lab_save(&mut self) {
        self.ws
            .extra
            .insert("labUsage".into(), self.lab.ledger.to_json());
        self.ws
            .extra
            .insert("labSamples".into(), Value::Array(self.lab.samples.clone()));
        self.touch();
    }

    /// The `complete` handler: what the finished turn measured joins the ledger, and the
    /// sample stays in the history unless the context filled.
    pub fn lab_record(&mut self, message_id: &str, stats: &Value, context_full: bool) {
        let Some(name) = self.ws.model.clone() else {
            return;
        };
        let model = self.models.iter().find(|m| m.name == name).cloned();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0) as i64;
        let day = usage::local_day(now as f64);
        let hw = crate::macos::hardware();
        let (runtime, context) = match &self.engine {
            crate::EngineState::Ready {
                info,
                context_limit,
                ..
            } => (info.runtime.clone(), context_limit.unwrap_or(0) as i64),
            _ => ("unknown".to_string(), 0),
        };
        let mut v = json!({"id": message_id, "date": crate::store::iso8601(now), "model": name, "modelPath": model.as_ref().map(|m| m.path.clone()).unwrap_or_default(),
            "mode": "agent", "runtime": if runtime.is_empty() { "unknown".into() } else { runtime },
            "system": hw.system, "hardware": format!("{} · {} · {} B", hw.machine, hw.chip, hw.memory), "context": context,
            "temperature": self.ws.temperature, "topK": self.ws.top_k, "mtp": self.mtp_applicable(), "dflash": self.dflash_applicable(), "stats": stats});
        if let Some(d) = day {
            v["localDay"] = json!(d)
        }
        if let Some(b) = model.and_then(|m| m.bits) {
            v["bits"] = json!(b)
        }
        let Some(sample) = sample_of(&v) else { return };
        self.lab.ledger.record(&sample);
        if !context_full && sample.valid() {
            self.lab.samples.push(v);
            let extra = self.lab.samples.len().saturating_sub(usage::MAX_SAMPLES);
            self.lab.samples.drain(..extra);
        }
        self.lab_save();
    }

    pub fn lab_open(&mut self) {
        if self.generating() {
            return;
        }
        self.page = Page::Lab;
        if self.lab.page == LabPage::Images {
            self.lab_images_refresh()
        }
        if self.lab.page == LabPage::Compare {
            self.compare_sync_draft()
        }
    }

    pub fn lab_select(&mut self, page: LabPage) {
        self.lab.page = page;
        if page == LabPage::Images {
            self.lab_images_refresh()
        }
        if page == LabPage::Compare {
            self.compare_sync_draft()
        }
    }

    /// `leaveLab`: a running comparison stops first; the Lab closes once its process is gone.
    pub fn lab_close(&mut self) {
        if self.compare_leave() {
            return;
        }
        self.page = Page::Agent;
        self.lab.card = None;
        self.compare_restore_model();
    }

    fn lab_today(&self) -> Option<i64> {
        self.lab.today.or_else(|| {
            usage::local_day(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0),
            )
        })
    }

    pub fn lab_set_period(&mut self, period: Period) {
        self.lab.period = period;
        self.lab.model = None;
        self.lab.limit = 12;
        self.lab.hovered = None;
    }

    /// `LabImageUsageView`'s read: reconciles the gallery, then counts.
    pub fn lab_images_refresh(&mut self) {
        if self.accel.dry_run {
            return;
        }
        let Some(today) = self.lab_today() else {
            self.lab.images = Some(Err("date".into()));
            return;
        };
        let usage =
            crate::image_store::Usage::new(crate::image_store::History::default_directory());
        self.lab.images = Some(usage.summary(today, None));
    }

    /// The samples of the page's period, newest first.
    fn lab_recent(&self) -> Vec<(&Value, Sample)> {
        let range = if self.lab.period == Period::AllTime {
            Some((i64::MIN, i64::MAX))
        } else {
            self.lab_today().map(|t| self.lab.period.days_ending(t))
        };
        let mut out: Vec<(&Value, Sample)> = self
            .lab
            .samples
            .iter()
            .filter_map(|v| sample_of(v).map(|s| (v, s)))
            .filter(|(_, s)| {
                s.valid()
                    && s.day
                        .or_else(|| usage::local_day(s.epoch))
                        .is_some_and(|d| range.is_some_and(|(a, b)| (a..=b).contains(&d)))
            })
            .collect();
        out.sort_by(|a, b| b.1.epoch.total_cmp(&a.1.epoch));
        out
    }

    pub fn lab_export(&mut self) {
        let Some(path) = crate::macos::save_panel("Trellis-Lab.json", None, "public.json") else {
            return;
        };
        let text = crate::tool_call::foundation_pretty(&Value::Array(self.lab.samples.clone()));
        if let Err(e) = std::fs::write(&path, text) {
            self.warning = Some(e.to_string())
        }
    }

    pub fn lab_show_card(&mut self, index: usize) {
        let Some(v) = self.lab.samples.get(index) else {
            return;
        };
        let hw = crate::macos::hardware();
        let card = benchmark::generation(v, (hw.chip != "—").then_some(hw.chip), Some(hw.memory));
        self.lab_open_card(card);
    }

    pub fn lab_open_card(&mut self, card: Card) {
        self.lab.card_serial += 1;
        self.lab.card_png = None;
        self.lab.card_status = None;
        let json = card.to_json().to_string();
        self.lab.card = Some(card);
        if self.accel.dry_run {
            return;
        }
        let (inbox, serial) = (self.inbox.clone(), self.lab.card_serial);
        std::thread::spawn(move || {
            let result = render_card(&json);
            if let Some(i) = inbox {
                i.push(crate::engine::Event::InstallDone {
                    op: format!("lab:card:{serial}"),
                    result,
                })
            }
        });
    }

    pub fn lab_card_done(&mut self, op: &str, result: Result<Vec<u8>, String>) {
        if op != format!("lab:card:{}", self.lab.card_serial) || self.lab.card.is_none() {
            return;
        }
        self.lab.card_png = Some(result);
    }

    pub fn lab_card_close(&mut self) {
        self.lab.card = None;
        self.lab.card_png = None;
        self.lab.card_status = None;
    }

    pub fn lab_card_copy(&mut self) {
        let Some(Ok(png)) = &self.lab.card_png else {
            return;
        };
        let ok = crate::macos::copy_png(png);
        self.lab.card_status = Some(
            if ok {
                l("Image copiée.", "Image copied.")
            } else {
                l("Copie impossible.", "Could not copy.")
            }
            .into(),
        );
    }

    pub fn lab_card_save(&mut self) {
        let (Some(card), Some(Ok(png))) = (&self.lab.card, &self.lab.card_png) else {
            return;
        };
        let Some(path) = crate::macos::save_png_panel(&card.file_name(), None) else {
            return;
        };
        self.lab.card_status = Some(
            match crate::image_store::write_atomic(std::path::Path::new(&path), png) {
                Ok(()) => l("Image enregistrée.", "Image saved.").into(),
                Err(e) => e,
            },
        );
    }
}

/// The card drawn by this executable without a window: `--snap` at 2×, as the app's
/// `ImageRenderer` (2400 × 1350 pixels).
pub(crate) fn render_card(json: &str) -> Result<Vec<u8>, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let dir = std::env::temp_dir().join(format!(
        "mlxl3-card-{}-{}",
        std::process::id(),
        crate::macos::uuid()
    ));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let png = dir.join("card.png");
    let out = std::process::Command::new(exe)
        .args([
            "--snap",
            &png.display().to_string(),
            "--scene",
            "benchmark-card",
            "--size",
            "1200x675",
            "--scale",
            "2",
            "--at",
            "1.5",
        ])
        .env("MLXL3_BENCHMARK_CARD", json)
        .env("MLXL3_RUNE_NO_AUTOLOAD", "1")
        .env_remove("MLXL3_PREFERENCES_DOMAIN")
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| e.to_string())?;
    let result = if out.status.success() {
        std::fs::read(&png).map_err(|e| e.to_string())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let _ = std::fs::remove_dir_all(&dir);
    result
}

// MARK: the window

pub fn window(s: &State, p: &Palette) -> El {
    let mut nav = col().key("lab-nav").w_full().px(8.0).gap(1.0);
    for page in LabPage::ALL {
        let on = s.lab.page == page;
        nav = nav.child(
            row_button(format!("lab-{}", page.raw()), p, on, 7.0)
                .w_full()
                .label(page.title().to_string())
                .checked(on)
                .h(28.0)
                .pl(9.0)
                .pr(10.0)
                .gap(9.0)
                .on_press(move |s: &mut State| s.lab_select(page))
                .child(el().w(18.0).center().child(glyph(
                    page.icon(),
                    12.5,
                    if on { p.ink } else { p.quiet() },
                )))
                .child(
                    text(page.title())
                        .font(style(13.0, if on { 500.0 } else { 400.0 }))
                        .color(if on { p.ink } else { p.secondary() }),
                ),
        );
    }
    let back = row_button("lab-back".into(), p, false, 7.0)
        .w_full()
        .label(l("Retour", "Back"))
        .h(30.0)
        .pl(9.0)
        .pr(10.0)
        .gap(9.0)
        .on_press(|s: &mut State| s.lab_close())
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
    let sidebar = col()
        .key("lab-sidebar")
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
                    text("Lab")
                        .font(style(15.0, 600.0).tracking(-0.2))
                        .color(p.ink),
                ),
        )
        .child(col().grow(1.0).min_h(0.0).child(nav))
        .child(row().w_full().px(8.0).pt(4.0).pb(10.0).child(back));
    let mut root = row()
        .key("lab-window")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .child(sidebar)
        .child(el().w(0.5).h_full().fill(p.c(0.085 * 0.7)))
        .child(column(s, p));
    if let Some(sheet) = benchmark::sheet(s, p) {
        root = root.child(sheet)
    }
    if let Some(sheet) = crate::html_page::sites_sheet(s, p) {
        root = root.child(sheet)
    }
    root
}

fn segmented(s: &State, p: &Palette) -> El {
    let mut r = row()
        .key("lab-period")
        .role("radiogroup")
        .label(l("Période", "Period"))
        .gap(2.0)
        .padding(2.0)
        .radius(8.0)
        .fill(p.c(0.06));
    for period in Period::ALL {
        let on = s.lab.period == period;
        let b = row()
            .key(format!("lab-period-{period:?}"))
            .role("radio")
            .focusable(true)
            .label(period_title(period).to_string())
            .checked(on)
            .h(24.0)
            .px(10.0)
            .center_y()
            .radius(6.0)
            .child(
                text(period_title(period))
                    .font(style(12.0, if on { 500.0 } else { 400.0 }))
                    .color(if on { p.ink } else { p.secondary() }),
            );
        r = r.child(if on {
            b.fill(p.c(0.10))
        } else {
            b.hover_fill(p.c(0.05))
                .on_press(move |s: &mut State| s.lab_set_period(period))
        });
    }
    r
}

fn column(s: &State, p: &Palette) -> El {
    let page = s.lab.page;
    let mut trailing = vec![];
    if matches!(page, LabPage::Usage | LabPage::Generations) {
        trailing.push(segmented(s, p))
    }
    let mut body = col()
        .w_full()
        .gap(24.0)
        .child(crate::image_view::page_header(
            page.heading(),
            page.detail(),
            trailing,
            p,
        ));
    body = body.child(match page {
        LabPage::Usage => usage_page(s, p),
        LabPage::Images => images_page(s, p),
        LabPage::Compare => crate::lab_compare::page(s, p),
        LabPage::Generations => generations_page(s, p),
        LabPage::Hardware => hardware_page(s, p),
    });
    let width = if page == LabPage::Compare {
        940.0
    } else {
        820.0
    };
    col()
        .key(format!("lab-column-{}", page.raw()))
        .grow(1.0)
        .h_full()
        .min_w(0.0)
        .items_center()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(body.max_w(width + 72.0).px(36.0).pt(40.0).pb(36.0))
}

// MARK: usage

fn usage_page(s: &State, p: &Palette) -> El {
    let today = s.lab_today();
    let summary = s.lab.ledger.summary(s.lab.period, today);
    let days = today
        .map(|t| s.lab.ledger.daily(s.lab.period, t, 90))
        .unwrap_or_default();
    let samples: Vec<Sample> = s.lab.samples.iter().filter_map(sample_of).collect();
    let (median, measured, retained) = usage::median_first_text(&samples, s.lab.period, today);
    let mut v = col().w_full().gap(16.0);
    if !summary.models.is_empty() {
        v = v.child(overview(s, &summary, p));
        if s.lab.period != Period::AllTime && s.lab.period != Period::Today && days.len() > 1
            || s.lab.period == Period::AllTime && days.len() > 1
        {
            v = v.child(
                row()
                    .w_full()
                    .gap(12.0)
                    .items_stretch()
                    .child(chart(s, &days, p).grow(1.0).min_w(0.0))
                    .child(activity(&summary, median, measured, retained, true, p).w(236.0)),
            );
        } else {
            v = v.child(activity(&summary, median, measured, retained, false, p));
        }
        v = v.child(
            col()
                .w_full()
                .gap(9.0)
                .pt(6.0)
                .child(section_title(l("Par modèle", "By model"), None, p))
                .child(model_table(&summary.models, p)),
        );
    } else if s.lab.period != Period::AllTime && s.lab.ledger.has_activity() {
        v = v
            .child(overview(s, &summary, p))
            .child(card(p, 0.0).child(empty_state(
                icon::CALENDAR,
                l(
                    "Aucune génération enregistrée sur cette période",
                    "No generations recorded in this period",
                ),
                Some(l(
                    "Des mesures plus anciennes existent.",
                    "Older measurements exist.",
                )),
                vec![
                    button(
                        "lab-all-time",
                        l("Afficher tout l’historique", "Show all time"),
                        None,
                        Look::Secondary,
                        28.0,
                        false,
                        p,
                    )
                    .on_press(|s: &mut State| s.lab_set_period(Period::AllTime)),
                ],
                p,
            )));
    } else {
        v = v.child(card(p, 0.0).child(empty_state(icon::USAGE, l("Aucune génération enregistrée", "No generations recorded"),
            Some(l("Les statistiques apparaîtront après une première réponse dans Chat ou Agent sur ce Mac.", "Your stats will appear after your first reply in Chat or Agent on this Mac.")),
            vec![button("lab-open-chat", l("Ouvrir une conversation", "Open a conversation"), None, Look::Primary, 28.0, false, p).on_press(|s: &mut State| s.lab_close())], p)));
    }
    v
}

fn overview(s: &State, summary: &usage::Summary, p: &Palette) -> El {
    let t = &summary.totals;
    let mut label = row().gap(8.0).center_y().child(
        text(l("Tokens utilisés", "Tokens used"))
            .font(style(12.0, 500.0))
            .color(p.secondary()),
    );
    if let Some(c) = change(t.total(), summary.previous) {
        label = label.child(trend(c, p))
    }
    let days = if summary.active_days == 1 {
        l("1 jour actif", "1 active day").to_string()
    } else {
        ls(
            format!("{} jours actifs", grouped(summary.active_days)),
            format!("{} active days", grouped(summary.active_days)),
        )
    };
    let mut left = col()
        .grow(1.0)
        .gap(5.0)
        .child(label)
        .child(
            text(grouped(t.total()))
                .key("lab-usage-total")
                .font(style(42.0, 600.0).tracking(-0.8))
                .color(p.ink)
                .max_lines(1),
        )
        .child(
            text(format!("{} · {}", generations(t.generations), days))
                .font(style(13.0, 400.0))
                .color(p.secondary()),
        );
    if let Some(prior) = summary.previous {
        let n = grouped(prior);
        let line = match s.lab.period {
            Period::Today => Some(ls(
                format!("{n} tokens hier"),
                format!("{n} tokens yesterday"),
            )),
            Period::SevenDays => Some(ls(
                format!("{n} tokens sur les 7 jours précédents"),
                format!("{n} tokens in the previous 7 days"),
            )),
            Period::ThirtyDays => Some(ls(
                format!("{n} tokens sur les 30 jours précédents"),
                format!("{n} tokens in the previous 30 days"),
            )),
            Period::AllTime => None,
        };
        if let Some(line) = line {
            left = left.child(text(line).font(style(12.0, 400.0)).color(p.quiet()))
        }
    }
    let out = output_color(p);
    let count = |title: &str, n: i64, output: bool| {
        col()
            .gap(4.0)
            .child(
                row()
                    .gap(5.0)
                    .center_y()
                    .child(el().size(7.0, 7.0).radius(3.5).fill(if output {
                        out
                    } else {
                        p.secondary()
                    }))
                    .child(
                        text(title.to_string())
                            .font(style(12.0, 400.0))
                            .color(p.secondary()),
                    ),
            )
            .child(
                text(grouped(n))
                    .font(style(18.0, 500.0))
                    .color(if output { out } else { p.ink })
                    .max_lines(1),
            )
    };
    let total = t.input as f64 + t.output as f64;
    let output_share = if total > 0.0 {
        t.output as f64 / total
    } else {
        0.0
    };
    let bar = row()
        .w_full()
        .h(6.0)
        .radius(3.0)
        .fill(if total > 0.0 {
            p.secondary()
        } else {
            p.c(0.085)
        })
        .justify_end()
        .child(el().w_frac(output_share as f32).h_full().fill(out));
    let mut right = col()
        .w(304.0)
        .gap(11.0)
        .child(
            row()
                .w_full()
                .child(count(l("Entrée", "Input"), t.input, false))
                .child(el().grow(1.0))
                .child(count(l("Sortie", "Output"), t.output, true)),
        )
        .child(bar);
    if let Some(cached) = t.cached
        && t.input > 0
    {
        let f = share(cached as f64 / t.input as f64);
        right = right.child(
            text(ls(
                format!("{} en cache · {f} de l’entrée", grouped(cached)),
                format!("{} cached · {f} of input", grouped(cached)),
            ))
            .font(style(12.0, 400.0))
            .color(p.secondary()),
        );
    }
    card(p, 18.0)
        .radius(13.0)
        .child(row().w_full().gap(34.0).center_y().child(left).child(right))
}

fn trend(change: f64, p: &Palette) -> El {
    let value = share(change.abs().min(99.99));
    let (up, flat) = (change > 0.0, change == 0.0);
    let shown = if flat {
        value
    } else {
        format!("{}{value}", if up { "+" } else { "−" })
    };
    row()
        .key("lab-trend")
        .gap(4.0)
        .center_y()
        .px(7.0)
        .h(19.0)
        .radius(9.5)
        .fill(p.c(0.06))
        .label(format!("{}{shown}", l("Évolution ", "Change ")))
        .help(l(
            "Par rapport à la période précédente",
            "Compared with the previous period",
        ))
        .child(glyph(
            if flat {
                icon::FLAT
            } else if up {
                icon::UP
            } else {
                icon::DOWN_RIGHT
            },
            10.0,
            p.secondary(),
        ))
        .child(text(shown).font(style(11.5, 500.0)).color(p.secondary()))
}

fn activity(
    summary: &usage::Summary,
    median: Option<f64>,
    measured: usize,
    retained: usize,
    stacked: bool,
    p: &Palette,
) -> El {
    let t = &summary.totals;
    let average = decimal(t.output as f64 / t.generations as f64, 0, 1);
    let note = if measured == 1 {
        l("Médiane · 1 mesure", "Median · 1 measurement").to_string()
    } else {
        ls(
            format!("Médiane · {} mesures", grouped(measured as i64)),
            format!("Median · {} measurements", grouped(measured as i64)),
        )
    };
    let help = ls(
        format!(
            "Délai médian du moteur avant le premier texte. {} mesures parmi {} générations détaillées conservées sur cette période.",
            grouped(measured as i64),
            grouped(retained as i64)
        ),
        format!(
            "Median time from the engine receiving a request to first text. {} measurements across {} retained generation details for this period.",
            grouped(measured as i64),
            grouped(retained as i64)
        ),
    );
    let busiest = summary.busiest.map(|(d, n)| {
        (
            crate::macos::civil_day_label(d, language()),
            format!("{} tokens", grouped(n)),
        )
    });
    let figures: Vec<(String, String, String, rune::Color, Option<String>)> = vec![
        (
            l("Réponse moyenne", "Avg. response").into(),
            format!("{average} tokens"),
            l("par génération", "per generation").into(),
            output_color(p),
            None,
        ),
        (
            l("Premier texte", "First text").into(),
            median.map(duration).unwrap_or_else(|| "—".into()),
            if measured > 0 {
                note
            } else {
                l("Délai non mesuré", "Time not measured").into()
            },
            p.ink,
            Some(help),
        ),
        (
            l("Jour le plus actif", "Busiest day").into(),
            busiest
                .as_ref()
                .map(|b| b.0.clone())
                .unwrap_or_else(|| "—".into()),
            busiest.map(|b| b.1).unwrap_or_default(),
            p.ink,
            None,
        ),
    ];
    if stacked {
        let mut c = card(p, 0.0);
        for (i, (name, number, note, color, help)) in figures.into_iter().enumerate() {
            if i > 0 {
                c = c.child(el().w_full().h(0.5).fill(p.c(0.085 * 0.7)))
            }
            let mut cell = col()
                .w_full()
                .grow(1.0)
                .gap(2.0)
                .px(14.0)
                .py(9.0)
                .child(text(name).font(style(11.5, 500.0)).color(p.secondary()))
                .child(
                    text(number)
                        .font(style(15.0, 600.0))
                        .color(color)
                        .max_lines(1),
                )
                .child(
                    text(note)
                        .font(style(11.5, 400.0))
                        .color(p.quiet())
                        .max_lines(1),
                );
            if let Some(h) = help {
                cell = cell.help(h)
            }
            c = c.child(cell);
        }
        c
    } else {
        let mut r = row().w_full().gap(12.0).equal_columns(3);
        for (name, number, note, color, help) in figures {
            let mut cell = card(p, 15.0)
                .gap(5.0)
                .child(text(name).font(style(12.0, 500.0)).color(p.secondary()))
                .child(
                    text(number)
                        .font(style(20.0, 600.0))
                        .color(color)
                        .max_lines(1),
                )
                .child(
                    text(note)
                        .font(style(12.0, 400.0))
                        .color(p.quiet())
                        .max_lines(1),
                );
            if let Some(h) = help {
                cell = cell.help(h)
            }
            r = r.child(cell);
        }
        r
    }
}

/// `LabDailyChart`: input and output stacked per civil day; pointing at a day reads it.
fn chart(s: &State, days: &[usage::Day], p: &Palette) -> El {
    let peak = days.iter().map(|d| d.tokens).max().unwrap_or(1).max(1);
    let out = output_color(p);
    let shown = s.lab.hovered.and_then(|i| days.get(i));
    let lang = language();
    let header_value = match shown {
        Some(d) => text(format!(
            "{} · {}",
            crate::macos::civil_day_label(d.day, lang),
            ls(
                format!(
                    "{} en entrée · {} en sortie",
                    grouped(d.input),
                    grouped(d.output)
                ),
                format!("{} input · {} output", grouped(d.input), grouped(d.output))
            )
        ))
        .font(style(12.0, 400.0))
        .color(p.ink)
        .max_lines(1),
        None => text(ls(
            format!("Pic : {} tokens", grouped(peak)),
            format!("Peak: {} tokens", grouped(peak)),
        ))
        .font(style(12.0, 400.0))
        .color(p.quiet()),
    };
    let gap = if days.len() > 45 {
        1.0
    } else if days.len() > 14 {
        2.0
    } else {
        5.0
    };
    let height = 86.0;
    let mut bars = row()
        .key("lab-chart")
        .role("img")
        .label(l("Activité quotidienne", "Daily activity"))
        .help(ls(
            format!("{} jours, pic de {} tokens", days.len(), grouped(peak)),
            format!("{} days, peak of {} tokens", days.len(), grouped(peak)),
        ))
        .w_full()
        .grow(1.0)
        .min_h(height)
        .gap(gap)
        .items_stretch();
    for (i, d) in days.iter().enumerate() {
        let total = (d.tokens as f64 / peak as f64) as f32;
        let output = if d.tokens > 0 {
            total * (d.output as f64 / d.tokens as f64) as f32
        } else {
            0.0
        };
        let dim = s.lab.hovered.is_some_and(|h| h != i);
        let mut bar = col()
            .key(format!("lab-day-{i}"))
            .grow(1.0)
            .min_w(1.0)
            .justify_end()
            .opacity(if dim { 0.45 } else { 1.0 })
            .on_hover_change(move |s: &mut State, inside, _| {
                if inside {
                    s.lab.hovered = Some(i)
                } else if s.lab.hovered == Some(i) {
                    s.lab.hovered = None
                }
            });
        if d.tokens > 0 {
            // An active day never rounds down to nothing.
            bar = bar
                .child(
                    el().w_full()
                        .h_frac(output.max(0.0))
                        .fill(out)
                        .radius(if d.output > 0 { 2.0 } else { 0.0 }),
                )
                .child(
                    el().w_full()
                        .h_frac((total - output).max(0.0))
                        .min_h(if d.output == 0 { 2.0 } else { 0.0 })
                        .fill(p.secondary()),
                );
        } else {
            bar = bar.child(el().w_full().h(1.0).fill(p.c(0.09)));
        }
        bars = bars.child(bar);
    }
    let legend = |t: &str, c: rune::Color| {
        row()
            .gap(5.0)
            .center_y()
            .child(el().size(8.0, 8.0).radius(1.5).fill(c))
            .child(
                text(t.to_string())
                    .font(style(11.0, 400.0))
                    .color(p.quiet()),
            )
    };
    card(p, 16.0)
        .gap(12.0)
        .h_full()
        .child(
            row()
                .w_full()
                .gap(12.0)
                .center_y()
                .child(
                    text(l("Activité quotidienne", "Daily activity"))
                        .font(style(12.0, 500.0))
                        .color(p.secondary()),
                )
                .child(el().grow(1.0))
                .child(header_value),
        )
        .child(bars)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text(
                        days.first()
                            .map(|d| crate::macos::civil_day_label(d.day, lang))
                            .unwrap_or_default(),
                    )
                    .font(style(11.0, 400.0))
                    .color(p.quiet()),
                )
                .child(el().grow(1.0))
                .child(
                    row()
                        .gap(12.0)
                        .child(legend(l("Entrée", "Input"), p.secondary()))
                        .child(legend(l("Sortie", "Output"), out)),
                )
                .child(el().grow(1.0))
                .child(
                    text(
                        days.last()
                            .map(|d| crate::macos::civil_day_label(d.day, lang))
                            .unwrap_or_default(),
                    )
                    .font(style(11.0, 400.0))
                    .color(p.quiet()),
                ),
        )
}

fn speed(rate: Option<f64>) -> String {
    rate.map(|r| decimal(r, 1, 1)).unwrap_or_else(|| "—".into())
}

fn model_table(models: &[(String, usage::Totals)], p: &Palette) -> El {
    let column = 104.0;
    let total: f64 = models
        .iter()
        .map(|(_, t)| t.input as f64 + t.output as f64)
        .sum();
    let help = l(
        "Débit de décodage en tokens par seconde. Chaque génération mesurée compte une fois dans la moyenne.",
        "Decode speed in tokens per second. Each measured generation counts once toward the average.",
    );
    let head = |t: &str, w: Option<f32>| {
        let x = text(t.to_string())
            .font(style(11.5, 500.0))
            .color(p.quiet());
        match w {
            Some(w) => row().w(w).justify_end().child(x),
            None => el().grow(1.0).child(x),
        }
    };
    let mut c = card(p, 0.0).key("lab-models").child(
        row()
            .w_full()
            .gap(10.0)
            .px(16.0)
            .py(10.0)
            .help(help)
            .child(head(l("Modèle", "Model"), None))
            .child(head("Tokens", Some(column)))
            .child(head(l("Moy. tok/s", "Avg. tok/s"), Some(column)))
            .child(head(l("Max. tok/s", "Max. tok/s"), Some(column))),
    );
    for (i, (name, t)) in models.iter().enumerate() {
        let fraction = if total > 0.0 {
            (t.input as f64 + t.output as f64) / total
        } else {
            0.0
        };
        let sh = share(fraction);
        let cell = |v: String, w: f32, quiet: bool, weight: f32| {
            row().w(w).justify_end().child(
                text(v)
                    .font(style(13.5, weight))
                    .color(if quiet { p.secondary() } else { p.ink })
                    .max_lines(1),
            )
        };
        let detail = format!(
            "{} · {}",
            generations(t.generations),
            ls(
                format!(
                    "{} en entrée · {} en sortie",
                    grouped(t.input),
                    grouped(t.output)
                ),
                format!("{} input · {} output", grouped(t.input), grouped(t.output))
            )
        );
        let decoded = t.decode.map_or(0, |d| d.count);
        c = c.child(el().w_full().h(0.5).fill(p.c(0.085 * 0.7))).child(
            col()
                .key(format!("lab-model-{i}"))
                .w_full()
                .gap(7.0)
                .px(16.0)
                .py(12.0)
                .label(name.clone())
                .help(format!(
                    "{name} · {}",
                    ls(
                        format!("Débit mesuré sur {}.", generations(decoded)),
                        format!("Speed measured over {}.", generations(decoded))
                    )
                ))
                .child(
                    row()
                        .w_full()
                        .gap(10.0)
                        .center_y()
                        .child(
                            el().grow(1.0).min_w(0.0).child(
                                text(name.clone())
                                    .font(style(13.5, 500.0))
                                    .color(p.ink)
                                    .max_lines(1)
                                    .truncate(),
                            ),
                        )
                        .child(cell(grouped(t.total()), column, false, 600.0))
                        .child(cell(
                            speed(t.decode.map(|d| d.average)),
                            column,
                            t.decode.is_none(),
                            400.0,
                        ))
                        .child(cell(
                            speed(t.decode.map(|d| d.maximum)),
                            column,
                            t.decode.is_none(),
                            400.0,
                        )),
                )
                .child(
                    row()
                        .w_full()
                        .gap(10.0)
                        .center_y()
                        .child(
                            el().grow(1.0).min_w(0.0).child(
                                text(detail)
                                    .font(style(12.0, 400.0))
                                    .color(p.secondary())
                                    .max_lines(1),
                            ),
                        )
                        .child(
                            el().w(column)
                                .items_end()
                                .help(l(
                                    "Part des tokens sur la période",
                                    "Share of tokens in this period",
                                ))
                                .child(text(sh).font(style(12.0, 400.0)).color(p.secondary())),
                        )
                        .child(
                            row()
                                .w(2.0 * column + 10.0)
                                .h(4.0)
                                .radius(2.0)
                                .fill(p.c(0.07))
                                .child(
                                    el().w_frac(fraction as f32)
                                        .min_w(if fraction > 0.0 { 3.0 } else { 0.0 })
                                        .h_full()
                                        .radius(2.0)
                                        .fill(p.secondary()),
                                ),
                        ),
                ),
        );
    }
    c
}

// MARK: generations

fn generations_page(s: &State, p: &Palette) -> El {
    let recent = s.lab_recent();
    let mut models: Vec<String> = recent
        .iter()
        .map(|(_, s)| s.model.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    models.sort();
    let chosen = s.lab.model.clone().filter(|m| models.contains(m));
    let shown: Vec<&(&Value, Sample)> = recent
        .iter()
        .filter(|(_, x)| chosen.as_ref().is_none_or(|m| &x.model == m))
        .collect();
    let mut bar = row().w_full().gap(12.0).center_y();
    if !models.is_empty() {
        let label = chosen
            .clone()
            .unwrap_or_else(|| l("Tous les modèles", "All models").into());
        let list = models.clone();
        bar = bar
            .child(
                row()
                    .key("lab-history-model")
                    .role("button")
                    .label(l("Modèle", "Model"))
                    .h(28.0)
                    .px(10.0)
                    .gap(6.0)
                    .center_y()
                    .radius(7.0)
                    .fill(p.c(0.06))
                    .border(0.5, p.c(0.06))
                    .child(text(label).font(style(12.5, 500.0)).color(p.ink))
                    .child(glyph(icon::DOWN, 10.0, p.quiet()))
                    .on_press(move |_: &mut State, tx: &mut rune::Tx| {
                        let mut menu = rune::PopupMenu::new().item(rune::PopupItem::new(
                            "",
                            l("Tous les modèles", "All models"),
                        ));
                        for m in &list {
                            menu = menu.item(rune::PopupItem::new(m.clone(), m.clone()))
                        }
                        tx.popup_menu(
                            menu,
                            "lab-history-model",
                            |s: &mut State, picked: Option<&str>, _: &mut rune::Tx| {
                                if let Some(m) = picked {
                                    s.lab.model = (!m.is_empty()).then(|| m.to_string());
                                    s.lab.limit = 12
                                }
                            },
                        );
                    }),
            )
            .child(
                text(generations(shown.len() as i64))
                    .font(style(12.0, 400.0))
                    .color(p.quiet()),
            );
    }
    bar = bar.child(el().grow(1.0)).child(button("lab-history-export", l("Exporter…", "Export…"), Some(icon::EXPORT), Look::Secondary, 28.0, s.lab.samples.is_empty(), p)
        .help(l("Exporter en JSON toutes les générations détaillées conservées, toutes périodes et tous modèles confondus.", "Export all retained generation details as JSON, across every model and period."))
        .on_press(|s: &mut State| s.lab_export()));
    let mut v = col().w_full().gap(14.0).child(bar);
    if shown.is_empty() {
        return v.child(card(p, 0.0).key("lab-history-empty").child(empty_state(
            icon::GENERATIONS,
            l("Aucun détail de génération", "No generation details"),
            Some(l(
                "Aucun détail de génération disponible pour cette période.",
                "No generation details available for this period.",
            )),
            vec![],
            p,
        )));
    }
    let mut list = card(p, 0.0);
    for (i, (v, sample)) in shown.iter().take(s.lab.limit).enumerate() {
        if i > 0 {
            list = list.child(el().w_full().h(0.5).fill(p.c(0.085 * 0.7)))
        }
        list = list.child(generation_row(s, v, sample, p));
    }
    v = v.child(list);
    if shown.len() > s.lab.limit {
        v = v.child(
            row().w_full().center().child(
                button(
                    "lab-history-more",
                    l("Afficher davantage", "Show more"),
                    None,
                    Look::Secondary,
                    28.0,
                    false,
                    p,
                )
                .on_press(|s: &mut State| s.lab.limit += 12),
            ),
        );
    }
    v
}

fn generation_row(s: &State, v: &Value, sample: &Sample, p: &Palette) -> El {
    let id = sample.id.clone();
    let open = s.lab.expanded.contains(&id);
    let date = crate::macos::day_and_time(sample.epoch, language());
    let mode = v.get("mode").and_then(Value::as_str).unwrap_or("");
    let rate = decode_rate(sample);
    let toggle = id.clone();
    let head = row()
        .key(format!("lab-generation-{id}"))
        .role("button")
        .focusable(true)
        .w_full()
        .gap(11.0)
        .px(16.0)
        .py(11.0)
        .center_y()
        .hover_fill(p.c(0.03))
        .label(sample.model.clone())
        .help(if open {
            l("Masquer les mesures", "Hide the measurements")
        } else {
            l("Afficher les mesures", "Show the measurements")
        })
        .on_press(move |s: &mut State| {
            if !s.lab.expanded.remove(&toggle) {
                s.lab.expanded.insert(toggle.clone());
            }
        })
        .child(el().w(12.0).center().child(glyph(
            if open { icon::DOWN } else { icon::RIGHT },
            9.5,
            p.quiet(),
        )))
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(3.0)
                .child(
                    text(sample.model.clone())
                        .font(style(13.0, 500.0))
                        .color(p.ink)
                        .max_lines(1)
                        .truncate(),
                )
                .child(
                    text(format!("{date} · {mode}"))
                        .font(style(12.0, 400.0))
                        .color(p.secondary()),
                ),
        )
        .child(
            text(format!("{} tokens", grouped(sample.stats.generated_tokens)))
                .font(style(12.0, 400.0))
                .color(p.quiet()),
        )
        .child(
            row().min_w(84.0).justify_end().child(match rate {
                Some(r) => text(format!("{} tok/s", decimal(r, 1, 1)))
                    .font(style(13.0, 500.0))
                    .color(p.ink),
                None => text("—").font(style(13.0, 400.0)).color(p.quiet()),
            }),
        );
    let mut c = col().w_full().child(head);
    if open {
        c = c.child(details(s, v, sample, p).pl(39.0).pr(16.0).pb(14.0).pt(2.0))
    }
    c
}

fn details(s: &State, v: &Value, sample: &Sample, p: &Palette) -> El {
    let st = &sample.stats;
    let raw = v.get("stats").cloned().unwrap_or(json!({}));
    let metric = |x: f64, unit: &str| {
        if x.is_finite() && x >= 0.0 {
            format!("{} {unit}", decimal(x, 1, 1))
        } else {
            "—".into()
        }
    };
    let reading = |label: &str, value: String| {
        row()
            .w_full()
            .gap(18.0)
            .child(
                text(label.to_string())
                    .font(style(13.0, 400.0))
                    .color(p.secondary()),
            )
            .child(el().grow(1.0))
            .child(
                text(value)
                    .font(style(13.0, 400.0))
                    .color(p.ink)
                    .selectable(true),
            )
    };
    let caption = |t: &str| {
        text(t.to_string())
            .font(style(11.5, 600.0))
            .color(p.quiet())
            .pb(1.0)
            .role("heading")
    };
    let (on, off) = (l("Activé", "On"), l("Désactivé", "Off"));
    let mut left = col()
        .gap(7.0)
        .child(caption(l("Mesures", "Measurements")))
        .child(reading(
            l("Tokens en entrée / sortie", "Input / output tokens"),
            format!(
                "{} / {}",
                grouped(st.prompt_tokens),
                grouped(st.generated_tokens)
            ),
        ))
        .child(reading(
            l("Tokens en cache", "Cached tokens"),
            st.cached.map(grouped).unwrap_or_else(|| "—".into()),
        ))
        .child(reading(
            l("Préremplissage", "Prefill"),
            metric(st.prefill_tps, "tok/s"),
        ))
        .child(reading(
            l("Premier token (moteur)", "First token (engine)"),
            metric(st.ttft * 1000.0, "ms"),
        ));
    if let Some(e) = st.end_to_end_ttft {
        left = left.child(reading(
            l("Premier token (bout en bout)", "First token (end to end)"),
            metric(e * 1000.0, "ms"),
        ))
    }
    if let Some(e) = raw.get("elapsed_seconds").and_then(Value::as_f64) {
        left = left.child(reading(l("Durée", "Duration"), metric(e, "s")))
    }
    let num = |k: &str| v.get(k).and_then(Value::as_f64);
    let mut right = col().gap(7.0).child(caption(l("Configuration", "Setup")));
    if let Some(b) = num("bits") {
        right = right.child(reading(
            l("Quantification", "Quantization"),
            metric(b, "bpw"),
        ))
    }
    right = right
        .child(reading(
            l("Contexte", "Context"),
            grouped(v.get("context").and_then(Value::as_i64).unwrap_or(0)),
        ))
        .child(reading(
            l("Température / Top K", "Temperature / Top K"),
            format!(
                "{} / {}",
                decimal(num("temperature").unwrap_or(0.0), 0, 3),
                grouped(v.get("topK").and_then(Value::as_i64).unwrap_or(0))
            ),
        ))
        .child(reading(
            "MTP / DFlash",
            format!(
                "{} / {}",
                if v.get("mtp").and_then(Value::as_bool) == Some(true) {
                    on
                } else {
                    off
                },
                if v.get("dflash").and_then(Value::as_bool) == Some(true) {
                    on
                } else {
                    off
                }
            ),
        ));
    if let Some(m) = raw.get("memory").filter(|m| m.is_object()) {
        let b = |k: &str| m.get(k).and_then(Value::as_u64);
        right = match b("native_metal_allocated_bytes") {
            Some(metal) => right.child(reading(
                l("Allocation Metal", "Metal allocation"),
                bytes(Some(metal)),
            )),
            None => right.child(reading(
                l("Pic MLX", "MLX peak"),
                bytes(b("mlx_peak_bytes")),
            )),
        };
        right = right.child(reading(
            l("Mémoire du processus", "Process memory"),
            bytes(b("process_footprint_bytes")),
        ));
    }
    let index = s
        .lab
        .samples
        .iter()
        .position(|x| x.get("id") == v.get("id"));
    col()
        .w_full()
        .gap(12.0)
        .child(
            row()
                .w_full()
                .gap(28.0)
                .items_start()
                .equal_columns(2)
                .child(left)
                .child(right),
        )
        .child(
            row().child(
                button(
                    "lab-generation-card",
                    l("Carte de benchmark", "Benchmark card"),
                    Some(icon::CARD),
                    Look::Secondary,
                    26.0,
                    index.is_none(),
                    p,
                )
                .help(l(
                    "Créer une image à partager avec les mesures de cette génération.",
                    "Make a shareable image of this generation’s measurements.",
                ))
                .on_press(move |s: &mut State| {
                    if let Some(i) = index {
                        s.lab_show_card(i)
                    }
                }),
            ),
        )
}

// MARK: this Mac

fn hardware_page(s: &State, p: &Palette) -> El {
    let hw = crate::macos::hardware();
    let engine = s
        .bridge
        .as_ref()
        .and_then(|b| crate::context::footprint(b.pid()));
    let interface = crate::context::footprint(std::process::id());
    let total = hw.memory.max(1) as f64;
    let engine_share = (engine.unwrap_or(0) as f64 / total).min(1.0);
    let interface_share = (interface.unwrap_or(0) as f64 / total).min(1.0 - engine_share);
    let mut bar = row().w_full().h(8.0).radius(4.0).gap(2.0);
    if engine_share > 0.0 {
        bar = bar.child(
            el().w_frac(engine_share as f32)
                .min_w(3.0)
                .h_full()
                .fill(p.ink),
        )
    }
    if interface_share > 0.0 {
        bar = bar.child(
            el().w_frac(interface_share as f32)
                .min_w(3.0)
                .h_full()
                .fill(p.secondary()),
        )
    }
    bar = bar.child(el().grow(1.0).h_full().fill(p.c(0.08)));
    let part = |title: &str, value: String, c: rune::Color| {
        row()
            .gap(7.0)
            .center_y()
            .child(el().size(7.0, 7.0).radius(3.5).fill(c))
            .child(
                text(title.to_string())
                    .font(style(12.0, 400.0))
                    .color(p.secondary()),
            )
            .child(text(value).font(style(13.0, 500.0)).color(p.ink))
    };
    let memory = card(p, 18.0)
        .radius(13.0)
        .gap(12.0)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text(l("Mémoire utilisée par Trellis", "Memory used by Trellis"))
                        .font(style(12.0, 500.0))
                        .color(p.secondary()),
                )
                .child(el().grow(1.0))
                .child(
                    text(ls(
                        format!("sur {} de mémoire unifiée", bytes(Some(hw.memory))),
                        format!("of {} unified memory", bytes(Some(hw.memory))),
                    ))
                    .font(style(12.0, 400.0))
                    .color(p.quiet()),
                ),
        )
        .child(bar)
        .child(
            row()
                .gap(22.0)
                .child(part(
                    l("Moteur", "Engine"),
                    if engine.unwrap_or(0) == 0 {
                        l("aucun modèle chargé", "no model loaded").into()
                    } else {
                        bytes(engine)
                    },
                    p.ink,
                ))
                .child(part("Studio", bytes(interface), p.secondary())),
        );
    let reading = |label: &str, value: String| {
        crate::settings::setting(
            label,
            None,
            None,
            text(value)
                .font(style(13.0, 400.0))
                .color(p.ink)
                .selectable(true),
            p,
        )
    };
    let gpu = hw.gpu.clone();
    let runtime = match &s.engine {
        crate::EngineState::Ready { info, .. } if !info.runtime.is_empty() => info.runtime.clone(),
        _ => "—".into(),
    };
    let (thermal, low) = crate::macos::power_state();
    let thermal = match thermal {
        0 => l("Normal", "Nominal"),
        1 => l("Modéré", "Fair"),
        2 => l("Élevé", "Serious"),
        3 => l("Critique", "Critical"),
        _ => "—",
    };
    col()
        .w_full()
        .gap(22.0)
        .child(memory)
        .child(crate::settings::section(
            l("Matériel", "Hardware"),
            icon::CPU,
            None,
            vec![
                reading(l("Puce", "Chip"), hw.chip.clone()),
                reading(
                    l("Identifiant du Mac", "Mac identifier"),
                    hw.machine.clone(),
                ),
                reading(l("Cœurs CPU", "CPU cores"), grouped(hw.cores)),
                reading(
                    l("Mémoire unifiée", "Unified memory"),
                    bytes(Some(hw.memory)),
                ),
                reading(
                    "GPU Metal",
                    gpu.as_ref()
                        .map(|g| g.0.clone())
                        .unwrap_or_else(|| "—".into()),
                ),
                reading(
                    l("Budget GPU conseillé", "Recommended GPU budget"),
                    bytes(gpu.map(|g| g.1)),
                ),
            ],
            p,
        ))
        .child(crate::settings::section(
            l("Logiciels", "Software"),
            icon::BOX,
            None,
            vec![
                reading("macOS", hw.system.clone()),
                reading("Trellis Studio", env!("CARGO_PKG_VERSION").into()),
                reading(l("Moteur", "Runtime"), runtime),
            ],
            p,
        ))
        .child(crate::settings::section(
            l("État actuel", "Current status"),
            icon::PULSE,
            None,
            vec![
                reading(l("État thermique", "Thermal state"), thermal.into()),
                reading(
                    l("Mode économie d’énergie", "Low power mode"),
                    if low {
                        l("Activé", "On")
                    } else {
                        l("Désactivé", "Off")
                    }
                    .into(),
                ),
            ],
            p,
        ))
}

// MARK: images

fn images_page(s: &State, p: &Palette) -> El {
    let retry = || {
        button(
            "lab-images-retry",
            l("Réessayer", "Retry"),
            None,
            Look::Secondary,
            28.0,
            false,
            p,
        )
        .on_press(|s: &mut State| s.lab_images_refresh())
    };
    let body = match &s.lab.images {
        None => text(l("Lecture des statistiques…", "Loading statistics…"))
            .font(style(12.5, 400.0))
            .color(p.secondary()),
        Some(Err(_)) => row()
            .w_full()
            .center_y()
            .child(
                text(l(
                    "Statistiques d’images indisponibles.",
                    "Image statistics unavailable.",
                ))
                .font(style(13.0, 400.0))
                .color(p.ink)
                .grow(1.0),
            )
            .child(retry()),
        Some(Ok(u)) => {
            let head = |t: &str| {
                text(t.to_string())
                    .font(style(12.0, 500.0))
                    .color(p.secondary())
            };
            let line = |name: &str, (recent, all): (i64, i64), key: &str| {
                row()
                    .key(key.to_string())
                    .w_full()
                    .gap(16.0)
                    .center_y()
                    .label(name.to_string())
                    .help(ls(
                        format!(
                            "{} sur les 30 derniers jours, {} depuis le début",
                            grouped(recent),
                            grouped(all)
                        ),
                        format!(
                            "{} in the last 30 days, {} all time",
                            grouped(recent),
                            grouped(all)
                        ),
                    ))
                    .child(
                        text(name.to_string())
                            .font(style(14.0, 600.0))
                            .color(p.ink)
                            .grow(1.0),
                    )
                    .child(
                        row().w(140.0).justify_end().child(
                            text(grouped(recent))
                                .font(style(18.0, 500.0))
                                .color(output_color(p)),
                        ),
                    )
                    .child(
                        row()
                            .w(140.0)
                            .justify_end()
                            .child(text(grouped(all)).font(style(18.0, 500.0)).color(p.ink)),
                    )
            };
            let mut c = col()
                .w_full()
                .gap(14.0)
                .child(
                    row()
                        .w_full()
                        .gap(16.0)
                        .child(el().grow(1.0).child(head(l("Mode", "Mode"))))
                        .child(
                            row()
                                .w(140.0)
                                .justify_end()
                                .child(head(l("30 derniers jours", "Last 30 days"))),
                        )
                        .child(
                            row()
                                .w(140.0)
                                .justify_end()
                                .child(head(l("Depuis le début", "All time"))),
                        ),
                )
                .child(el().w_full().h(0.5).fill(p.c(0.085)))
                .child(line("Base", u.base, "lab-images-base"))
                .child(el().w_full().h(0.5).fill(p.c(0.085)))
                .child(line("Turbo", u.turbo, "lab-images-turbo"));
            if u.history_unavailable {
                c = c.child(row().w_full().gap(12.0).center_y().child(text(l("L’historique est inaccessible. Certaines anciennes images peuvent manquer dans ces totaux.",
                    "History is unavailable. Some older images may be missing from these totals.")).font(style(12.0, 400.0)).color(p.secondary()).wrap().grow(1.0)).child(retry()));
            } else if u.unclassified > 0 {
                let n = grouped(u.unclassified);
                c = c.child(
                    text(if u.unclassified == 1 {
                        l(
                            "Le mode utilisé est inconnu pour une image de l’historique.",
                            "The mode used for one image in your history is unknown.",
                        )
                        .to_string()
                    } else {
                        ls(
                            format!("Le mode utilisé est inconnu pour {n} images de l’historique."),
                            format!("The mode used for {n} images in your history is unknown."),
                        )
                    })
                    .font(style(12.0, 400.0))
                    .color(p.secondary())
                    .wrap(),
                );
            }
            c
        }
    };
    card(p, 18.0).key("lab-images").child(body)
}

#[cfg(test)]
#[path = "lab_view_tests.rs"]
mod tests;
