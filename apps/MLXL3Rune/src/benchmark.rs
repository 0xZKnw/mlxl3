//! `BenchmarkCard.swift`: a shareable picture of one Lab generation or one comparison. It holds
//! only what the Lab measured and what identifies the setup (model name, bpw, chip, memory,
//! engine version), never the prompt, the answer or a path. Written in English for sharing.
//! The PNG is the card scene rendered headless by this same executable (`--snap`).

use rune::{El, col, el, row, text};
use serde_json::{Value, json};

use crate::view::{Palette, glyph, style};

pub const PROJECT_URL: &str = "github.com/0xZKnw/trellis";
pub const MISSING: &str = "—";
pub const WIDTH: f32 = 1200.0;
pub const HEIGHT: f32 = 675.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drafter {
    None,
    Mtp,
    DFlash2,
    DSpark,
}

impl Drafter {
    pub fn raw(self) -> &'static str {
        match self {
            Drafter::None => "None",
            Drafter::Mtp => "MTP",
            Drafter::DFlash2 => "DFlash2",
            Drafter::DSpark => "DSpark",
        }
    }
    fn from_raw(s: &str) -> Option<Drafter> {
        [
            Drafter::None,
            Drafter::Mtp,
            Drafter::DFlash2,
            Drafter::DSpark,
        ]
        .into_iter()
        .find(|d| d.raw() == s)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Entry {
    pub model: String,
    pub detail: Option<String>,
    pub bits: Option<f64>,
    pub decode_tps: Option<f64>,
    pub prefill_tps: Option<f64>,
    pub first_token_seconds: Option<f64>,
    pub prompt_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub drafter: Option<Drafter>,
    pub acceptance: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Card {
    pub entries: Vec<Entry>,
    pub chip: Option<String>,
    pub memory: Option<u64>,
    pub engine: Option<String>,
}

fn positive(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite() && *x > 0.0)
}
fn int(v: &Value, k: &str) -> Option<i64> {
    v.get(k).and_then(Value::as_i64)
}

/// The drafter the engine reports having used; one switched on that proposed nothing is named
/// without an acceptance rate.
pub fn drafter(stats: &Value, mtp: bool, dflash: bool) -> (Drafter, Option<f64>) {
    let rate = |a: &str, p: &str| -> Option<f64> {
        let (a, p) = (int(stats, a)?, int(stats, p)?);
        (p > 0 && (0..=p).contains(&a)).then(|| a as f64 / p as f64)
    };
    if int(stats, "dspark_blocks").unwrap_or(0) > 0 {
        return (
            Drafter::DSpark,
            rate("dspark_accepted_tokens", "dspark_proposed_tokens"),
        );
    }
    if int(stats, "dflash_blocks").unwrap_or(0) > 0 {
        return (
            Drafter::DFlash2,
            rate("dflash_accepted_tokens", "dflash_proposed_tokens"),
        );
    }
    if int(stats, "mtp_blocks").unwrap_or(0) > 0 {
        return (
            Drafter::Mtp,
            rate("mtp_accepted_tokens", "mtp_proposed_tokens"),
        );
    }
    if dflash {
        return (Drafter::DFlash2, None);
    }
    if mtp {
        return (Drafter::Mtp, None);
    }
    (Drafter::None, None)
}

/// `CharacterSet.controlCharacters`: Cc and Cf.
fn control(c: char) -> bool {
    c.is_control()
        || matches!(c, '\u{AD}' | '\u{600}'..='\u{605}' | '\u{61C}' | '\u{6DD}' | '\u{70F}' | '\u{890}' | '\u{891}' | '\u{8E2}' | '\u{180E}'
        | '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2064}' | '\u{2066}'..='\u{206F}' | '\u{FEFF}' | '\u{FFF9}'..='\u{FFFB}'
        | '\u{110BD}' | '\u{110CD}' | '\u{13430}'..='\u{1343F}' | '\u{1BCA0}'..='\u{1BCA3}' | '\u{1D173}'..='\u{1D17A}' | '\u{E0001}' | '\u{E0020}'..='\u{E007F}')
}

/// A library name, never a path: the last component without the engine's 8-digit download
/// suffix, printable characters only, at most 48 of them.
pub fn display_name(name: &str) -> String {
    use unicode_segmentation::UnicodeSegmentation;
    let mut value: String = name
        .split('/')
        .rfind(|p| !p.is_empty())
        .unwrap_or("")
        .chars()
        .filter(|c| !control(*c))
        .collect();
    if let Some(dash) = value.rfind('-')
        && dash > 0
    {
        let tail = &value[dash + 1..];
        if value[dash..].graphemes(true).count() == 9
            && tail
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        {
            value.truncate(dash)
        }
    }
    let value = value
        .trim_matches(|c: char| crate::memories::space(c))
        .to_string();
    let value = crate::engine::model_label(&value, None, false);
    let g: Vec<&str> = value.graphemes(true).collect();
    let value = if g.len() > 48 {
        format!("{}…", g[..47].concat())
    } else {
        value
    };
    if value.is_empty() {
        MISSING.into()
    } else {
        value
    }
}

/// The engine version inside the runtime identity the Lab recorded ("mlx · 2.0.40 · …").
pub fn engine_version(runtime: &str) -> Option<String> {
    runtime
        .split(" · ")
        .find(|part| {
            // `split(separator: "-", maxSplits: 1).first`: empty pieces are left out.
            let head = part.trim_start_matches('-').split('-').next().unwrap_or("");
            let numbers: Vec<&str> = if head.is_empty() {
                vec![]
            } else {
                head.split('.').collect()
            };
            (2..=4).contains(&numbers.len())
                && numbers
                    .iter()
                    .all(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
                && part.chars().count() <= 24
        })
        .map(str::to_string)
}

/// `LabHardware.identity` as recorded: "machine · chip · <bytes> B".
pub fn hardware(identity: &str) -> (Option<String>, Option<u64>) {
    let parts: Vec<&str> = identity.split(" · ").collect();
    if parts.len() != 3 {
        return (None, None);
    }
    let chip = (parts[1] != MISSING && !parts[1].is_empty()).then(|| parts[1].to_string());
    let bytes = parts[2]
        .strip_suffix(" B")
        .and_then(|b| b.parse::<u64>().ok())
        .filter(|b| *b > 0);
    (chip, bytes)
}

/// One reply from the Lab history; its hardware is the one recorded with it.
pub fn generation(
    sample: &Value,
    fallback_chip: Option<String>,
    fallback_memory: Option<u64>,
) -> Card {
    let stats = sample.get("stats").cloned().unwrap_or(json!({}));
    let flag = |k: &str| sample.get(k).and_then(Value::as_bool).unwrap_or(false);
    let (d, acceptance) = drafter(&stats, flag("mtp"), flag("dflash"));
    let (chip, memory) = hardware(sample.get("hardware").and_then(Value::as_str).unwrap_or(""));
    let f = |k: &str| stats.get(k).and_then(Value::as_f64);
    let generated = int(&stats, "generated_tokens");
    let decode = (generated.unwrap_or(0) > 1)
        .then(|| positive(f("decode_tps")))
        .flatten();
    Card {
        entries: vec![Entry {
            model: display_name(sample.get("model").and_then(Value::as_str).unwrap_or("")),
            detail: None,
            bits: sample.get("bits").and_then(Value::as_f64),
            decode_tps: decode,
            prefill_tps: positive(f("prefill_tps")),
            first_token_seconds: positive(f("end_to_end_ttft_seconds"))
                .or(positive(f("ttft_seconds"))),
            prompt_tokens: int(&stats, "prompt_tokens").filter(|n| *n >= 0),
            output_tokens: generated.filter(|n| *n >= 0),
            drafter: Some(d),
            acceptance,
        }],
        chip: chip.or(fallback_chip),
        memory: memory.or(fallback_memory),
        engine: engine_version(sample.get("runtime").and_then(Value::as_str).unwrap_or("")),
    }
}

// Text on the card: English, fixed formatting.

pub fn integer(v: i64) -> String {
    let digits = v.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',')
        }
        out.push(c);
    }
    if v < 0 { format!("-{out}") } else { out }
}

/// ICU's rounding: the shortest decimal that reads back as `v`, rounded half-even at `max`
/// digits (12.345 → 12.34, 2.135 → 2.14), not the binary value's own expansion.
pub fn fixed(v: f64, max: usize) -> String {
    let shortest = format!("{}", v.abs());
    let (whole, frac) = shortest.split_once('.').unwrap_or((&shortest, ""));
    let mut digits: Vec<u8> = whole
        .bytes()
        .chain(frac.bytes().chain(std::iter::repeat(b'0')).take(max))
        .map(|b| b - b'0')
        .collect();
    if frac.len() > max {
        let (next, rest) = (frac.as_bytes()[max] - b'0', &frac.as_bytes()[max + 1..]);
        let odd = digits.last().is_some_and(|d| d % 2 == 1);
        if next > 5 || (next == 5 && (rest.iter().any(|b| *b != b'0') || odd)) {
            let mut i = digits.len();
            loop {
                if i == 0 {
                    digits.insert(0, 1);
                    break;
                }
                i -= 1;
                if digits[i] == 9 {
                    digits[i] = 0
                } else {
                    digits[i] += 1;
                    break;
                }
            }
        }
    }
    let split = digits.len() - max;
    let text: String = digits.iter().map(|d| (d + b'0') as char).collect();
    // ICU keeps the sign of a negative value that rounds to zero (« -0 », « -0.0 »).
    let sign = if v.is_sign_negative() { "-" } else { "" };
    if max == 0 {
        format!("{sign}{text}")
    } else {
        format!("{sign}{}.{}", &text[..split], &text[split..])
    }
}

/// `.number.locale(en_US).precision(.fractionLength(min...max))`: half-even rounding, grouped.
pub fn decimal(v: f64, min: usize, max: usize) -> String {
    let fixed = fixed(v, max);
    let (whole, frac) = fixed.split_once('.').unwrap_or((&fixed, ""));
    let mut frac = frac.to_string();
    while frac.len() > min && frac.ends_with('0') {
        frac.pop();
    }
    let neg = whole.starts_with('-');
    let digits = whole.trim_start_matches('-');
    let mut grouped = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            grouped.push(',')
        }
        grouped.push(c);
    }
    let sign = if neg { "-" } else { "" };
    if frac.is_empty() {
        format!("{sign}{grouped}")
    } else {
        format!("{sign}{grouped}.{frac}")
    }
}

pub fn speed(v: Option<f64>) -> String {
    match v.filter(|x| x.is_finite() && *x > 0.0) {
        Some(x) if x >= 1000.0 => decimal(x, 0, 0),
        Some(x) => decimal(x, 1, 1),
        None => MISSING.into(),
    }
}

pub fn duration(v: Option<f64>) -> String {
    match v.filter(|x| x.is_finite() && *x > 0.0) {
        Some(s) if s < 1.0 => format!("{} ms", decimal(s * 1000.0, 0, 0)),
        Some(s) => format!("{} s", decimal(s, 2, 2)),
        None => MISSING.into(),
    }
}

pub fn tokens(v: Option<i64>) -> String {
    v.map(integer).unwrap_or_else(|| MISSING.into())
}

pub fn bits(v: Option<f64>) -> Option<String> {
    v.filter(|x| x.is_finite() && *x > 0.0)
        .map(|x| format!("{} bpw", decimal(x, 0, 2)))
}

pub fn drafter_text(e: &Entry) -> String {
    match (e.drafter, e.acceptance) {
        (None, _) => MISSING.into(),
        (Some(d), None) => d.raw().into(),
        (Some(d), Some(a)) => format!("{} · {}%", d.raw(), decimal(a * 100.0, 0, 0)),
    }
}

pub fn memory(bytes: Option<u64>) -> String {
    match bytes.filter(|b| *b > 0) {
        Some(b) => format!(
            "{} GB",
            integer((b as f64 / 1_073_741_824.0).round() as i64)
        ),
        None => MISSING.into(),
    }
}

impl Card {
    pub fn hardware_text(&self) -> String {
        format!(
            "{} · {}",
            self.chip.as_deref().unwrap_or(MISSING),
            memory(self.memory)
        )
    }
    pub fn engine_text(&self) -> String {
        format!(
            "Trellis engine {}",
            self.engine.as_deref().unwrap_or(MISSING)
        )
    }

    /// Every string the card draws, for the privacy check.
    pub fn all_text(&self) -> Vec<String> {
        let mut t = vec![
            self.hardware_text(),
            self.engine_text(),
            PROJECT_URL.into(),
            "Trellis".into(),
        ];
        for e in &self.entries {
            t.extend([
                e.model.clone(),
                e.detail.clone().unwrap_or_default(),
                bits(e.bits).unwrap_or_default(),
                speed(e.decode_tps),
                speed(e.prefill_tps),
                duration(e.first_token_seconds),
                tokens(e.prompt_tokens),
                tokens(e.output_tokens),
                drafter_text(e),
            ]);
        }
        t
    }

    /// A file name from the model name only.
    pub fn file_name(&self) -> String {
        let model = if self.entries.len() == 1 {
            self.entries[0].model.clone()
        } else {
            "comparison".into()
        };
        let safe: String = model
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || "._-".contains(c) {
                    c
                } else {
                    '-'
                }
            })
            .take(60)
            .collect();
        format!("Trellis-benchmark-{safe}.png")
    }

    /// The card as JSON, for the headless renderer.
    pub fn to_json(&self) -> Value {
        json!({"chip": self.chip, "memory": self.memory, "engine": self.engine, "entries": self.entries.iter().map(|e| json!({
            "model": e.model, "detail": e.detail, "bits": e.bits, "decode": e.decode_tps, "prefill": e.prefill_tps, "first": e.first_token_seconds,
            "prompt": e.prompt_tokens, "output": e.output_tokens, "drafter": e.drafter.map(Drafter::raw), "acceptance": e.acceptance})).collect::<Vec<_>>()})
    }

    pub fn from_json(v: &Value) -> Option<Card> {
        let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
        let f = |v: &Value, k: &str| v.get(k).and_then(Value::as_f64);
        let entries = v
            .get("entries")?
            .as_array()?
            .iter()
            .map(|e| Entry {
                model: s(e, "model").unwrap_or_default(),
                detail: s(e, "detail"),
                bits: f(e, "bits"),
                decode_tps: f(e, "decode"),
                prefill_tps: f(e, "prefill"),
                first_token_seconds: f(e, "first"),
                prompt_tokens: int(e, "prompt"),
                output_tokens: int(e, "output"),
                drafter: s(e, "drafter").and_then(|d| Drafter::from_raw(&d)),
                acceptance: f(e, "acceptance"),
            })
            .collect();
        Some(Card {
            entries,
            chip: s(v, "chip"),
            memory: v.get("memory").and_then(Value::as_u64),
            engine: s(v, "engine"),
        })
    }
}

// The picture: always dark, the aurora print, neutral highlights.

fn gray(v: u8) -> rune::Color {
    rune::color::hex(&format!("#{v:02x}{v:02x}{v:02x}")).unwrap()
}

pub fn view(card: &Card) -> El {
    let ink = gray(232);
    let quiet = ink.alpha(0.58);
    let edge = rune::color::hex("#ffffff").unwrap().alpha(0.085);
    let font = |size: f32, weight: f32| style(size, weight);
    let title = |e: &Entry, size: f32| {
        let line: Vec<String> = [bits(e.bits), e.detail.clone()]
            .into_iter()
            .flatten()
            .collect();
        let line = if line.is_empty() {
            MISSING.to_string()
        } else {
            line.join(" · ")
        };
        col()
            .gap(6.0)
            .child(
                text(e.model.clone())
                    .font(font(size, 400.0).tracking(-0.8))
                    .color(ink)
                    .max_lines(1),
            )
            .child(text(line).font(font(17.0, 400.0)).color(quiet))
    };
    let decode = |e: &Entry, size: f32| {
        let missing = e.decode_tps.is_none();
        row()
            .gap(12.0)
            .items_end()
            .child(
                text(speed(e.decode_tps))
                    .font(
                        font(if missing { size * 0.45 } else { size }, 600.0)
                            .tracking(-size * 0.03),
                    )
                    .color(if missing { quiet } else { gray(248) }),
            )
            .child(
                col()
                    .gap(2.0)
                    .pb(size * 0.16)
                    .child(text("tok/s").font(font(size * 0.22, 500.0)).color(ink))
                    .child(text("decode").font(font(size * 0.18, 400.0)).color(quiet)),
            )
    };
    let metrics = |e: &Entry| -> Vec<(String, String)> {
        let unit = |v: String, missing: bool, u: &str| if missing { v } else { format!("{v} {u}") };
        vec![
            (
                "PREFILL".into(),
                unit(speed(e.prefill_tps), e.prefill_tps.is_none(), "tok/s"),
            ),
            ("FIRST TOKEN".into(), duration(e.first_token_seconds)),
            (
                "PROMPT".into(),
                unit(tokens(e.prompt_tokens), e.prompt_tokens.is_none(), "tok"),
            ),
            (
                "OUTPUT".into(),
                unit(tokens(e.output_tokens), e.output_tokens.is_none(), "tok"),
            ),
            ("DRAFTER".into(), drafter_text(e)),
        ]
    };
    let metric = |label: String, value: String, size: f32| {
        let missing = value == MISSING;
        col()
            .gap(5.0)
            .child(
                text(label)
                    .font(font(11.5, 600.0).tracking(1.4))
                    .color(quiet),
            )
            .child(
                text(value)
                    .font(font(size, 500.0))
                    .color(if missing { quiet } else { ink })
                    .max_lines(1),
            )
    };
    let panel = || {
        col()
            .radius(14.0)
            .fill(rune::color::hex("#ffffff").unwrap().alpha(0.035))
            .border(1.0, edge)
    };
    let body = if card.entries.len() == 1 {
        let e = &card.entries[0];
        let mut strip = row().w_full().equal_columns(5);
        for (l, v) in metrics(e) {
            strip = strip.child(metric(l, v, 24.0))
        }
        col()
            .gap(26.0)
            .child(title(e, 44.0))
            .child(decode(e, 124.0))
            .child(panel().w_full().py(16.0).px(20.0).child(strip))
    } else {
        let mut pair = row().w_full().gap(28.0).equal_columns(2);
        for e in card.entries.iter().take(2) {
            let m = metrics(e);
            let mut grid = col().gap(14.0);
            for chunk in m.chunks(2) {
                let mut r = row().w_full().gap(14.0).equal_columns(2);
                for (l, v) in chunk {
                    r = r.child(metric(l.clone(), v.clone(), 20.0))
                }
                if chunk.len() == 1 {
                    r = r.child(el())
                }
                grid = grid.child(r);
            }
            pair = pair.child(
                panel()
                    .padding(22.0)
                    .gap(18.0)
                    .child(title(e, 30.0))
                    .child(decode(e, 84.0))
                    .child(grid),
            );
        }
        col().child(pair)
    };
    let header = row()
        .w_full()
        .gap(14.0)
        .center_y()
        .child(
            text("Trellis")
                .font(font(26.0, 600.0).tracking(-0.5))
                .color(ink),
        )
        .child(
            text(if card.entries.len() == 1 {
                "LOCAL BENCHMARK"
            } else {
                "LOCAL COMPARISON"
            })
            .font(font(13.0, 600.0).tracking(2.2))
            .color(quiet)
            .pl(8.0),
        )
        .child(el().grow(1.0))
        .child(
            text("EXL3 · Apple silicon")
                .font(font(14.0, 400.0))
                .color(quiet),
        );
    let label = |c: char, t: String| {
        row()
            .gap(8.0)
            .center_y()
            .child(glyph(c, 14.0, quiet))
            .child(text(t).font(font(15.0, 500.0)).color(ink))
    };
    let footer = col()
        .w_full()
        .gap(14.0)
        .child(el().w_full().h(1.0).fill(edge))
        .child(
            row()
                .w_full()
                .gap(22.0)
                .center_y()
                .child(label('\u{F0322}', card.hardware_text()))
                .child(label('\u{EC19}', card.engine_text()))
                .child(el().grow(1.0))
                .child(text(PROJECT_URL).font(font(15.0, 500.0)).color(gray(248))),
        );
    let canvas = gray(18);
    el().key("benchmark-card")
        .size(WIDTH, HEIGHT)
        .fill(canvas)
        .child(
            rune::effect(crate::aurora_gpu::SLOT)
                .absolute(0.0, 0.0)
                .size(WIDTH, HEIGHT)
                .opacity(0.58),
        )
        .child(el().absolute(0.0, 0.0).size(WIDTH, HEIGHT).linear_gradient(
            90.0,
            [
                (0.0, canvas.alpha(0.88)),
                (0.5, canvas.alpha(0.35)),
                (1.0, canvas.alpha(0.05)),
            ],
        ))
        .child(
            col()
                .absolute(0.0, 0.0)
                .size(WIDTH, HEIGHT)
                .px(64.0)
                .pt(52.0)
                .pb(44.0)
                .child(header)
                .child(el().grow(1.0).min_h(18.0))
                .child(body)
                .child(el().grow(1.0).min_h(18.0))
                .child(footer),
        )
}

/// The sheet over the Lab: the PNG once made, Copy image, Save…, Close.
pub fn sheet(s: &crate::State, p: &Palette) -> Option<El> {
    use crate::i18n::l;
    use crate::models_view::{Look, button};
    let card = s.lab.card.as_ref()?;
    let (w, h) = (WIDTH * 0.5, HEIGHT * 0.5);
    let mut preview = el()
        .size(w, h)
        .radius(10.0)
        .border(0.5, p.c(0.085))
        .center()
        .role("img")
        .label(l(
            "Aperçu de la carte de benchmark",
            "Benchmark card preview",
        ));
    let ready = matches!(&s.lab.card_png, Some(Ok(_)));
    preview = match &s.lab.card_png {
        Some(Ok(png)) => match crate::image_view::picture(
            s,
            format!("card:{}", s.lab.card_serial),
            || crate::image_view::Source::Bytes(png.clone()),
            1200,
        ) {
            Some(Some(px)) => preview.child(
                el().w_full()
                    .h_full()
                    .pixels_fit(&px, rune::SurfaceFit::Fit),
            ),
            _ => preview.child(
                text(l("Création de l’image…", "Making the image…"))
                    .font(style(12.0, 400.0))
                    .color(p.secondary()),
            ),
        },
        Some(Err(_)) => preview.child(
            text(l(
                "Impossible de créer l’image.",
                "Could not create the image.",
            ))
            .font(style(12.0, 400.0))
            .color(p.secondary()),
        ),
        None => preview.child(
            text(l("Création de l’image…", "Making the image…"))
                .font(style(12.0, 400.0))
                .color(p.secondary()),
        ),
    };
    let status = s.lab.card_status.clone().or_else(|| {
        matches!(&s.lab.card_png, Some(Err(_))).then(|| {
            l(
                "Impossible de créer l’image.",
                "Could not create the image.",
            )
            .to_string()
        })
    });
    let actions = row()
        .w_full()
        .gap(8.0)
        .center_y()
        .child(
            text(status.unwrap_or_default())
                .font(style(12.0, 400.0))
                .color(p.secondary())
                .grow(1.0),
        )
        .child(
            button(
                "card-copy",
                l("Copier l’image", "Copy image"),
                Some('\u{EBCC}'),
                Look::Secondary,
                28.0,
                !ready,
                p,
            )
            .on_press(|s: &mut crate::State| s.lab_card_copy()),
        )
        .child(
            button(
                "card-save",
                l("Enregistrer…", "Save…"),
                Some('\u{EB4B}'),
                Look::Secondary,
                28.0,
                !ready,
                p,
            )
            .on_press(|s: &mut crate::State| s.lab_card_save()),
        );
    let _ = card;
    let panel = col().key("benchmark-sheet").role("dialog").label(l("Carte de benchmark", "Benchmark card")).gap(14.0).padding(20.0).radius(14.0)
        .fill(p.composer).border(0.5, p.c(0.1)).shadow(16.0, 40.0, rune::color::hex("#000000").unwrap().alpha(0.3))
        .child(row().w_full().center_y().child(text(l("Carte de benchmark", "Benchmark card")).font(style(17.0, 600.0)).color(p.ink).grow(1.0))
            .child(button("card-close", l("Fermer", "Close"), None, Look::Quiet, 26.0, false, p).on_press(|s: &mut crate::State| s.lab_card_close())))
        .child(preview)
        .child(text(l("Seulement les mesures du Lab, le modèle et ce Mac : ni le prompt, ni la réponse, ni aucun chemin de fichier.",
            "Only Lab measurements, the model and this Mac: no prompt, no answer and no file path.")).font(style(12.0, 400.0)).color(p.secondary()).wrap().max_w(w))
        .child(actions);
    Some(
        el().key("benchmark-scrim")
            .absolute(0.0, 0.0)
            .w_full()
            .h_full()
            .center()
            .fill(rune::color::hex("#000000").unwrap().alpha(0.32))
            .on_press(|_: &mut crate::State| {})
            .child(panel),
    )
}

#[cfg(test)]
#[path = "benchmark_tests.rs"]
mod tests;
