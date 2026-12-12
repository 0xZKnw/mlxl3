//! The Decision mode (`DecisionStudio.swift`): typed, calibrated answers read off one forward
//! pass of a Liquid d1 model, with no generated text. The Playground drives
//! `mlxl3 decide-bridge`; the Server tab runs `mlxl3 decide-serve` ([`crate::server`]).

type Example = (&'static str, fn() -> Draft);

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rune::TextEdit;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::engine::{Event, Inbox};
use crate::i18n::{l, ls};
use crate::macos::json;
use crate::server::LocalServer;
use crate::{Page, State};

// MARK: drafts

/// `DecisionQuestionKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Noul,
    Choice,
    Multiple,
    Score,
    Text,
    Number,
    Date,
    Estimate,
    Box,
    Boxes,
}

impl Kind {
    pub const ALL: [Kind; 10] = [
        Kind::Noul,
        Kind::Choice,
        Kind::Multiple,
        Kind::Score,
        Kind::Text,
        Kind::Number,
        Kind::Date,
        Kind::Estimate,
        Kind::Box,
        Kind::Boxes,
    ];

    pub fn raw(self) -> &'static str {
        match self {
            Kind::Noul => "noul",
            Kind::Choice => "choice",
            Kind::Multiple => "multiple",
            Kind::Score => "score",
            Kind::Text => "text",
            Kind::Number => "number",
            Kind::Date => "date",
            Kind::Estimate => "estimate",
            Kind::Box => "box",
            Kind::Boxes => "boxes",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Kind::Noul => l("Oui / non", "Yes / no"),
            Kind::Choice => l("Choix", "Choice"),
            Kind::Multiple => l("Choix multiple", "Multiple choice"),
            Kind::Score => l("Score", "Score"),
            Kind::Text => l("Texte lu", "Read text"),
            Kind::Number => l("Nombre lu", "Read number"),
            Kind::Date => l("Date lue", "Read date"),
            Kind::Estimate => l("Estimation", "Estimate"),
            Kind::Box => l("Boîte", "Box"),
            Kind::Boxes => l("Boîtes", "Boxes"),
        }
    }

    pub fn uses_options(self) -> bool {
        matches!(self, Kind::Choice | Kind::Multiple | Kind::Score)
    }
    pub fn needs_picture(self) -> bool {
        matches!(self, Kind::Box | Kind::Boxes)
    }
}

/// Text fields are kept as editors; the saved draft holds their text only.
mod txt {
    use rune::TextEdit;
    use serde::{Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(t: &TextEdit, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&t.text)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<TextEdit, D::Error> {
        String::deserialize(d).map(TextEdit::new)
    }
}

fn id() -> String {
    crate::store::uuid()
}
fn low_default() -> TextEdit {
    TextEdit::new("0")
}
fn high_default() -> TextEdit {
    TextEdit::new("10")
}
fn step_default() -> TextEdit {
    TextEdit::new("1")
}

/// `DecisionOption`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Opt {
    #[serde(default = "id")]
    pub id: String,
    #[serde(with = "txt")]
    pub name: TextEdit,
    #[serde(with = "txt", default)]
    pub detail: TextEdit,
}

impl Opt {
    pub fn new(name: &str, detail: &str) -> Opt {
        Opt {
            id: id(),
            name: TextEdit::new(name),
            detail: TextEdit::new(detail),
        }
    }
}

/// `DecisionQuestion`, saved with the app's `Codable` keys.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Question {
    #[serde(default = "id")]
    pub id: String,
    #[serde(with = "txt")]
    pub name: TextEdit,
    pub kind: Kind,
    #[serde(with = "txt", default)]
    pub instructions: TextEdit,
    /// A spoken question's clip (16-bit PCM WAV); replaces the written instructions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spoken_path: Option<String>,
    #[serde(default)]
    pub options: Vec<Opt>,
    #[serde(with = "txt", default)]
    pub yes_means: TextEdit,
    #[serde(with = "txt", default)]
    pub no_means: TextEdit,
    #[serde(with = "txt", default = "low_default")]
    pub low: TextEdit,
    #[serde(with = "txt", default = "high_default")]
    pub high: TextEdit,
    #[serde(with = "txt", default = "step_default")]
    pub step: TextEdit,
    #[serde(with = "txt", default)]
    pub unit: TextEdit,
    #[serde(with = "txt", default)]
    pub max_boxes: TextEdit,
}

impl Question {
    pub fn new(name: &str, kind: Kind, instructions: &str) -> Question {
        Question {
            id: id(),
            name: TextEdit::new(name),
            kind,
            instructions: TextEdit::new(instructions),
            spoken_path: None,
            options: Vec::new(),
            yes_means: TextEdit::new(""),
            no_means: TextEdit::new(""),
            low: low_default(),
            high: high_default(),
            step: step_default(),
            unit: TextEdit::new(""),
            max_boxes: TextEdit::new(""),
        }
    }

    fn with_options(mut self, options: &[(&str, &str)]) -> Question {
        self.options = options.iter().map(|(n, d)| Opt::new(n, d)).collect();
        self
    }

    /// The question in the API's JSON (`json()`); an error names what to fix. Object keys are
    /// in the order the app writes them (sorted), except a choice's options, which keep theirs.
    pub fn json(&self) -> Result<Value, String> {
        let key = trim_spaces(&self.name.text);
        if key.is_empty() {
            return Err(l("Chaque question a un nom.", "Every question needs a name.").into());
        }
        let mut out: BTreeMap<&str, Value> = BTreeMap::new();
        if let Some(path) = &self.spoken_path {
            out.insert(
                "instructions",
                object([
                    ("path", Value::from(path.as_str())),
                    ("type", Value::from("audio")),
                ]),
            );
        } else {
            if trim_white(&self.instructions.text).is_empty() {
                return Err(ls(
                    format!("« {key} » n’a pas de consigne."),
                    format!("“{key}” has no instructions."),
                ));
            }
            out.insert("instructions", Value::from(self.instructions.text.as_str()));
        }
        let named: Vec<&Opt> = self
            .options
            .iter()
            .filter(|o| !trim_spaces(&o.name.text).is_empty())
            .collect();
        match self.kind {
            Kind::Noul => {
                out.insert("type", "noul".into());
                if !self.yes_means.text.is_empty() || !self.no_means.text.is_empty() {
                    out.insert(
                        "criteria",
                        object([
                            ("false", self.no_means.text.as_str().into()),
                            ("true", self.yes_means.text.as_str().into()),
                        ]),
                    );
                }
            }
            Kind::Choice | Kind::Multiple => {
                if named.is_empty() {
                    return Err(ls(
                        format!("« {key} » n’a pas d’option."),
                        format!("“{key}” has no options."),
                    ));
                }
                let names: HashSet<String> = named
                    .iter()
                    .map(|o| crate::macos::canonical(&o.name.text))
                    .collect();
                if names.len() != named.len() {
                    return Err(ls(
                        format!("« {key} » a deux options du même nom."),
                        format!("“{key}” has two options with the same name."),
                    ));
                }
                out.insert("type", "choice".into());
                if self.kind == Kind::Multiple {
                    out.insert("multiple", true.into());
                }
                let mut criteria = Map::new();
                for o in &named {
                    criteria.insert(
                        o.name.text.clone(),
                        if o.detail.text.is_empty() {
                            Value::Null
                        } else {
                            o.detail.text.as_str().into()
                        },
                    );
                }
                out.insert("criteria", Value::Object(criteria));
            }
            Kind::Score => {
                if !(2..=10).contains(&named.len()) {
                    return Err(l(
                        "Un score a de 2 à 10 niveaux.",
                        "A score has 2 to 10 levels.",
                    )
                    .into());
                }
                out.insert("type", "score".into());
                out.insert(
                    "criteria",
                    Value::Array(
                        named
                            .iter()
                            .map(|o| Value::from(o.name.text.as_str()))
                            .collect(),
                    ),
                );
            }
            Kind::Text | Kind::Date => {
                out.insert("type", self.kind.raw().into());
            }
            Kind::Number => {
                out.insert("type", "number".into());
                if !self.unit.text.is_empty() {
                    out.insert("unit", self.unit.text.as_str().into());
                }
            }
            Kind::Estimate => {
                let range = (
                    swift_double(&self.low.text.replace(',', ".")),
                    swift_double(&self.high.text.replace(',', ".")),
                );
                let (Some(low), Some(high)) = range else {
                    return Err(range_error(key));
                };
                if low.partial_cmp(&high) != Some(std::cmp::Ordering::Less) {
                    return Err(range_error(key));
                }
                out.insert("type", "number".into());
                out.insert("range", Value::Array(vec![number(low), number(high)]));
                let mut finite = low.is_finite() && high.is_finite();
                if !self.step.text.is_empty() {
                    match swift_double(&self.step.text.replace(',', ".")) {
                        Some(step) if step > 0.0 => {
                            finite &= step.is_finite();
                            out.insert("step", number(step));
                        }
                        _ => {
                            return Err(ls(
                                format!("« {key} » : le pas est un nombre positif."),
                                format!("“{key}”: the step is a positive number."),
                            ));
                        }
                    }
                }
                // The app raises writing an infinite value (JSONSerialization), right after this
                // question's checks: refused here at that point, with the range message.
                if !finite {
                    return Err(range_error(key));
                }
                if !self.unit.text.is_empty() {
                    out.insert("unit", self.unit.text.as_str().into());
                }
            }
            Kind::Box => {
                out.insert("type", "box".into());
            }
            Kind::Boxes => {
                out.insert("type", "boxes".into());
                if !self.max_boxes.text.is_empty() {
                    match swift_int(&self.max_boxes.text) {
                        Some(v) if (1..=16).contains(&v) => {
                            out.insert("max", v.into());
                        }
                        _ => {
                            return Err(ls(
                                format!("« {key} » : au plus 1 à 16 boîtes."),
                                format!("“{key}”: at most 1 to 16 boxes."),
                            ));
                        }
                    }
                }
            }
        }
        Ok(Value::Object(
            out.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        ))
    }
}

fn range_error(key: &str) -> String {
    ls(
        format!("« {key} » : l’intervalle va du bas au haut."),
        format!("“{key}”: the range runs low to high."),
    )
}

fn object<const N: usize>(pairs: [(&str, Value); N]) -> Value {
    Value::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// A whole double travels as an integer, as `JSONSerialization` writes it.
/// A `Double` the app stores: `JSONSerialization` writes it (`10`, `-0`, `0.10000000000000001`).
fn number(v: f64) -> Value {
    Value::from(v)
}

unsafe extern "C" {
    /// `strtod` in a given locale; a null locale is the C locale on Darwin (`LC_C_LOCALE`).
    fn strtod_l(
        s: *const libc::c_char,
        end: *mut *mut libc::c_char,
        locale: *mut libc::c_void,
    ) -> f64;
}

/// `Double(String)`: what `strtod` reads when it reads the whole text (no spaces, hexadecimal
/// floats included).
pub fn swift_double(text: &str) -> Option<f64> {
    if text.is_empty() || text.contains('\0') || text.starts_with(|c: char| c.is_ascii_whitespace())
    {
        return None;
    }
    let c = std::ffi::CString::new(text).ok()?;
    let mut end: *mut libc::c_char = std::ptr::null_mut();
    // SAFETY: a NUL-terminated string; strtod_l writes `end` inside it. The C locale reads "."
    // as the decimal point, as Swift does.
    let value = unsafe { strtod_l(c.as_ptr(), &mut end, std::ptr::null_mut()) };
    let read = end as usize - c.as_ptr() as usize;
    (read == text.len()).then_some(value)
}

/// `Int(String)`: an optional sign and ASCII digits, within 64 bits.
pub fn swift_int(text: &str) -> Option<i64> {
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// `trimmingCharacters(in: .whitespaces)`: spaces (Unicode Zs) and tabs.
pub fn trim_spaces(s: &str) -> &str {
    let space = |c: char| {
        c == '\t'
            || (c.is_whitespace()
                && !matches!(
                    c,
                    '\n' | '\u{0B}' | '\u{0C}' | '\r' | '\u{85}' | '\u{2028}' | '\u{2029}'
                ))
    };
    s.trim_matches(space)
}

/// `trimmingCharacters(in: .whitespacesAndNewlines)`.
pub fn trim_white(s: &str) -> &str {
    s.trim()
}

/// `DecisionMediaKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaKind {
    Image,
    Audio,
}

impl MediaKind {
    pub fn raw(self) -> &'static str {
        if self == MediaKind::Image {
            "image"
        } else {
            "audio"
        }
    }
}

/// `DecisionMediaItem`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Media {
    #[serde(default = "id")]
    pub id: String,
    pub kind: MediaKind,
    pub path: String,
    pub label: String,
}

/// `DecisionDraft`, saved under `decision.draft` as the app's `JSONEncoder` writes it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Draft {
    #[serde(with = "txt", default)]
    pub state: TextEdit,
    #[serde(rename = "stateIsJSON", default)]
    pub state_is_json: bool,
    #[serde(default)]
    pub media: Vec<Media>,
    #[serde(default)]
    pub questions: Vec<Question>,
}

impl Default for Draft {
    fn default() -> Draft {
        Draft {
            state: TextEdit::new(""),
            state_is_json: false,
            media: Vec::new(),
            questions: Vec::new(),
        }
    }
}

impl Draft {
    /// `DecisionDraft.example`.
    pub fn example() -> Draft {
        Draft {
            state: TextEdit::new(
                "I was charged twice and my parcel never arrived. Please refund one charge.",
            ),
            questions: vec![
                Question::new("refund", Kind::Noul, "Is the customer asking for a refund?"),
                Question::new("team", Kind::Choice, "Which team should handle this?").with_options(
                    &[
                        ("billing", "Charges, refunds, invoices"),
                        ("shipping", "Delivery and parcels"),
                        ("technical", "App or site faults"),
                    ],
                ),
                Question::new("urgency", Kind::Score, "How urgent is this ticket?")
                    .with_options(&[("low", ""), ("medium", ""), ("high", "")]),
            ],
            ..Draft::default()
        }
    }

    /// `DecisionDraft.invoice`: reads a vendor, an amount and a date.
    pub fn invoice() -> Draft {
        let mut total = Question::new("total", Kind::Number, "What is the total due?");
        total.unit = TextEdit::new("EUR");
        Draft {
            state: TextEdit::new(
                "Invoice 2026-118 from ACME SA, issued on 3 April 2026. Total due: 1,234.50 EUR within 30 days.",
            ),
            questions: vec![
                Question::new("vendor", Kind::Text, "Who issued the invoice?"),
                total,
                Question::new("issued", Kind::Date, "When was the invoice issued?"),
            ],
            ..Draft::default()
        }
    }

    /// `DecisionDraft.order`: a JSON state.
    pub fn order() -> Draft {
        Draft {
            state: TextEdit::new(
                "{\n  \"customer\": \"Lena\",\n  \"items\": [{\"name\": \"kettle\", \"price\": 39}, {\"name\": \"mug\", \"price\": 8}],\n  \"note\": \"Please deliver after 6 pm, nobody is home before.\"\n}",
            ),
            state_is_json: true,
            questions: vec![
                Question::new(
                    "timing",
                    Kind::Noul,
                    "Does the customer set a delivery time constraint?",
                ),
                Question::new("size", Kind::Choice, "How large is the order?")
                    .with_options(&[("small", "Under 50"), ("large", "50 or more")]),
            ],
            ..Draft::default()
        }
    }

    pub fn examples() -> [Example; 3] {
        [
            (l("Ticket de support", "Support ticket"), Draft::example),
            (l("Facture (lectures)", "Invoice (reads)"), Draft::invoice),
            (l("Commande en JSON", "Order as JSON"), Draft::order),
        ]
    }

    /// A state that starts like a JSON object or array and parses is sent as JSON.
    pub fn looks_like_json(text: &str) -> bool {
        let t = trim_white(text);
        (t.starts_with('{') || t.starts_with('[')) && json::parse(t.as_bytes(), false).is_ok()
    }

    /// The bridge request `{"state", "questions", "media"}`, with local paths (`request()`).
    pub fn request(&self) -> Result<Vec<u8>, String> {
        if self.questions.is_empty() {
            return Err(l(
                "Ajoutez au moins une question.",
                "Add at least one question.",
            )
            .into());
        }
        let names: Vec<&str> = self
            .questions
            .iter()
            .map(|q| trim_spaces(&q.name.text))
            .collect();
        // Swift strings compare by canonical equivalence: `é` and `e\u{301}` are one name.
        if names
            .iter()
            .map(|n| crate::macos::canonical(n))
            .collect::<HashSet<_>>()
            .len()
            != names.len()
        {
            return Err(l(
                "Deux questions portent le même nom.",
                "Two questions have the same name.",
            )
            .into());
        }
        let pictures = self
            .media
            .iter()
            .filter(|m| m.kind == MediaKind::Image)
            .count();
        if self.questions.iter().any(|q| q.kind.needs_picture()) && pictures != 1 {
            return Err(l(
                "Une question boîte lit exactement une image.",
                "A box question reads exactly one picture.",
            )
            .into());
        }
        let trimmed = trim_white(&self.state.text);
        if trimmed.is_empty() && self.media.is_empty() {
            return Err(l(
                "Donnez un état (texte) ou un média.",
                "Give a state (text) or a media item.",
            )
            .into());
        }
        let mut state = "null".to_string();
        if !trimmed.is_empty() {
            if self.state_is_json {
                if json::parse(trimmed.as_bytes(), true).is_err() {
                    return Err(l(
                        "L’état n’est pas du JSON valide.",
                        "The state is not valid JSON.",
                    )
                    .into());
                }
                // The text as written: d1 reads object keys in their order. Valid JSON has no raw
                // line break inside a string, so joining lines keeps one bridge line.
                state = trimmed.replace(['\r', '\n'], " ");
            } else {
                state = encode(&Value::from(self.state.text.as_str()));
            }
        }
        let mut text = format!("{{\"state\":{state},\"questions\":{{");
        for (i, q) in self.questions.iter().enumerate() {
            if i > 0 {
                text.push(',')
            }
            text += &encode(&Value::from(names[i]));
            text.push(':');
            text += &encode(&q.json()?);
        }
        text.push('}');
        if !self.media.is_empty() {
            let media: Vec<Value> = self
                .media
                .iter()
                .map(|m| {
                    object([
                        ("path", m.path.as_str().into()),
                        ("type", m.kind.raw().into()),
                    ])
                })
                .collect();
            text += ",\"media\":";
            text += &encode(&Value::Array(media));
        }
        text.push('}');
        Ok(text.into_bytes())
    }

    /// Whether running it needs a model that hears (`needsAudio` in `run()`).
    pub fn needs_audio(&self) -> bool {
        self.media.iter().any(|m| m.kind == MediaKind::Audio)
            || self.questions.iter().any(|q| q.spoken_path.is_some())
    }
}

/// `DecisionJSON.encode` on a value this port built: objects keep their key order (built
/// sorted, or in option order for criteria), scalars are written by `JSONSerialization`.
fn encode(v: &Value) -> String {
    match v {
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, v)| format!("{}:{}", json::scalar_string(k), encode(v)))
                .collect::<Vec<_>>()
                .join(",")
        ),
        Value::Array(a) => format!("[{}]", a.iter().map(encode).collect::<Vec<_>>().join(",")),
        scalar => json::scalar(scalar),
    }
}

// MARK: answers

/// `DecisionStudio.Outcome`.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// The answers that are objects, by question name.
    pub answers: Map<String, Value>,
    /// The request's question order, as the bridge writes the answers.
    pub order: Vec<String>,
    pub input_tokens: i64,
    pub elapsed_ms: f64,
    /// The result, pretty-printed with sorted keys.
    pub raw: String,
}

// `JSONSerialization` gives numbers and booleans as `NSNumber`, which `as?` bridges loosely:
// a boolean reads as 1 or 0, the numbers 0 and 1 read as booleans.

/// `as? Double`: a number, or a boolean as 1 or 0.
pub fn double(v: &Value) -> Option<f64> {
    match v {
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// `as? Int`: a whole number within 64 bits, or a boolean as 1 or 0.
pub fn int(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64()
                .filter(|f| {
                    f.fract() == 0.0
                        && (-9.223_372_036_854_776e18..9.223_372_036_854_776e18).contains(f)
                })
                .map(|f| f as i64)
        }),
        _ => None,
    }
}

/// `as? Bool`: a boolean, or the number 0 or 1.
pub fn boolean(v: &Value) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => match n.as_f64() {
            Some(0.0) => Some(false),
            Some(1.0) => Some(true),
            _ => None,
        },
        _ => None,
    }
}

/// `DecisionStudio.parse`.
pub fn parse(line: &[u8]) -> Result<Outcome, String> {
    let invalid = || l("Réponse du moteur invalide.", "Invalid engine answer.").to_string();
    // A line JSONSerialization cannot read throws its own message (`try`, not the guard).
    let event = json::parse(line, false)?;
    let value = event.value();
    let result = value
        .get("result")
        .and_then(Value::as_object)
        .ok_or_else(invalid)?;
    let answers = result
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(invalid)?;
    // The request's question order: the bridge writes answers in that order.
    let listed = object_keys(line, &["result", "answers"]);
    let mut rest: Vec<&String> = answers.keys().filter(|k| !listed.contains(*k)).collect();
    rest.sort_by(|a, b| json::swift_order(a, b));
    let order = listed
        .iter()
        .filter(|k| answers.contains_key(*k))
        .cloned()
        .chain(rest.into_iter().cloned())
        .collect();
    let input_tokens = result
        .get("usage")
        .and_then(Value::as_object)
        .and_then(|u| u.get("input_tokens"))
        .and_then(int)
        .unwrap_or(0);
    let raw = event
        .get("result")
        .and_then(|r| r.pretty_sorted())
        .unwrap_or_else(|| String::from_utf8_lossy(line).into_owned());
    Ok(Outcome {
        answers: answers
            .iter()
            .filter(|(_, v)| v.is_object())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
        order,
        input_tokens,
        elapsed_ms: value.get("elapsed_ms").and_then(double).unwrap_or(0.0),
        raw,
    })
}

/// `objectKeys(in:path:)`: the keys of the object at `path`, in the order the text writes them.
pub fn object_keys(bytes: &[u8], path: &[&str]) -> Vec<String> {
    struct Scan<'a> {
        b: &'a [u8],
        i: usize,
    }
    impl Scan<'_> {
        fn space(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], 9 | 10 | 13 | 32) {
                self.i += 1
            }
        }
        fn string(&mut self) -> Option<String> {
            if self.i >= self.b.len() || self.b[self.i] != b'"' {
                return None;
            }
            let start = self.i;
            self.i += 1;
            while self.i < self.b.len() && self.b[self.i] != b'"' {
                self.i += if self.b[self.i] == b'\\' { 2 } else { 1 }
            }
            self.i += 1;
            if self.i > self.b.len() {
                return None;
            }
            json::parse(&self.b[start..self.i], true)
                .ok()?
                .value()
                .as_str()
                .map(String::from)
        }
        fn skip_value(&mut self) {
            self.space();
            if self.i >= self.b.len() {
                return;
            }
            if self.b[self.i] == b'"' {
                self.string();
                return;
            }
            if matches!(self.b[self.i], b'{' | b'[') {
                let mut depth = 0i64;
                while self.i < self.b.len() {
                    match self.b[self.i] {
                        b'"' => {
                            self.string();
                            continue;
                        }
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => depth -= 1,
                        _ => {}
                    }
                    self.i += 1;
                    if depth == 0 {
                        return;
                    }
                }
                return;
            }
            while self.i < self.b.len() && !matches!(self.b[self.i], b',' | b'}' | b']') {
                self.i += 1
            }
        }
        /// One object's members; `body` returns true to descend into the member's value.
        fn members(&mut self, body: &mut dyn FnMut(&mut Self, String) -> bool) -> bool {
            self.space();
            if self.i >= self.b.len() || self.b[self.i] != b'{' {
                return false;
            }
            self.i += 1;
            loop {
                self.space();
                if self.i < self.b.len() && self.b[self.i] == b'}' {
                    self.i += 1;
                    return true;
                }
                let Some(key) = self.string() else {
                    return false;
                };
                self.space();
                if self.i >= self.b.len() || self.b[self.i] != b':' {
                    return false;
                }
                self.i += 1;
                if body(self, key) {
                    return true;
                }
                self.skip_value();
                self.space();
                if self.i < self.b.len() && self.b[self.i] == b',' {
                    self.i += 1
                }
            }
        }
    }
    fn descend(scan: &mut Scan, remaining: &[&str], keys: &mut Vec<String>) {
        if remaining.is_empty() {
            scan.members(&mut |_, k| {
                keys.push(k);
                false
            });
            return;
        }
        scan.members(&mut |scan, k| {
            if k != remaining[0] {
                return false;
            }
            descend(scan, &remaining[1..], keys);
            true
        });
    }
    let mut keys = Vec::new();
    descend(&mut Scan { b: bytes, i: 0 }, path, &mut keys);
    keys
}

/// `String(format:)` with one double, for `%g`, `%.1f` and `%.0f`.
pub fn c_format(spec: &str, value: f64) -> String {
    let format = std::ffi::CString::new(spec).unwrap_or_default();
    let mut buf = [0 as libc::c_char; 128];
    // SAFETY: the buffer and its length; one double for one conversion.
    let n = unsafe { libc::snprintf(buf.as_mut_ptr(), buf.len(), format.as_ptr(), value) };
    if n < 0 {
        return String::new();
    }
    // SAFETY: snprintf NUL-terminates within the buffer.
    unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn strings(v: Option<&Value>) -> Option<Vec<String>> {
    v?.as_array()?
        .iter()
        .map(|x| x.as_str().map(String::from))
        .collect()
}

/// `as? [String: String]`.
fn string_map(v: Option<&Value>) -> Option<Map<String, Value>> {
    let m = v?.as_object()?;
    m.values().all(Value::is_string).then(|| m.clone())
}

/// `as? [String: Double]`: an object whose values are all numbers.
pub fn number_map(v: Option<&Value>) -> Option<BTreeMap<String, f64>> {
    let m = v?.as_object()?;
    m.iter()
        .map(|(k, v)| double(v).map(|f| (k.clone(), f)))
        .collect()
}

/// `DecisionAnswerRow.headline`.
pub fn headline(answer: &Map<String, Value>) -> String {
    let get = |k: &str| answer.get(k);
    match get("type").and_then(Value::as_str) {
        Some("noul") => if get("noul").and_then(double).unwrap_or(0.0) >= 0.5 {
            l("oui", "yes")
        } else {
            l("non", "no")
        }
        .into(),
        Some("choice") => {
            if let Some(choices) = strings(get("choices")) {
                return if choices.is_empty() {
                    "—".into()
                } else {
                    choices.join(", ")
                };
            }
            get("choice").and_then(Value::as_str).unwrap_or("—").into()
        }
        Some("score") => {
            let level = get("score").and_then(double).unwrap_or(0.0) as i64;
            string_map(get("legend"))
                .and_then(|m| {
                    m.get(&level.to_string())
                        .and_then(Value::as_str)
                        .map(String::from)
                })
                .unwrap_or_else(|| level.to_string())
        }
        Some(kind @ ("number" | "text" | "date")) => {
            if kind == "number"
                && let (Some(interval), Some(value)) = (
                    get("interval").and_then(Value::as_array),
                    get("number").and_then(double),
                )
                && let Some(bounds) = interval.iter().map(double).collect::<Option<Vec<f64>>>()
                && bounds.len() >= 2
            {
                let unit = get("unit")
                    .and_then(Value::as_str)
                    .map(|u| format!(" {u}"))
                    .unwrap_or_default();
                return format!(
                    "{}  [{} – {}]{unit}",
                    c_format("%g", value),
                    c_format("%g", bounds[0]),
                    c_format("%g", bounds[1])
                );
            }
            match get("text").and_then(Value::as_str) {
                Some(t) => format!("« {t} »"),
                None => l("absent", "absent").into(),
            }
        }
        Some("box") => if number_map(get("box")).is_some() {
            l("trouvée", "found")
        } else {
            l("absente", "absent")
        }
        .into(),
        Some("boxes") => {
            let count = get("count").and_then(int).unwrap_or(0);
            format!(
                "{count}{}",
                if get("at_least").and_then(boolean) == Some(true) {
                    "+"
                } else {
                    ""
                }
            )
        }
        _ => String::new(),
    }
}

/// `probabilities()`: levels keep their order; options are listed most likely first.
pub fn probabilities(answer: &Map<String, Value>) -> Vec<(String, f64)> {
    let Some(raw) = answer.get("probabilities").and_then(Value::as_object) else {
        return Vec::new();
    };
    let legend = string_map(answer.get("legend"));
    let mut rows: Vec<(String, f64)> = raw
        .iter()
        .filter_map(|(k, v)| double(v).map(|f| (k.clone(), f)))
        .collect();
    if rows.iter().all(|(k, _)| swift_int(k).is_some()) {
        rows.sort_by_key(|(k, _)| swift_int(k).unwrap_or(0));
    } else {
        rows.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
    rows.into_iter()
        .map(|(k, v)| {
            (
                legend
                    .as_ref()
                    .and_then(|m| m.get(&k))
                    .and_then(Value::as_str)
                    .map(String::from)
                    .unwrap_or(k),
                v,
            )
        })
        .collect()
}

/// The options a choice picked, for the strong bars.
pub fn chosen(answer: &Map<String, Value>) -> HashSet<String> {
    let mut out: HashSet<String> = strings(answer.get("choices"))
        .unwrap_or_default()
        .into_iter()
        .collect();
    if let Some(c) = answer.get("choice").and_then(Value::as_str) {
        out.insert(c.to_string());
    }
    out
}

/// Every box the answers found, in question order, as `[left, top, right, bottom]` fractions.
pub fn boxes(outcome: &Outcome) -> Vec<[f64; 4]> {
    let corners = |m: BTreeMap<String, f64>| {
        ["left", "top", "right", "bottom"].map(|k| m.get(k).copied().unwrap_or(0.0))
    };
    outcome
        .order
        .iter()
        .filter_map(|name| outcome.answers.get(name).and_then(Value::as_object))
        .flat_map(|answer| {
            if let Some(b) = number_map(answer.get("box")) {
                return vec![corners(b)];
            }
            // `as? [[String: Any]]`: the list counts only when every item is an object.
            answer
                .get("boxes")
                .and_then(Value::as_array)
                .filter(|list| list.iter().all(Value::is_object))
                .map(|list| {
                    list.iter()
                        .filter_map(|x| number_map(x.get("box")).map(corners))
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect()
}

/// `highlighted(_:span:)`: up to 60 characters around the span, and the span's byte range in it.
pub fn excerpt(text: &str, span: (i64, i64)) -> (String, std::ops::Range<usize>) {
    let scalars: Vec<char> = text.chars().collect();
    let n = scalars.len() as i64;
    let start = span.0.clamp(0, n) as usize;
    let end = span.1.clamp(start as i64, n) as usize;
    let from = start.saturating_sub(60);
    let to = (end + 60).min(scalars.len());
    let before: String = scalars[from..start].iter().collect();
    let hit: String = scalars[start..end].iter().collect();
    let after: String = scalars[end..to].iter().collect();
    (
        format!("{before}{hit}{after}"),
        before.len()..before.len() + hit.len(),
    )
}

/// `String(format: "%.1f %%", value * 100)`.
pub fn percent(value: f64) -> String {
    c_format("%.1f %%", value * 100.0)
}

// MARK: models

/// `DecisionModelEntry`: a folder whose config records `d1_attention`.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub name: String,
    pub path: String,
    pub audio: bool,
    pub custom: bool,
}

impl Entry {
    /// `inspect(path:name:custom:)`.
    pub fn inspect(path: &str, name: Option<&str>, custom: bool) -> Option<Entry> {
        let path = file_url_path(path);
        let dir = Path::new(&path);
        let config: Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
        let config = config.as_object()?;
        if !config.contains_key("d1_attention") || !dir.join("quantization_config.json").exists() {
            return None;
        }
        Some(Entry {
            name: name.map(String::from).unwrap_or_else(|| {
                dir.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            }),
            audio: config.get("model_type").and_then(Value::as_str) == Some("lfm3_omni"),
            path,
            custom,
        })
    }

    /// The inputs it reads, in the model menu.
    pub fn inputs(&self) -> &'static str {
        if self.audio {
            l("texte, images, audio", "text, pictures, audio")
        } else {
            l("texte, images", "text, pictures")
        }
    }
}

/// `URL(fileURLWithPath:).path`: no trailing slash.
fn file_url_path(path: &str) -> String {
    let t = path.trim_end_matches('/');
    if t.is_empty() && path.starts_with('/') {
        "/".into()
    } else {
        t.to_string()
    }
}

// MARK: the bridge

/// `DecisionStudio.EngineState`.
#[derive(Clone, Debug, PartialEq)]
pub enum Engine {
    Idle,
    Loading,
    Ready,
    Failed(String),
}

/// `DecisionStudio.Capabilities`.
#[derive(Clone, Debug, PartialEq)]
pub struct Capabilities {
    pub model: String,
    pub images: bool,
    pub audio: bool,
    pub set_size: i64,
}

/// The Playground or the Server tab (`decision.tab`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Playground,
    Server,
}

/// What a running decision process sends the window.
#[derive(Clone, Debug, PartialEq)]
pub enum Out {
    Line(Vec<u8>),
    /// A line longer than the app's 96 MB bound.
    TooLong,
    Exited {
        status: i32,
        stderr: String,
    },
    /// The microphone answer (`AVCaptureDevice.requestAccess`), for this recording target.
    Microphone {
        granted: bool,
        target: Target,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub ticket: u64,
    pub out: Out,
}

/// What a recording fills: the state's media or a question's spoken instructions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    State,
    Question(String),
}

/// Who waits for the model: the Load button or a decision.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Waiter {
    Load,
    Run,
}

/// What waits for the chat model and the chat server to have gone (`await prepareForLoad`).
#[derive(Clone, Debug, PartialEq)]
enum Deferred {
    Load(String, Waiter),
    Server(String, i64, &'static str),
}

pub const LINE_LIMIT: usize = 96 * 1024 * 1024;
const ANSWER_TIMEOUT: f64 = 600.0;

/// One running `mlxl3 decide-bridge`.
struct Process {
    pid: u32,
    stdin: Option<ChildStdin>,
    exited: Arc<AtomicBool>,
}

impl Process {
    /// SIGTERM, then SIGKILL after 3 s if it is still there (`unload`).
    fn terminate(mut self, kill_later: bool) {
        self.stdin = None;
        if self.exited.load(Ordering::SeqCst) {
            return;
        }
        // SAFETY: a child of this process that has not been reaped (its reader waits for it).
        unsafe { libc::kill(self.pid as i32, libc::SIGTERM) };
        if !kill_later {
            return;
        }
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(3));
            if !self.exited.load(Ordering::SeqCst) {
                unsafe { libc::kill(self.pid as i32, libc::SIGKILL) };
            }
        });
    }
}

/// `DecisionStudio`'s state.
pub struct Studio {
    /// Loads and server starts waiting for the chat engine to leave memory.
    deferred: Vec<Deferred>,
    pub draft: Draft,
    /// The draft as last saved, to write only changes.
    saved: Option<Vec<u8>>,
    pub models: Vec<Entry>,
    pub selected: Option<String>,
    /// Folders the user added (`decision.folders`).
    pub folders: Vec<String>,
    pub engine: Engine,
    pub capabilities: Option<Capabilities>,
    pub running: bool,
    pub outcome: Option<Outcome>,
    pub error: Option<String>,
    pub tab: Tab,
    pub port: TextEdit,
    pub network: bool,
    pub server: LocalServer,
    pub show_raw: bool,
    pub show_log: bool,
    pub key_revealed: bool,
    pub recording: Option<Target>,
    recorder: Option<crate::macos::Recorder>,
    recording_path: Option<String>,
    /// Where imported and recorded media go (`DecisionMediaImport.folder`).
    pub media_dir: PathBuf,
    /// The engine to run; tests give a fake one (`executable`).
    pub executable: Option<PathBuf>,
    process: Option<Process>,
    loaded: Option<String>,
    ticket: u64,
    next_id: i64,
    /// The request in flight: its id and when it gives up.
    sent: Option<(i64, f64)>,
    /// The request a decision sends once the model is ready.
    job: Option<Vec<u8>>,
    ready_waiters: Vec<Waiter>,
    /// Waiters answered during this call, resumed once its state has settled (Swift resumes
    /// continuations after the current main-actor turn).
    settled: Vec<(Waiter, Result<(), String>)>,
    /// The draft changed since the last save check (`didSet`).
    touched: bool,
    /// The state text the JSON detection last saw (`onChange(of: draft.state)`).
    state_seen: String,
}

impl Default for Studio {
    fn default() -> Studio {
        Studio {
            deferred: Vec::new(),
            draft: Draft::example(),
            saved: None,
            models: Vec::new(),
            selected: None,
            folders: Vec::new(),
            engine: Engine::Idle,
            capabilities: None,
            running: false,
            outcome: None,
            error: None,
            tab: Tab::Playground,
            port: TextEdit::new("8100"),
            network: false,
            server: LocalServer::default(),
            show_raw: false,
            show_log: false,
            key_revealed: false,
            recording: None,
            recorder: None,
            recording_path: None,
            media_dir: media_folder(),
            executable: None,
            process: None,
            loaded: None,
            ticket: 0,
            next_id: 1,
            sent: None,
            job: None,
            ready_waiters: Vec::new(),
            settled: Vec::new(),
            touched: false,
            state_seen: String::new(),
        }
    }
}

/// `~/Library/Application Support/io.mlxl3.desktop/Decision/Media`.
pub fn media_folder() -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join("Library/Application Support/io.mlxl3.desktop/Decision/Media")
}

pub mod key {
    pub const DRAFT: &str = "decision.draft";
    pub const MODEL: &str = "decision.model";
    pub const FOLDERS: &str = "decision.folders";
    pub const TAB: &str = "decision.tab";
    pub const PORT: &str = "decision.server.port";
    pub const NETWORK: &str = "decision.server.network";
}

impl Studio {
    /// A load or a server start waits for the chat engine to leave memory.
    pub fn deferred_waiting(&self) -> bool {
        !self.deferred.is_empty()
    }

    /// `active`: a bridge process runs.
    pub fn active(&self) -> bool {
        self.process.is_some()
    }
    pub fn selected_model(&self) -> Option<&Entry> {
        self.models
            .iter()
            .find(|m| Some(&m.path) == self.selected.as_ref())
    }
    pub fn valid_port(&self) -> Option<u16> {
        swift_int(&self.port.text)
            .filter(|p| (1024..=65535).contains(p))
            .map(|p| p as u16)
    }

    /// The draft for a change: it is saved at the next check.
    pub fn draft_mut(&mut self) -> &mut Draft {
        self.touched = true;
        &mut self.draft
    }

    /// The saved draft (`init`): the state's kind is detected from its text since 2.0.7.
    pub fn restore(&mut self, data: Option<&[u8]>) {
        if let Some(mut d) = data.and_then(|d| serde_json::from_slice::<Draft>(d).ok()) {
            d.state_is_json = Draft::looks_like_json(&d.state.text);
            self.draft = d;
        }
        self.state_seen = self.draft.state.text.clone();
        self.saved = serde_json::to_vec(&self.draft).ok();
    }

    /// The draft's JSON when it changed since it was last saved (`persist`, on each change).
    pub fn draft_to_save(&mut self) -> Option<Vec<u8>> {
        let now = serde_json::to_vec(&self.draft).ok()?;
        if self.saved.as_ref() == Some(&now) {
            return None;
        }
        self.saved = Some(now.clone());
        Some(now)
    }

    fn resolve(&mut self, waiter: Waiter, result: Result<(), String>) {
        self.settled.push((waiter, result))
    }

    fn fail_all(&mut self, message: &str) {
        if self.sent.take().is_some() {
            self.resolve(Waiter::Run, Err(message.into()))
        }
        for w in std::mem::take(&mut self.ready_waiters) {
            self.resolve(w, Err(message.into()))
        }
    }

    /// `unload()`.
    pub fn unload(&mut self) {
        self.ticket += 1;
        // A load still waiting for the chat engine is cancelled with the others.
        for d in std::mem::take(&mut self.deferred) {
            if let Deferred::Load(_, w) = d {
                self.ready_waiters.push(w)
            }
        }
        self.fail_all(l("Moteur de décision arrêté.", "Decision engine stopped."));
        if let Some(p) = self.process.take() {
            p.terminate(true)
        }
        self.loaded = None;
        self.capabilities = None;
        self.engine = Engine::Idle;
    }

    /// `fail(_:)`.
    fn fail(&mut self, message: String) {
        let process = self.process.take();
        self.ticket += 1;
        self.fail_all(&message);
        self.engine = Engine::Failed(message);
        self.loaded = None;
        if let Some(p) = process {
            p.terminate(false)
        }
    }

    fn engine_path(&self) -> Option<PathBuf> {
        self.executable.clone().or_else(crate::engine::executable)
    }

    /// Starts `decide-bridge <path>`; its output comes back as [`Event::Decision`].
    fn spawn(&mut self, exe: &Path, path: &str, inbox: &Inbox) -> Result<(), String> {
        let mut child = Command::new(exe)
            .args(["decide-bridge", path])
            .current_dir(crate::engine::working_directory(exe))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        let (stdout, mut stderr, stdin) = (
            child.stdout.take().unwrap(),
            child.stderr.take().unwrap(),
            child.stdin.take(),
        );
        let (pid, ticket) = (child.id(), self.ticket);
        let exited = Arc::new(AtomicBool::new(false));
        let tail = Arc::new(Mutex::new(String::new()));
        let err_thread = {
            let tail = tail.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 4096];
                while let Ok(n) = stderr.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let mut t = tail.lock().unwrap();
                    t.push_str(&String::from_utf8_lossy(&buf[..n]));
                    let chars = t.chars().count();
                    if chars > 4000 {
                        *t = t.chars().skip(chars - 4000).collect()
                    }
                }
            })
        };
        let (inbox, flag) = (inbox.clone(), exited.clone());
        std::thread::Builder::new()
            .name("mlxl3-decide".into())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = Vec::new();
                while let Ok(buf) = reader.fill_buf() {
                    if buf.is_empty() {
                        break;
                    }
                    let (chunk, used) = match buf.iter().position(|&b| b == b'\n') {
                        Some(i) => (&buf[..i], i + 1),
                        None => (buf, buf.len()),
                    };
                    let ended = used > chunk.len();
                    line.extend_from_slice(chunk);
                    reader.consume(used);
                    if line.len() > LINE_LIMIT {
                        inbox.push(Event::Decision(Message {
                            ticket,
                            out: Out::TooLong,
                        }));
                        break;
                    }
                    if ended {
                        inbox.push(Event::Decision(Message {
                            ticket,
                            out: Out::Line(std::mem::take(&mut line)),
                        }))
                    }
                }
                drop(reader);
                let status = child
                    .wait()
                    .map(|s| {
                        use std::os::unix::process::ExitStatusExt;
                        s.code().or(s.signal()).unwrap_or(-1)
                    })
                    .unwrap_or(-1);
                flag.store(true, Ordering::SeqCst);
                let _ = err_thread.join();
                let stderr = tail.lock().unwrap().clone();
                inbox.push(Event::Decision(Message {
                    ticket,
                    out: Out::Exited { status, stderr },
                }));
            })
            .map_err(|e| e.to_string())?;
        self.process = Some(Process { pid, stdin, exited });
        Ok(())
    }
}

// MARK: media

/// `DecisionMediaImport.destination(extension:)`: a new file in the media folder.
pub fn destination(dir: &Path, ext: &str) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    Ok(dir.join(format!("{}.{ext}", crate::store::uuid())))
}

fn last_component(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string())
}

/// `DecisionMediaImport.prepare`: pictures as PNG, JPEG or WebP (others converted to PNG), any
/// other file as a 16-bit PCM WAV (`normalizedAudio`).
pub fn prepare_media(path: &str, dir: &Path) -> Result<Media, String> {
    let label = last_component(path);
    let ext = Path::new(path)
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if crate::macos::conforms(&ext, "public.image") {
        if ["public.png", "public.jpeg", "org.webmproject.webp"]
            .iter()
            .any(|t| crate::macos::conforms(&ext, t))
        {
            return Ok(Media {
                id: id(),
                kind: MediaKind::Image,
                path: path.to_string(),
                label,
            });
        }
        let Some(png) = crate::macos::png_data(path) else {
            return Err(l("Image illisible.", "Unreadable picture.").into());
        };
        let out = destination(dir, "png")?;
        std::fs::write(&out, png).map_err(|e| e.to_string())?;
        return Ok(Media {
            id: id(),
            kind: MediaKind::Image,
            path: out.display().to_string(),
            label,
        });
    }
    let out = crate::macos::normalized_audio(path, &ext, || destination(dir, "wav"))?;
    Ok(Media {
        id: id(),
        kind: MediaKind::Audio,
        path: out,
        label,
    })
}

/// Standard base64, for `data:` URLs.
pub fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

impl Draft {
    /// `serverBody()`: the draft as an HTTP request body, media inlined as `data:` URLs.
    pub fn server_body(&self) -> Result<String, String> {
        let data = self.request()?;
        let parsed = json::parse(&data, false)?;
        let Value::Object(object) = parsed.value() else {
            return Ok(String::new());
        };
        let inline = |item: &Value| -> Result<Value, String> {
            let (Some(kind), Some(path)) = (
                item.get("type").and_then(Value::as_str),
                item.get("path").and_then(Value::as_str),
            ) else {
                return Ok(item.clone());
            };
            let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
            let ext = Path::new(path)
                .extension()
                .map(|e| e.to_string_lossy().into_owned())
                .unwrap_or_default();
            let mime = if kind == "audio" {
                "audio/wav".to_string()
            } else {
                crate::macos::mime_type(&ext).unwrap_or_else(|| "image/png".into())
            };
            Ok(object_value([
                ("type", kind.into()),
                (
                    "url",
                    format!("data:{mime};base64,{}", base64(&bytes)).into(),
                ),
            ]))
        };
        let names: Vec<&str> = self
            .questions
            .iter()
            .map(|q| trim_spaces(&q.name.text))
            .collect();
        let state = parsed
            .get("state")
            .map_or_else(|| "null".to_string(), |s| s.swift_encoded());
        let mut text = format!("{{\"state\":{state},\"questions\":{{");
        for (i, q) in self.questions.iter().enumerate() {
            if i > 0 {
                text.push(',')
            }
            let mut json = q.json()?;
            if let Some(spoken) = object
                .get("questions")
                .and_then(|qs| qs.get(names[i]))
                .and_then(|q| q.get("instructions"))
                .filter(|v| v.is_object())
            {
                json["instructions"] = inline(spoken)?;
            }
            text += &format!("{}:{}", encode(&Value::from(names[i])), encode(&json));
        }
        text.push('}');
        if let Some(Value::Array(media)) = object.get("media") {
            let inlined: Vec<Value> = media.iter().map(inline).collect::<Result<_, _>>()?;
            text += &format!(",\"media\":{}", encode(&Value::Array(inlined)));
        }
        Ok(text + "}")
    }
}

fn object_value<const N: usize>(pairs: [(&str, Value); N]) -> Value {
    object(pairs)
}

// MARK: the window's side

/// The workspace pages (Models and Settings return to the last of them).
/// A mode of the sidebar; Models, Settings and Images open above one.
pub fn is_mode(page: Page) -> bool {
    !matches!(page, Page::Models | Page::Settings | Page::Image)
}

impl State {
    fn decision_resolve_now(&mut self) {
        while !self.decision.settled.is_empty() {
            for (waiter, result) in std::mem::take(&mut self.decision.settled) {
                match (waiter, result) {
                    (Waiter::Load, Ok(())) => {}
                    (Waiter::Load, Err(m)) => {
                        if !matches!(self.decision.engine, Engine::Failed(_)) {
                            self.decision.error = Some(m)
                        }
                    }
                    (Waiter::Run, Err(m)) => {
                        self.decision.error = Some(m);
                        self.decision.running = false;
                        self.decision.job = None
                    }
                    (Waiter::Run, Ok(())) => self.decision_send(),
                }
            }
        }
    }

    /// `prepareForLoad` (`releaseChatModelForDecision`): the chat server and the chat model
    /// leave memory first; true once both have gone.
    fn release_chat_model_for_decision(&mut self) -> bool {
        if self.serve.server.active() {
            self.serve.server.stop()
        }
        if self.bridge.is_some()
            || !matches!(self.engine, crate::EngineState::Idle)
            || self.generating()
        {
            self.eject()
        }
        self.chat_released()
    }

    fn chat_released(&mut self) -> bool {
        self.bridges_gone() && !self.serve.server.active()
    }

    /// Runs the loads and server starts that waited for the chat engine.
    pub fn decision_after_release(&mut self) {
        if self.decision.deferred.is_empty() || !self.chat_released() {
            return;
        }
        for d in std::mem::take(&mut self.decision.deferred) {
            match d {
                Deferred::Load(path, waiter) => self.decision_spawn(path, waiter),
                Deferred::Server(path, port, host) => {
                    self.decision_launch_server(&path, port, host)
                }
            }
        }
        self.decision_resolve_now();
    }

    /// `load()`: the selected model, loaded once; `waiter` goes on when it is ready.
    fn decision_load(&mut self, waiter: Waiter) {
        let d = &mut self.decision;
        let Some(path) = d.selected.clone() else {
            d.resolve(
                waiter,
                Err(l(
                    "Choisissez un modèle de décision.",
                    "Choose a decision model.",
                )
                .into()),
            );
            return;
        };
        if d.loaded.as_deref() == Some(path.as_str()) && d.process.is_some() {
            if d.engine == Engine::Ready {
                d.resolve(waiter, Ok(()))
            } else {
                d.ready_waiters.push(waiter)
            }
            return;
        }
        d.unload();
        if d.server.active() {
            d.server.stop()
        }
        if !self.release_chat_model_for_decision() {
            self.decision.deferred.push(Deferred::Load(path, waiter));
            return;
        }
        self.decision_spawn(path, waiter);
    }

    /// The rest of `load()`, once the chat engine has gone.
    fn decision_spawn(&mut self, path: String, waiter: Waiter) {
        let d = &mut self.decision;
        let (Some(exe), Some(inbox)) = (d.engine_path(), self.inbox.clone()) else {
            let m = l("Moteur Trellis introuvable.", "Trellis engine not found.").to_string();
            d.engine = Engine::Failed(m.clone());
            d.resolve(waiter, Err(m));
            return;
        };
        d.loaded = Some(path.clone());
        d.engine = Engine::Loading;
        d.capabilities = None;
        match d.spawn(&exe, &path, &inbox) {
            Ok(()) => d.ready_waiters.push(waiter),
            Err(e) => {
                d.loaded = None;
                d.engine = Engine::Failed(e.clone());
                d.resolve(waiter, Err(e))
            }
        }
    }

    /// The request once the model is ready (`run()` after `load()`, then `send`).
    fn decision_send(&mut self) {
        let d = &mut self.decision;
        let Some(request) = d.job.take() else {
            d.running = false;
            return;
        };
        let fail = |d: &mut Studio, m: String| {
            d.error = Some(m);
            d.running = false
        };
        if let Some(c) = &d.capabilities
            && d.draft.needs_audio()
            && !c.audio
        {
            return fail(
                d,
                l(
                    "Ce modèle ne prend pas l’audio : choisissez d1-Omni.",
                    "This model takes no audio: choose d1-Omni.",
                )
                .into(),
            );
        }
        let Some(stdin) = d.process.as_mut().and_then(|p| p.stdin.as_mut()) else {
            return fail(d, l("Moteur non chargé.", "Engine not loaded.").into());
        };
        let id = d.next_id;
        d.next_id += 1;
        let mut line = format!("{{\"id\":{id},\"request\":").into_bytes();
        line.extend_from_slice(&request);
        line.extend_from_slice(b"}\n");
        if line.len() > LINE_LIMIT {
            return fail(
                d,
                l("Requête trop grande (96 Mo).", "Request too large (96 MB).").into(),
            );
        }
        d.sent = Some((id, self.clock + ANSWER_TIMEOUT));
        if let Err(e) = stdin.write_all(&line).and_then(|_| stdin.flush()) {
            d.sent = None;
            fail(d, e.to_string())
        }
    }

    /// `run()`: decides with the draft, loading the selected model when needed.
    pub fn decision_run(&mut self) {
        if self.decision.running {
            return;
        }
        match self.decision.draft.request() {
            Err(e) => {
                self.decision.error = Some(e);
                return;
            }
            Ok(r) => self.decision.job = Some(r),
        }
        self.decision.error = None;
        self.decision.running = true;
        self.decision_load(Waiter::Run);
        self.decision_resolve_now();
    }

    /// Whether Décider (and ⌘↩) can run now.
    pub fn decision_can_run(&self) -> bool {
        !self.decision.running && self.decision.selected.is_some() && !self.decision.server.active()
    }

    /// `loadSelected()`: the Load button.
    pub fn decision_load_selected(&mut self) {
        if self.decision.selected.is_none() || self.decision.server.active() {
            return;
        }
        self.decision.error = None;
        self.decision_load(Waiter::Load);
        self.decision_resolve_now();
    }

    /// `unload()`, the eject button.
    pub fn decision_unload(&mut self) {
        self.decision.unload();
        self.decision_resolve_now()
    }

    /// `selectedPath`'s setter: saved, and the loaded model leaves when another is chosen.
    pub fn decision_select(&mut self, path: Option<String>) {
        if let Some(d) = &self.defaults {
            match &path {
                Some(p) => d.set_string(key::MODEL, p),
                None => d.remove(key::MODEL),
            }
        }
        self.decision.selected = path;
        if self.decision.selected != self.decision.loaded {
            self.decision.unload()
        }
        self.decision_resolve_now();
    }

    /// `refresh(registered:)`: decision models among the registered ones, then added folders.
    pub fn decision_refresh(&mut self) {
        let mut found: Vec<Entry> = self
            .models
            .iter()
            .filter_map(|m| Entry::inspect(&m.path, Some(&m.name), false))
            .collect();
        for path in self.decision.folders.clone() {
            if !found.iter().any(|e| e.path == path)
                && let Some(e) = Entry::inspect(&path, None, true)
            {
                found.push(e)
            }
        }
        let keep = self
            .decision
            .selected
            .as_ref()
            .is_some_and(|s| found.iter().any(|e| &e.path == s));
        let first = found.first().map(|e| e.path.clone());
        self.decision.models = found;
        if !keep {
            self.decision_select(first)
        }
    }

    /// `addFolder(_:registered:)`.
    pub fn decision_add_folder(&mut self, path: &str) -> bool {
        let Some(entry) = Entry::inspect(path, None, true) else {
            self.decision.error = Some(
                l(
                    "Ce dossier n’est pas un modèle de décision EXL3 (config sans d1_attention).",
                    "This folder is not an EXL3 decision model (no d1_attention in its config).",
                )
                .into(),
            );
            return false;
        };
        if !self.decision.folders.contains(&entry.path) {
            self.decision.folders.push(entry.path.clone())
        }
        if let Some(d) = &self.defaults {
            d.set_strings(key::FOLDERS, &self.decision.folders)
        }
        self.decision_refresh();
        self.decision_select(Some(entry.path));
        self.decision.error = None;
        true
    }

    /// `removeFolder(_:registered:)`.
    pub fn decision_remove_folder(&mut self, path: &str) {
        self.decision.folders.retain(|f| f != path);
        if let Some(d) = &self.defaults {
            d.set_strings(key::FOLDERS, &self.decision.folders)
        }
        if self.decision.selected.as_deref() == Some(path) {
            self.decision_select(None)
        }
        self.decision_refresh();
    }

    /// `open(path:)`: a model opened from the library or the menu, loaded now.
    pub fn decision_open(&mut self, path: &str) {
        if self.decision.selected.as_deref() != Some(path) {
            self.decision_select(Some(path.to_string()))
        }
        self.decision_load_selected();
    }

    /// `addQuestion(_:)`: named `q<n>`, the first free number from the count.
    pub fn decision_add_question(&mut self, kind: Kind) {
        let names: HashSet<String> = self
            .decision
            .draft
            .questions
            .iter()
            .map(|q| q.name.text.clone())
            .collect();
        let mut index = self.decision.draft.questions.len() + 1;
        while names.contains(&format!("q{index}")) {
            index += 1
        }
        let mut q = Question::new(&format!("q{index}"), kind, "");
        if kind.uses_options() {
            q.options = vec![Opt::new("a", ""), Opt::new("b", "")]
        }
        self.decision.draft_mut().questions.push(q);
    }

    pub fn decision_question(&mut self, id: &str) -> Option<&mut Question> {
        self.decision
            .draft_mut()
            .questions
            .iter_mut()
            .find(|q| q.id == id)
    }

    /// The Examples menu: the draft replaced, the answers cleared (`clearOutcome`).
    pub fn decision_example(&mut self, draft: Draft) {
        *self.decision.draft_mut() = draft;
        self.decision.outcome = None;
        self.decision.error = None;
    }

    /// `importMedia(_:spokenFor:)`.
    pub fn decision_import(&mut self, paths: &[String], spoken_for: Option<&str>) {
        for path in paths {
            let result = prepare_media(path, &self.decision.media_dir).and_then(|item| {
                let d = &mut self.decision;
                d.touched = true;
                if let Some(q) = spoken_for
                    && let Some(question) = d.draft.questions.iter_mut().find(|x| x.id == q)
                {
                    if item.kind != MediaKind::Audio {
                        return Err(l(
                            "Une question parlée est un clip audio.",
                            "A spoken question is an audio clip.",
                        )
                        .to_string());
                    }
                    question.spoken_path = Some(item.path);
                } else {
                    if d.draft.media.len() >= 8 {
                        return Err(l("8 médias au plus.", "At most 8 media items.").to_string());
                    }
                    d.draft.media.push(item);
                }
                Ok(())
            });
            self.decision.error = result.err();
        }
    }

    /// `toggleRecording(for:)`: starts after the microphone answer; a second press stops.
    pub fn decision_toggle_recording(&mut self, question: Option<String>) {
        let target = question.map_or(Target::State, Target::Question);
        if let Some(current) = self.decision.recording.clone() {
            self.decision_stop_recording(true);
            if current == target {
                return;
            }
        }
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        crate::macos::request_microphone(Box::new(move |granted| {
            inbox.push(Event::Decision(Message {
                ticket: 0,
                out: Out::Microphone { granted, target },
            }))
        }));
    }

    fn decision_microphone(&mut self, granted: bool, target: Target) {
        if !granted {
            self.decision.error = Some(
                l(
                    "Accès au micro refusé (Réglages Système › Confidentialité).",
                    "Microphone access denied (System Settings › Privacy).",
                )
                .into(),
            );
            return;
        }
        let started = destination(&self.decision.media_dir, "wav").and_then(|url| {
            let path = url.display().to_string();
            crate::macos::Recorder::start(&path).map(|r| (r, path))
        });
        match started {
            Ok((recorder, path)) => {
                self.decision.recorder = Some(recorder);
                self.decision.recording_path = Some(path);
                self.decision.recording = Some(target)
            }
            Err(e) => self.decision.error = Some(e),
        }
    }

    /// `stopRecording(keep:)`: a kept clip joins the state's media or becomes the question.
    pub fn decision_stop_recording(&mut self, keep: bool) {
        let d = &mut self.decision;
        let (Some(recorder), Some(path)) = (d.recorder.take(), d.recording_path.take()) else {
            return;
        };
        recorder.stop();
        let target = d.recording.take();
        if !keep {
            return;
        }
        let label = format!(
            "{} {}",
            l("Enregistrement", "Recording"),
            crate::macos::short_time()
        );
        d.touched = true;
        match target {
            Some(Target::State) => d.draft.media.push(Media {
                id: id(),
                kind: MediaKind::Audio,
                path,
                label,
            }),
            Some(Target::Question(q)) => {
                if let Some(question) = d.draft.questions.iter_mut().find(|x| x.id == q) {
                    question.spoken_path = Some(path)
                }
            }
            None => {}
        }
    }

    /// `shutdown()`: leaving the mode frees the decision model and stops its server.
    pub fn decision_shutdown(&mut self) {
        self.decision_stop_recording(false);
        self.decision.unload();
        self.decision.server.stop();
        self.decision_resolve_now();
    }

    /// `startServer(port:network:)`.
    pub fn decision_start_server(&mut self) {
        let Some(path) = self.decision.selected.clone() else {
            self.decision.error = Some(
                l(
                    "Choisissez un modèle de décision.",
                    "Choose a decision model.",
                )
                .into(),
            );
            return;
        };
        let port = self.decision.valid_port().map_or(0, i64::from);
        self.decision.unload();
        self.decision_resolve_now();
        let host = if self.decision.network {
            "0.0.0.0"
        } else {
            "127.0.0.1"
        };
        if !self.release_chat_model_for_decision() {
            self.decision
                .deferred
                .push(Deferred::Server(path, port, host));
            return;
        }
        self.decision_launch_server(&path, port, host);
    }

    fn decision_launch_server(&mut self, path: &str, port: i64, host: &str) {
        let (exe, inbox, now) = (self.decision.engine_path(), self.inbox.clone(), self.clock);
        if let Some(inbox) = inbox {
            self.decision
                .server
                .start_decision(path, port, host, exe, &inbox, now)
        }
    }

    /// Copy a curl request: the body in a file beside the media, the command for the pasteboard.
    pub fn decision_curl(&mut self) -> Option<String> {
        let (Some(port), Some(key)) = (
            self.decision.server.port,
            self.decision.server.api_key.clone(),
        ) else {
            return None;
        };
        let written = self.decision.draft.server_body().and_then(|body| {
            let file = destination(&self.decision.media_dir, "json")?;
            std::fs::write(&file, body).map_err(|e| e.to_string())?;
            Ok(file)
        });
        match written {
            Ok(file) => Some(format!(
                "curl -s -H 'Authorization: Bearer {key}' -H 'Content-Type: application/json' --data-binary @'{}' http://127.0.0.1:{port}/v1/decide",
                file.display()
            )),
            Err(e) => {
                self.decision.error = Some(e);
                None
            }
        }
    }

    /// A line or the end of the bridge, or the microphone's answer.
    pub fn decision_event(&mut self, m: Message) {
        if let Out::Microphone { granted, target } = m.out {
            return self.decision_microphone(granted, target);
        }
        if m.ticket != self.decision.ticket {
            return;
        }
        match m.out {
            Out::Line(bytes) => self.decision_line(&bytes),
            Out::TooLong => self.decision.fail(
                l(
                    "Réponse du moteur trop longue.",
                    "Engine response too long.",
                )
                .into(),
            ),
            Out::Exited { status, stderr } => {
                let detail = stderr.trim();
                let message = if detail.is_empty() {
                    ls(
                        format!("Le moteur de décision s’est arrêté ({status})."),
                        format!("The decision engine exited ({status})."),
                    )
                } else {
                    let n = detail.chars().count();
                    detail.chars().skip(n.saturating_sub(1200)).collect()
                };
                self.decision.fail(message);
            }
            Out::Microphone { .. } => {}
        }
        self.decision_resolve_now();
    }

    /// `handle(_:)`.
    fn decision_line(&mut self, bytes: &[u8]) {
        let Some(Value::Object(event)) = json::parse(bytes, false).ok().map(|o| o.value()) else {
            return;
        };
        let Some(kind) = event.get("type").and_then(Value::as_str) else {
            return;
        };
        let message = event
            .get("message")
            .and_then(Value::as_str)
            .map(String::from);
        let d = &mut self.decision;
        match kind {
            "ready" => {
                d.capabilities = Some(Capabilities {
                    model: event
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .into(),
                    images: event.get("images").and_then(boolean).unwrap_or(false),
                    audio: event.get("audio").and_then(boolean).unwrap_or(false),
                    set_size: event.get("set_size").and_then(int).unwrap_or(16),
                });
                d.engine = Engine::Ready;
                for w in std::mem::take(&mut d.ready_waiters) {
                    d.resolve(w, Ok(()))
                }
            }
            "result" | "error" => {
                let id = event.get("id").and_then(int);
                if let (Some(id), Some((sent, _))) = (id, d.sent)
                    && id == sent
                {
                    d.sent = None;
                    d.running = false;
                    if kind == "result" {
                        match parse(bytes) {
                            Ok(o) => d.outcome = Some(o),
                            Err(e) => d.error = Some(e),
                        }
                    } else {
                        d.error = Some(message.unwrap_or_else(|| {
                            l("Échec de la décision.", "Decision failed.").into()
                        }));
                    }
                } else if kind == "error" && d.engine == Engine::Loading {
                    d.fail(message.unwrap_or_else(|| "load failed".into()));
                }
            }
            _ => {}
        }
    }

    /// The 10-minute answer limit and the server's readiness limit; the time left.
    pub fn decision_tick(&mut self) -> Option<f64> {
        let now = self.clock;
        let mut left = self.decision.server.tick(now);
        if let Some((_, deadline)) = self.decision.sent {
            if now >= deadline {
                self.decision.sent = None;
                self.decision.resolve(
                    Waiter::Run,
                    Err(l("Pas de réponse après 10 min.", "No answer after 10 min.").into()),
                );
                self.decision_resolve_now();
            } else {
                left = Some(left.map_or(deadline - now, |l: f64| l.min(deadline - now)));
            }
        }
        left
    }

    /// Follows the page: entering the mode lists its models; leaving it for Agent frees the
    /// decision model and stops its server (`selectMode`).
    pub fn decision_follow_page(&mut self) {
        if !is_mode(self.page) || self.page == self.mode {
            return;
        }
        let old = std::mem::replace(&mut self.mode, self.page);
        if self.page == Page::Decision {
            self.decision_refresh()
        }
        if self.page == Page::Agent
            && (old == Page::Decision || self.decision.active() || self.decision.server.active())
        {
            self.decision_shutdown()
        }
    }

    /// The saved Decision settings (`DecisionStudio.init`, its `@AppStorage`).
    pub fn decision_load_preferences(&mut self, d: &crate::defaults::Defaults) {
        self.decision.restore(d.data(key::DRAFT).as_deref());
        self.decision.selected = d.string(key::MODEL);
        self.decision.folders = d.strings(key::FOLDERS).unwrap_or_default();
        self.decision.tab = if d.string(key::TAB).as_deref() == Some("server") {
            Tab::Server
        } else {
            Tab::Playground
        };
        self.decision.port = TextEdit::new(d.string(key::PORT).unwrap_or_else(|| "8100".into()));
        self.decision.network = d.bool(key::NETWORK).unwrap_or(false);
    }

    /// Writes the draft and the port when they changed (`persist`, `@AppStorage`).
    pub fn decision_sync_preferences(&mut self) {
        let st = &mut self.decision;
        let draft = if std::mem::take(&mut st.touched) {
            if st.draft.state.text != st.state_seen {
                st.state_seen = st.draft.state.text.clone();
                st.draft.state_is_json = Draft::looks_like_json(&st.state_seen);
            }
            st.draft_to_save()
        } else {
            None
        };
        let Some(d) = &self.defaults else { return };
        if let Some(data) = draft {
            d.set_data(key::DRAFT, &data)
        }
        if d.string(key::PORT).as_deref() != Some(self.decision.port.text.as_str())
            && !(self.decision.port.text == "8100" && !d.has(key::PORT))
        {
            d.set_string(key::PORT, &self.decision.port.text)
        }
    }

    pub fn decision_set_tab(&mut self, tab: Tab) {
        self.decision.tab = tab;
        if let Some(d) = &self.defaults {
            d.set_string(
                key::TAB,
                if tab == Tab::Server {
                    "server"
                } else {
                    "playground"
                },
            )
        }
    }

    pub fn decision_set_network(&mut self, on: bool) {
        self.decision.network = on;
        if let Some(d) = &self.defaults {
            d.set_bool(key::NETWORK, on)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Event, Inbox};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn q(name: &str, kind: Kind, text: &str) -> Question {
        Question::new(name, kind, text)
    }
    fn draft(state: &str, questions: Vec<Question>) -> Draft {
        Draft {
            state: TextEdit::new(state),
            questions,
            ..Draft::default()
        }
    }
    fn request(d: &Draft) -> Result<String, String> {
        d.request().map(|b| String::from_utf8(b).unwrap())
    }

    #[test]
    fn a_request_is_checked_in_the_swift_order() {
        let none = draft("x", vec![]);
        assert_eq!(
            request(&none).unwrap_err(),
            l(
                "Ajoutez au moins une question.",
                "Add at least one question."
            )
        );
        let twins = draft(
            "",
            vec![q(" a", Kind::Noul, "?"), q("a\t", Kind::Text, "?")],
        );
        assert_eq!(
            request(&twins).unwrap_err(),
            l(
                "Deux questions portent le même nom.",
                "Two questions have the same name."
            )
        );
        // The box check comes before the empty state.
        let boxes = draft("", vec![q("b", Kind::Box, "?")]);
        assert_eq!(
            request(&boxes).unwrap_err(),
            l(
                "Une question boîte lit exactement une image.",
                "A box question reads exactly one picture."
            )
        );
        let empty = draft(" \n ", vec![q("a", Kind::Noul, "?")]);
        assert_eq!(
            request(&empty).unwrap_err(),
            l(
                "Donnez un état (texte) ou un média.",
                "Give a state (text) or a media item."
            )
        );
        let mut bad = draft("{\"a\":", vec![q("a", Kind::Noul, "?")]);
        bad.state_is_json = true;
        assert_eq!(
            request(&bad).unwrap_err(),
            l(
                "L’état n’est pas du JSON valide.",
                "The state is not valid JSON."
            )
        );
    }

    #[test]
    fn a_request_keeps_option_order_and_sorts_other_keys() {
        let mut d = Draft::example();
        d.media.push(Media {
            id: "m".into(),
            kind: MediaKind::Image,
            path: "/p/a.png".into(),
            label: "a".into(),
        });
        let text = request(&d).unwrap();
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            v["state"],
            "I was charged twice and my parcel never arrived. Please refund one charge."
        );
        let team = text.find("\"team\"").unwrap();
        let (b, s, t) = (
            text[team..].find("billing").unwrap(),
            text[team..].find("shipping").unwrap(),
            text[team..].find("technical").unwrap(),
        );
        assert!(b < s && s < t, "criteria keep the option order: {text}");
        assert_eq!(
            v["questions"]["refund"],
            serde_json::json!({"type": "noul", "instructions": "Is the customer asking for a refund?"})
        );
        assert_eq!(
            v["media"],
            serde_json::json!([{"path": "/p/a.png", "type": "image"}])
        );
        // Inside a question, keys are sorted.
        let refund = &text[text.find("\"refund\"").unwrap()..];
        assert!(refund.find("\"instructions\"").unwrap() < refund.find("\"type\"").unwrap());
        // Questions keep their draft order.
        assert!(
            text.find("\"refund\"").unwrap() < team && team < text.find("\"urgency\"").unwrap()
        );
    }

    #[test]
    fn a_json_state_is_sent_as_written_on_one_line() {
        let mut d = draft(
            "{\"b\": 1,\n \"a\": [1,\r\n2]}",
            vec![q("a", Kind::Noul, "?")],
        );
        d.state_is_json = true;
        let text = request(&d).unwrap();
        assert!(
            text.starts_with("{\"state\":{\"b\": 1,  \"a\": [1,  2]},"),
            "{text}"
        );
        assert!(!text.contains('\n'));
    }

    #[test]
    fn swift_number_parsing_is_strict() {
        assert_eq!(swift_double("1.5"), Some(1.5));
        assert_eq!(swift_double("1e3"), Some(1000.0));
        assert_eq!(swift_double("-0x10"), Some(-16.0));
        for bad in ["", " 1", "1 ", "1,5", "1.5x", "abc"] {
            assert_eq!(swift_double(bad), None, "{bad:?}")
        }
        assert!(swift_double("inf").is_some_and(f64::is_infinite));
        assert_eq!(swift_int("+7"), Some(7));
        assert_eq!(swift_int("-0"), Some(0));
        for bad in ["", "+", "1.0", " 1", "١"] {
            assert_eq!(swift_int(bad), None, "{bad:?}")
        }
        assert_eq!(swift_int("9223372036854775808"), None);
    }

    #[test]
    fn canonically_equal_names_are_the_same_name() {
        let twins = draft(
            "x",
            vec![q("é", Kind::Noul, "?"), q("e\u{301}", Kind::Noul, "?")],
        );
        assert_eq!(
            request(&twins).unwrap_err(),
            l(
                "Deux questions portent le même nom.",
                "Two questions have the same name."
            )
        );
        let choice = q("c", Kind::Choice, "?").with_options(&[("é", ""), ("e\u{301}", "")]);
        assert_eq!(
            choice.json().unwrap_err(),
            ls(
                "« c » a deux options du même nom.".into(),
                "“c” has two options with the same name.".into()
            )
        );
        // Different letters stay apart.
        assert!(
            q("c", Kind::Choice, "?")
                .with_options(&[("é", ""), ("e", "")])
                .json()
                .is_ok()
        );
    }

    #[test]
    fn names_trim_spaces_but_not_line_breaks() {
        assert_eq!(trim_spaces(" \t\u{a0}\u{3000}a b\u{2009} "), "a b");
        for kept in [
            "\na",
            "a\n",
            "\u{2028}a",
            "a\u{85}",
            "\u{b}a",
            "\u{c}a",
            "\ra",
        ] {
            assert_eq!(trim_spaces(kept), kept, "{kept:?}")
        }
        assert_eq!(trim_white(" \n\u{2028}a\u{85}\r"), "a");
    }

    #[test]
    fn estimates_and_boxes_check_their_fields() {
        let mut e = q("e", Kind::Estimate, "?");
        e.low = TextEdit::new("-inf");
        assert!(
            e.json().is_err(),
            "an infinite bound is refused (Swift would crash)"
        );
        e.low = TextEdit::new("10");
        assert!(e.json().is_err(), "the range runs low to high");
        e.low = TextEdit::new("0,5");
        e.step = TextEdit::new("0");
        assert!(e.json().is_err());
        e.step = TextEdit::new("");
        let v = e.json().unwrap();
        assert_eq!(
            v,
            serde_json::json!({"type": "number", "instructions": "?", "range": [0.5, 10.0]})
        );
        assert_eq!(
            encode(&v),
            r#"{"instructions":"?","range":[0.5,10],"type":"number"}"#
        );
        e.low = TextEdit::new("-0");
        assert_eq!(
            encode(&e.json().unwrap()["range"]),
            "[-0,10]",
            "a negative zero stays a double"
        );
        e.step = TextEdit::new("2.5");
        assert_eq!(e.json().unwrap()["step"], 2.5);
        let mut b = q("b", Kind::Boxes, "?");
        for (max, ok) in [
            ("", true),
            ("1", true),
            ("16", true),
            ("0", false),
            ("17", false),
            ("x", false),
        ] {
            b.max_boxes = TextEdit::new(max);
            assert_eq!(b.json().is_ok(), ok, "{max:?}");
        }
    }

    fn answer(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn answers_read_as_the_swift_rows_do() {
        let line = br#"{"type":"result","id":1,"elapsed_ms":12.5,"result":{"answers":{"z":{"type":"noul","noul":0.2},"a":3,
            "s":{"type":"score","score":2.0,"probabilities":{"10":0.1,"2":0.7,"1":0.2},"legend":{"2":"high"}}},"usage":{"input_tokens":40}}}"#;
        let o = parse(line).unwrap();
        assert_eq!(o.input_tokens, 40);
        assert_eq!(o.elapsed_ms, 12.5);
        assert!(
            !o.answers.contains_key("a"),
            "non-object answers are left out"
        );
        assert_eq!(
            headline(o.answers["z"].as_object().unwrap()),
            l("non", "no")
        );
        let s = o.answers["s"].as_object().unwrap();
        assert_eq!(headline(s), "high");
        let p: Vec<String> = probabilities(s).into_iter().map(|(k, _)| k).collect();
        assert_eq!(
            p,
            ["1", "high", "10"],
            "levels sort by number, labelled by the legend"
        );
        assert_eq!(
            parse(b"{}").unwrap_err(),
            l("Réponse du moteur invalide.", "Invalid engine answer.")
        );
        let c = answer(
            serde_json::json!({"type": "choice", "probabilities": {"b": 0.4, "a": 0.4, "c": 0.2}, "choices": []}),
        );
        assert_eq!(headline(&c), "—");
        assert_eq!(
            probabilities(&c)
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
        let n = answer(
            serde_json::json!({"type": "number", "number": 1234.5, "interval": [1000, 1500.25], "unit": "EUR"}),
        );
        assert_eq!(headline(&n), "1234.5  [1000 – 1500.25] EUR");
        assert_eq!(
            headline(&answer(
                serde_json::json!({"type": "boxes", "count": 3, "at_least": true})
            )),
            "3+"
        );
        assert_eq!(percent(0.9624), "96.2 %");
    }

    #[test]
    fn an_excerpt_cuts_on_characters_and_marks_the_span() {
        let text = format!("{}café {}", "é".repeat(70), "x".repeat(70));
        let (cut, range) = excerpt(&text, (70, 74));
        assert_eq!(&cut[range.clone()], "café");
        // 60 characters on each side, no ellipsis (`highlighted(_:span:)`).
        assert_eq!(cut, format!("{}café {}", "é".repeat(60), "x".repeat(59)));
        let (whole, r) = excerpt("abc", (1, 2));
        assert_eq!((whole.as_str(), &whole[r]), ("abc", "b"));
        // A span past the end is clamped.
        let (_, r) = excerpt("abc", (2, 99));
        assert_eq!(r.len(), 1);
    }

    // MARK: The bridge, against `tests/fake-decision-engine.py`.

    fn fake() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fake-decision-engine.py")
            .canonicalize()
            .unwrap()
    }
    fn state(model: &str) -> State {
        let mut s = State::default();
        s.accel.dry_run = true;
        s.inbox = Some(Inbox::new(Arc::new(|| {})));
        s.page = Page::Decision;
        s.mode = Page::Decision;
        s.decision.executable = Some(fake());
        s.decision.media_dir =
            std::env::temp_dir().join(format!("mlxl3-rune-decision-{}", std::process::id()));
        s.decision.models = vec![Entry {
            name: model.into(),
            path: format!("/fake/{model}"),
            audio: model.contains("omni"),
            custom: false,
        }];
        s.decision.selected = Some(format!("/fake/{model}"));
        s
    }
    /// Applies events until `done` holds; fails after 10 s.
    fn pump(s: &mut State, done: impl Fn(&State) -> bool) {
        let start = Instant::now();
        while !done(s) {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "timed out: engine {:?}, error {:?}",
                s.decision.engine,
                s.decision.error
            );
            for e in s.inbox.as_ref().unwrap().drain() {
                s.apply(e)
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A 16-bit mono PCM WAV of `frames` silent samples at 16 kHz.
    fn wav16(path: &Path, frames: u32) {
        let data = frames * 2;
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        for v in [
            16u32.to_le_bytes(),
            [1, 0, 1, 0],
            16_000u32.to_le_bytes(),
            32_000u32.to_le_bytes(),
            [2, 0, 16, 0],
        ] {
            b.extend_from_slice(&v)
        }
        b.extend_from_slice(b"data");
        b.extend_from_slice(&data.to_le_bytes());
        b.resize(b.len() + data as usize, 0);
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn imports_fill_the_draft_up_to_eight_items() {
        let mut s = state("d1-test");
        let dir = s.decision.media_dir.with_extension("in");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let clip = dir.join("clip.wav");
        wav16(&clip, 1600);
        let picture = dir.join("photo.webp");
        std::fs::write(&picture, b"webp bytes").unwrap();
        let text = dir.join("notes.txt");
        std::fs::write(&text, b"hello").unwrap();
        let (clip, picture, text) = (
            clip.display().to_string(),
            picture.display().to_string(),
            text.display().to_string(),
        );
        s.decision.draft = draft("x", vec![q("a", Kind::Noul, "?")]);
        s.decision_import(std::slice::from_ref(&clip), None);
        assert_eq!(s.decision.error, None);
        let m = &s.decision.draft.media[0];
        assert_eq!(
            (m.kind, m.path.as_str(), m.label.as_str()),
            (MediaKind::Audio, clip.as_str(), "clip.wav"),
            "a 16-bit WAV passes through"
        );
        assert!(s.decision.touched);
        s.decision_import(std::slice::from_ref(&text), None);
        assert_eq!(
            s.decision.error.as_deref(),
            Some(l("Fichier audio illisible.", "Unreadable audio file."))
        );
        // A later success clears the message, as `error = nil` does.
        s.decision_import(std::slice::from_ref(&picture), None);
        assert_eq!(s.decision.error, None);
        assert_eq!(s.decision.draft.media[1].kind, MediaKind::Image);
        s.decision_import(&vec![picture.clone(); 7], None);
        assert_eq!(s.decision.draft.media.len(), 8);
        assert_eq!(
            s.decision.error.as_deref(),
            Some(l("8 médias au plus.", "At most 8 media items."))
        );
        // A spoken question takes a clip, never a picture.
        let id = s.decision.draft.questions[0].id.clone();
        s.decision_import(std::slice::from_ref(&picture), Some(&id));
        assert_eq!(
            s.decision.error.as_deref(),
            Some(l(
                "Une question parlée est un clip audio.",
                "A spoken question is an audio clip."
            ))
        );
        s.decision_import(std::slice::from_ref(&clip), Some(&id));
        assert_eq!(
            s.decision.draft.questions[0].spoken_path.as_deref(),
            Some(clip.as_str())
        );
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&s.decision.media_dir);
    }

    #[test]
    fn the_draft_and_server_settings_are_saved_in_the_apps_keys() {
        let domain = format!("io.mlxl3.rune.test.{}.decision", std::process::id());
        let d = crate::defaults::Defaults::open(&domain).unwrap();
        let mut s = state("d1-test");
        s.decision_load_preferences(&d);
        assert_eq!(
            s.decision.draft.questions.len(),
            3,
            "a fresh draft is the example"
        );
        assert_eq!(
            (
                s.decision.port.text.as_str(),
                s.decision.network,
                s.decision.tab
            ),
            ("8100", false, Tab::Playground)
        );
        s.defaults = Some(d);
        s.decision_sync_preferences();
        let d = s.defaults.as_ref().unwrap();
        assert!(
            !d.has(key::DRAFT) && !d.has(key::PORT),
            "nothing changed, nothing written"
        );
        s.decision.draft_mut().state = TextEdit::new("{\"a\": 1}");
        s.decision.port = TextEdit::new("8200");
        s.decision_sync_preferences();
        assert!(
            s.decision.draft.state_is_json,
            "the state kind follows the text"
        );
        s.decision_set_tab(Tab::Server);
        s.decision_set_network(true);
        s.decision_select(Some("/fake/d1-test".into()));
        let d = s.defaults.take().unwrap();
        let mut again = state("d1-test");
        again.decision_load_preferences(&d);
        assert_eq!(again.decision.draft.state.text, "{\"a\": 1}");
        assert!(again.decision.draft.state_is_json);
        assert_eq!(
            again
                .decision
                .draft
                .questions
                .iter()
                .map(|q| q.name.text.as_str())
                .collect::<Vec<_>>(),
            ["refund", "team", "urgency"]
        );
        assert_eq!(
            (
                again.decision.port.text.as_str(),
                again.decision.network,
                again.decision.tab
            ),
            ("8200", true, Tab::Server)
        );
        assert_eq!(again.decision.selected.as_deref(), Some("/fake/d1-test"));
        d.remove_domain();
    }

    #[test]
    fn a_run_loads_the_model_then_answers() {
        let mut s = state("d1-test");
        s.decision.draft = Draft::example();
        assert!(s.decision_can_run());
        s.decision_run();
        assert!(s.decision.running && s.decision.engine == Engine::Loading);
        assert!(!s.decision_can_run());
        pump(&mut s, |s| !s.decision.running);
        assert_eq!(s.decision.error, None);
        assert_eq!(s.decision.engine, Engine::Ready);
        assert_eq!(
            s.decision
                .capabilities
                .as_ref()
                .map(|c| (c.images, c.audio, c.set_size)),
            Some((true, false, 16))
        );
        let o = s.decision.outcome.clone().unwrap();
        assert_eq!(o.order, ["refund", "team", "urgency"]);
        assert_eq!(headline(o.answers["team"].as_object().unwrap()), "billing");
        assert_eq!(
            headline(o.answers["urgency"].as_object().unwrap()),
            "medium"
        );
        // A second run reuses the loaded process.
        let pid = s.decision.process.as_ref().unwrap().pid;
        s.decision_run();
        assert!(s.decision.running && s.decision.engine == Engine::Ready);
        pump(&mut s, |s| !s.decision.running);
        assert_eq!(s.decision.process.as_ref().unwrap().pid, pid);
        s.decision_unload();
        assert_eq!(s.decision.engine, Engine::Idle);
        assert!(s.decision.process.is_none());
    }

    #[test]
    fn an_engine_error_names_the_question_and_keeps_the_model() {
        let mut s = state("d1-test");
        s.decision.draft = draft("x", vec![q("fail", Kind::Noul, "?")]);
        s.decision_run();
        pump(&mut s, |s| !s.decision.running);
        assert_eq!(
            s.decision.error.as_deref(),
            Some("question 'fail': unsupported")
        );
        assert_eq!(s.decision.engine, Engine::Ready);
        assert!(s.decision.outcome.is_none());
    }

    #[test]
    fn a_crash_fails_the_run_with_its_status() {
        let mut s = state("d1-test");
        s.decision.draft = draft("x", vec![q("crash", Kind::Noul, "?")]);
        s.decision_run();
        pump(&mut s, |s| !s.decision.running);
        let m = ls(
            "Le moteur de décision s’est arrêté (9).".into(),
            "The decision engine exited (9).".into(),
        );
        assert_eq!(s.decision.engine, Engine::Failed(m.clone()));
        assert_eq!(s.decision.error, Some(m));
        assert!(s.decision.process.is_none());
    }

    #[test]
    fn a_broken_model_reports_the_engine_stderr() {
        let mut s = state("d1-broken");
        s.decision_load_selected();
        pump(&mut s, |s| matches!(s.decision.engine, Engine::Failed(_)));
        assert_eq!(
            s.decision.engine,
            Engine::Failed("checkpoint has no safetensors weights".into())
        );
        // A load failure is shown by the model bar, not as a second error.
        assert_eq!(s.decision.error, None);
    }

    #[test]
    fn audio_needs_a_model_that_hears() {
        let mut s = state("d1-test");
        let mut d = draft("", vec![q("a", Kind::Noul, "?")]);
        d.media.push(Media {
            id: "m".into(),
            kind: MediaKind::Audio,
            path: "/x/a.wav".into(),
            label: "a".into(),
        });
        s.decision.draft = d.clone();
        s.decision_run();
        pump(&mut s, |s| !s.decision.running);
        assert_eq!(
            s.decision.error.as_deref(),
            Some(l(
                "Ce modèle ne prend pas l’audio : choisissez d1-Omni.",
                "This model takes no audio: choose d1-Omni."
            ))
        );
        let mut s = state("d1-omni");
        s.decision.draft = d;
        s.decision_run();
        pump(&mut s, |s| !s.decision.running);
        assert_eq!(s.decision.error, None);
        assert!(s.decision.outcome.is_some());
    }

    #[test]
    fn choosing_another_model_unloads_and_late_output_is_ignored() {
        let mut s = state("d1-test");
        s.decision_load_selected();
        pump(&mut s, |s| s.decision.engine == Engine::Ready);
        let old = s.decision.ticket;
        s.decision.models.push(Entry {
            name: "d1-other".into(),
            path: "/fake/d1-other".into(),
            audio: false,
            custom: false,
        });
        s.decision_select(Some("/fake/d1-other".into()));
        assert_eq!(s.decision.engine, Engine::Idle);
        assert!(s.decision.process.is_none() && s.decision.loaded.is_none());
        // Output from the old process carries the old ticket.
        s.apply(Event::Decision(Message {
            ticket: old,
            out: Out::Line(br#"{"type":"ready"}"#.to_vec()),
        }));
        assert_eq!(s.decision.engine, Engine::Idle);
    }

    #[test]
    fn leaving_for_agent_stops_the_mode_but_models_and_settings_keep_it() {
        let mut s = state("d1-test");
        s.decision_load_selected();
        pump(&mut s, |s| s.decision.engine == Engine::Ready);
        s.page = Page::Models;
        s.decision_follow_page();
        assert_eq!(
            s.decision.engine,
            Engine::Ready,
            "the model manager is an overlay"
        );
        s.close_models();
        assert_eq!(s.page, Page::Decision);
        s.page = Page::Agent;
        s.decision_follow_page();
        assert_eq!(s.decision.engine, Engine::Idle);
        assert!(s.decision.process.is_none());
    }

    #[test]
    fn the_server_starts_with_a_fresh_key_and_stops() {
        // A wrapper sets the argv log for this engine only (the tests run in parallel).
        let dir =
            std::env::temp_dir().join(format!("mlxl3-rune-decision-serve-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (log, wrapper) = (dir.join("argv.log"), dir.join("engine"));
        std::fs::write(
            &wrapper,
            format!(
                "#!/bin/sh\nMLXL3_FAKE_DECISION_LOG='{}' exec '{}' \"$@\"\n",
                log.display(),
                fake().display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(
            &wrapper,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        let mut s = state("d1-test");
        s.decision.executable = Some(wrapper);
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        s.decision.port = TextEdit::new(port.to_string());
        s.decision.tab = Tab::Server;
        s.decision_start_server();
        assert!(s.decision.server.active() && s.decision.server.busy);
        assert!(!s.decision_can_run());
        pump(&mut s, |s| s.decision.server.running);
        assert_eq!(s.decision.server.port, Some(port));
        let key = s.decision.server.api_key.clone().unwrap();
        assert_eq!(key.len(), 36);
        let curl = s.decision_curl().unwrap();
        assert!(
            curl.contains(&format!("http://127.0.0.1:{port}/v1/decide")) && curl.contains(&key),
            "{curl}"
        );
        let argv: Vec<String> = serde_json::from_str(
            std::fs::read_to_string(&log)
                .unwrap()
                .lines()
                .last()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            argv,
            [
                "decide-serve",
                "/fake/d1-test",
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--api-key-stdin"
            ]
        );
        assert!(
            !argv.iter().any(|a| a.contains(&key)),
            "the key is never on the command line"
        );
        let asked = Instant::now();
        s.decision.server.stop();
        pump(&mut s, |s| !s.decision.server.active());
        // SIGTERM ends it; the SIGKILL fallback waits 3 s.
        assert!(
            asked.elapsed() < Duration::from_secs(2),
            "stopped by SIGTERM, not the fallback: {:?}",
            asked.elapsed()
        );
        assert!(!s.decision.server.running);
        assert_eq!(s.decision.server.error, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Differential check against `DecisionStudio.swift` compiled as an oracle: run with
    /// `MLXL3_DECISION_ORACLE=<cases.jsonl>` (and `MLXL3_DECISION_REREAD=<out.jsonl>` to write
    /// this port's saved drafts back for the Swift side to decode).
    #[test]
    #[ignore = "needs the Swift oracle's cases"]
    fn swift_oracle() {
        let Ok(path) = std::env::var("MLXL3_DECISION_ORACLE") else {
            panic!("MLXL3_DECISION_ORACLE is not set")
        };
        let text = std::fs::read_to_string(path).unwrap();
        let (mut counts, mut failures) = (BTreeMap::<&str, usize>::new(), Vec::<String>::new());
        let mut reread = String::new();
        let file_error = |m: &str| {
            m.contains("couldn’t be opened")
                || m.contains("pu être ouvert")
                || m.contains("No such file")
        };
        for line in text.lines() {
            let c: Value = serde_json::from_str(line).unwrap();
            crate::i18n::set_french(c["fr"].as_bool().unwrap());
            let i = c["i"].as_i64().unwrap();
            let mut fail = |what: &str, got: String, want: String| {
                failures.push(format!("#{i} {what}\n  rust:  {got}\n  swift: {want}"))
            };
            if let Some(draft) = c["draft"].as_str() {
                let mut studio = Studio::default();
                studio.restore(Some(draft.as_bytes()));
                let d = studio.draft.clone();
                *counts.entry("drafts").or_default() += 1;
                if Draft::looks_like_json(&d.state.text) != c["looks"].as_bool().unwrap() {
                    fail(
                        "looksLikeJSON",
                        Draft::looks_like_json(&d.state.text).to_string(),
                        c["looks"].to_string(),
                    );
                }
                let got = d.request().map(|b| String::from_utf8(b).unwrap());
                match (&got, c["request"].as_object().unwrap()) {
                    (Err(_), want) if want.contains_key("crash") => {
                        *counts.entry("swift traps, port refuses").or_default() += 1
                    }
                    (Ok(g), _) if c["request"].get("crash").is_some() => {
                        fail("request (Swift traps)", g.clone(), "trap".into())
                    }
                    (Ok(g), want) if want.get("ok").and_then(Value::as_str) == Some(g) => {
                        *counts.entry("requests").or_default() += 1
                    }
                    (Err(g), want) if want.get("err").and_then(Value::as_str) == Some(g) => {
                        *counts.entry("request errors").or_default() += 1
                    }
                    (g, _) => fail("request", format!("{g:?}"), c["request"].to_string()),
                }
                if let Some(want) = c.get("server").and_then(Value::as_object) {
                    match (d.server_body(), want) {
                        (Ok(g), w) if w.get("ok").and_then(Value::as_str) == Some(g.as_str()) => {
                            *counts.entry("server bodies").or_default() += 1
                        }
                        (Err(g), w) if w.get("err").and_then(Value::as_str) == Some(g.as_str()) => {
                            *counts.entry("server errors").or_default() += 1
                        }
                        (Err(_), w)
                            if w.get("err").and_then(Value::as_str).is_some_and(file_error) =>
                        {
                            *counts
                                .entry("server file errors (wording differs)")
                                .or_default() += 1
                        }
                        (g, _) => fail(
                            "serverBody",
                            format!("{g:?}"),
                            Value::Object(want.clone()).to_string(),
                        ),
                    }
                }
                let saved = serde_json::to_string(&d).unwrap();
                reread += &serde_json::to_string(&serde_json::json!({"i": i, "fr": c["fr"], "draft": saved, "request": match &got {
                    Ok(g) => serde_json::json!({"ok": g}), Err(e) => serde_json::json!({"err": e}) }})).unwrap();
                reread.push('\n');
            } else if let Some(line) = c["line"].as_str() {
                let want = &c["parse"];
                match parse(line.as_bytes()) {
                    Err(e) if want["err"].as_str() == Some(e.as_str()) => {
                        *counts.entry("parse errors").or_default() += 1
                    }
                    Err(e) => fail("parse", e, want.to_string()),
                    Ok(o) => {
                        let w = &want["ok"];
                        let order: Vec<String> =
                            serde_json::from_value(w["order"].clone()).unwrap_or_default();
                        if want.get("ok").is_none() {
                            fail("parse", format!("{:?}", o.order), want.to_string());
                            continue;
                        }
                        if o.order != order {
                            fail("order", format!("{:?}", o.order), w["order"].to_string())
                        }
                        if Some(o.input_tokens) != w["tokens"].as_i64() {
                            fail(
                                "input_tokens",
                                o.input_tokens.to_string(),
                                w["tokens"].to_string(),
                            )
                        }
                        if Some(o.elapsed_ms) != w["ms"].as_f64() {
                            fail("elapsed_ms", o.elapsed_ms.to_string(), w["ms"].to_string())
                        }
                        if Some(o.raw.as_str()) != w["raw"].as_str() {
                            fail("raw", o.raw.clone(), w["raw"].as_str().unwrap_or("").into())
                        }
                        let rows = w["rows"].as_object().unwrap();
                        let mine: Vec<&String> = o
                            .order
                            .iter()
                            .filter(|n| o.answers.get(*n).is_some_and(Value::is_object))
                            .collect();
                        if mine.len() != rows.len() {
                            fail(
                                "answer rows",
                                format!("{mine:?}"),
                                format!("{:?}", rows.keys().collect::<Vec<_>>()),
                            )
                        }
                        for (name, row) in rows {
                            let Some(Value::Object(a)) = o.answers.get(name) else {
                                fail("answer", name.clone(), row.to_string());
                                continue;
                            };
                            if Some(headline(a).as_str()) != row["h"].as_str() {
                                fail(
                                    &format!("headline {name}"),
                                    headline(a),
                                    row["h"].to_string(),
                                )
                            }
                            let p = probabilities(a);
                            let want: Vec<(String, f64)> = row["p"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|x| {
                                    (x[0].as_str().unwrap().to_string(), x[1].as_f64().unwrap())
                                })
                                .collect();
                            if p != want {
                                fail(
                                    &format!("probabilities {name}"),
                                    format!("{p:?}"),
                                    format!("{want:?}"),
                                )
                            }
                            let mut chosen: Vec<String> = chosen(a).into_iter().collect();
                            chosen.sort();
                            if serde_json::json!(chosen) != row["c"] {
                                fail(
                                    &format!("chosen {name}"),
                                    format!("{chosen:?}"),
                                    row["c"].to_string(),
                                )
                            }
                            *counts.entry("answer rows").or_default() += 1;
                        }
                        *counts.entry("parsed lines").or_default() += 1;
                    }
                }
            } else {
                let text = c["text"].as_str().unwrap();
                let span = c["span"].as_array().unwrap();
                let (cut, r) =
                    excerpt(text, (span[0].as_i64().unwrap(), span[1].as_i64().unwrap()));
                let got = serde_json::json!([&cut[..r.start], &cut[r.clone()], &cut[r.end..]]);
                if got != c["pieces"] {
                    fail("excerpt", got.to_string(), c["pieces"].to_string())
                } else {
                    *counts.entry("excerpts").or_default() += 1
                }
            }
        }
        crate::i18n::set_french(true);
        if let Ok(out) = std::env::var("MLXL3_DECISION_REREAD") {
            std::fs::write(out, reread).unwrap()
        }
        eprintln!("oracle: {counts:?}");
        for f in failures.iter().take(25) {
            eprintln!("{f}")
        }
        for f in &failures {
            eprintln!("KIND {}", f.lines().next().unwrap_or(""))
        }
        assert!(failures.is_empty(), "{} differences", failures.len());
    }

    /// `DecisionMediaImport.prepare` against the Swift app's own, compiled with its folder moved:
    /// `MLXL3_DECISION_MEDIA=<swift.jsonl>` and `MLXL3_DECISION_MEDIA_IN=<folder>`.
    #[test]
    #[ignore = "needs the Swift media oracle's output"]
    fn media_oracle() {
        let (Ok(results), Ok(input)) = (
            std::env::var("MLXL3_DECISION_MEDIA"),
            std::env::var("MLXL3_DECISION_MEDIA_IN"),
        ) else {
            panic!("set MLXL3_DECISION_MEDIA and MLXL3_DECISION_MEDIA_IN")
        };
        let out =
            std::env::temp_dir().join(format!("mlxl3-rune-media-oracle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let (mut same, mut failures) = (0, Vec::new());
        for line in std::fs::read_to_string(results).unwrap().lines() {
            let want: Value = serde_json::from_str(line).unwrap();
            let name = want["name"].as_str().unwrap();
            let path = format!("{input}/{name}");
            match prepare_media(&path, &out) {
                Err(e) if want["err"].as_str() == Some(e.as_str()) => same += 1,
                Err(e) => failures.push(format!("{name}: rust error {e:?}, swift {want}")),
                Ok(m) => {
                    let kind = match m.kind {
                        MediaKind::Image => "image",
                        MediaKind::Audio => "audio",
                    };
                    let passthrough = m.path == path;
                    if Some(kind) != want["kind"].as_str()
                        || Some(m.label.as_str()) != want["label"].as_str()
                        || Some(passthrough) != want["same"].as_bool()
                    {
                        failures.push(format!(
                            "{name}: rust {kind} {:?} passthrough {passthrough}, swift {want}",
                            m.label
                        ));
                        continue;
                    }
                    if !passthrough {
                        assert!(
                            m.path.starts_with(&out.display().to_string()),
                            "written in the media folder: {}",
                            m.path
                        );
                        let (mine, theirs) = (
                            std::fs::read(&m.path).unwrap(),
                            std::fs::read(want["out"].as_str().unwrap()).unwrap(),
                        );
                        if mine != theirs {
                            failures.push(format!(
                                "{name}: output bytes differ ({} vs {})",
                                mine.len(),
                                theirs.len()
                            ));
                            continue;
                        }
                    }
                    same += 1;
                }
            }
        }
        let _ = std::fs::remove_dir_all(&out);
        eprintln!("media oracle: {same} identical");
        assert!(failures.is_empty(), "{failures:#?}");
    }
}
