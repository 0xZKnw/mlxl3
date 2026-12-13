//! Image generation, after `ImageGeneration.swift`: Qwen-Image-2.1 (Turbo or Base) through the
//! app's Python worker (`Image21/render.py`, prepared by `uv`), the model's discovery,
//! folder choice and verified download, the edit reference, cancellation, the saved history
//! and the usage count. The page is `image_view.rs`.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rune::TextEdit;

use crate::State;
use crate::engine::{Event, Inbox};
use crate::i18n::{l, ls};
use crate::image_store::{self as store, Stop};
pub use crate::image_store::{Catalog, History, Record, Size, Usage, Variant};

pub mod key {
    pub const VARIANT: &str = "image21Variant";
    pub const BASE_FOLDER: &str = "image21ModelDirectory";
    pub const TURBO_FOLDER: &str = "image21TurboModelDirectory";
    pub const AUTOSAVE: &str = crate::prefs::key::AUTOSAVE_IMAGES;
}

/// `ImageEditReference.size` and `maximumInputBytes`.
pub const EDIT_SIZE: i64 = 512;
pub const MAX_INPUT_BYTES: u64 = 32 * 1024 * 1024;

// MARK: hardware (`Image21Hardware`)

/// Qwen Image needs an Apple M5 GPU and macOS 26.3 or later with TensorOps.
pub fn supports(gpu: Option<&str>, os: (i64, i64), disabled: bool) -> bool {
    if disabled || !(os.0 > 26 || (os.0 == 26 && os.1 >= 3)) {
        return false;
    }
    gpu.is_some_and(|g| g == "Apple M5" || g.starts_with("Apple M5 "))
}

pub fn supports_low_memory(gpu: Option<&str>, memory: u64) -> bool {
    gpu == Some("Apple M5") && memory == 24 * 1024 * 1024 * 1024
}

/// `Image21Hardware.available` and `lowMemoryAvailable`, read once.
pub fn hardware() -> (bool, bool) {
    static HW: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *HW.get_or_init(|| {
        let gpu = crate::macos::gpu_name();
        let available = supports(
            gpu.as_deref(),
            crate::macos::os_version(),
            std::env::var_os("MLXL3_DISABLE_TENSOR_OPS").is_some(),
        );
        (
            available,
            available && supports_low_memory(gpu.as_deref(), crate::macos::physical_memory()),
        )
    })
}

pub fn requirement() -> &'static str {
    l(
        "Qwen Image nécessite un GPU Apple M5 et macOS 26.3 ou ultérieur avec TensorOps activé.",
        "Qwen Image requires an Apple M5 GPU and macOS 26.3 or later with TensorOps enabled.",
    )
}

// MARK: deadline and progress

/// `ImageWorkerDeadline`: a 2048 px render renews its deadline at each new step.
pub struct Deadline {
    interval: Duration,
    renewable: Option<i64>,
    last: i64,
    pub end: Instant,
}

impl Deadline {
    pub fn new(start: Instant, interval: Duration, size: Option<Size>, steps: Option<i64>) -> Self {
        Deadline {
            interval,
            renewable: if size == Some(Size::square(2048)) {
                steps
            } else {
                None
            },
            last: 0,
            end: start + interval,
        }
    }
    pub fn is_active(&mut self, now: Instant, completed: Option<i64>) -> bool {
        if now >= self.end {
            return false;
        }
        if let (Some(r), Some(c)) = (self.renewable, completed)
            && c > self.last
            && c <= r
        {
            self.last = c;
            self.end = now + self.interval;
        }
        true
    }
}

/// `Character.isNewline`.
fn is_newline(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}
/// `CharacterSet.whitespaces`: tab, the space separators and, in Foundation's set, U+200B.
fn is_whitespace(c: char) -> bool {
    matches!(
        c,
        '\t' | ' ' | '\u{A0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200B}' | '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

/// `String.split(whereSeparator: \.isNewline)`: "\r\n" is one separator, empty pieces dropped.
fn lines(log: &str) -> Vec<&str> {
    use unicode_segmentation::UnicodeSegmentation;
    let mut out = Vec::new();
    let mut start = 0;
    for (i, g) in log.grapheme_indices(true) {
        if g.chars().next().is_some_and(is_newline) && (g.chars().count() == 1 || g == "\r\n") {
            if i > start {
                out.push(&log[start..i])
            }
            start = i + g.len();
        }
    }
    if start < log.len() {
        out.push(&log[start..])
    }
    out
}

/// `trimmingCharacters(in: .whitespaces)`, by grapheme: a trimmed character never carries a mark.
fn trim_whitespace(s: &str) -> &str {
    use unicode_segmentation::UnicodeSegmentation;
    let g: Vec<(usize, &str)> = s.grapheme_indices(true).collect();
    let blank = |x: &str| {
        let mut c = x.chars();
        c.next().is_some_and(is_whitespace) && c.next().is_none()
    };
    let Some(first) = g.iter().position(|(_, x)| !blank(x)) else {
        return "";
    };
    let last = g.iter().rposition(|(_, x)| !blank(x)).unwrap();
    &s[g[first].0..g[last].0 + g[last].1.len()]
}

/// `hasPrefix` on Characters: the prefix must end on a character boundary.
fn has_prefix(s: &str, prefix: &str) -> bool {
    use unicode_segmentation::UnicodeSegmentation;
    s.starts_with(prefix)
        && (s.len() == prefix.len() || s.grapheme_indices(true).any(|(i, _)| i == prefix.len()))
}

/// `ImageGeneration.progress(in:steps:)`: the newest tqdm bar or loading stage in the log.
pub fn progress(log: &str, steps: i64) -> Option<(String, Option<i64>)> {
    for line in lines(log).into_iter().rev() {
        let trimmed = trim_whitespace(line);
        // `Int(_:)` reads ASCII digits only.
        let int = |t: &str| {
            if t.bytes().all(|b| b.is_ascii_digit()) {
                t.parse::<i64>().ok()
            } else {
                None
            }
        };
        if let Some((done, total)) = tqdm_bar(trimmed)
            && int(&total) == Some(steps)
            && let Some(done) = int(&done)
            && (0..=steps).contains(&done)
        {
            let message = if done == steps {
                l("Finalisation de l’image…", "Finishing the image…").to_string()
            } else {
                ls(
                    format!("Étape {done} sur {steps}"),
                    format!("Step {done} of {steps}"),
                )
            };
            return Some((message, Some(done)));
        }
        if has_prefix(trimmed, "Loading edit encoder") {
            return Some((
                l(
                    "Préparation de l’encodeur d’images…",
                    "Preparing the image encoder…",
                )
                .into(),
                None,
            ));
        }
        if has_prefix(trimmed, "Loading tokenizer") {
            return Some((
                l(
                    "Chargement de l’encodeur de texte et du VAE…",
                    "Loading the text encoder and VAE…",
                )
                .into(),
                None,
            ));
        }
    }
    None
}

/// `Character.isNumber` (its first scalar has a Unicode numeric type), the scalars Swift's
/// regex `\d` accepts: read from Swift 6.4 on macOS 27.2, as ranges.
const NUMBERS: [(u32, u32); 235] = [
    (0x30, 0x39),
    (0xB2, 0xB3),
    (0xB9, 0xB9),
    (0xBC, 0xBE),
    (0x660, 0x669),
    (0x6F0, 0x6F9),
    (0x7C0, 0x7C9),
    (0x966, 0x96F),
    (0x9E6, 0x9EF),
    (0x9F4, 0x9F9),
    (0xA66, 0xA6F),
    (0xAE6, 0xAEF),
    (0xB66, 0xB6F),
    (0xB72, 0xB77),
    (0xBE6, 0xBF2),
    (0xC66, 0xC6F),
    (0xC78, 0xC7E),
    (0xCE6, 0xCEF),
    (0xD58, 0xD5E),
    (0xD66, 0xD78),
    (0xDE6, 0xDEF),
    (0xE50, 0xE59),
    (0xED0, 0xED9),
    (0xF20, 0xF33),
    (0x1040, 0x1049),
    (0x1090, 0x1099),
    (0x1369, 0x137C),
    (0x16EE, 0x16F0),
    (0x17E0, 0x17E9),
    (0x17F0, 0x17F9),
    (0x1810, 0x1819),
    (0x1946, 0x194F),
    (0x19D0, 0x19DA),
    (0x1A80, 0x1A89),
    (0x1A90, 0x1A99),
    (0x1B50, 0x1B59),
    (0x1BB0, 0x1BB9),
    (0x1C40, 0x1C49),
    (0x1C50, 0x1C59),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2150, 0x2182),
    (0x2185, 0x2189),
    (0x2460, 0x249B),
    (0x24EA, 0x24FF),
    (0x2776, 0x2793),
    (0x2CFD, 0x2CFD),
    (0x3007, 0x3007),
    (0x3021, 0x3029),
    (0x3038, 0x303A),
    (0x3192, 0x3195),
    (0x3220, 0x3229),
    (0x3248, 0x324F),
    (0x3251, 0x325F),
    (0x3280, 0x3289),
    (0x32B1, 0x32BF),
    (0x3405, 0x3405),
    (0x3483, 0x3483),
    (0x382A, 0x382A),
    (0x3B4D, 0x3B4D),
    (0x4E00, 0x4E00),
    (0x4E03, 0x4E03),
    (0x4E07, 0x4E07),
    (0x4E09, 0x4E09),
    (0x4E24, 0x4E24),
    (0x4E5D, 0x4E5D),
    (0x4E8C, 0x4E8C),
    (0x4E94, 0x4E94),
    (0x4E96, 0x4E96),
    (0x4EAC, 0x4EAC),
    (0x4EBF, 0x4EC0),
    (0x4EDF, 0x4EDF),
    (0x4EE8, 0x4EE8),
    (0x4F0D, 0x4F0D),
    (0x4F70, 0x4F70),
    (0x4FE9, 0x4FE9),
    (0x5006, 0x5006),
    (0x5104, 0x5104),
    (0x5146, 0x5146),
    (0x5169, 0x5169),
    (0x516B, 0x516B),
    (0x516D, 0x516D),
    (0x5341, 0x5341),
    (0x5343, 0x5345),
    (0x534C, 0x534C),
    (0x53C1, 0x53C4),
    (0x56DB, 0x56DB),
    (0x58F1, 0x58F1),
    (0x58F9, 0x58F9),
    (0x5E7A, 0x5E7A),
    (0x5EFE, 0x5EFF),
    (0x5F0C, 0x5F0E),
    (0x5F10, 0x5F10),
    (0x62D0, 0x62D0),
    (0x62FE, 0x62FE),
    (0x634C, 0x634C),
    (0x67D2, 0x67D2),
    (0x6D1E, 0x6D1E),
    (0x6F06, 0x6F06),
    (0x7396, 0x7396),
    (0x767E, 0x767E),
    (0x7695, 0x7695),
    (0x79ED, 0x79ED),
    (0x8086, 0x8086),
    (0x842C, 0x842C),
    (0x8CAE, 0x8CAE),
    (0x8CB3, 0x8CB3),
    (0x8D30, 0x8D30),
    (0x920E, 0x920E),
    (0x94A9, 0x94A9),
    (0x9621, 0x9621),
    (0x9646, 0x9646),
    (0x964C, 0x964C),
    (0x9678, 0x9678),
    (0x96F6, 0x96F6),
    (0xA620, 0xA629),
    (0xA6E6, 0xA6EF),
    (0xA830, 0xA835),
    (0xA8D0, 0xA8D9),
    (0xA900, 0xA909),
    (0xA9D0, 0xA9D9),
    (0xA9F0, 0xA9F9),
    (0xAA50, 0xAA59),
    (0xABF0, 0xABF9),
    (0xF96B, 0xF96B),
    (0xF973, 0xF973),
    (0xF978, 0xF978),
    (0xF9B2, 0xF9B2),
    (0xF9D1, 0xF9D1),
    (0xF9D3, 0xF9D3),
    (0xF9FD, 0xF9FD),
    (0xFF10, 0xFF19),
    (0x10107, 0x10133),
    (0x10140, 0x10178),
    (0x1018A, 0x1018B),
    (0x102E1, 0x102FB),
    (0x10320, 0x10323),
    (0x10341, 0x10341),
    (0x1034A, 0x1034A),
    (0x103D1, 0x103D5),
    (0x104A0, 0x104A9),
    (0x10858, 0x1085F),
    (0x10879, 0x1087F),
    (0x108A7, 0x108AF),
    (0x108FB, 0x108FF),
    (0x10916, 0x1091B),
    (0x109BC, 0x109BD),
    (0x109C0, 0x109CF),
    (0x109D2, 0x109FF),
    (0x10A40, 0x10A48),
    (0x10A7D, 0x10A7E),
    (0x10A9D, 0x10A9F),
    (0x10AEB, 0x10AEF),
    (0x10B58, 0x10B5F),
    (0x10B78, 0x10B7F),
    (0x10BA9, 0x10BAF),
    (0x10CFA, 0x10CFF),
    (0x10D30, 0x10D39),
    (0x10D40, 0x10D49),
    (0x10E60, 0x10E7E),
    (0x10F1D, 0x10F26),
    (0x10F51, 0x10F54),
    (0x10FC5, 0x10FCB),
    (0x11052, 0x1106F),
    (0x110F0, 0x110F9),
    (0x11136, 0x1113F),
    (0x111D0, 0x111D9),
    (0x111E1, 0x111F4),
    (0x112F0, 0x112F9),
    (0x11450, 0x11459),
    (0x114D0, 0x114D9),
    (0x11650, 0x11659),
    (0x116C0, 0x116C9),
    (0x116D0, 0x116E3),
    (0x11730, 0x1173B),
    (0x118E0, 0x118F2),
    (0x11950, 0x11959),
    (0x11BF0, 0x11BF9),
    (0x11C50, 0x11C6C),
    (0x11D50, 0x11D59),
    (0x11DA0, 0x11DA9),
    (0x11DE0, 0x11DE9),
    (0x11F50, 0x11F59),
    (0x11FC0, 0x11FD4),
    (0x12038, 0x12039),
    (0x12079, 0x12079),
    (0x12226, 0x12226),
    (0x1222B, 0x1222B),
    (0x1230B, 0x1230B),
    (0x1230D, 0x1230D),
    (0x12399, 0x12399),
    (0x12400, 0x1246E),
    (0x16130, 0x16139),
    (0x16A60, 0x16A69),
    (0x16AC0, 0x16AC9),
    (0x16B50, 0x16B59),
    (0x16B5B, 0x16B61),
    (0x16D70, 0x16D79),
    (0x16E80, 0x16E96),
    (0x16FF4, 0x16FF6),
    (0x1CCF0, 0x1CCF9),
    (0x1D2C0, 0x1D2D3),
    (0x1D2E0, 0x1D2F3),
    (0x1D360, 0x1D378),
    (0x1D7CE, 0x1D7FF),
    (0x1E140, 0x1E149),
    (0x1E2F0, 0x1E2F9),
    (0x1E4F0, 0x1E4F9),
    (0x1E5F1, 0x1E5FA),
    (0x1E8C7, 0x1E8CF),
    (0x1E950, 0x1E959),
    (0x1EC71, 0x1ECAB),
    (0x1ECAD, 0x1ECAF),
    (0x1ECB1, 0x1ECB4),
    (0x1ED01, 0x1ED2D),
    (0x1ED2F, 0x1ED3D),
    (0x1F100, 0x1F10C),
    (0x1FBF0, 0x1FBF9),
    (0x20001, 0x20001),
    (0x20064, 0x20064),
    (0x200E2, 0x200E2),
    (0x20121, 0x20121),
    (0x2092A, 0x2092A),
    (0x20983, 0x20983),
    (0x2098C, 0x2098C),
    (0x2099C, 0x2099C),
    (0x20AEA, 0x20AEA),
    (0x20AFD, 0x20AFD),
    (0x20B19, 0x20B19),
    (0x22390, 0x22390),
    (0x22998, 0x22998),
    (0x23B1B, 0x23B1B),
    (0x2626D, 0x2626D),
    (0x2F890, 0x2F890),
];

fn is_number(c: char) -> bool {
    let u = c as u32;
    NUMBERS
        .binary_search_by(|&(lo, hi)| {
            if hi < u {
                std::cmp::Ordering::Less
            } else if lo > u {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// The tqdm bar `^\d{1,3}%\|[^|]*\|\s*(\d+)/(\d+)\s` as Swift's regex reads it, one Character
/// at a time: a class matches a Character by its first scalar (`isNumber`, `isWhitespace`),
/// a literal only the Character itself. Returns the two captures.
fn tqdm_bar(s: &str) -> Option<(String, String)> {
    use unicode_segmentation::UnicodeSegmentation;
    let g: Vec<&str> = s.graphemes(true).collect();
    let at = |i: usize| g.get(i).copied();
    let first = |i: usize, f: fn(char) -> bool| at(i).and_then(|x| x.chars().next()).is_some_and(f);
    let mut i = 0;
    while first(i, is_number) {
        i += 1
    }
    if !(1..=3).contains(&i) || at(i) != Some("%") || at(i + 1) != Some("|") {
        return None;
    }
    i += 2;
    while at(i).is_some_and(|x| x != "|") {
        i += 1
    }
    if at(i) != Some("|") {
        return None;
    }
    i += 1;
    while first(i, char::is_whitespace) {
        i += 1
    }
    let start = i;
    while first(i, is_number) {
        i += 1
    }
    if i == start || at(i) != Some("/") {
        return None;
    }
    let done = g[start..i].concat();
    let start = i + 1;
    i = start;
    while first(i, is_number) {
        i += 1
    }
    if i == start || !first(i, char::is_whitespace) {
        return None;
    }
    Some((done, g[start..i].concat()))
}

// MARK: state

/// `ImageModelAvailability`.
#[derive(Clone, Debug, PartialEq)]
pub enum Availability {
    Checking,
    Missing(i64),
    Installed(PathBuf),
    Downloading { completed: i64, total: i64 },
    Paused(i64),
    Failed(String, i64),
}

/// `ImageEditReference`: the picture to edit, as a PNG at most 512 px.
#[derive(Clone, Debug, PartialEq)]
pub struct Reference {
    pub name: String,
    pub png: Vec<u8>,
}

impl Reference {
    /// `ImageEditReference.load`.
    pub fn load(path: &Path) -> Result<Reference, String> {
        use std::io::Read;
        let unsupported = || {
            l(
                "Choisis une image lisible de 32 Mio maximum.",
                "Choose a readable image up to 32 MiB.",
            )
            .to_string()
        };
        let info = std::fs::symlink_metadata(path).map_err(|_| unsupported())?;
        if !info.is_file() || info.len() == 0 || info.len() > MAX_INPUT_BYTES {
            return Err(unsupported());
        }
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .map_err(|e| e.to_string())?
            .take(MAX_INPUT_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() as u64 > MAX_INPUT_BYTES {
            return Err(unsupported());
        }
        let png =
            crate::macos::imageio::reference_png(&bytes, EDIT_SIZE).ok_or_else(unsupported)?;
        Ok(Reference {
            name: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            png,
        })
    }
}

/// `GeneratedImageOutput`.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub id: String,
    pub png: Vec<u8>,
    pub saved: Option<PathBuf>,
    pub seed: u32,
    pub is_edit: bool,
}

/// The page's three destinations.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Tab {
    #[default]
    Generate,
    Svg,
    History,
}

/// The launcher and script a test runs in place of `uv` and `render.py`.
#[derive(Clone, Debug)]
pub struct Worker {
    pub launcher: PathBuf,
    pub script: PathBuf,
}

/// What a worker thread sends back.
#[derive(Clone, Debug, PartialEq)]
pub enum Out {
    Lookup {
        request: u64,
        result: Result<(Option<PathBuf>, i64, bool), String>,
    },
    Folder {
        request: u64,
        result: Result<Option<PathBuf>, String>,
    },
    DownloadProgress {
        completed: i64,
        total: i64,
    },
    DownloadDone {
        result: Result<PathBuf, (bool, String)>,
        total: i64,
    },
    History {
        request: u64,
        revision: u64,
        result: Result<Vec<Record>, String>,
    },
    Reference {
        request: u64,
        result: Result<Reference, String>,
    },
    Status {
        job: u64,
        text: String,
    },
    Finalizing {
        job: u64,
    },
    Finished {
        job: u64,
        result: Result<Done, Option<String>>,
    },
    /// A picture the page shows finished decoding.
    Decoded,
}

/// A finished render (`Err(None)` above is a cancellation).
#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub id: String,
    pub png: Vec<u8>,
    pub record: Option<Record>,
    pub counted: bool,
    pub warnings: Vec<String>,
    pub seed: u32,
    pub is_edit: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub out: Out,
}

/// Shared between the page and a render's thread: cancel and finalize exclude each other.
#[derive(Default)]
pub struct Control {
    cancelled: bool,
    finalizing: bool,
    pid: Option<i32>,
}

pub struct Studio {
    /// `showImages`: the page is open (it stays open under Models and Settings).
    pub shown: bool,
    pub tab: Tab,
    /// The history's opened picture.
    pub selected: Option<PathBuf>,
    pub prompt: TextEdit,
    pub size: Size,
    pub base_steps: i64,
    pub variant: Variant,
    pub availability: Availability,
    pub folder_error: Option<String>,
    pub reference: Option<Reference>,
    pub reference_importing: bool,
    pub reference_error: Option<String>,
    waiting_for_reference: bool,
    reference_request: u64,
    pub seed: u32,
    pub seed_text: TextEdit,
    pub running: bool,
    pub finalizing: bool,
    pub status: String,
    pub result: Option<Output>,
    pub error: Option<String>,
    pub history: Vec<Record>,
    pub loading_history: bool,
    pub history_error: Option<String>,
    history_revision: u64,
    history_read: u64,
    history_cancel: Option<Arc<AtomicBool>>,
    pub usage_revision: u64,
    pub low_memory_base: bool,
    pub low_memory_turbo: bool,
    model_lookup: u64,
    download_cancel: Option<Arc<AtomicBool>>,
    job: u64,
    control: Option<Arc<Mutex<Control>>>,
    /// The variant whose model the page looked up (`.task(id: engine.variant)`).
    pub looked_up: Option<Variant>,
    /// The history page's scan has run since it opened (`.task(id: refreshID)`).
    pub history_shown: bool,
    /// A file drag is over the page and a reference can be imported.
    pub drop_targeted: bool,
    /// Demo scenes: the page shows what they set and runs nothing (no lookup, render or download).
    pub demo: bool,
    // Configuration.
    pub supported: bool,
    pub low_memory_available: bool,
    pub history_directory: PathBuf,
    pub worker: Option<Worker>,
    pub catalog: Catalog,
    pub ca: Option<PathBuf>,
    next: u64,
}

fn random_seed() -> u32 {
    let mut b = [0u8; 4];
    // SAFETY: arc4random_buf fills the buffer.
    unsafe { libc::arc4random_buf(b.as_mut_ptr().cast(), 4) };
    u32::from_ne_bytes(b)
}

impl Default for Studio {
    fn default() -> Self {
        let (supported, low) = if cfg!(test) {
            (true, false)
        } else {
            hardware()
        };
        let seed = random_seed();
        Studio {
            shown: false,
            tab: Tab::Generate,
            selected: None,
            prompt: TextEdit::new(""),
            size: Size::square(512),
            base_steps: 40,
            variant: Variant::Turbo,
            availability: Availability::Checking,
            folder_error: None,
            reference: None,
            reference_importing: false,
            reference_error: None,
            waiting_for_reference: false,
            reference_request: 0,
            seed,
            seed_text: TextEdit::new(seed.to_string()),
            running: false,
            finalizing: false,
            status: String::new(),
            result: None,
            error: None,
            history: Vec::new(),
            loading_history: false,
            history_error: None,
            history_revision: 0,
            history_read: 0,
            history_cancel: None,
            usage_revision: 0,
            low_memory_base: false,
            low_memory_turbo: false,
            model_lookup: 0,
            download_cancel: None,
            job: 0,
            control: None,
            looked_up: None,
            history_shown: false,
            drop_targeted: false,
            demo: false,
            supported,
            low_memory_available: low,
            history_directory: History::default_directory(),
            worker: None,
            catalog: Catalog::bundled(),
            ca: None,
            next: 0,
        }
    }
}

impl Studio {
    pub fn steps(&self) -> i64 {
        if self.variant == Variant::Turbo {
            8
        } else {
            self.base_steps
        }
    }
    pub fn editing(&self) -> bool {
        self.waiting_for_reference || self.reference.is_some()
    }
    pub fn model_directory(&self) -> Option<&PathBuf> {
        if let Availability::Installed(p) = &self.availability {
            Some(p)
        } else {
            None
        }
    }
    pub fn is_downloading(&self) -> bool {
        matches!(self.availability, Availability::Downloading { .. })
    }
    pub fn low_memory(&self) -> bool {
        if self.variant == Variant::Turbo {
            self.low_memory_turbo
        } else {
            self.low_memory_base
        }
    }
    pub fn set_low_memory(&mut self, on: bool) {
        if self.variant == Variant::Turbo {
            self.low_memory_turbo = on
        } else {
            self.low_memory_base = on
        }
    }

    pub fn offers_low_memory(&self, size: Size) -> bool {
        self.supported
            && self.low_memory_available
            && (size == Size::square(1024)
                || (self.variant == Variant::Turbo && size == Size::square(2048)))
    }

    /// `canImportReference`.
    pub fn can_import_reference(&self) -> bool {
        self.variant == Variant::Turbo
            && !self.running
            && !self.is_downloading()
            && !self.reference_importing
    }

    /// The Generate button's disabled state.
    pub fn can_start(&self) -> bool {
        !self.running
            && self.model_directory().is_some()
            && !self.reference_importing
            && !(self.editing() && (self.reference.is_none() || self.variant != Variant::Turbo))
            && !self.prompt.text.trim().is_empty()
    }

    fn ticket(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    pub fn set_seed(&mut self, seed: u32) {
        self.seed = seed;
        self.seed_text = TextEdit::new(seed.to_string())
    }

    /// The seed field: a number it reads replaces the seed.
    pub fn sync_seed(&mut self) {
        if let Ok(v) = self.seed_text.text.parse::<u32>()
            && self.seed_text.text.bytes().all(|b| b.is_ascii_digit())
        {
            self.seed = v
        }
    }

    fn folder_key(&self) -> &'static str {
        if self.variant == Variant::Base {
            key::BASE_FOLDER
        } else {
            key::TURBO_FOLDER
        }
    }

    /// `removeReference`.
    pub fn remove_reference(&mut self) {
        if self.running {
            return;
        }
        self.reference_request = self.ticket();
        self.reference_importing = false;
        self.reference = None;
        self.reference_error = None;
        self.waiting_for_reference = false;
    }

    /// `requestEditReference`.
    pub fn request_edit_reference(&mut self) {
        if self.running {
            return;
        }
        self.remove_reference();
        self.waiting_for_reference = true;
    }

    /// Back leaves an opened picture first, then the page.
    pub fn go_back(&mut self) -> bool {
        if self.tab == Tab::History && self.selected.is_some() {
            self.selected = None;
            false
        } else {
            true
        }
    }
}

// MARK: actions

fn post(inbox: &Option<Inbox>, out: Out) {
    if let Some(i) = inbox {
        i.push(Event::Image(Message { out }))
    }
}

impl State {
    fn image_preferred_folder(&self) -> Option<PathBuf> {
        let d = self.defaults.as_ref()?;
        d.string(self.image.folder_key())
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
    }

    pub fn image_load_preferences(&mut self, d: &crate::defaults::Defaults) {
        self.image.variant = d
            .string(key::VARIANT)
            .and_then(|v| Variant::from_raw(&v))
            .unwrap_or(Variant::Turbo);
    }

    /// `showImages = true`, where the hardware runs the model.
    pub fn open_images(&mut self) {
        if !self.image.supported {
            return;
        }
        self.image.shown = true;
        self.page = crate::Page::Image;
    }

    /// The page's Back (`close`).
    pub fn close_images(&mut self) {
        self.image.shown = false;
        self.image.selected = None;
        self.page = self.mode;
    }

    /// Escape and Back: an opened picture first, then the page.
    pub fn image_back(&mut self) {
        if self.image.go_back() {
            self.close_images()
        }
    }

    /// The page under Models and Settings once they close.
    pub fn base_page(&self) -> crate::Page {
        if self.image.shown {
            crate::Page::Image
        } else {
            self.mode
        }
    }

    pub fn image_tab(&mut self, tab: Tab) {
        self.image.selected = None;
        self.image.tab = tab;
    }

    /// The page's `.task`s: the model lookup for the variant shown, the history when it opens.
    pub fn image_follow_page(&mut self) {
        // Demo scenes set what the page shows and run nothing.
        if self.image.demo {
            return;
        }
        let shown = self.page == crate::Page::Image;
        if !shown {
            self.image.looked_up = None
        }
        if shown && self.image.looked_up != Some(self.image.variant) {
            self.image.looked_up = Some(self.image.variant);
            self.image_refresh_model();
        }
        let history = shown && self.image.tab == Tab::History;
        if history && !self.image.history_shown {
            self.image.history_shown = true;
            self.image_refresh_history()
        }
        if !history && self.image.history_shown {
            self.image.history_shown = false;
            self.image_cancel_history()
        }
    }

    /// `refreshModelDirectory`.
    pub fn image_refresh_model(&mut self) {
        if self.image.demo {
            return;
        }
        if self.image.is_downloading() {
            return;
        }
        let request = self.image.ticket();
        self.image.model_lookup = request;
        let (catalog, variant, preferred, inbox) = (
            self.image.catalog.clone(),
            self.image.variant,
            self.image_preferred_folder(),
            self.inbox.clone(),
        );
        std::thread::spawn(move || {
            let result = catalog
                .package(variant)
                .map(|p| p.total_bytes())
                .map(|bytes| {
                    let directory = catalog.installed_directory(variant, preferred.as_deref());
                    let partial = directory.is_none()
                        && catalog.has_partial_download(variant, &AtomicBool::new(false));
                    (directory, bytes, partial)
                });
            post(&inbox, Out::Lookup { request, result });
        });
    }

    /// `selectVariant`.
    pub fn image_select_variant(&mut self, selection: Variant) {
        let im = &mut self.image;
        if im.running || im.is_downloading() || selection == im.variant {
            return;
        }
        im.variant = selection;
        if let Some(d) = &self.defaults {
            d.set_string(key::VARIANT, selection.raw())
        }
        let im = &mut self.image;
        im.model_lookup = im.ticket();
        im.availability = Availability::Checking;
        im.folder_error = None;
        im.error = None;
        im.status.clear();
    }

    /// `selectModelDirectory`: a folder holding the variant's model (or Turbo's `4bit`).
    pub fn image_select_folder(&mut self, directory: PathBuf) {
        if self.image.demo {
            return;
        }
        let im = &mut self.image;
        if im.running || im.is_downloading() || im.availability == Availability::Checking {
            return;
        }
        let request = im.ticket();
        im.model_lookup = request;
        let (catalog, variant, inbox) = (im.catalog.clone(), im.variant, self.inbox.clone());
        std::thread::spawn(move || {
            let result = catalog
                .package(variant)
                .map(|p| p.installed_folder(&directory));
            post(&inbox, Out::Folder { request, result });
        });
    }

    /// `downloadModel`.
    pub fn image_download(&mut self) {
        if self.image.demo {
            return;
        }
        let im = &mut self.image;
        if im.running
            || im.is_downloading()
            || im.model_directory().is_some()
            || im.availability == Availability::Checking
        {
            return;
        }
        if !im.supported {
            im.availability = Availability::Failed(requirement().into(), 0);
            return;
        }
        let (catalog, variant, preferred, inbox) = (
            self.image.catalog.clone(),
            self.image.variant,
            self.image_preferred_folder(),
            self.inbox.clone(),
        );
        let im = &mut self.image;
        im.model_lookup = im.ticket();
        im.folder_error = None;
        im.availability = Availability::Downloading {
            completed: 0,
            total: 0,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        im.download_cancel = Some(cancel.clone());
        let ca = im.ca.clone();
        std::thread::spawn(move || {
            let mut total = 0;
            let result = (|| -> Result<PathBuf, Stop> {
                let package = catalog.package(variant)?.clone();
                let installed = catalog.installed_directory(variant, preferred.as_deref());
                total = package.total_bytes();
                if let Some(installed) = installed {
                    return Ok(installed);
                }
                if cancel.load(Ordering::Relaxed) {
                    return Err(Stop::Cancelled);
                }
                let destination = catalog.destination(variant);
                post(
                    &inbox,
                    Out::DownloadProgress {
                        completed: 0,
                        total,
                    },
                );
                let curl = store::Curl {
                    cancel: cancel.clone(),
                    ca,
                };
                let fetch = |f: &store::File, target: &Path, report: &dyn Fn(i64)| {
                    curl.fetch(f, target, report)
                };
                store::install(
                    &package.files,
                    &destination,
                    &|c, t| {
                        post(
                            &inbox,
                            Out::DownloadProgress {
                                completed: c,
                                total: t,
                            },
                        )
                    },
                    &cancel,
                    &fetch,
                )?;
                if !package.is_installed(&destination) {
                    return Err(Stop::Failed(
                        l(
                            "Le modèle téléchargé est incomplet.",
                            "The downloaded model is incomplete.",
                        )
                        .into(),
                    ));
                }
                Ok(destination)
            })();
            let cancelled = cancel.load(Ordering::Relaxed);
            let result = result.map_err(|e| {
                (
                    cancelled,
                    match e {
                        Stop::Cancelled => String::new(),
                        Stop::Failed(m) => m,
                    },
                )
            });
            post(&inbox, Out::DownloadDone { result, total });
        });
    }

    pub fn image_cancel_download(&mut self) {
        if let Some(c) = &self.image.download_cancel {
            c.store(true, Ordering::Relaxed)
        }
    }

    /// `refreshHistory`: the saved pictures, read again if an image is saved meanwhile.
    pub fn image_refresh_history(&mut self) {
        if self.image.demo {
            return;
        }
        self.image_cancel_history();
        let request = self.image.ticket();
        self.image.history_read = request;
        self.image.loading_history = true;
        self.image.history_error = None;
        self.image_scan_history(request);
    }

    fn image_scan_history(&mut self, request: u64) {
        let cancel = Arc::new(AtomicBool::new(false));
        self.image.history_cancel = Some(cancel.clone());
        let (history, revision, inbox) = (
            History::new(self.image.history_directory.clone()),
            self.image.history_revision,
            self.inbox.clone(),
        );
        std::thread::spawn(move || {
            let result = history.records(&Default::default(), Some(&cancel));
            if !cancel.load(Ordering::Relaxed) {
                post(
                    &inbox,
                    Out::History {
                        request,
                        revision,
                        result,
                    },
                )
            }
        });
    }

    /// The history's task ends with its page.
    fn image_cancel_history(&mut self) {
        if let Some(c) = self.image.history_cancel.take() {
            c.store(true, Ordering::Relaxed)
        }
        if self.image.loading_history {
            self.image.history_read = self.image.ticket()
        }
        self.image.loading_history = false;
    }

    /// `importReference`: a picture to edit, with Turbo.
    pub fn image_import_reference(&mut self, path: PathBuf) {
        if self.image.demo {
            return;
        }
        let im = &mut self.image;
        if im.running || im.is_downloading() || im.variant != Variant::Turbo {
            return;
        }
        let request = im.ticket();
        im.reference_request = request;
        im.reference_importing = true;
        im.reference_error = None;
        let inbox = self.inbox.clone();
        std::thread::spawn(move || {
            post(
                &inbox,
                Out::Reference {
                    request,
                    result: Reference::load(&path),
                },
            )
        });
    }

    /// `acceptReferenceDrop`: one file, while a reference can be imported.
    pub fn image_accept_drop(&mut self, paths: &[PathBuf]) -> bool {
        if !self.image.can_import_reference() || paths.len() != 1 {
            return false;
        }
        self.image_import_reference(paths[0].clone());
        true
    }

    /// The Generate button.
    pub fn image_generate(&mut self) {
        let Some(model) = self.image.model_directory().cloned() else {
            return;
        };
        let (prompt, size, steps, seed, low) = (
            self.image.prompt.text.clone(),
            self.image.size,
            self.image.steps(),
            self.image.seed,
            self.image.low_memory(),
        );
        self.image_start(model, prompt, size, steps, seed, low);
    }

    /// `start(model:prompt:size:steps:seed:lowMemory:)`.
    pub fn image_start(
        &mut self,
        model: PathBuf,
        prompt: String,
        size: Size,
        steps: i64,
        seed: u32,
        low_memory: bool,
    ) {
        if self.image.demo {
            return;
        }
        let autosave = self
            .defaults
            .as_ref()
            .is_some_and(|d| d.flag(key::AUTOSAVE));
        let im = &mut self.image;
        if im.running || im.is_downloading() || im.reference_importing {
            return;
        }
        let is_edit = im.editing();
        let size = if is_edit {
            Size::square(EDIT_SIZE)
        } else {
            size
        };
        let job = Job {
            supported: im.supported,
            variant: im.variant,
            reference: im.reference.clone(),
            is_edit,
            size,
            steps,
            seed,
            prompt,
            model,
            low_memory: low_memory && im.offers_low_memory(size),
            autosave,
            worker: im.worker.clone(),
            history: History::new(im.history_directory.clone()),
            usage: Usage::new(im.history_directory.clone()),
        };
        im.running = true;
        // An unsuccessful retry should not discard the only copy of an unsaved image.
        if im.result.as_ref().is_some_and(|r| r.saved.is_some()) {
            im.result = None
        }
        im.error = None;
        im.status = l("Préparation du moteur…", "Preparing the engine…").into();
        let ticket = im.ticket();
        im.job = ticket;
        let control = Arc::new(Mutex::new(Control::default()));
        im.control = Some(control.clone());
        let inbox = self.inbox.clone();
        std::thread::spawn(move || {
            let result = job.run(ticket, &control, &inbox);
            post(
                &inbox,
                Out::Finished {
                    job: ticket,
                    result,
                },
            );
        });
    }

    /// `cancel()`: ignored once the image is being finished.
    pub fn image_cancel(&mut self) {
        let Some(control) = &self.image.control else {
            return;
        };
        let mut c = control.lock().unwrap();
        if c.finalizing {
            return;
        }
        c.cancelled = true;
        if let Some(pid) = c.pid {
            unsafe { libc::kill(pid, libc::SIGTERM) };
        }
    }

    /// Settings of a saved picture back in the generator (`Réutiliser les réglages`).
    pub fn image_reuse(&mut self, record: &Record) {
        let (Some(prompt), Some(variant), Some(steps), Some(seed)) = (
            record.prompt.clone(),
            record.variant,
            record.steps,
            record.seed,
        ) else {
            return;
        };
        let size = Size {
            width: record.width,
            height: record.height,
        };
        if !Size::PRESETS.contains(&size)
            || !variant.step_range().contains(&steps)
            || self.image.running
            || self.image.is_downloading()
        {
            return;
        }
        if record.is_edit {
            self.image.request_edit_reference()
        } else {
            self.image.remove_reference();
            self.image.size = size
        }
        self.image_select_variant(variant);
        let im = &mut self.image;
        im.prompt = TextEdit::new(prompt);
        if variant == Variant::Base {
            im.base_steps = steps
        }
        im.set_seed(seed);
        im.selected = None;
        im.tab = Tab::Generate;
    }

    pub fn image_receive(&mut self, m: Message) {
        let im = &mut self.image;
        match m.out {
            Out::Lookup { request, result } => {
                if request != im.model_lookup {
                    return;
                }
                im.availability = match result {
                    Ok((Some(directory), _, _)) => Availability::Installed(directory),
                    Ok((None, bytes, partial)) => match &im.availability {
                        Availability::Paused(_) => Availability::Paused(bytes),
                        Availability::Failed(message, _) => {
                            Availability::Failed(message.clone(), bytes)
                        }
                        _ => {
                            if partial {
                                Availability::Paused(bytes)
                            } else {
                                Availability::Missing(bytes)
                            }
                        }
                    },
                    Err(message) => Availability::Failed(message, 0),
                };
            }
            Out::Folder { request, result } => {
                if request != im.model_lookup {
                    return;
                }
                match result {
                    Ok(Some(installed)) => {
                        if let Some(d) = &self.defaults {
                            d.set_string(self.image.folder_key(), &installed.display().to_string())
                        }
                        let im = &mut self.image;
                        im.availability = Availability::Installed(installed);
                        im.folder_error = None;
                        im.error = None;
                    }
                    Ok(None) => {
                        im.folder_error = Some(
                            l(
                                "Choisis le dossier complet de la version sélectionnée.",
                                "Choose the complete folder for the selected variant.",
                            )
                            .into(),
                        )
                    }
                    Err(message) => im.folder_error = Some(message),
                }
            }
            Out::DownloadProgress { completed, total } => {
                if im.is_downloading() {
                    im.availability = Availability::Downloading { completed, total }
                }
            }
            Out::DownloadDone { result, total } => {
                im.download_cancel = None;
                im.availability = match result {
                    Ok(directory) => Availability::Installed(directory),
                    Err((true, _)) => Availability::Paused(total),
                    Err((false, message)) => Availability::Failed(message, total),
                };
            }
            Out::History {
                request,
                revision,
                result,
            } => {
                if request != im.history_read {
                    return;
                }
                match result {
                    // A scan can predate an image that just finished.
                    Ok(_) if revision != im.history_revision => {
                        return self.image_scan_history(request);
                    }
                    Ok(records) => im.history = records,
                    Err(message) => im.history_error = Some(message),
                }
                im.loading_history = false;
                im.history_cancel = None;
                if let Some(sel) = &im.selected
                    && !im.history.iter().any(|r| &r.file == sel)
                {
                    im.selected = None
                }
            }
            Out::Reference { request, result } => {
                if request != im.reference_request {
                    return;
                }
                im.reference_importing = false;
                match result {
                    Ok(image) if im.variant == Variant::Turbo => {
                        im.reference = Some(image);
                        im.waiting_for_reference = false
                    }
                    Ok(_) => {}
                    Err(message) => im.reference_error = Some(message),
                }
            }
            Out::Status { job, text } => {
                if job == im.job && im.running {
                    im.status = text
                }
            }
            Out::Finalizing { job } => {
                if job == im.job {
                    im.finalizing = true;
                    im.status = l("Finalisation de l’image…", "Finishing the image…").into()
                }
            }
            Out::Decoded => {}
            Out::Finished { job, result } => {
                if job != im.job {
                    return;
                }
                im.finalizing = false;
                im.running = false;
                im.control = None;
                match result {
                    Ok(done) => {
                        if let Some(record) = &done.record {
                            im.history_revision += 1;
                            let at = im
                                .history
                                .iter()
                                .position(|r| {
                                    Record::newest_first(record, r) == std::cmp::Ordering::Less
                                })
                                .unwrap_or(im.history.len());
                            im.history.insert(at, record.clone());
                        }
                        if done.counted || done.record.is_some() {
                            im.usage_revision += 1
                        }
                        im.result = Some(Output {
                            id: done.id,
                            png: done.png,
                            saved: done.record.map(|r| r.file),
                            seed: done.seed,
                            is_edit: done.is_edit,
                        });
                        if !done.warnings.is_empty() {
                            im.error = Some(done.warnings.join("\n"))
                        }
                        im.status.clear();
                        self.notify_task_finished("image");
                    }
                    Err(None) => {
                        im.status = l("Génération annulée.", "Generation cancelled.").into()
                    }
                    Err(Some(message)) => {
                        im.error = Some(message);
                        im.status.clear()
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "image_tests.rs"]
pub(crate) mod tests;

// MARK: the render

/// Everything a render needs, captured when it starts.
struct Job {
    supported: bool,
    variant: Variant,
    reference: Option<Reference>,
    is_edit: bool,
    size: Size,
    steps: i64,
    seed: u32,
    prompt: String,
    model: PathBuf,
    low_memory: bool,
    autosave: bool,
    worker: Option<Worker>,
    history: History,
    usage: Usage,
}

/// `Err(None)`: cancelled.
type Step<T> = Result<T, Option<String>>;

fn fail<T>(message: &str) -> Step<T> {
    Err(Some(message.to_string()))
}

/// The last 4 KiB of the worker's log.
fn tail(path: &Path) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else {
        return String::new();
    };
    let end = f.seek(SeekFrom::End(0)).unwrap_or(0);
    let _ = f.seek(SeekFrom::Start(end.saturating_sub(4096)));
    let mut b = Vec::new();
    let _ = f.read_to_end(&mut b);
    String::from_utf8_lossy(&b).into_owned()
}

/// The bundled worker: `<app>/Contents/Resources/Image21`, else the repository's copy.
pub fn bundled_script() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let bundle = exe.parent()?.parent()?.join("Resources/Image21/render.py");
    if bundle.is_file() {
        return Some(bundle);
    }
    let repo =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../MLXL3Studio/Resources/Image21/render.py");
    repo.is_file().then_some(repo)
}

impl Job {
    fn cancelled(control: &Mutex<Control>) -> bool {
        control.lock().unwrap().cancelled
    }

    fn run(&self, ticket: u64, control: &Arc<Mutex<Control>>, inbox: &Option<Inbox>) -> Step<Done> {
        if !self.supported {
            return fail(requirement());
        }
        if self.is_edit {
            if self.variant != Variant::Turbo {
                return fail(l("La retouche utilise Turbo.", "Editing uses Turbo."));
            }
            if self.reference.is_none() {
                return fail(l("Ajoute l’image à retoucher.", "Add the image to edit."));
            }
        }
        if !Size::PRESETS.contains(&self.size) {
            return fail(l(
                "Choisis une taille d’image proposée pour ce modèle.",
                "Choose an image size offered for this model.",
            ));
        }
        if !self.variant.step_range().contains(&self.steps) {
            if self.variant == Variant::Turbo {
                return fail(l("Turbo utilise 8 étapes.", "Turbo uses 8 steps."));
            }
            return fail(l(
                "Choisis entre 2 et 50 étapes.",
                "Choose between 2 and 50 steps.",
            ));
        }
        let manifest = if self.variant == Variant::Turbo {
            "quantization.json"
        } else {
            "manifest.json"
        };
        if std::fs::metadata(self.model.join(manifest)).is_err() {
            if self.variant == Variant::Turbo {
                return fail(l(
                    "Choisis le dossier EXL3 Turbo 4 bits contenant quantization.json.",
                    "Choose the Turbo 4-bit EXL3 folder containing quantization.json.",
                ));
            }
            return fail(l(
                "Choisis le dossier EXL3 contenant manifest.json.",
                "Choose the EXL3 folder containing manifest.json.",
            ));
        }
        let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
        let executable = |p: &Path| {
            std::fs::metadata(p).is_ok_and(|m| {
                use std::os::unix::fs::PermissionsExt;
                m.is_file() && m.permissions().mode() & 0o111 != 0
            })
        };
        let uv = self
            .worker
            .as_ref()
            .map(|w| w.launcher.clone())
            .or_else(|| {
                [
                    home.join(".local/bin/uv"),
                    "/opt/homebrew/bin/uv".into(),
                    "/usr/local/bin/uv".into(),
                ]
                .into_iter()
                .find(|p| executable(p))
            });
        let Some(uv) = uv else {
            return fail(l(
                "Installe uv pour préparer le moteur image (docs.astral.sh/uv).",
                "Install uv to set up the image engine (docs.astral.sh/uv).",
            ));
        };
        let Some(script) = self
            .worker
            .as_ref()
            .map(|w| w.script.clone())
            .or_else(bundled_script)
        else {
            return fail(l(
                "Le composant Image21 manque dans l’application.",
                "The Image21 component is missing from the app.",
            ));
        };
        let work = std::env::temp_dir().join(crate::macos::uuid());
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&work)
                .map_err(|e| Some(e.to_string()))?;
        }
        struct Remove(PathBuf);
        impl Drop for Remove {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _work = Remove(work.clone());
        let log = work.join("worker.log");
        let interpreter = work.join("interpreter.txt");
        let args: Vec<String> = [
            "run",
            "--no-project",
            "--python",
            "3.12",
            "--script",
            &script.display().to_string(),
            "--interpreter",
        ]
        .map(String::from)
        .to_vec();
        self.process(
            &uv,
            &args,
            &log,
            Some(&interpreter),
            1800,
            None,
            control,
            ticket,
            inbox,
        )?;
        let python = std::fs::read_to_string(&interpreter).map_err(|e| Some(e.to_string()))?;
        let python = python.trim_matches(|c: char| c.is_whitespace());
        if !python.starts_with('/') || !executable(Path::new(python)) {
            return fail(l(
                "Interpréteur Python introuvable.",
                "Python interpreter could not be found.",
            ));
        }
        post(
            inbox,
            Out::Status {
                job: ticket,
                text: l("Chargement du modèle…", "Loading the model…").into(),
            },
        );
        let png = work.join("image.png");
        let mut args: Vec<String> = vec![
            "-I".into(),
            "-u".into(),
            script.display().to_string(),
            "--variant".into(),
            self.variant.raw().into(),
            "--model".into(),
            self.model.display().to_string(),
            format!("--prompt={}", self.prompt),
            "--size".into(),
            self.size.width.to_string(),
            "--steps".into(),
            self.steps.to_string(),
            "--seed".into(),
            self.seed.to_string(),
            "--output".into(),
            png.display().to_string(),
        ];
        if self.low_memory {
            args.push("--low-memory".into())
        }
        if let Some(reference) = &self.reference {
            let source = work.join("reference.png");
            store::write_atomic(&source, &reference.png).map_err(Some)?;
            args.extend(["--reference-image".into(), source.display().to_string()]);
        }
        self.process(
            Path::new(python),
            &args,
            &log,
            None,
            3600,
            Some(self.steps),
            control,
            ticket,
            inbox,
        )?;
        if Self::cancelled(control) {
            return Err(None);
        }
        let verified = self.history.validated_png(&png, self.size).map_err(Some)?;
        {
            // Once accepted, the render is counted even if saving its PNG fails.
            let mut c = control.lock().unwrap();
            if c.cancelled {
                return Err(None);
            }
            c.finalizing = true;
        }
        post(inbox, Out::Finalizing { job: ticket });
        let id = crate::macos::uuid();
        let created_at = store::since_2001(std::time::SystemTime::now());
        let model_name = self
            .model
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut warnings = Vec::new();
        let mut record = None;
        if self.autosave {
            match self.history.save(
                &verified,
                &self.prompt,
                &model_name,
                self.variant,
                self.steps,
                self.seed,
                &id,
                created_at,
                self.is_edit,
            ) {
                Ok(r) => record = Some(r),
                Err(e) => warnings.push(format!(
                    "{} {e}",
                    l(
                        "L’enregistrement automatique a échoué.",
                        "Automatic saving failed."
                    )
                )),
            }
        }
        let counted = match self.usage.record(&id, self.variant, created_at) {
            Ok(()) => true,
            Err(e) => {
                warnings.push(format!(
                    "{} {e}",
                    l(
                        "Le compteur d’images n’a pas été mis à jour.",
                        "The image count could not be updated."
                    )
                ));
                false
            }
        };
        Ok(Done {
            id,
            png: verified.data,
            record,
            counted,
            warnings,
            seed: self.seed,
            is_edit: self.is_edit,
        })
    }

    /// `run(_:_:log:stdout:timeout:steps:size:)`: the child's output in the log (or `stdout`),
    /// its progress every 400 ms, stopped by Cancel or its deadline and reaped before returning.
    #[allow(clippy::too_many_arguments)]
    fn process(
        &self,
        exe: &Path,
        args: &[String],
        log: &Path,
        stdout: Option<&Path>,
        timeout: u64,
        steps: Option<i64>,
        control: &Arc<Mutex<Control>>,
        ticket: u64,
        inbox: &Option<Inbox>,
    ) -> Step<()> {
        if Self::cancelled(control) {
            return Err(None);
        }
        let errors =
            std::fs::File::create(log).map_err(|_| Some("Cannot create worker log".to_string()))?;
        let output = match stdout {
            Some(p) => std::fs::File::create(p).map_err(|e| Some(e.to_string()))?,
            None => errors.try_clone().map_err(|e| Some(e.to_string()))?,
        };
        let mut child = {
            let mut c = control.lock().unwrap();
            if c.cancelled {
                return Err(None);
            }
            let child = Command::new(exe)
                .args(args)
                .stdin(Stdio::null())
                .stdout(output)
                .stderr(errors)
                .spawn()
                .map_err(|e| Some(e.to_string()))?;
            c.pid = Some(child.id() as i32);
            child
        };
        let mut deadline = Deadline::new(
            Instant::now(),
            Duration::from_secs(timeout),
            steps.map(|_| self.size),
            steps,
        );
        let outcome: Step<()> = loop {
            if child.try_wait().ok().flatten().is_some() {
                break if Self::cancelled(control) {
                    Err(None)
                } else {
                    Ok(())
                };
            }
            let wake = Instant::now() + Duration::from_millis(400);
            while Instant::now() < wake && !Self::cancelled(control) {
                std::thread::sleep(Duration::from_millis(10))
            }
            if Self::cancelled(control) {
                break Err(None);
            }
            let progress = steps.and_then(|s| progress(&tail(log), s));
            if !deadline.is_active(Instant::now(), progress.as_ref().and_then(|p| p.1)) {
                break fail(l(
                    "Le moteur image a dépassé le délai.",
                    "The image engine timed out.",
                ));
            }
            if let Some((text, _)) = progress {
                post(inbox, Out::Status { job: ticket, text })
            }
        };
        if outcome.is_err() {
            if child.try_wait().ok().flatten().is_none() {
                unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
            }
            // Reap the worker before another generation can start.
            for _ in 0..20 {
                if child.try_wait().ok().flatten().is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            if child.try_wait().ok().flatten().is_none() {
                let _ = child.kill();
            }
            let _ = child.wait();
            control.lock().unwrap().pid = None;
            return outcome;
        }
        let status = child.wait().map_err(|e| Some(e.to_string()))?;
        control.lock().unwrap().pid = None;
        if !status.success() {
            let t = tail(log);
            let all = lines(&t);
            let detail = all[all.len().saturating_sub(3)..].join("\n");
            return fail(if detail.is_empty() {
                l("Le moteur image s’est arrêté.", "The image engine stopped.")
            } else {
                &detail
            });
        }
        Ok(())
    }
}
