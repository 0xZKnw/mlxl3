//! Images › Image vers SVG (`SVGVectorizer`): Unlimited-SVG on the engine's `svg` command.
//! The pinned model package and its discovery, the partial document shown while the model
//! writes, the engine's final line, the run, the download and the page's actions.

use crate::State;
use crate::engine::Inbox;
use crate::i18n::l;
use crate::image_store::{self as store, File, J, Stop, parse_json};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

// MARK: the package (`SVGModelPackage`)

pub const REPOSITORY: &str = "0xzknw/Unlimited-SVG-EXL3-8bpw";
/// Immutable revision; later revisions only add the model card.
pub const REVISION: &str = "24945bccfb727fc56ca8dcb71f6f3bac390dcc02";
pub const DIRECTORY_NAME: &str = "Unlimited-SVG-EXL3-8bpw";

/// Files the engine reads (`checkpoint::inspect`, the vision tower and `tokenizer.json`).
const FILES: [(&str, i64, &str); 8] = [
    (
        "config.json",
        3400,
        "badd9809009318abf3f5439ebe9c37315ca34d5bb53785572b0d702aef74357c",
    ),
    (
        "model-vision.safetensors",
        802_803_056,
        "a3c3430bbd88cf8647c28fd34b11fbd37f5d6c7fc677d610e0d7237aec2fd336",
    ),
    (
        "model.safetensors",
        3_277_588_703,
        "49ede8aaef94a3a9abb1af5670dc1c02cc7eaaa30c9a7ac6a4eb7312d91893df",
    ),
    (
        "model.safetensors.index.json",
        659_686,
        "71166718c636c6c0b82743b95010c26f3d2cd2848d9013af96c05ffa178f1392",
    ),
    (
        "quantization_config.json",
        2_686_863,
        "c48f4c7ad7aba894cf7000aed788e1ce2bd0e54c641d13169c72594c7d8c701d",
    ),
    (
        "special_tokens_map.json",
        801,
        "ab4bd57ce17d62e39e0a39e739de1e407484f090f0b2c7e391312bca7a5b061a",
    ),
    (
        "tokenizer.json",
        10_350_376,
        "1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad",
    ),
    (
        "tokenizer_config.json",
        760_325,
        "6c0effa3f079bc97fb363e3813c0d272adde38d6c8645a06e0e1d554fef87f94",
    ),
];

pub const HUB: &str = "https://huggingface.co";

/// The package's files on a hub (tests serve them from a local one).
pub fn files_from(hub: &str) -> Vec<File> {
    FILES
        .iter()
        .map(|(name, size, sha256)| File {
            name: name.to_string(),
            url: format!("{hub}/{REPOSITORY}/resolve/{REVISION}/{name}"),
            size: *size,
            sha256: sha256.to_string(),
        })
        .collect()
}

pub fn total_bytes() -> i64 {
    FILES.iter().map(|f| f.1).sum()
}

pub fn destination(models_root: &Path) -> PathBuf {
    models_root.join(DIRECTORY_NAME)
}

/// Discovery only stats the files (exact published sizes); the installer verified their SHA-256.
pub fn is_installed(directory: &Path) -> bool {
    FILES.iter().all(|(name, size, _)| {
        std::fs::metadata(store::resolve(&directory.join(name)))
            .is_ok_and(|m| m.is_file() && m.len() as i64 == *size)
    })
}

/// Managed folder first, then an `hf download` snapshot of this repository.
pub fn installed_directory(models_root: &Path, hub_cache: Option<&Path>) -> Option<PathBuf> {
    let managed = destination(models_root);
    if is_installed(&managed) {
        return Some(managed);
    }
    let snapshots = hub_cache?
        .join(format!("models--{}", REPOSITORY.replace('/', "--")))
        .join("snapshots");
    let pinned = snapshots.join(REVISION);
    if is_installed(&pinned) {
        return Some(pinned);
    }
    let mut revisions: Vec<String> = std::fs::read_dir(&snapshots)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    // Swift orders Strings by their canonical (NFC) scalars.
    revisions.sort_by_cached_key(|n| n.nfc().collect::<String>());
    revisions
        .into_iter()
        .map(|r| snapshots.join(r))
        .find(|d| is_installed(d))
}

// MARK: the partial document (`SVGPartial`)

/// Elements that paint when they are not inside a non-rendered container.
const SHAPES: [&str; 11] = [
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "text",
    "image",
    "use",
    "foreignObject",
];
/// Containers whose content is only referenced or metadata, never painted where it stands.
const HIDDEN: [&str; 13] = [
    "defs",
    "clipPath",
    "mask",
    "pattern",
    "marker",
    "symbol",
    "linearGradient",
    "radialGradient",
    "filter",
    "style",
    "title",
    "desc",
    "metadata",
];

/// Swift's `==` on Strings: canonical equivalence.
fn same(a: &str, b: &str) -> bool {
    a == b || a.nfc().eq(b.nfc())
}

/// Where `pattern` (Characters, compared as Swift does) starts in `g` at or after `from`.
fn find(g: &[&str], from: usize, pattern: &[&str]) -> Option<usize> {
    (from..g.len()).find(|&i| {
        g.len() - i >= pattern.len() && pattern.iter().enumerate().all(|(k, p)| g[i + k] == *p)
    })
}

/// A document the model is still writing, made renderable: cut after its last complete tag,
/// open tags closed.
pub fn renderable(text: &str) -> Option<String> {
    scan(text).map(|s| s.0)
}

/// The renderable document, and whether it paints anything yet. Models write `<defs>`
/// (gradients, filters…) first, often for hundreds of tokens: rendering that gives a fully
/// transparent image. Works on Characters (grapheme clusters), like the Swift scan.
pub fn scan(text: &str) -> Option<(String, bool)> {
    let all: Vec<&str> = text.graphemes(true).collect();
    let start = find(&all, 0, &["<", "s", "v", "g"])?;
    let body = &all[start..];
    let mut open: Vec<String> = Vec::new();
    let mut draws = false;
    let mut cut: Option<usize> = None;
    let mut index = 0;
    let name = |tag: &[&str]| -> String {
        tag.iter()
            .take_while(|c| *c != &"/" && !c.chars().next().is_some_and(char::is_whitespace))
            .copied()
            .collect()
    };
    while let Some(tag_start) = (index..body.len()).find(|&i| body[i] == "<") {
        // Comments and CDATA may hold `>`: they end at their own terminator.
        let special = [
            (&["<", "!", "-", "-"][..], &["-", "-", ">"][..]),
            (
                &["<", "!", "[", "C", "D", "A", "T", "A", "["][..],
                &["]", "]", ">"][..],
            ),
        ]
        .into_iter()
        .find(|(opener, _)| {
            body.len() - tag_start >= opener.len()
                && opener
                    .iter()
                    .enumerate()
                    .all(|(k, o)| body[tag_start + k] == *o)
        });
        if let Some((opener, terminator)) = special {
            let Some(end) = find(body, tag_start + opener.len(), terminator) else {
                break;
            };
            cut = Some(end + terminator.len());
            index = end + terminator.len();
            continue;
        }
        // The tag ends at the first `>` outside a quoted attribute value; an unfinished tag
        // stops the scan.
        let mut quote: Option<&str> = None;
        let mut tag_end = None;
        for (cursor, &c) in body.iter().enumerate().skip(tag_start + 1) {
            if let Some(active) = quote {
                if c == active {
                    quote = None
                }
            } else if c == "\"" || c == "'" {
                quote = Some(c);
            } else if c == ">" {
                tag_end = Some(cursor);
                break;
            }
        }
        let Some(tag_end) = tag_end else { break };
        let tag = &body[tag_start + 1..tag_end];
        if tag.first() == Some(&"/") {
            let closed = name(&tag[1..]);
            if let Some(position) = open.iter().rposition(|o| same(o, &closed)) {
                open.truncate(position)
            }
        } else if tag.first() != Some(&"!") && tag.first() != Some(&"?") {
            let element = name(tag);
            if !draws
                && SHAPES.iter().any(|s| same(s, &element))
                && !open.iter().any(|o| HIDDEN.iter().any(|h| same(h, o)))
            {
                draws = true
            }
            if tag.last() != Some(&"/") {
                open.push(element)
            }
        }
        cut = Some(tag_end + 1);
        index = tag_end + 1;
        if open.is_empty() {
            break;
        }
    }
    let cut = cut.filter(|c| *c > 0)?;
    let mut document = body[..cut].concat();
    for element in open.iter().rev() {
        document.push_str(&format!("</{element}>"))
    }
    Some((document, draws))
}

// MARK: the result (`SVGVectorization`, `SVGEngineEvent`)

#[derive(Clone, Debug, PartialEq)]
pub struct Vectorization {
    pub svg: String,
    /// False when the model stopped before `</svg>` (token limit, loop or cancel) and the
    /// document was closed here.
    pub complete: bool,
    /// The engine stopped the model because it was repeating itself.
    pub repeated: bool,
    pub tokens: i64,
    /// Vision encoding + image prefill + decoding (model loading excluded).
    pub seconds: f64,
    pub decode_seconds: f64,
    pub source: PathBuf,
}

impl Vectorization {
    pub fn tokens_per_second(&self) -> Option<f64> {
        (self.decode_seconds > 0.0).then(|| self.tokens as f64 / self.decode_seconds)
    }

    /// `<source name>.svg`, never empty.
    pub fn filename(&self) -> String {
        let path = crate::macos::file_system_path(&self.source.to_string_lossy());
        let stem = deleting_path_extension(&last_path_component(&path));
        format!("{}.svg", if stem.is_empty() { "Vector" } else { &stem })
    }

    /// The composer's line once the run is over.
    pub fn summary(&self) -> String {
        if self.repeated {
            return format!(
                "{} tokens{}",
                self.tokens,
                l(
                    " · arrêté : le modèle se répétait, dessin gardé avant la boucle",
                    " · stopped: the model was repeating itself, drawing kept up to the loop"
                )
            );
        }
        if !self.complete {
            return format!(
                "{} tokens{}",
                self.tokens,
                l(
                    " · arrêté avant la fin, SVG fermé tel quel",
                    " · stopped before the end, SVG closed as is"
                )
            );
        }
        let seconds = crate::macos::format_number(self.seconds, 1);
        let speed = self
            .tokens_per_second()
            .map(|t| format!(" · {} tok/s", crate::macos::format_number(t, 0)))
            .unwrap_or_default();
        format!(
            "{} tokens {} {seconds} s{speed}",
            self.tokens,
            l("en", "in")
        )
    }
}

/// `URL.lastPathComponent` for an absolute path: trailing slashes dropped, `/` for the root.
pub fn last_path_component(path: &str) -> String {
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() {
        return if path.starts_with('/') {
            "/".into()
        } else {
            String::new()
        };
    }
    trimmed.rsplit('/').next().unwrap_or_default().to_string()
}

/// The dot that starts a name's extension, as `URL` finds it: the last one, with something
/// after it and something other than dots before it.
fn extension_dot(name: &str) -> Option<usize> {
    let dot = name.rfind('.')?;
    if name[..dot].bytes().all(|b| b == b'.') {
        return None;
    }
    (dot + 1 < name.len()).then_some(dot)
}

/// `URL.pathExtension` of a name: empty when it holds a space.
pub fn path_extension(name: &str) -> String {
    extension_dot(name)
        .map(|d| &name[d + 1..])
        .filter(|e| !e.contains(' '))
        .unwrap_or_default()
        .to_string()
}

/// `URL.deletingPathExtension().lastPathComponent` of a name.
pub fn deleting_path_extension(name: &str) -> String {
    extension_dot(name).map_or(name, |d| &name[..d]).to_string()
}

/// One JSON line of `mlxl3-rs svg`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Event {
    pub event: String,
    pub tokens: Option<i64>,
    pub text: Option<String>,
    pub svg: Option<String>,
    pub finished: Option<bool>,
    /// `eos`, `max_tokens` or `repetition` (engine 2.0.43 and later).
    pub stop_reason: Option<String>,
    pub seconds: Option<f64>,
    pub encode_seconds: Option<f64>,
    pub prefill_seconds: Option<f64>,
    pub decode_seconds: Option<f64>,
    pub message: Option<String>,
}

fn missing_error() -> String {
    l(
        "Les données n’ont pas pu être lues car elles sont introuvables.",
        "The data couldn’t be read because it is missing.",
    )
    .into()
}
fn format_error() -> String {
    l(
        "Impossible de lire les données car le format n’est pas correct.",
        "The data couldn’t be read because it isn’t in the correct format.",
    )
    .into()
}

/// `JSONDecoder().decode(SVGEngineEvent.self, from:)`, with `localizedDescription`'s wording
/// for its two failures (`event` missing or null; anything else).
pub fn decode_event(line: &[u8]) -> Result<Event, String> {
    let o = parse_json(line).ok_or_else(format_error)?;
    // A keyed container from `null` is a missing value; from anything else, a mismatch.
    if o == J::Null {
        return Err(missing_error());
    }
    if !matches!(o, J::Obj(_)) {
        return Err(format_error());
    }
    let event = match o.get("event") {
        None | Some(J::Null) => return Err(missing_error()),
        Some(J::Str(s)) => s.clone(),
        Some(_) => return Err(format_error()),
    };
    let opt = |key: &str, f: fn(&J) -> Result<J, ()>| -> Result<Option<J>, String> {
        match o.get(key) {
            None | Some(J::Null) => Ok(None),
            Some(v) => f(v).map(Some).map_err(|_| format_error()),
        }
    };
    let int = |v: &J| store::j_int(v).map(|_| v.clone());
    let num = |v: &J| match v {
        J::Num(t) if t.parse::<f64>().is_ok_and(f64::is_finite) => Ok(v.clone()),
        _ => Err(()),
    };
    let string = |v: &J| {
        if matches!(v, J::Str(_)) {
            Ok(v.clone())
        } else {
            Err(())
        }
    };
    let boolean = |v: &J| {
        if matches!(v, J::Bool(_)) {
            Ok(v.clone())
        } else {
            Err(())
        }
    };
    let as_int = |v: Option<J>| v.and_then(|v| store::j_int(&v).ok());
    let as_f64 = |v: Option<J>| {
        v.and_then(|v| {
            if let J::Num(t) = v {
                t.parse::<f64>().ok()
            } else {
                None
            }
        })
    };
    let as_str = |v: Option<J>| v.and_then(|v| if let J::Str(s) = v { Some(s) } else { None });
    // Members in declaration order: the first mismatch is the error.
    Ok(Event {
        event,
        tokens: as_int(opt("tokens", int)?),
        text: as_str(opt("text", string)?),
        svg: as_str(opt("svg", string)?),
        finished: opt("finished", boolean)?.map(|v| v == J::Bool(true)),
        stop_reason: as_str(opt("stop_reason", string)?),
        seconds: as_f64(opt("seconds", num)?),
        encode_seconds: as_f64(opt("encode_seconds", num)?),
        prefill_seconds: as_f64(opt("prefill_seconds", num)?),
        decode_seconds: as_f64(opt("decode_seconds", num)?),
        message: as_str(opt("message", string)?),
    })
}

/// Parses the final line. A document cut before `</svg>` is closed and returned as
/// incomplete; only output with no renderable `<svg …>` at all is an error.
pub fn vectorization(line: &[u8], source: &Path) -> Result<Vectorization, String> {
    let event = decode_event(line)?;
    if event.event == "error" {
        let message = event.message.unwrap_or_default();
        return Err(if message.is_empty() {
            l("Le moteur a échoué.", "The engine failed.").into()
        } else {
            message
        });
    }
    if event.event != "done" {
        return Err(l(
            "Réponse du moteur incomplète.",
            "Incomplete engine response.",
        )
        .into());
    }
    let decode = event.decode_seconds.unwrap_or(0.0);
    let seconds =
        event.encode_seconds.unwrap_or(0.0) + event.prefill_seconds.unwrap_or(0.0) + decode;
    let repeated = event.stop_reason.as_deref() == Some("repetition");
    let tokens = event.tokens.unwrap_or(0);
    if let Some(svg) = event.svg.filter(|s| !s.is_empty()) {
        return Ok(Vectorization {
            svg,
            complete: true,
            repeated,
            tokens,
            seconds,
            decode_seconds: decode,
            source: source.to_path_buf(),
        });
    }
    let partial = event.text.as_deref().and_then(renderable).ok_or_else(|| {
        l(
            "Le modèle n’a pas produit de SVG.",
            "The model produced no SVG.",
        )
        .to_string()
    })?;
    Ok(Vectorization {
        svg: partial,
        complete: false,
        repeated,
        tokens,
        seconds,
        decode_seconds: decode,
        source: source.to_path_buf(),
    })
}

/// `SVGStyle`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Style {
    /// Greedy decoding: icons, logos, illustrations and charts (the model card's default).
    #[default]
    Graphic,
    /// Sampling at T 0.6 for photographs (the model card's advice).
    Photo,
}

impl Style {
    pub fn title(self) -> &'static str {
        if self == Style::Photo {
            l("Photo", "Photo")
        } else {
            l("Graphique / icône", "Graphic / icon")
        }
    }
    /// `String(style.temperature)`.
    pub fn temperature(self) -> &'static str {
        if self == Style::Photo { "0.6" } else { "0.0" }
    }
}

/// The model's whole context (32768) minus the 1060-token image prompt.
pub const MAX_TOKENS: i64 = 31_708;
pub const PROGRESS_EVERY: i64 = 32;

pub fn arguments(model: &Path, image: &Path, style: Style) -> Vec<String> {
    vec![
        "svg".into(),
        model.display().to_string(),
        "--image".into(),
        image.display().to_string(),
        "--max-tokens".into(),
        MAX_TOKENS.to_string(),
        "--temperature".into(),
        style.temperature().into(),
        "--progress-every".into(),
        PROGRESS_EVERY.to_string(),
    ]
}

/// `UTType(filenameExtension: url.pathExtension)?.conforms(to: .image)`.
pub fn is_image(path: &Path) -> bool {
    let ext = path_extension(&last_path_component(&crate::macos::file_system_path(
        &path.to_string_lossy(),
    )));
    crate::macos::conforms(&ext, "public.image")
}

// MARK: state

/// `SVGVectorizer.Availability`.
#[derive(Clone, Debug, PartialEq)]
pub enum Availability {
    Checking,
    Installed(PathBuf),
    Missing,
    Downloading(i64, i64),
    Failed(String),
}

/// A picture as the page draws it.
pub type Picture = Option<rune::Pixels>;
/// Decoded RGBA pixels, as a worker hands them over.
pub type Raw = Option<(u32, u32, Vec<u8>)>;

/// A document drawn now, for the demo scenes.
pub fn drawn(svg: &str) -> Picture {
    picture(draw(svg, PICTURE_SIDE))
}

fn picture(raw: Raw) -> Picture {
    raw.map(|(w, h, rgba)| rune::Pixels::from_rgba(w, h, rgba))
}

pub struct Vectorizer {
    pub availability: Availability,
    pub source: Option<PathBuf>,
    pub style: Style,
    pub running: bool,
    pub status: String,
    pub generated_tokens: i64,
    pub live_text: String,
    /// Rendering of the document so far, refreshed while the model writes it.
    pub live_preview: Picture,
    live_renderable: Option<String>,
    pub result: Option<Vectorization>,
    /// None until drawn; Some(None) when the document does not draw.
    pub result_preview: Option<Picture>,
    pub error: Option<String>,
    /// The result panel shows the code instead of the picture (`showsCode`).
    pub shows_code: bool,
    pub drop_targeted: bool,
    /// The page's `.task`: the lookup already ran for this visit.
    pub looked_up: bool,
    pub models_root: PathBuf,
    pub hub_cache: Option<PathBuf>,
    /// The engine; none: the app's (`CLIResolver.executable`). Tests give a fake.
    pub executable: Option<PathBuf>,
    /// Tests trust their local server's certificate.
    pub ca: Option<PathBuf>,
    /// Where the files download from; tests point it at their local server.
    pub hub: String,
    /// Demo scenes: the page shows what they set and runs nothing.
    pub demo: bool,
    lookup: u64,
    download_cancel: Option<Arc<AtomicBool>>,
    job: u64,
    run: Option<Run>,
    rendering: bool,
    render_next: Option<String>,
    next: u64,
}

impl Default for Vectorizer {
    fn default() -> Self {
        Vectorizer {
            availability: Availability::Checking,
            source: None,
            style: Style::Graphic,
            running: false,
            status: String::new(),
            generated_tokens: 0,
            live_text: String::new(),
            live_preview: None,
            live_renderable: None,
            result: None,
            result_preview: None,
            error: None,
            shows_code: false,
            drop_targeted: false,
            looked_up: false,
            models_root: store::Catalog::default_models_root(),
            hub_cache: store::default_hub_cache(),
            executable: None,
            ca: None,
            hub: HUB.into(),
            demo: false,
            lookup: 0,
            download_cancel: None,
            job: 0,
            run: None,
            rendering: false,
            render_next: None,
            next: 0,
        }
    }
}

impl Vectorizer {
    fn ticket(&mut self) -> u64 {
        self.next += 1;
        self.next
    }
    pub fn model_directory(&self) -> Option<&Path> {
        if let Availability::Installed(p) = &self.availability {
            Some(p)
        } else {
            None
        }
    }
    pub fn can_run(&self) -> bool {
        self.model_directory().is_some() && self.source.is_some() && !self.running
    }
    pub fn is_downloading(&self) -> bool {
        matches!(self.availability, Availability::Downloading(..))
    }

    fn clear_live(&mut self) {
        self.live_text.clear();
        self.live_preview = None;
        self.live_renderable = None;
        self.generated_tokens = 0;
        self.render_next = None;
    }
}

/// A running engine: the latest progress waits here until the window takes it, so a fast
/// engine never queues more than one update (`DispatchQueue.main.sync` in Swift).
#[derive(Clone, Default)]
struct Run {
    inner: Arc<Mutex<RunState>>,
}
#[derive(Default)]
struct RunState {
    cancelled: bool,
    pid: Option<u32>,
    progress: Option<(Option<i64>, Option<String>)>,
    waiting: bool,
}

impl Run {
    /// `CLICommand.cancel()`: SIGTERM, then SIGKILL after 2 s.
    fn cancel(&self) {
        let mut g = self.inner.lock().unwrap();
        g.cancelled = true;
        if let Some(pid) = g.pid.take() {
            unsafe { libc::kill(pid as i32, libc::SIGTERM) };
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(2));
                unsafe { libc::kill(pid as i32, libc::SIGKILL) };
            });
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Out {
    Lookup {
        request: u64,
        found: Option<PathBuf>,
    },
    DownloadProgress {
        completed: i64,
        total: i64,
    },
    DownloadDone(Result<PathBuf, Option<String>>),
    Loaded {
        job: u64,
    },
    Progress {
        job: u64,
    },
    /// A partial document drawn (or not) while the model writes.
    Live {
        job: u64,
        picture: Raw,
    },
    /// `Err(None)`: cancelled.
    Finished {
        job: u64,
        result: Result<(Vectorization, Raw), Option<String>>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub out: Out,
}

fn post(inbox: &Option<Inbox>, out: Out) {
    if let Some(i) = inbox {
        i.push(crate::engine::Event::Svg(Message { out }))
    }
}

/// The pixels of an SVG document, at most `max` px on its longer side.
fn draw(svg: &str, max: u32) -> Raw {
    crate::macos::svg_rgba(svg.as_bytes(), max)
}

const PICTURE_SIDE: u32 = 1400;

impl State {
    /// The page's `.task { await vectorizer.refresh() }`, each time the SVG tab appears.
    pub fn svg_follow_page(&mut self) {
        if self.svg.demo {
            return;
        }
        let shown = self.page == crate::Page::Image && self.image.tab == crate::image::Tab::Svg;
        if !shown {
            self.svg.looked_up = false;
            return;
        }
        if !self.svg.looked_up {
            self.svg.looked_up = true;
            self.svg_refresh()
        }
    }

    /// `refresh()`.
    pub fn svg_refresh(&mut self) {
        if self.svg.demo || self.svg.is_downloading() {
            return;
        }
        let request = self.svg.ticket();
        self.svg.lookup = request;
        let (root, cache, inbox) = (
            self.svg.models_root.clone(),
            self.svg.hub_cache.clone(),
            self.inbox.clone(),
        );
        std::thread::spawn(move || {
            post(
                &inbox,
                Out::Lookup {
                    request,
                    found: installed_directory(&root, cache.as_deref()),
                },
            )
        });
    }

    /// `download()`.
    pub fn svg_download(&mut self) {
        let v = &mut self.svg;
        if v.demo || v.download_cancel.is_some() || v.running {
            return;
        }
        v.availability = Availability::Downloading(0, total_bytes());
        let cancel = Arc::new(AtomicBool::new(false));
        v.download_cancel = Some(cancel.clone());
        let (destination, ca, hub, inbox) = (
            destination(&v.models_root),
            v.ca.clone(),
            v.hub.clone(),
            self.inbox.clone(),
        );
        std::thread::spawn(move || {
            let curl = store::Curl {
                cancel: cancel.clone(),
                ca,
            };
            let fetch =
                |f: &File, target: &Path, report: &dyn Fn(i64)| curl.fetch(f, target, report);
            let progress = |c: i64, t: i64| {
                post(
                    &inbox,
                    Out::DownloadProgress {
                        completed: c,
                        total: t,
                    },
                )
            };
            let result =
                match store::install(&files_from(&hub), &destination, &progress, &cancel, &fetch) {
                    Ok(()) => Ok(destination),
                    Err(Stop::Cancelled) => Err(None),
                    Err(Stop::Failed(m)) => Err(Some(m)),
                };
            post(&inbox, Out::DownloadDone(result));
        });
    }

    pub fn svg_cancel_download(&mut self) {
        if let Some(c) = &self.svg.download_cancel {
            c.store(true, Ordering::Relaxed)
        }
    }

    /// `SVGVectorizePane.accept`: one image file, while nothing runs.
    pub fn svg_accept(&mut self, paths: &[PathBuf]) -> bool {
        let [path] = paths else { return false };
        if self.svg.running || !path.is_absolute() || !is_image(path) {
            return false;
        }
        self.svg_choose(path.clone());
        true
    }

    /// `choose(_:)`.
    pub fn svg_choose(&mut self, path: PathBuf) {
        let v = &mut self.svg;
        if v.running || !path.is_absolute() {
            return;
        }
        v.source = Some(path);
        v.result = None;
        v.result_preview = None;
        v.error = None;
        v.clear_live();
    }

    /// `updateLive(_:)`: re-renders only when a new tag was completed, and only once the
    /// document paints something (until then the page shows the code being written).
    fn svg_update_live(&mut self, text: String) {
        let partial = scan(&text);
        self.svg.live_text = text;
        let Some((document, draws)) = partial else {
            return;
        };
        if self.svg.live_renderable.as_deref() == Some(document.as_str()) {
            return;
        }
        self.svg.live_renderable = Some(document.clone());
        // A transparent image would replace the waiting state and leave the panel blank.
        if !draws {
            return;
        }
        if self.svg.rendering {
            self.svg.render_next = Some(document);
            return;
        }
        self.svg_render_live(document);
    }

    fn svg_render_live(&mut self, document: String) {
        self.svg.rendering = true;
        let (job, inbox) = (self.svg.job, self.inbox.clone());
        std::thread::spawn(move || {
            post(
                &inbox,
                Out::Live {
                    job,
                    picture: draw(&document, PICTURE_SIDE),
                },
            );
        });
    }

    /// `run()`.
    pub fn svg_run(&mut self) {
        if self.svg.demo || !self.svg.can_run() {
            return;
        }
        let (Some(model), Some(image)) = (
            self.svg.model_directory().map(Path::to_path_buf),
            self.svg.source.clone(),
        ) else {
            return;
        };
        let job = self.svg.ticket();
        let v = &mut self.svg;
        v.job = job;
        v.running = true;
        v.error = None;
        v.result = None;
        v.result_preview = None;
        v.clear_live();
        v.status = l("Chargement du modèle…", "Loading the model…").into();
        let args = arguments(&model, &image, v.style);
        let run = Run::default();
        v.run = Some(run.clone());
        let (exe, overridden, inbox) = (
            v.executable.clone().or_else(crate::engine::executable),
            v.executable.is_some(),
            self.inbox.clone(),
        );
        std::thread::spawn(move || {
            let result = match run_engine(exe, overridden, &args, job, &run, &inbox) {
                Ok(last) => vectorization(&last, &image)
                    .map(|v| {
                        let picture = draw(&v.svg, PICTURE_SIDE);
                        (v, picture)
                    })
                    .map_err(Some),
                Err(e) => Err(e),
            };
            post(&inbox, Out::Finished { job, result });
        });
    }

    pub fn svg_cancel(&mut self) {
        if let Some(r) = &self.svg.run {
            r.cancel()
        }
    }

    /// `save(select:)`: the document in a file the person picks, beside the source image.
    pub fn svg_save(&mut self) {
        let Some(result) = &self.svg.result else {
            return;
        };
        let directory = result.source.parent().map(|d| d.display().to_string());
        let Some(path) =
            crate::macos::save_panel(&result.filename(), directory.as_deref(), "public.svg-image")
        else {
            return;
        };
        if let Err(e) = store::write_atomic(Path::new(&path), result.svg.as_bytes()) {
            self.svg.error = Some(e)
        }
    }

    pub fn svg_receive(&mut self, m: Message) {
        let v = &mut self.svg;
        match m.out {
            Out::Lookup { request, found } => {
                // A download started meanwhile keeps its state.
                if request != v.lookup || v.is_downloading() {
                    return;
                }
                v.availability = found.map_or(Availability::Missing, Availability::Installed);
            }
            Out::DownloadProgress { completed, total } => {
                if v.is_downloading() {
                    v.availability = Availability::Downloading(completed, total)
                }
            }
            Out::DownloadDone(result) => {
                v.download_cancel = None;
                v.availability = match result {
                    Ok(path) => Availability::Installed(path),
                    Err(None) => Availability::Missing,
                    Err(Some(message)) => Availability::Failed(message),
                };
            }
            Out::Loaded { job } => {
                if job == v.job && v.running {
                    v.status = l("Lecture de l’image…", "Reading the image…").into()
                }
            }
            Out::Progress { job } => {
                let Some(run) = v.run.clone() else { return };
                let progress = {
                    let mut g = run.inner.lock().unwrap();
                    g.waiting = false;
                    g.progress.take()
                };
                if job != v.job || !v.running {
                    return;
                }
                let Some((tokens, text)) = progress else {
                    return;
                };
                if let Some(t) = tokens {
                    v.generated_tokens = t
                }
                if let Some(text) = text {
                    self.svg_update_live(text)
                }
                self.svg.status = l("Écriture du SVG…", "Writing the SVG…").into();
            }
            Out::Live { job, picture: raw } => {
                if job != v.job {
                    return;
                }
                v.rendering = false;
                if v.running && raw.is_some() {
                    v.live_preview = picture(raw)
                }
                if let Some(next) = v.render_next.take()
                    && v.running
                {
                    self.svg_render_live(next)
                }
            }
            Out::Finished { job, result } => {
                if job != v.job {
                    return;
                }
                match result {
                    Ok((output, raw)) => {
                        v.generated_tokens = output.tokens;
                        v.result = Some(output);
                        v.result_preview = Some(picture(raw));
                    }
                    Err(None) => {
                        // Keep what was drawn: the document so far becomes an incomplete result.
                        if let (Some(partial), Some(image)) =
                            (v.live_renderable.clone(), v.source.clone())
                        {
                            v.result = Some(Vectorization {
                                svg: partial,
                                complete: false,
                                repeated: false,
                                tokens: v.generated_tokens,
                                seconds: 0.0,
                                decode_seconds: 0.0,
                                source: image,
                            });
                            v.result_preview = Some(v.live_preview.clone());
                        }
                        v.error = None;
                    }
                    Err(Some(message)) => v.error = Some(message),
                }
                v.running = false;
                v.status.clear();
                v.run = None;
                v.rendering = false;
                v.render_next = None;
            }
        }
    }
}

/// `CLICommand.output(arguments, onLine:)` for `mlxl3 svg`: each line that decodes as an
/// event is handed over, and the last line is the result. A failure carries the stderr tail.
fn run_engine(
    exe: Option<PathBuf>,
    overridden: bool,
    args: &[String],
    job: u64,
    run: &Run,
    inbox: &Option<Inbox>,
) -> Result<Vec<u8>, Option<String>> {
    let exe = exe.ok_or_else(|| {
        Some(
            l(
                "Runtime Trellis introuvable. Réinstalle Trellis Desktop depuis le DMG.",
                "Trellis runtime not found. Reinstall Trellis Desktop from the DMG.",
            )
            .to_string(),
        )
    })?;
    let mut child = {
        let mut g = run.inner.lock().unwrap();
        if g.cancelled {
            return Err(None);
        }
        let mut command = Command::new(&exe);
        command
            .args(args)
            .current_dir(crate::engine::working_directory(&exe))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if overridden {
            command.env("MLXL3_OWNER_PID", std::process::id().to_string());
        }
        let child = command.spawn().map_err(|e| Some(e.to_string()))?;
        g.pid = Some(child.id());
        child
    };
    let mut stderr = child.stderr.take().unwrap();
    let errors = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = stderr.read_to_end(&mut b);
        b
    });
    let mut stdout = child.stdout.take().unwrap();
    let (mut result, mut pending, mut buf) = (Vec::new(), Vec::new(), [0u8; 65536]);
    let hand = |line: &[u8]| {
        let Ok(event) = decode_event(line) else {
            return;
        };
        match event.event.as_str() {
            "loaded" => post(inbox, Out::Loaded { job }),
            "progress" => {
                let mut g = run.inner.lock().unwrap();
                let (tokens, text) = g.progress.take().unwrap_or((None, None));
                g.progress = Some((event.tokens.or(tokens), event.text.or(text)));
                if !g.waiting {
                    g.waiting = true;
                    drop(g);
                    post(inbox, Out::Progress { job })
                }
            }
            _ => {}
        }
    };
    let mut failure = None;
    loop {
        let n = match stdout.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        pending.extend_from_slice(&buf[..n]);
        while let Some(i) = pending.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = pending.drain(..=i).take(i).collect();
            hand(&line);
            result = line;
        }
        if result.len() + pending.len() > 8_000_000 {
            run.cancel();
            failure = Some(
                l(
                    "La commande mlxl3 a renvoyé une réponse illisible.",
                    "The mlxl3 command returned an unreadable response.",
                )
                .to_string(),
            );
            break;
        }
    }
    if failure.is_some() {
        drop(stdout)
    }
    let status = child.wait().map_err(|e| Some(e.to_string()))?;
    let err = errors.join().unwrap_or_default();
    if let Some(f) = failure {
        return Err(Some(f));
    }
    let cancelled = {
        let mut g = run.inner.lock().unwrap();
        g.pid = None;
        g.cancelled
    };
    if cancelled {
        return Err(None);
    }
    if !status.success() {
        let fallback = if pending.is_empty() {
            &result
        } else {
            &pending
        };
        let tail = if err.is_empty() { fallback } else { &err };
        return Err(Some(
            String::from_utf8_lossy(&tail[tail.len().saturating_sub(8000)..]).into_owned(),
        ));
    }
    if !pending.is_empty() {
        hand(&pending);
        result = pending;
    }
    Ok(result)
}

#[cfg(test)]
#[path = "svg_tests.rs"]
mod tests;
