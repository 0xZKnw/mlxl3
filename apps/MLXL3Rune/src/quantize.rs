//! Quantization Studio (`QuantizationStudio.swift`): Safetensors → EXL3 with the bundled
//! `mlxl3-quantize` worker, its JSON on standard input and its JSON lines on standard output.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use rune::{El, TextEdit, col, el, row, text, text_input};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::State;
use crate::engine::{Event, Inbox};
use crate::i18n::{l, ls};
use crate::models_view::{Look, Notice, button, card, notice, section_title};
use crate::view::{Palette, glyph, style};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Source {
    pub source: String,
    pub revision: String,
    pub fingerprint: String,
    pub model_type: String,
    pub inference_supported: bool,
    pub conversion_supported: bool,
    pub reason: String,
    pub source_bytes: i64,
    pub parameters: i64,
    pub modules: Vec<String>,
    pub header_checked: bool,
    pub tied_head: bool,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Settings {
    pub bits: f64,
    pub head_bits: i64,
    pub rows: i64,
    pub sequence: i64,
    pub excluded: Vec<String>,
    pub keep_head: bool,
    pub calibration: String,
    pub validation: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            bits: 4.0,
            head_bits: 6,
            rows: 1024,
            sequence: 1024,
            excluded: vec![],
            keep_head: false,
            calibration: String::new(),
            validation: String::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Probe,
    Convert,
    Publish,
}

/// The worker's lines and its end, for the window.
#[derive(Clone, Debug, PartialEq)]
pub enum Msg {
    Line {
        serial: u64,
        kind: Kind,
        line: Vec<u8>,
    },
    Done {
        serial: u64,
        kind: Kind,
        result: Result<Vec<u8>, String>,
        cancelled: bool,
    },
    /// The conversation model's process is gone (`prepareForQuantization`).
    Prepared { serial: u64 },
}

/// A running worker: SIGTERM then SIGKILL, like `CLICommand.cancel()`.
#[derive(Clone, Default)]
pub struct Handle {
    inner: Arc<Mutex<(bool, Option<u32>)>>,
}

impl Handle {
    pub fn cancel(&self) {
        let mut g = self.inner.lock().unwrap();
        g.0 = true;
        if let Some(pid) = g.1.take() {
            unsafe { libc::kill(pid as i32, libc::SIGTERM) };
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(2));
                unsafe { libc::kill(pid as i32, libc::SIGKILL) };
            });
        }
    }
}

/// `CLICommand(executable:environment:).output([], input:, onLine:)`: the input on standard input,
/// each line delivered as it comes when `lines`, the result being the last line (else all of
/// standard output); a failure gives the end of standard error, else of the output.
pub fn run(
    exe: PathBuf,
    input: Vec<u8>,
    env: Vec<(String, String)>,
    lines: bool,
    serial: u64,
    kind: Kind,
    inbox: Inbox,
) -> Handle {
    let handle = Handle::default();
    let h = handle.clone();
    std::thread::spawn(move || {
        let push = |m: Msg| inbox.push(Event::Quantize(m));
        let result = (|| -> Result<Vec<u8>, String> {
            let mut child = {
                let mut g = h.inner.lock().unwrap();
                if g.0 {
                    return Err(String::new());
                }
                let child = Command::new(&exe)
                    .envs(env)
                    .env("MLXL3_OWNER_PID", std::process::id().to_string())
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .map_err(|e| e.to_string())?;
                g.1 = Some(child.id());
                child
            };
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(&input);
            }
            let mut stderr = child.stderr.take().unwrap();
            let errors = std::thread::spawn(move || {
                let mut b = Vec::new();
                let _ = stderr.read_to_end(&mut b);
                b
            });
            let mut stdout = child.stdout.take().unwrap();
            let (mut result, mut pending, mut buf) = (Vec::new(), Vec::new(), [0u8; 8192]);
            loop {
                let n = match stdout.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                if lines {
                    pending.extend_from_slice(&buf[..n]);
                    while let Some(i) = pending.iter().position(|b| *b == b'\n') {
                        let line: Vec<u8> = pending.drain(..=i).take(i).collect();
                        result = line.clone();
                        push(Msg::Line { serial, kind, line });
                    }
                } else {
                    result.extend_from_slice(&buf[..n]);
                }
                if result.len() + pending.len() > 8_000_000 {
                    h.cancel();
                    return Err(l(
                        "La commande mlxl3 a renvoyé une réponse illisible.",
                        "The mlxl3 command returned an unreadable response.",
                    )
                    .into());
                }
            }
            let status = child.wait().map_err(|e| e.to_string())?;
            let err = errors.join().unwrap_or_default();
            if h.inner.lock().unwrap().0 {
                return Err(String::new());
            }
            if !status.success() {
                let fallback = if pending.is_empty() {
                    &result
                } else {
                    &pending
                };
                let tail = if err.is_empty() { fallback } else { &err };
                return Err(
                    String::from_utf8_lossy(&tail[tail.len().saturating_sub(8000)..]).to_string(),
                );
            }
            if lines && !pending.is_empty() {
                push(Msg::Line {
                    serial,
                    kind,
                    line: pending.clone(),
                });
                result = pending;
            }
            Ok(result)
        })();
        let cancelled = {
            let mut g = h.inner.lock().unwrap();
            g.1 = None;
            g.0
        };
        push(Msg::Done {
            serial,
            kind,
            result,
            cancelled,
        });
    });
    handle
}

pub struct Quantizer {
    pub input: TextEdit,
    /// The input the current source belongs to: an edit drops the inspection (`input.didSet`).
    pub input_seen: String,
    pub settings: Settings,
    pub source: Option<Source>,
    pub inspecting: bool,
    pub converting: bool,
    pub progress: Option<f64>,
    pub phase: String,
    pub logs: String,
    pub error: Option<String>,
    pub output: Option<String>,
    pub quality: Option<String>,
    pub publish_repo: TextEdit,
    pub publish_private: bool,
    pub publishing: bool,
    pub published: Option<String>,
    pub publish_error: Option<String>,
    pub token_saved: bool,
    completed_job: Option<String>,
    pub serial: u64,
    handle: Option<Handle>,
    job: Option<String>,
    pub stop_requested: bool,
    /// The conversion waiting for the conversation model to unload: its output folder and request.
    waiting: Option<(String, f64, i64)>,
    pub worker_override: Option<PathBuf>,
    pub jobs_dir: PathBuf,
    /// The page's own state (`@State` in the view).
    pub expert: bool,
    pub preset: f64,
    pub flash_bits: f64,
    pub flash_rows: i64,
    pub exclusions: TextEdit,
    pub validate: bool,
    pub token_input: TextEdit,
    pub confirm_publish: bool,
    pub show_log: bool,
    pub show_modules: bool,
    /// Tests replace the Keychain.
    pub token_store: Option<Arc<Mutex<Option<String>>>>,
}

impl Default for Quantizer {
    fn default() -> Self {
        let jobs = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_default()
            .join("Library/Application Support/io.mlxl3.desktop/quantization-jobs");
        Quantizer {
            input: TextEdit::new(""),
            input_seen: String::new(),
            settings: Settings::default(),
            source: None,
            inspecting: false,
            converting: false,
            progress: None,
            phase: String::new(),
            logs: String::new(),
            error: None,
            output: None,
            quality: None,
            publish_repo: TextEdit::new(""),
            publish_private: true,
            publishing: false,
            published: None,
            publish_error: None,
            token_saved: false,
            completed_job: None,
            serial: 0,
            handle: None,
            job: None,
            stop_requested: false,
            waiting: None,
            worker_override: None,
            jobs_dir: jobs,
            expert: false,
            preset: 4.0,
            flash_bits: 4.0,
            flash_rows: 128,
            exclusions: TextEdit::new(""),
            validate: false,
            token_input: TextEdit::new(""),
            confirm_publish: false,
            show_log: false,
            show_modules: false,
            token_store: None,
        }
    }
}

/// `HuggingFaceToken.isPlausible`.
pub fn plausible_token(token: &str) -> bool {
    let n = token.chars().count();
    token.starts_with("hf_")
        && (8..=256).contains(&n)
        && token
            .chars()
            .all(|c| (c as u32) > 0x20 && (c as u32) < 0x7f)
}

/// `publishRepoValid`: `owner/name`, ASCII letters, digits and `-_.`, no leading dot, no `..`.
pub fn valid_repo(repo: &str) -> bool {
    let parts: Vec<&str> = repo.trim().split('/').collect();
    parts.len() == 2
        && parts.iter().all(|p| {
            !p.is_empty()
                && unicode_segmentation::UnicodeSegmentation::graphemes(*p, true).count() <= 96
                && !p.starts_with('.')
                && !p.contains("..")
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        })
}

/// `URL(string:)?.host == "huggingface.co"` for the worker's published address.
pub fn huggingface_url(address: &str) -> bool {
    let Some((scheme, rest)) = address.split_once("://") else {
        return false;
    };
    if scheme.is_empty()
        || !scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
        || address.chars().any(|c| c.is_whitespace())
    {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = authority.rsplit('@').next().unwrap_or("");
    let host = host.split(':').next().unwrap_or("");
    host == "huggingface.co"
}

/// `String(describing: metrics["tokens"] ?? 0)`: an NSNumber's description.
fn number_description(v: Option<&Value>) -> String {
    match v {
        None => "0".into(),
        Some(Value::Number(n)) => n
            .as_i64()
            .map(|i| i.to_string())
            .or_else(|| n.as_u64().map(|u| u.to_string()))
            .unwrap_or_else(|| {
                let f = n.as_f64().unwrap_or(0.0);
                if f.fract() == 0.0 && f.abs() < 1e15 {
                    format!("{}", f as i64)
                } else {
                    format!("{f}")
                }
            }),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => {
            if *b {
                "1".into()
            } else {
                "0".into()
            }
        }
        Some(Value::Null) => "<null>".into(),
        Some(other) => other.to_string(),
    }
}

/// The quality line of a validated conversion.
pub fn quality_line(metrics: &Value) -> Option<String> {
    let (ppl, teacher, kl) = (
        metrics.get("ppl")?.as_f64()?,
        metrics.get("teacher_ppl")?.as_f64()?,
        metrics.get("kl")?.as_f64()?,
    );
    Some(format!(
        "PPL {ppl:.4} · Source {teacher:.4} · KL {kl:.6} · {} tokens",
        number_description(metrics.get("tokens"))
    ))
}

/// The excluded prefixes typed in Expert mode: one per line or comma separated.
pub fn exclusions(text: &str) -> Vec<String> {
    text.split([
        ',', '\n', '\r', '\u{0B}', '\u{0C}', '\u{85}', '\u{2028}', '\u{2029}',
    ])
    .map(|p| p.trim().to_string())
    .filter(|p| !p.is_empty())
    .collect()
}

// MARK: Keychain (`HuggingFaceToken`: service io.mlxl3.desktop.huggingface, account write-token)

mod keychain {
    use std::ffi::c_void;
    const SERVICE: &str = "io.mlxl3.desktop.huggingface";
    const ACCOUNT: &str = "write-token";
    #[link(name = "Security", kind = "framework")]
    unsafe extern "C" {
        fn SecKeychainFindGenericPassword(
            k: *const c_void,
            sl: u32,
            s: *const u8,
            al: u32,
            a: *const u8,
            pl: *mut u32,
            p: *mut *mut c_void,
            item: *mut *mut c_void,
        ) -> i32;
        fn SecKeychainAddGenericPassword(
            k: *const c_void,
            sl: u32,
            s: *const u8,
            al: u32,
            a: *const u8,
            pl: u32,
            p: *const u8,
            item: *mut *mut c_void,
        ) -> i32;
        fn SecKeychainItemDelete(item: *mut c_void) -> i32;
        fn SecKeychainItemFreeContent(attrs: *mut c_void, data: *mut c_void) -> i32;
    }
    #[allow(clashing_extern_declarations)]
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    fn find(want_data: bool) -> (Option<String>, *mut c_void) {
        let (mut len, mut data, mut item) = (0u32, std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: the default keychain; the out-pointers are valid; returned data and item are freed by the callers below.
        let status = unsafe {
            SecKeychainFindGenericPassword(
                std::ptr::null(),
                SERVICE.len() as u32,
                SERVICE.as_ptr(),
                ACCOUNT.len() as u32,
                ACCOUNT.as_ptr(),
                if want_data {
                    &mut len
                } else {
                    std::ptr::null_mut()
                },
                if want_data {
                    &mut data
                } else {
                    std::ptr::null_mut()
                },
                &mut item,
            )
        };
        if status != 0 {
            return (None, std::ptr::null_mut());
        }
        let text = (want_data && !data.is_null())
            .then(|| {
                // SAFETY: `len` bytes at `data`, owned by Security until freed.
                let bytes =
                    unsafe { std::slice::from_raw_parts(data as *const u8, len as usize) }.to_vec();
                unsafe { SecKeychainItemFreeContent(std::ptr::null_mut(), data) };
                String::from_utf8(bytes).ok()
            })
            .flatten();
        (text, item)
    }

    pub fn read() -> Option<String> {
        let (text, item) = find(true);
        if !item.is_null() {
            unsafe { CFRelease(item) }
        }
        text.filter(|t| super::plausible_token(t))
    }

    pub fn delete() {
        loop {
            let (_, item) = find(false);
            if item.is_null() {
                return;
            }
            // SAFETY: an item found above, released after its deletion.
            let status = unsafe { SecKeychainItemDelete(item) };
            unsafe { CFRelease(item) };
            if status != 0 {
                return;
            }
        }
    }

    pub fn save(token: &str) -> bool {
        delete();
        // SAFETY: lengths match the buffers; no item is returned.
        unsafe {
            SecKeychainAddGenericPassword(
                std::ptr::null(),
                SERVICE.len() as u32,
                SERVICE.as_ptr(),
                ACCOUNT.len() as u32,
                ACCOUNT.as_ptr(),
                token.len() as u32,
                token.as_ptr(),
                std::ptr::null_mut(),
            ) == 0
        }
    }
}

impl Quantizer {
    pub fn read_token(&self) -> Option<String> {
        match &self.token_store {
            Some(t) => t.lock().unwrap().clone().filter(|t| plausible_token(t)),
            None => keychain::read(),
        }
    }
    fn write_token(&self, token: Option<&str>) -> bool {
        match (&self.token_store, token) {
            (Some(t), v) => {
                *t.lock().unwrap() = v.map(str::to_string);
                true
            }
            (None, Some(v)) => keychain::save(v),
            (None, None) => {
                keychain::delete();
                true
            }
        }
    }

    /// `worker`: the override, `MLXL3_QUANTIZER`, else the app bundle's `quantizer/mlxl3-quantize`.
    pub fn worker(&self) -> Option<PathBuf> {
        if let Some(w) = &self.worker_override {
            return Some(w.clone());
        }
        if let Some(o) = std::env::var_os("MLXL3_QUANTIZER").filter(|o| !o.is_empty()) {
            return Some(o.into());
        }
        let exe = std::env::current_exe().ok()?;
        let url = exe
            .parent()?
            .parent()?
            .join("Resources/quantizer/mlxl3-quantize");
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(&url)
            .ok()
            .filter(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            .map(|_| url)
    }
}

impl State {
    /// `input.didSet`: a different source drops what the last one said, unless a conversion runs.
    pub fn quantize_follow_input(&mut self) {
        let q = &mut self.quant;
        if q.input.text == q.input_seen {
            return;
        }
        q.input_seen = q.input.text.clone();
        if q.converting {
            return;
        }
        if let Some(h) = q.handle.take() {
            h.cancel()
        }
        q.serial += 1;
        q.inspecting = false;
        q.source = None;
        q.output = None;
        q.quality = None;
    }

    /// `inspect()`.
    pub fn quantize_inspect(&mut self) {
        self.quantize_follow_input();
        let q = &mut self.quant;
        if q.converting {
            return;
        }
        if let Some(h) = q.handle.take() {
            h.cancel()
        }
        q.serial += 1;
        let source = q.input.text.trim().to_string();
        (q.source, q.output, q.error, q.quality) = (None, None, None, None);
        q.inspecting = true;
        let Some(worker) = q.worker() else {
            q.inspecting = false;
            q.error = Some(
                l(
                    "Le convertisseur est absent de ce paquet. Utilise le DMG bêta 5 complet.",
                    "This package has no converter. Use the full beta 5 DMG.",
                )
                .into(),
            );
            return;
        };
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let input = serde_json::to_vec(&json!({"operation": "probe", "source": source}))
            .unwrap_or_default();
        q.handle = Some(run(
            worker,
            input,
            vec![],
            false,
            q.serial,
            Kind::Probe,
            inbox,
        ));
    }

    /// `convert(to:flashBits:flashRows:prepare:)`: the conversation model is unloaded first.
    pub fn quantize_convert(&mut self, destination: String, flash_bits: f64, flash_rows: i64) {
        let q = &self.quant;
        if q.inspecting
            || q.converting
            || !q.source.as_ref().is_some_and(|s| s.conversion_supported)
            || q.worker().is_none()
        {
            return;
        }
        let q = &mut self.quant;
        q.serial += 1;
        q.stop_requested = false;
        q.job = None;
        q.error = None;
        q.logs.clear();
        (q.output, q.quality, q.progress) = (None, None, None);
        q.converting = true;
        q.phase = l(
            "Libération du modèle interactif…",
            "Unloading the interactive model…",
        )
        .into();
        q.waiting = Some((destination, flash_bits, flash_rows));
        self.eject();
        let (waits, serial) = (self.retiring.clone(), self.quant.serial);
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        std::thread::spawn(move || {
            while !waits
                .iter()
                .all(|w: &Arc<AtomicBool>| w.load(std::sync::atomic::Ordering::SeqCst))
            {
                std::thread::sleep(std::time::Duration::from_millis(20))
            }
            inbox.push(Event::Quantize(Msg::Prepared { serial }));
        });
    }

    fn quantize_start_worker(&mut self) {
        let q = &mut self.quant;
        let Some((destination, flash_bits, flash_rows)) = q.waiting.take() else {
            return;
        };
        if q.stop_requested {
            self.quantize_converted();
            return;
        }
        let (Some(source), Some(worker), Some(inbox)) =
            (q.source.clone(), q.worker(), self.inbox.clone())
        else {
            self.quantize_converted();
            return;
        };
        let engine = crate::engine::executable()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();
        let mut source_value = serde_json::to_value(&source).unwrap_or(json!({}));
        source_value["modules"] = json!([]);
        let mut settings = q.settings.clone();
        if source.model_type == "qwen4_exp" {
            settings.bits = flash_bits;
            settings.rows = flash_rows;
            settings.excluded = vec![];
            settings.keep_head = true;
        }
        let request = json!({"operation": "convert", "engine": engine, "source": source_value, "settings": settings,
            "output": destination, "jobs": q.jobs_dir.to_string_lossy()});
        q.waiting = Some((destination, flash_bits, flash_rows));
        q.handle = Some(run(
            worker,
            serde_json::to_vec(&request).unwrap_or_default(),
            vec![],
            true,
            q.serial,
            Kind::Convert,
            inbox,
        ));
    }

    /// The conversion's end, whatever it was (`defer`).
    fn quantize_converted(&mut self) {
        let q = &mut self.quant;
        if q.stop_requested {
            mark_interrupted(q.job.as_deref())
        }
        q.job = None;
        q.converting = false;
        q.waiting = None;
        q.handle = None;
    }

    /// `receive(_:)`.
    fn quantize_line(&mut self, line: &[u8]) {
        let q = &mut self.quant;
        let Ok(event) = serde_json::from_slice::<Value>(line) else {
            return;
        };
        let Some(kind) = event.get("type").and_then(Value::as_str) else {
            return;
        };
        if q.stop_requested && kind != "job" {
            return;
        }
        let text = |k: &str| event.get(k).and_then(Value::as_str);
        match kind {
            "progress" => {
                q.phase = format!(
                    "{} · {}",
                    text("phase").unwrap_or(""),
                    text("text").unwrap_or("")
                );
                let (completed, total) = (
                    event
                        .get("completed")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0),
                    event.get("total").and_then(Value::as_f64).unwrap_or(0.0),
                );
                q.progress = (total > 0.0 && completed.is_finite() && total.is_finite())
                    .then(|| (completed / total).clamp(0.0, 1.0));
            }
            "log" => {
                let all = format!("{}{}\n", q.logs, text("text").unwrap_or(""));
                let chars: Vec<&str> =
                    unicode_segmentation::UnicodeSegmentation::graphemes(all.as_str(), true)
                        .collect();
                q.logs = chars[chars.len().saturating_sub(24_000)..].concat();
            }
            "job" => q.job = text("path").map(str::to_string),
            "error" => q.error = text("text").map(str::to_string),
            _ => {}
        }
    }

    pub fn quantize_receive(&mut self, m: Msg) {
        match m {
            Msg::Prepared { serial } => {
                if serial == self.quant.serial && self.quant.converting {
                    self.quantize_start_worker()
                }
            }
            Msg::Line { serial, kind, line } => match kind {
                Kind::Convert if serial == self.quant.serial && self.quant.converting => {
                    self.quantize_line(&line)
                }
                Kind::Publish if self.quant.publishing => self.quantize_line(&line),
                _ => {}
            },
            Msg::Done {
                serial,
                kind: Kind::Probe,
                result,
                cancelled,
            } => {
                if serial != self.quant.serial {
                    return;
                }
                let q = &mut self.quant;
                q.inspecting = false;
                q.handle = None;
                if cancelled {
                    return;
                }
                match result.and_then(|out| parse_probe(&out)) {
                    Ok(s) => q.source = Some(s),
                    Err(e) => q.error = Some(e),
                }
            }
            Msg::Done {
                serial,
                kind: Kind::Convert,
                result,
                cancelled,
            } => {
                if serial != self.quant.serial {
                    return;
                }
                let destination = self
                    .quant
                    .waiting
                    .as_ref()
                    .map(|w| w.0.clone())
                    .unwrap_or_default();
                if !cancelled {
                    let q = &mut self.quant;
                    let complete = result
                        .as_ref()
                        .ok()
                        .filter(|_| q.error.is_none())
                        .and_then(|out| serde_json::from_slice::<Value>(out).ok())
                        .filter(|e| e.get("type").and_then(Value::as_str) == Some("result"))
                        .and_then(|e| e.get("result").cloned())
                        .filter(|r| {
                            r.get("status").and_then(Value::as_str) == Some("complete")
                                && r.get("output").and_then(Value::as_str)
                                    == Some(destination.as_str())
                        });
                    match complete {
                        Some(r) => {
                            q.output = Some(destination);
                            q.completed_job = q
                                .job
                                .as_ref()
                                .map(|j| format!("{}/job.json", j.trim_end_matches('/')));
                            (q.published, q.publish_error, q.progress) = (None, None, Some(1.0));
                            q.phase = l(
                                "Conversion EXL3 terminée et fichiers vérifiés",
                                "EXL3 conversion complete; checkpoint files verified",
                            )
                            .into();
                            if let Some(line) = r.get("quality").and_then(quality_line) {
                                q.quality = Some(line)
                            }
                            self.notify_task_finished("conversion");
                        }
                        None => {
                            if q.error.is_none() {
                                q.error = Some(match result {
                                    Err(e) => e,
                                    Ok(_) => l(
                                        "Conversion terminée sans validation complète.",
                                        "Conversion ended without complete validation.",
                                    )
                                    .into(),
                                });
                            }
                        }
                    }
                }
                self.quantize_converted();
            }
            Msg::Done {
                kind: Kind::Publish,
                result,
                ..
            } => {
                let q = &mut self.quant;
                q.publishing = false;
                let url = result
                    .as_ref()
                    .ok()
                    .and_then(|out| serde_json::from_slice::<Value>(out).ok())
                    .filter(|e| e.get("type").and_then(Value::as_str) == Some("result"))
                    .and_then(|e| e.get("result").cloned())
                    .filter(|r| r.get("status").and_then(Value::as_str) == Some("published"))
                    .and_then(|r| r.get("url").and_then(Value::as_str).map(str::to_string))
                    .filter(|u| huggingface_url(u));
                match url {
                    Some(u) => {
                        q.published = Some(u);
                        q.progress = Some(1.0);
                        q.phase = l("Publié sur Hugging Face", "Published to Hugging Face").into();
                    }
                    None => {
                        let fallback = match &result {
                            Err(e) => e.clone(),
                            Ok(_) => q.error.clone().unwrap_or_else(|| {
                                l(
                                    "La publication n’a pas abouti.",
                                    "Publishing did not complete.",
                                )
                                .into()
                            }),
                        };
                        q.publish_error = Some(q.error.take().unwrap_or(fallback));
                    }
                }
            }
        }
    }

    /// `cancel()`.
    pub fn quantize_cancel(&mut self) {
        let q = &mut self.quant;
        if !q.inspecting && !q.converting {
            return;
        }
        q.stop_requested = true;
        if let Some(h) = &q.handle {
            h.cancel()
        }
        if !q.converting {
            return;
        }
        q.progress = None;
        q.phase = l(
            "Arrêt demandé. Les fichiers partiels restent hors de la bibliothèque.",
            "Stop requested. Partial files remain outside the library.",
        )
        .into();
    }

    /// `publish()`: the worker creates the repository and uploads the shards and a model card.
    pub fn quantize_publish(&mut self) {
        let q = &self.quant;
        let (Some(output), Some(worker), Some(inbox)) =
            (q.output.clone(), q.worker(), self.inbox.clone())
        else {
            return;
        };
        if q.converting || q.publishing {
            return;
        }
        let mut request = json!({"operation": "publish", "output": output, "repo": q.publish_repo.text.trim(), "private": q.publish_private});
        if let Some(job) = &q.completed_job {
            request["job"] = json!(job)
        }
        let mut env = vec![("HF_HUB_DISABLE_TELEMETRY".to_string(), "1".to_string())];
        if let Some(token) = q.read_token() {
            env.push(("HF_TOKEN".into(), token))
        }
        let q = &mut self.quant;
        q.publishing = true;
        q.confirm_publish = false;
        (q.publish_error, q.published, q.progress) = (None, None, None);
        q.phase = l(
            "Publication sur Hugging Face…",
            "Publishing to Hugging Face…",
        )
        .into();
        run(
            worker,
            serde_json::to_vec(&request).unwrap_or_default(),
            env,
            true,
            q.serial,
            Kind::Publish,
            inbox,
        );
    }

    pub fn quantize_save_token(&mut self) {
        let token = self.quant.token_input.text.trim().to_string();
        let saved = plausible_token(&token) && self.quant.write_token(Some(&token));
        self.quant.token_saved = self.quant.read_token().is_some();
        if saved {
            self.quant.token_input = TextEdit::new("")
        }
    }

    pub fn quantize_forget_token(&mut self) {
        self.quant.write_token(None);
        self.quant.token_saved = false;
    }

    /// `blocked`.
    pub fn quantize_blocked(&self) -> bool {
        let q = &self.quant;
        q.converting
            || self.generating()
            || self.lab.compare.running
            || self.serve.server.active()
            || self.studio.as_ref().is_some_and(|s| s.busy)
            || q.expert && q.validate && q.settings.validation.is_empty()
    }

    /// `start()`: Simple mode resets the settings to the preset; the output is a new folder.
    pub fn quantize_start(&mut self, destination: Option<String>) {
        if self.lab.compare.running || self.quantize_blocked() {
            return;
        }
        let q = &mut self.quant;
        if !q.expert {
            q.settings = Settings {
                bits: q.preset,
                ..Settings::default()
            };
        } else {
            q.settings.excluded = if q
                .source
                .as_ref()
                .is_some_and(|s| s.model_type == "inkling2_loop")
            {
                vec![]
            } else {
                exclusions(&q.exclusions.text)
            };
        }
        if q.validate && q.expert && q.settings.validation.is_empty() {
            return;
        }
        let bits = if q
            .source
            .as_ref()
            .is_some_and(|s| s.model_type == "qwen4_exp")
        {
            q.flash_bits
        } else {
            q.settings.bits
        };
        let destination = match destination {
            Some(d) => d,
            None => {
                if self.accel.dry_run {
                    return;
                }
                #[cfg(target_os = "macos")]
                {
                    match crate::macos::save_panel(
                        &format!("Model-EXL3-{bits:.1}bpw"),
                        None,
                        "folder",
                    ) {
                        Some(d) => d,
                        None => return,
                    }
                }
                #[cfg(not(target_os = "macos"))]
                return;
            }
        };
        let (flash_bits, rows) = (
            self.quant.flash_bits,
            if self.quant.expert {
                self.quant.flash_rows
            } else {
                128
            },
        );
        self.quantize_convert(destination, flash_bits, rows);
    }

    /// `addQuantizedModel`.
    pub fn quantize_add_to_library(&mut self) {
        if self.quant.converting || self.generating() {
            return;
        }
        if let Some(out) = self.quant.output.clone() {
            self.register_model_folder(&out, None)
        }
    }
}

/// The probe's answer: the last line, `{"type":"result","result":{…}}`.
pub fn parse_probe(out: &[u8]) -> Result<Source, String> {
    let unreadable = || {
        l(
            "La commande mlxl3 a renvoyé une réponse illisible.",
            "The mlxl3 command returned an unreadable response.",
        )
        .to_string()
    };
    let line = out
        .split(|b| *b == b'\n')
        .rfind(|l| !l.is_empty())
        .unwrap_or(out);
    let event: Value = serde_json::from_slice(line).map_err(|_| unreadable())?;
    if event.get("type").and_then(Value::as_str) != Some("result") {
        return Err(unreadable());
    }
    let value = event
        .get("result")
        .filter(|v| v.is_object())
        .ok_or_else(unreadable)?;
    serde_json::from_value(value.clone()).map_err(|_| unreadable())
}

/// `markRunningJobInterrupted`: a stopped conversion's job record says so.
fn mark_interrupted(job: Option<&str>) {
    let Some(job) = job else { return };
    let path = std::path::Path::new(job).join("job.json");
    let Ok(data) = std::fs::read(&path) else {
        return;
    };
    let Ok(Value::Object(mut state)) = serde_json::from_slice::<Value>(&data) else {
        return;
    };
    if state.get("status").and_then(Value::as_str) != Some("running") {
        return;
    }
    state.insert("status".into(), json!("interrupted"));
    if let Ok(text) = Ok::<_, ()>(crate::tool_call::foundation_pretty(&Value::Object(state))) {
        let tmp = path.with_extension(format!("json.{}", crate::store::uuid()));
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
}

// MARK: view

mod icon {
    pub const BOX: char = '\u{EB29}';
    pub const FOLDER: char = '\u{EA83}';
    pub const SLIDERS: char = '\u{EB52}';
    pub const UPLOAD: char = '\u{EAC1}';
    pub const KEY: char = '\u{EB11}';
    pub const HELP: char = '\u{EB32}';
    pub const RIGHT: char = '\u{EAB6}';
    pub const DOWN: char = '\u{EAB4}';
}

fn pill(label: &str, ok: bool, p: &Palette) -> El {
    let color = if ok {
        crate::models_view::success(p)
    } else {
        crate::models_view::orange(p)
    };
    row()
        .gap(6.0)
        .h(22.0)
        .px(9.0)
        .center_y()
        .radius(11.0)
        .fill(color.alpha(0.12))
        .child(el().size(6.0, 6.0).radius(3.0).fill(color))
        .child(
            text(format!(
                "{label} · {}",
                if ok {
                    l("pris en charge", "supported")
                } else {
                    l("non pris en charge", "unsupported")
                }
            ))
            .font(style(11.5, 500.0))
            .color(color),
        )
}

fn hint(title: &str, explanation: &str, p: &Palette) -> El {
    let mut r = row().gap(5.0).center_y();
    if !title.is_empty() {
        r = r.child(
            text(title.to_string())
                .font(style(12.5, 500.0))
                .color(p.ink),
        )
    }
    r.child(
        el().role("img")
            .label(explanation.to_string())
            .help(explanation.to_string())
            .child(glyph(icon::HELP, 11.0, p.quiet())),
    )
}

fn segmented_f(
    key: &'static str,
    choices: &[(f64, &'static str)],
    current: f64,
    pick: fn(&mut State, f64),
    disabled: bool,
    p: &Palette,
) -> El {
    let mut r = row()
        .key(key)
        .role("radiogroup")
        .gap(2.0)
        .padding(2.0)
        .radius(8.0)
        .fill(p.c(0.06));
    for &(v, t) in choices {
        let on = current == v;
        let b = row()
            .key(format!("{key}-{t}"))
            .role("radio")
            .focusable(true)
            .label(t)
            .checked(on)
            .h(24.0)
            .px(12.0)
            .center_y()
            .radius(6.0)
            .child(
                text(t)
                    .font(style(12.0, if on { 500.0 } else { 400.0 }))
                    .color(if on { p.ink } else { p.secondary() }),
            );
        r = r.child(if on {
            b.fill(p.c(0.10))
        } else if disabled {
            b.opacity(0.5)
        } else {
            b.hover_fill(p.c(0.05))
                .on_press(move |s: &mut State| pick(s, v))
        });
    }
    r
}

fn stepper(
    key: &'static str,
    value: String,
    minus: fn(&mut State),
    plus: fn(&mut State),
    disabled: bool,
    p: &Palette,
) -> El {
    let b = |k: String, c: char, f: fn(&mut State)| {
        let e = el()
            .key(k.clone())
            .role("button")
            .focusable(true)
            .label(k)
            .size(20.0, 18.0)
            .center()
            .radius(5.0)
            .fill(p.c(0.07))
            .child(glyph(c, 9.0, p.ink));
        if disabled {
            e.opacity(0.38)
        } else {
            e.hover_fill(p.c(0.1)).on_press(move |s: &mut State| f(s))
        }
    };
    row()
        .gap(6.0)
        .center_y()
        .child(text(value).font(style(12.5, 500.0)).color(p.ink))
        .child(
            row()
                .gap(1.0)
                .child(b(format!("{key}-minus"), '\u{EAB4}', minus))
                .child(b(format!("{key}-plus"), '\u{EAB7}', plus)),
        )
}

fn checkbox(key: &'static str, label: &str, on: bool, toggle: fn(&mut State), p: &Palette) -> El {
    row()
        .key(key)
        .role("checkbox")
        .focusable(true)
        .label(label.to_string())
        .checked(on)
        .gap(6.0)
        .center_y()
        .on_press(move |s: &mut State| toggle(s))
        .child(
            el().size(14.0, 14.0)
                .radius(4.0)
                .border(1.0, p.c(0.3))
                .fill(if on { p.accent() } else { p.c(0.04) })
                .center()
                .child(if on {
                    glyph('\u{EAB2}', 9.0, p.on_accent)
                } else {
                    el()
                }),
        )
        .child(
            text(label.to_string())
                .font(style(12.5, 400.0))
                .color(p.ink),
        )
}

fn field(
    edit: &TextEdit,
    key: &'static str,
    placeholder: &str,
    get: fn(&mut State) -> &mut TextEdit,
    submit: Option<fn(&mut State)>,
    secure: bool,
    p: &Palette,
) -> El {
    let mut input = text_input(
        edit,
        style(12.5, 400.0).family(rune::Family::Named("OpenMono")),
    )
    .key(key)
    .label(placeholder.to_string())
    .single_line()
    .placeholder(placeholder.to_string(), p.quiet())
    .color(p.ink)
    .grow(1.0)
    .on_edit(move |s: &mut State| get(s));
    if secure {
        input = input.secure()
    }
    if let Some(f) = submit {
        input = input.on_submit(move |s: &mut State, _: &mut rune::Tx| f(s))
    }
    row()
        .w_full()
        .h(30.0)
        .px(9.0)
        .center_y()
        .radius(8.0)
        .fill(p.c(0.04))
        .border(0.5, p.edge())
        .child(input)
}

pub fn page(s: &State, p: &Palette) -> El {
    let q = &s.quant;
    let busy = q.inspecting || q.converting;
    let mut v = col()
        .key("quantize")
        .w_full()
        .gap(20.0)
        .child(crate::image_view::page_header(
            "Quantization Studio",
            l(
                "Safetensors → EXL3, sur ce Mac.",
                "Safetensors → EXL3, on this Mac.",
            ),
            vec![],
            p,
        ));
    let mut source_row = row().w_full().gap(8.0).center_y().child(
        field(
            &q.input,
            "quantize-input",
            l(
                "Dossier local ou lien Hugging Face",
                "Local folder or Hugging Face URL",
            ),
            |s| &mut s.quant.input,
            Some(|s: &mut State| s.quantize_inspect()),
            false,
            p,
        )
        .grow(1.0),
    );
    source_row = source_row
        .child(
            button(
                "quantize-folder",
                l("Dossier…", "Folder…"),
                Some(icon::FOLDER),
                Look::Secondary,
                30.0,
                busy,
                p,
            )
            .on_press(|s: &mut State| {
                if s.accel.dry_run {
                    return;
                }
                #[cfg(target_os = "macos")]
                if let Some(path) =
                    crate::macos::pick_files(&["safetensors", "public.folder"], false)
                        .into_iter()
                        .next()
                        .or_else(|| crate::macos::pick_folder(l("Choisir", "Choose"), false))
                {
                    s.quant.input = TextEdit::new(&path);
                    s.quantize_inspect();
                }
            }),
        )
        .child(
            button(
                "quantize-inspect",
                l("Vérifier", "Inspect"),
                None,
                Look::Primary,
                30.0,
                busy || q.input.text.is_empty(),
                p,
            )
            .on_press(|s: &mut State| s.quantize_inspect()),
        );
    v = v.child(
        col()
            .w_full()
            .gap(9.0)
            .child(section_title(l("Source", "Source"), Some(icon::BOX), p))
            .child(source_row),
    );
    if q.inspecting {
        v = v.child(
            card(p, 12.0).child(
                row()
                    .w_full()
                    .gap(10.0)
                    .center_y()
                    .child(
                        rune_kit::Spinner::new()
                            .size(12.0)
                            .color(p.secondary())
                            .build(&crate::view::kit(p).0),
                    )
                    .child(
                        text(l(
                            "Lecture de la configuration et des en-têtes…",
                            "Reading configuration and headers…",
                        ))
                        .font(style(12.5, 400.0))
                        .color(p.secondary()),
                    )
                    .child(el().grow(1.0))
                    .child(
                        button(
                            "quantize-cancel-inspect",
                            l("Annuler", "Cancel"),
                            None,
                            Look::Secondary,
                            26.0,
                            false,
                            p,
                        )
                        .on_press(|s: &mut State| s.quantize_cancel()),
                    ),
            ),
        );
    }
    if let Some(src) = &q.source {
        let location = if src.revision == "local" {
            src.source.clone()
        } else {
            format!(
                "{} @ {}",
                src.source,
                src.revision.chars().take(12).collect::<String>()
            )
        };
        v = v.child(
            card(p, 15.0)
                .key("quantize-source")
                .gap(9.0)
                .child(
                    row()
                        .w_full()
                        .gap(8.0)
                        .child(
                            text(src.model_type.to_uppercase())
                                .font(style(14.0, 600.0))
                                .color(p.ink),
                        )
                        .child(el().grow(1.0))
                        .child(
                            text(crate::macos::format_byte_count(src.source_bytes))
                                .font(style(13.0, 500.0))
                                .color(p.secondary()),
                        ),
                )
                .child(
                    row()
                        .gap(8.0)
                        .child(pill(
                            l("Architecture du moteur", "Engine architecture"),
                            src.inference_supported,
                            p,
                        ))
                        .child(pill(
                            l("Conversion EXL3", "EXL3 conversion"),
                            src.conversion_supported,
                            p,
                        )),
                )
                .child(
                    text(src.reason.clone())
                        .font(style(12.0, 400.0))
                        .color(if src.conversion_supported {
                            p.secondary()
                        } else {
                            crate::models_view::orange(p)
                        })
                        .wrap(),
                )
                .child(
                    text(if src.header_checked {
                        l("En-têtes vérifiés", "Headers verified")
                    } else if !src.conversion_supported {
                        l("Métadonnées uniquement", "Metadata only")
                    } else {
                        l(
                            "En-têtes vérifiés après téléchargement, avant conversion",
                            "Headers checked after download, before conversion",
                        )
                    })
                    .font(style(12.0, 400.0))
                    .color(p.quiet()),
                )
                .child(
                    text(location)
                        .font(style(11.5, 400.0).family(rune::Family::Named("OpenMono")))
                        .color(p.secondary())
                        .max_lines(2)
                        .truncate()
                        .selectable(true),
                ),
        );
        if src.conversion_supported {
            let settings = if !q.expert && src.model_type == "qwen4_exp" {
                flash_profile(s, p)
            } else if !q.expert {
                setting_row(
                    l("Objectif", "Target"),
                    l(
                        "Les embeddings et autres tenseurs non quantifiés s’ajoutent aux poids EXL3. La calibration utilise du texte WikiText-2 inclus. Aucun réglage ne garantit à lui seul la qualité ou la RAM nécessaire.",
                        "Embeddings and other plain tensors add to the EXL3 weights. Calibration uses the included WikiText-2 excerpt. A setting alone does not guarantee quality or RAM usage.",
                    ),
                    segmented_f(
                        "quantize-preset",
                        &[(3.0, "3 bpw"), (4.0, "4 bpw"), (6.0, "6 bpw")],
                        q.preset,
                        |s, v| {
                            s.quant.preset = v;
                            s.quant.settings.bits = v
                        },
                        q.converting,
                        p,
                    ),
                    p,
                )
            } else {
                expert_settings(s, src, p)
            };
            v = v.child(
                col()
                    .w_full()
                    .gap(12.0)
                    .child(
                        row()
                            .w_full()
                            .center_y()
                            .child(section_title(
                                l("Réglages", "Settings"),
                                Some(icon::SLIDERS),
                                p,
                            ))
                            .child(el().grow(1.0))
                            .child(segmented_f(
                                "quantize-mode",
                                &[(0.0, "Simple"), (1.0, "Expert")],
                                if q.expert { 1.0 } else { 0.0 },
                                |s, v| s.quant.expert = v == 1.0,
                                false,
                                p,
                            )),
                    )
                    .child(card(p, 15.0).child(settings).opacity(if q.converting {
                        0.6
                    } else {
                        1.0
                    })),
            );
            let mut actions = row().w_full().gap(8.0).center_y().child(
                button(
                    "quantize-start",
                    l("Quantifier…", "Quantize…"),
                    Some(icon::SLIDERS),
                    Look::Primary,
                    34.0,
                    s.quantize_blocked(),
                    p,
                )
                .on_press(|s: &mut State| s.quantize_start(None)),
            );
            if q.converting {
                actions = actions.child(
                    button(
                        "quantize-stop",
                        l("Arrêter", "Stop"),
                        None,
                        Look::Destructive,
                        34.0,
                        false,
                        p,
                    )
                    .on_press(|s: &mut State| s.quantize_cancel()),
                );
            }
            actions = actions.child(el().grow(1.0));
            if let Some(out) = &q.output {
                let o = out.clone();
                actions = actions
                    .child(
                        button(
                            "quantize-add",
                            l("Ajouter à la bibliothèque", "Add to library"),
                            None,
                            Look::Secondary,
                            30.0,
                            false,
                            p,
                        )
                        .on_press(|s: &mut State| s.quantize_add_to_library()),
                    )
                    .child(
                        el().key("quantize-reveal")
                            .role("button")
                            .focusable(true)
                            .label(l("Afficher dans Finder", "Show in Finder"))
                            .help(l("Afficher dans Finder", "Show in Finder"))
                            .size(30.0, 30.0)
                            .center()
                            .radius(8.0)
                            .hover_fill(p.c(0.075))
                            .child(glyph(icon::FOLDER, 13.0, p.secondary()))
                            .on_press(move |s: &mut State| {
                                if !s.accel.dry_run {
                                    crate::macos::reveal_selecting(&o)
                                }
                            }),
                    );
            }
            v = v.child(actions);
        }
    }
    if let (Some(out), false) = (&q.output, q.converting) {
        v = v.child(publish_card(s, out, p))
    }
    if !q.phase.is_empty() {
        let mut c = card(p, 14.0).key("quantize-phase").gap(8.0);
        if let Some(progress) = q.progress {
            c = c.child(
                el().w_full().h(4.0).radius(2.0).fill(p.c(0.08)).child(
                    el().w_frac(progress as f32)
                        .h_full()
                        .radius(2.0)
                        .fill(p.accent()),
                ),
            );
        } else if q.converting {
            c = c.child(
                rune_kit::Spinner::new()
                    .size(12.0)
                    .color(p.secondary())
                    .build(&crate::view::kit(p).0),
            );
        }
        c = c.child(
            text(q.phase.clone())
                .font(style(12.5, 400.0))
                .color(p.ink)
                .wrap()
                .selectable(true),
        );
        if let Some(quality) = &q.quality {
            c = c
                .child(
                    text(quality.clone())
                        .font(style(11.5, 400.0).family(rune::Family::Named("OpenMono")))
                        .color(p.ink)
                        .selectable(true),
                )
                .child(
                    text(l(
                        "Validation limitée à une fenêtre indépendante de 256 tokens maximum.",
                        "Validation covers one independent window of at most 256 tokens.",
                    ))
                    .font(style(12.0, 400.0))
                    .color(p.quiet()),
                );
        }
        v = v.child(c);
    }
    if let Some(e) = &q.error {
        v = v.child(notice(Notice::Warning, e, p))
    }
    if !q.logs.is_empty() {
        let open = q.show_log;
        let mut d = col().w_full().gap(8.0).child(
            row()
                .key("quantize-log")
                .role("button")
                .focusable(true)
                .label(l("Journal de conversion", "Conversion log"))
                .gap(6.0)
                .center_y()
                .on_press(|s: &mut State| s.quant.show_log = !s.quant.show_log)
                .child(glyph(
                    if open { icon::DOWN } else { icon::RIGHT },
                    9.0,
                    p.secondary(),
                ))
                .child(
                    text(l("Journal de conversion", "Conversion log"))
                        .font(style(12.5, 500.0))
                        .color(p.secondary()),
                ),
        );
        if open {
            d = d.child(
                card(p, 12.0)
                    .h(170.0)
                    .scroll(rune::ScrollSpec { stick_bottom: true })
                    .child(
                        text(q.logs.clone())
                            .font(style(11.0, 400.0).family(rune::Family::Named("OpenMono")))
                            .color(p.ink)
                            .wrap()
                            .selectable(true),
                    ),
            );
        }
        v = v.child(d);
    }
    v.child(text(l("Le moteur natif convertit les LFM2, LFM3 et Qwen 3.5 denses, les experts d’Inkling 2 Mini et ceux de Qwen3.8 Flash Next. Pour Inkling, choisis le checkpoint ModelOpt d’origine. Les autres architectures, dont LFM2-MoE, Ling, Qwen MoE et Gemma 4, peuvent être lisibles par le moteur sans être convertibles ici. Les poids source restent inchangés ; la conversion utilise un nouveau dossier et décharge le modèle en cours.",
        "The native engine converts dense LFM2, LFM3 and Qwen 3.5 models, the experts of Inkling 2 Mini and those of Qwen3.8 Flash Next. For Inkling, choose the original ModelOpt checkpoint. Other architectures, including LFM2-MoE, Ling, Qwen MoE and Gemma 4, may run in the engine without being convertible here. Source weights remain unchanged; conversion uses a new output folder and unloads the active model."))
        .font(style(12.0, 400.0)).color(p.quiet()).wrap())
}

fn setting_row(title: &str, detail: &str, control: El, p: &Palette) -> El {
    row()
        .w_full()
        .gap(16.0)
        .center_y()
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(3.0)
                .child(
                    text(title.to_string())
                        .font(style(13.0, 500.0))
                        .color(p.ink),
                )
                .child(
                    text(detail.to_string())
                        .font(style(12.0, 400.0))
                        .color(p.secondary())
                        .wrap(),
                ),
        )
        .child(control)
}

fn flash_profile(s: &State, p: &Palette) -> El {
    setting_row(
        l("Précision des experts", "Expert precision"),
        l(
            "Les autres poids conservent leur précision source.",
            "Other weights keep their source precision.",
        ),
        segmented_f(
            "quantize-flash",
            &[(2.0, "2 bits"), (4.0, "4 bits"), (6.0, "6 bits")],
            s.quant.flash_bits,
            |s, v| s.quant.flash_bits = v,
            s.quant.converting,
            p,
        ),
        p,
    )
}

fn expert_settings(s: &State, src: &Source, p: &Palette) -> El {
    let q = &s.quant;
    let off = q.converting;
    let mut v = col().w_full().gap(12.0);
    if src.model_type == "qwen4_exp" {
        v = v.child(flash_profile(s, p));
    } else {
        v = v.child(row().w_full().gap(10.0).center_y()
            .child(hint("BPW", l("Bits moyens par poids des projections quantifiées, entre 2 et 8. Moins de bits réduit la taille et peut diminuer la qualité. Les tenseurs FP16 sont en plus.",
                "Average bits per quantized projection weight, from 2 to 8. Fewer bits reduces size and can reduce quality. Plain FP16 tensors are additional."), p))
            .child(el().grow(1.0))
            .child(stepper("quantize-bits", format!("{:.1}", q.settings.bits), |s| s.quant.settings.bits = step_bits(s.quant.settings.bits, -1), |s| s.quant.settings.bits = step_bits(s.quant.settings.bits, 1), off, p)));
    }
    let flash = src.model_type == "qwen4_exp";
    let rows = if flash { q.flash_rows } else { q.settings.rows };
    v = v.child(row().w_full().gap(10.0).center_y()
        .child(hint(l("Lignes de calibration", "Calibration rows"), l("Nombre d’activations capturées par projection pour guider LDLQ. Plus de lignes utilise davantage de temps, de mémoire et de disque.",
            "Activation rows captured per projection for LDLQ. More rows use more time, memory and disk."), p))
        .child(if flash { stepper("quantize-rows", rows.to_string(), |s| s.quant.flash_rows = step(s.quant.flash_rows, -32, 32, 8192), |s| s.quant.flash_rows = step(s.quant.flash_rows, 32, 32, 8192), off, p) }
            else { stepper("quantize-rows", rows.to_string(), |s| s.quant.settings.rows = step(s.quant.settings.rows, -32, 32, 8192), |s| s.quant.settings.rows = step(s.quant.settings.rows, 32, 32, 8192), off, p) })
        .child(el().grow(1.0))
        .child(hint(l("Contexte", "Sequence"), l("Longueur des séquences de calibration, indépendante du contexte utilisé en Chat.", "Calibration sequence length, independent of Chat context."), p))
        .child(stepper("quantize-sequence", q.settings.sequence.to_string(), |s| s.quant.settings.sequence = step(s.quant.settings.sequence, -32, 32, 4096),
            |s| s.quant.settings.sequence = step(s.quant.settings.sequence, 32, 32, 4096), off, p)));
    let calibration = if q.settings.calibration.is_empty() {
        "WikiText-2".to_string()
    } else {
        last_component(&q.settings.calibration)
    };
    let mut cal = row().w_full().gap(8.0).center_y()
        .child(hint(l("Texte de calibration", "Calibration text"), l("Un fichier UTF-8 représentatif. Sans fichier, le convertisseur utilise son extrait WikiText-2 inclus.",
            "Representative UTF-8 text. Without a file, the converter uses its included WikiText-2 excerpt."), p))
        .child(text(calibration).font(style(12.0, 400.0)).color(p.secondary()).max_lines(1).truncate())
        .child(el().grow(1.0))
        .child(button("quantize-calibration", l("Choisir…", "Choose…"), None, Look::Secondary, 26.0, off, p).on_press(|s: &mut State| choose_text(s, false)));
    if !q.settings.calibration.is_empty() {
        cal = cal.child(
            button(
                "quantize-calibration-reset",
                l("Réinitialiser", "Reset"),
                None,
                Look::Quiet,
                26.0,
                off,
                p,
            )
            .on_press(|s: &mut State| s.quant.settings.calibration.clear()),
        );
    }
    v = v.child(cal);
    if src.model_type == "inkling2_loop" {
        v = v.child(text(l("Seuls les experts routés sont quantifiés. La tête de vocabulaire, les routeurs et les autres poids conservent leur précision source.",
            "Only routed experts are quantized. The vocabulary head, routers and other weights retain their source precision.")).font(style(12.0, 400.0)).color(p.secondary()).wrap());
    } else if !flash {
        v = v.child(hint(l("Couches exclues", "Excluded modules"), l("Préfixes exacts, un par ligne, par exemple model.layers.0. Ces poids restent en FP16 ; les noms sans correspondance sont refusés.",
            "Exact prefixes, one per line, e.g. model.layers.0. These weights remain FP16; unmatched names are refused."), p))
            .child(text_input(&q.exclusions, style(12.5, 400.0).family(rune::Family::Named("OpenMono"))).key("quantize-exclusions").label(l("Couches exclues", "Excluded modules"))
                .placeholder("model.layers.0", p.quiet()).color(p.ink).w_full().min_h(30.0).max_h(120.0).padding(7.0).radius(8.0).fill(p.c(0.04)).border(0.5, p.edge())
                .on_edit(|s: &mut State| &mut s.quant.exclusions));
        if !src.modules.is_empty() {
            let open = q.show_modules;
            v = v.child(
                row()
                    .key("quantize-modules")
                    .role("button")
                    .focusable(true)
                    .label(l("Noms des modules", "Module names"))
                    .gap(6.0)
                    .center_y()
                    .on_press(|s: &mut State| s.quant.show_modules = !s.quant.show_modules)
                    .child(glyph(
                        if open { icon::DOWN } else { icon::RIGHT },
                        9.0,
                        p.secondary(),
                    ))
                    .child(
                        text(l("Noms des modules", "Module names"))
                            .font(style(12.5, 400.0))
                            .color(p.secondary()),
                    ),
            );
            if open {
                v = v.child(
                    el().w_full()
                        .h(110.0)
                        .scroll(rune::ScrollSpec {
                            stick_bottom: false,
                        })
                        .child(
                            text(
                                src.modules
                                    .iter()
                                    .take(1000)
                                    .cloned()
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                            )
                            .font(style(11.0, 400.0).family(rune::Family::Named("OpenMono")))
                            .color(p.ink)
                            .selectable(true),
                        ),
                );
            }
        }
        let mut head = row().w_full().gap(10.0).center_y().child(hint("lm_head", l("Projection du vocabulaire. Une précision supérieure peut aider la qualité, au prix de poids plus lourds. Une tête liée suit l’embedding conservé en FP16.",
            "Vocabulary projection. Higher precision can help quality at a size cost. A tied head follows the plain FP16 embedding."), p));
        if src.tied_head {
            head = head.child(
                text(l("Liée à l’embedding · FP16", "Tied to embedding · FP16"))
                    .font(style(12.0, 400.0))
                    .color(p.secondary()),
            );
        } else {
            head = head
                .child(checkbox(
                    "quantize-keep-head",
                    l("Conserver en FP16", "Keep FP16"),
                    q.settings.keep_head,
                    |s| s.quant.settings.keep_head = !s.quant.settings.keep_head,
                    p,
                ))
                .child(stepper(
                    "quantize-head-bits",
                    ls(
                        format!("{} bits", q.settings.head_bits),
                        format!("{} bits", q.settings.head_bits),
                    ),
                    |s| s.quant.settings.head_bits = step(s.quant.settings.head_bits, -1, 2, 8),
                    |s| s.quant.settings.head_bits = step(s.quant.settings.head_bits, 1, 2, 8),
                    off || q.settings.keep_head,
                    p,
                ));
        }
        v = v.child(head);
    }
    let mut validation = row().w_full().gap(8.0).center_y()
        .child(checkbox("quantize-validate", l("Validation KL / perplexité", "KL / perplexity validation"), q.validate, |s| {
            s.quant.validate = !s.quant.validate;
            if !s.quant.validate { s.quant.settings.validation.clear() }
        }, p))
        .child(hint("", l("Compare BF16 et EXL3 sur un texte séparé, 256 tokens maximum, un seul modèle GPU à la fois. Flash Next lit les projections à la demande.",
            "Compare BF16 and EXL3 on separate text, up to 256 tokens, one GPU model at a time. Flash Next reads projections on demand."), p));
    if q.validate {
        let label = if q.settings.validation.is_empty() {
            l("Choisir le texte test…", "Choose held-out text…").to_string()
        } else {
            last_component(&q.settings.validation)
        };
        validation = validation.child(
            button(
                "quantize-validation",
                &label,
                None,
                Look::Secondary,
                26.0,
                off,
                p,
            )
            .on_press(|s: &mut State| choose_text(s, true)),
        );
    }
    v.child(validation)
}

fn last_component(path: &str) -> String {
    path.trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or(path)
        .to_string()
}

/// `Stepper(value:in:step:)`: one step, clamped.
pub fn step(v: i64, by: i64, min: i64, max: i64) -> i64 {
    (v + by).clamp(min, max)
}

/// The BPW slider's 0.1 steps between 2 and 8 (a stepper here), kept on the 0.1 grid.
pub fn step_bits(v: f64, by: i32) -> f64 {
    (((v * 10.0).round() + by as f64) / 10.0).clamp(2.0, 8.0)
}

fn choose_text(s: &mut State, validation: bool) {
    if s.accel.dry_run {
        return;
    }
    #[cfg(target_os = "macos")]
    if let Some(path) = crate::macos::pick_files(&["public.plain-text"], false)
        .into_iter()
        .next()
    {
        if validation {
            s.quant.settings.validation = path
        } else {
            s.quant.settings.calibration = path
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = validation;
}

fn publish_card(s: &State, output: &str, p: &Palette) -> El {
    let q = &s.quant;
    let repo_ok = valid_repo(&q.publish_repo.text);
    let mut token = row().w_full().gap(8.0).center_y();
    if q.token_saved {
        token = token
            .child(
                row()
                    .gap(6.0)
                    .center_y()
                    .child(glyph(icon::KEY, 11.0, p.secondary()))
                    .child(
                        text(l("Jeton dans le trousseau", "Token in Keychain"))
                            .font(style(12.0, 400.0))
                            .color(p.secondary()),
                    ),
            )
            .child(
                button(
                    "quantize-forget-token",
                    l("Oublier", "Forget"),
                    None,
                    Look::Secondary,
                    26.0,
                    false,
                    p,
                )
                .on_press(|s: &mut State| s.quantize_forget_token()),
            );
    } else {
        token = token
            .child(
                field(
                    &q.token_input,
                    "quantize-token",
                    l(
                        "Jeton d’écriture hf_… (sinon hf auth login)",
                        "Write token hf_… (or hf auth login)",
                    ),
                    |s| &mut s.quant.token_input,
                    None,
                    true,
                    p,
                )
                .grow(1.0),
            )
            .child(
                button(
                    "quantize-save-token",
                    l("Enregistrer", "Save"),
                    None,
                    Look::Secondary,
                    26.0,
                    !plausible_token(q.token_input.text.trim()),
                    p,
                )
                .on_press(|s: &mut State| s.quantize_save_token()),
            );
    }
    token = token.child(el().grow(1.0)).child(
        button(
            "quantize-publish",
            l("Publier…", "Publish…"),
            Some(icon::UPLOAD),
            Look::Primary,
            30.0,
            !repo_ok || q.publishing,
            p,
        )
        .on_press(|s: &mut State| s.quant.confirm_publish = true),
    );
    let mut c = card(p, 15.0).key("quantize-publish-card").gap(10.0)
        .child(section_title(l("Publier sur Hugging Face", "Publish to Hugging Face"), Some(icon::UPLOAD), p))
        .child(text(l("Crée le dépôt, envoie les shards et une carte de modèle (format EXL3, bpw, modèle source, licence, mesures de qualité effectuées).",
            "Creates the repository and uploads the shards with a model card (EXL3 format, bpw, source model, license, quality measurements).")).font(style(12.0, 400.0)).color(p.secondary()).wrap())
        .child(row().w_full().gap(8.0).center_y().child(field(&q.publish_repo, "quantize-repo", l("compte/nom-du-modele", "owner/model-name"), |s| &mut s.quant.publish_repo, None, false, p).grow(1.0))
            .child(checkbox("quantize-private", l("Privé", "Private"), q.publish_private, |s| s.quant.publish_private = !s.quant.publish_private, p)))
        .child(token);
    if q.publishing {
        c = c.child(
            rune_kit::Spinner::new()
                .size(12.0)
                .color(p.secondary())
                .build(&crate::view::kit(p).0),
        )
    }
    if let Some(url) = &q.published {
        let u = url.clone();
        c = c.child(
            row()
                .key("quantize-published")
                .role("link")
                .focusable(true)
                .label(url.clone())
                .on_press(move |s: &mut State| {
                    if !s.accel.dry_run {
                        crate::macos::open_url(&u)
                    }
                })
                .child(text(url.clone()).font(style(12.5, 400.0)).color(p.accent())),
        );
    }
    if let Some(e) = &q.publish_error {
        c = c.child(notice(Notice::Warning, e, p))
    }
    if q.confirm_publish {
        let repo = q.publish_repo.text.trim().to_string();
        let message = format!(
            "huggingface.co/{repo} · {} · {}",
            last_component(output),
            if q.publish_private {
                l("dépôt privé", "private repository")
            } else {
                l("dépôt public", "public repository")
            }
        );
        c = c.child(
            col()
                .key("quantize-confirm")
                .role("alertdialog")
                .label(l("Publier ce modèle ?", "Publish this model?"))
                .w_full()
                .gap(10.0)
                .padding(12.0)
                .radius(10.0)
                .fill(p.c(0.05))
                .border(0.5, p.edge())
                .child(
                    text(l("Publier ce modèle ?", "Publish this model?"))
                        .font(style(13.0, 600.0))
                        .color(p.ink),
                )
                .child(
                    text(message)
                        .font(style(12.0, 400.0))
                        .color(p.secondary())
                        .wrap(),
                )
                .child(
                    row()
                        .gap(8.0)
                        .child(el().grow(1.0))
                        .child(
                            button(
                                "quantize-confirm-cancel",
                                l("Annuler", "Cancel"),
                                None,
                                Look::Secondary,
                                28.0,
                                false,
                                p,
                            )
                            .on_press(|s: &mut State| s.quant.confirm_publish = false),
                        )
                        .child(
                            button(
                                "quantize-confirm-publish",
                                if q.publish_private {
                                    l("Publier en privé", "Publish privately")
                                } else {
                                    l("Publier en public", "Publish publicly")
                                },
                                None,
                                Look::Primary,
                                28.0,
                                false,
                                p,
                            )
                            .on_press(|s: &mut State| s.quantize_publish()),
                        ),
                ),
        );
    }
    c
}

#[cfg(test)]
#[path = "quantize_tests.rs"]
mod tests;
