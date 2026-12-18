//! The MLXL3 engine, driven like MLXL3 Desktop drives it (`MLXL3Bridge.swift`): `mlxl3 list
//! --json` for the models, then one `mlxl3 bridge <model>` process per loaded model, JSON lines
//! both ways. SIGUSR1 cancels the running generation. Consecutive text deltas share a frame.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::streaming::FRAME as FLUSH;

/// One model of `mlxl3 list --json` (`LocalModel` in Domain.swift).
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct LocalModel {
    pub name: String,
    pub path: String,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub format: String,
    #[serde(default)]
    pub bits: Option<f64>,
    #[serde(default)]
    pub size_bytes: i64,
    #[serde(default)]
    pub size: String,
    #[serde(default)]
    pub modules: i64,
    /// The managed installation this entry belongs to, when it has one (`installationID`).
    #[serde(default)]
    pub installation_id: Option<String>,
}

impl LocalModel {
    /// Display only. The registry name remains the key for all actions and saved preferences.
    pub fn label(&self) -> String {
        model_label(&self.name, self.bits, self.installation_id.is_some())
    }
}

/// Also used before the registry finishes loading and for historical Lab entries.
pub fn model_label(raw: &str, bits: Option<f64>, installed: bool) -> String {
    let name = raw
        .rsplit_once('-')
        .filter(|(stem, id)| {
            !stem.is_empty()
                && id.len() == 8
                && id.bytes().all(|b| b.is_ascii_hexdigit())
                && (installed
                    || stem.to_ascii_lowercase().contains("exl3")
                    || stem.ends_with("bpw"))
        })
        .map_or(raw, |(stem, _)| stem);
    let lower = name.to_ascii_lowercase();
    let Some(pos) = lower.find("-exl3") else {
        return name.to_owned();
    };
    let family = &name[..pos];
    let tail = &lower[pos + 5..];
    if family.is_empty() || (!tail.is_empty() && !tail.starts_with('-')) {
        return name.to_owned();
    }
    let quant = tail.trim_start_matches('-');
    // The catalog advertises the expert rate. The measured mean also includes other weights.
    let rate = if quant.ends_with("gb") {
        crate::models::FAMILIES
            .iter()
            .flat_map(|(_, family)| family.iter().flat_map(|m| m.choices))
            .find(|c| {
                c.id.rsplit('/')
                    .next()
                    .is_some_and(|id| id.eq_ignore_ascii_case(name))
            })
            .and_then(|c| c.label.split_once(" bpw"))
            .and_then(|(rate, _)| rate.parse::<f64>().ok())
            .or(bits)
    } else if let Some(bpw) = quant.strip_suffix("bpw") {
        bpw.parse::<f64>().ok()
    } else if quant.is_empty() {
        bits
    } else {
        None
    };
    let Some(rate) = rate.filter(|r| r.is_finite() && *r > 0. && *r <= 32.) else {
        return name.to_owned();
    };
    let mut title = String::new();
    for token in family.split('-') {
        if !title.is_empty() {
            title.push(
                if token.starts_with(|c: char| c.is_ascii_digit())
                    || token.starts_with('A') && token.ends_with('B')
                {
                    ' '
                } else {
                    '-'
                },
            );
        }
        title.push_str(token);
    }
    let rate = format!("{rate:.2}");
    format!(
        "{title} · {} bpw",
        rate.trim_end_matches('0').trim_end_matches('.')
    )
}
#[test]
fn model_labels_keep_identity_and_fractional_rates() {
    for (name, expected) in [
        (
            "Qwen4-35B-A3B-EXL3-v2-12GB-0989dd0c",
            "Qwen4 35B A3B · 2 bpw",
        ),
        (
            "Cyber-Frost-35B-EXL3-v2-12GB-c9a01608",
            "Cyber-Frost 35B · 2 bpw",
        ),
        (
            "Qwen3.6-35B-A3B-exl3-2.49bpw-deadbeef",
            "Qwen3.6 35B A3B · 2.49 bpw",
        ),
        ("custom-20261213", "custom-20261213"),
        ("modèle-EXL3-finetune", "modèle-EXL3-finetune"),
    ] {
        let m: LocalModel =
            serde_json::from_value(serde_json::json!({"name":name,"path":"/tmp/test","bits":2.13}))
                .unwrap();
        assert_eq!(m.label(), expected);
        assert_eq!(m.name, name);
        assert_eq!(model_label(name, None, false), expected);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Thinking,
    Answer,
}

/// `effectiveOptions`: the engine's Qwen flags, sorted, else the older individual keys.
fn effective_options(v: &Value) -> String {
    if let Some(flags) = v.get("qwen_effective_flags").and_then(Value::as_object) {
        let mut keys: Vec<&String> = flags.keys().collect();
        keys.sort();
        return keys
            .into_iter()
            .filter_map(|k| flags[k].as_bool().map(|b| format!("qwen_{k}={b}")))
            .collect::<Vec<_>>()
            .join(",");
    }
    [
        "qwen_device_kv",
        "qwen_prefill_last_head",
        "qwen_group_expert_qmv",
        "qwen_group_expert_stages",
        "qwen_device_greedy",
    ]
    .into_iter()
    .filter_map(|k| {
        v.get(k)
            .and_then(Value::as_bool)
            .map(|b| format!("{k}={b}"))
    })
    .collect::<Vec<_>>()
    .join(",")
}

/// What `ready` says about the loaded model beyond its name (the inspector's details).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReadyInfo {
    /// The engine's version (`version`) and whether it runs the agent loop (`agent_loop_supported`).
    pub version: Option<String>,
    pub agent_loop: bool,
    pub model_context_limit: Option<u64>,
    pub resident_gb: Option<f64>,
    pub modules: Option<i64>,
    /// `runtimeIdentity`: backend, version, profiles, commit, MLX version, joined by " · ".
    pub runtime: String,
    pub context_memory: Option<crate::context::ContextMemory>,
    /// `reasoning_effort_supported` and the names the engine accepts (`reasoning_effort_levels`).
    pub reasoning_supported: bool,
    pub reasoning_levels: Option<Vec<crate::reasoning::Effort>>,
    /// `memory_saver_supported`: the engine frees its caches when asked (`memorySaverSupported`).
    pub memory_saver_supported: bool,
    /// `images_supported`: the checkpoint reads pictures (`imagesSupported`).
    pub images_supported: bool,
    /// What it says about MTP, DFlash2 and DSpark.
    pub accel: crate::accel::Caps,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Models(Result<Vec<LocalModel>, String>),
    Loading(String),
    Ready {
        model: String,
        load_seconds: f64,
        context_limit: Option<u64>,
        info: ReadyInfo,
    },
    /// The context the turn fills so far (`context_usage`).
    ContextUsage {
        request_id: String,
        used: i64,
        limit: i64,
    },
    Delta {
        request_id: String,
        phase: Phase,
        text: String,
    },
    Status {
        request_id: String,
        text: String,
        phase: Option<String>,
    },
    /// `tool_start` / `tool_result`: a tool call of the running turn.
    ToolStart {
        request_id: String,
        id: String,
        server: Option<String>,
        name: String,
        arguments: Option<String>,
    },
    ToolResult {
        request_id: String,
        id: String,
        result: Option<String>,
        error: bool,
    },
    /// `mcp_status`: the answer to `set_mcp`.
    McpStatus {
        request_id: Option<String>,
        servers: i64,
        tools: i64,
        errors: std::collections::BTreeMap<String, String>,
        catalog: Option<Vec<crate::mcp::Tool>>,
    },
    Complete {
        request_id: String,
        stats: Option<Value>,
        answer: Option<String>,
        stop_reason: Option<String>,
        context_full: bool,
    },
    Cancelled {
        request_id: String,
    },
    Error {
        request_id: Option<String>,
        message: String,
    },
    /// The answer to `set_mtp` / `set_dflash` (`mtp_status`, `dflash_status`).
    MtpStatus {
        request_id: String,
        active: Option<bool>,
    },
    DFlashStatus {
        request_id: String,
        active: Option<bool>,
    },
    /// Which acceleration the running turn uses (`generation_mode`).
    GenerationMode {
        request_id: String,
        dflash_active: Option<bool>,
        mtp_active: Option<bool>,
        mtp_reason: Option<String>,
    },
    /// `mtp_tune_progress` / `dflash_tune_progress`.
    TuneProgress {
        request_id: String,
        depth: Option<i64>,
        phase: Option<String>,
        completed: Option<i64>,
        total: Option<i64>,
    },
    /// `mtp_tune_complete` / `dflash_tune_complete`; rows that do not decode are `None`.
    TuneComplete {
        request_id: String,
        rows: Option<Vec<crate::accel::Row>>,
        best_depth: Option<i64>,
        tuning_key: Option<String>,
    },
    /// A head or draft command's progress line, then its result (`DFlashInstallEvent`).
    InstallProgress {
        op: String,
        completed: Option<f64>,
        total: Option<f64>,
        phase: Option<String>,
    },
    InstallDone {
        op: String,
        result: Result<Vec<u8>, String>,
    },
    /// A command stopped by [`CommandHandle::cancel`], once its process is gone (the app's
    /// `CancellationError` after `waitUntilExit`).
    InstallCancelled {
        op: String,
    },
    /// A storage scan or removal check finished on its worker.
    Storage(crate::storage::Report),
    /// `decide-bridge` output, its end, or the microphone's answer.
    Decision(crate::decision::Message),
    /// A local server's output or end.
    Server(crate::server::Message),
    /// An image render, lookup, download or history scan.
    Image(crate::image::Message),
    /// The SVG tool's run, lookup or download.
    Svg(crate::svg::Message),
    /// The quantization worker's lines and end.
    Quantize(crate::quantize::Msg),
    Update(crate::updater::Msg),
    Notify(crate::notify::Msg),
    /// A menu bar item was picked.
    Tray(String),
    /// A composer import finished.
    Attach(crate::attach_state::Done),
    /// The dictation heard something, started or stopped.
    Heard(crate::speech::Heard),
    Studio(crate::agent_studio::Message),
    Turn(crate::turn_result::Message),
    /// The bridge process ended; the message is its stderr tail when it was not asked to stop.
    Exited {
        pid: u32,
        message: Option<String>,
    },
    /// The managed engine refused the bridge protocol before `ready` and was disabled
    /// (`onRuntimeFallback`): the model loads again with the bundled one.
    RuntimeFallback {
        pid: u32,
    },
    /// A record or the end of the Agent's pi process.
    Pi(crate::pi::Msg),
    /// A page outside the studio loaded, or failed (`html_page`).
    PageShown {
        key: String,
        error: Option<String>,
    },
    /// The Agent model server's capabilities.
    PiFetched(crate::pi::Fetched),
}

/// Where MLXL3 Desktop looks for the engine, in its order (`CLIResolver.executable`):
/// `MLXL3_EXECUTABLE`, a verified engine update newer than the bundled one, the app's own runtime,
/// then (a development run outside a bundle) the installed app's.
pub fn executable() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(v) = std::env::var_os("MLXL3_EXECUTABLE").filter(|v| !v.is_empty()) {
        let v = v.to_string_lossy().to_string();
        candidates.push(PathBuf::from(match v.strip_prefix("~/") {
            Some(rest) => format!("{}/{rest}", std::env::var("HOME").unwrap_or_default()),
            None => v,
        }));
    }
    let bundle = crate::macos::bundle_path();
    let resources = bundle.as_ref().map(|b| b.join("Contents/Resources"));
    let app_version =
        crate::macos::bundle_info("CFBundleShortVersionString").unwrap_or_else(|| "1.2.0".into());
    let bundled = crate::engine_store::bundled_version(resources.as_deref(), Some(&app_version));
    if let Some(managed) =
        crate::engine_store::resolve(&app_version, &crate::engine_store::root(), &bundled)
    {
        candidates.push(managed)
    }
    if let Some(r) = &resources {
        candidates.push(r.join("runtime/mlxl3"))
    }
    candidates.push(PathBuf::from(
        "/Applications/Trellis Desktop.app/Contents/Resources/runtime/mlxl3",
    ));
    candidates.push(PathBuf::from(
        "/Applications/MLXL3 Desktop.app/Contents/Resources/runtime/mlxl3",
    ));
    candidates.into_iter().find(|p| is_executable(p))
}

fn is_executable(p: &std::path::Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(p)
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

/// Events waiting for the window, and when it was last woken for them.
#[derive(Default)]
struct Queue {
    events: Vec<Event>,
    last_wake: Option<Instant>,
    wake_due: bool,
    closed: bool,
}

/// The events the engine threads hand to the window. Deltas are merged and released at most
/// every [`FLUSH`]; anything else wakes the window at once.
#[derive(Clone)]
pub struct Inbox {
    inner: Arc<(Mutex<Queue>, Condvar)>,
    wake: Arc<dyn Fn() + Send + Sync>,
}

impl Inbox {
    pub fn new(wake: Arc<dyn Fn() + Send + Sync>) -> Self {
        let inbox = Inbox {
            inner: Arc::new((Mutex::new(Queue::default()), Condvar::new())),
            wake,
        };
        let timer = inbox.clone();
        std::thread::Builder::new()
            .name("mlxl3-flush".into())
            .spawn(move || timer.flush_loop())
            .ok();
        inbox
    }

    pub fn push(&self, event: Event) {
        let (lock, cv) = &*self.inner;
        let mut q = lock.lock().unwrap();
        let delta = matches!(event, Event::Delta { .. });
        match (q.events.last_mut(), &event) {
            (
                Some(Event::Delta {
                    request_id: r0,
                    phase: p0,
                    text: t0,
                }),
                Event::Delta {
                    request_id,
                    phase,
                    text,
                },
            ) if r0 == request_id && p0 == phase => t0.push_str(text),
            _ => q.events.push(event),
        }
        let now = Instant::now();
        if !delta || q.last_wake.is_none_or(|t| now.duration_since(t) >= FLUSH) {
            q.last_wake = delta.then_some(now);
            q.wake_due = false;
            drop(q);
            (self.wake)();
        } else if !q.wake_due {
            q.wake_due = true;
            cv.notify_all();
        }
    }

    pub fn drain(&self) -> Vec<Event> {
        std::mem::take(&mut self.inner.0.lock().unwrap().events)
    }

    fn flush_loop(&self) {
        let (lock, cv) = &*self.inner;
        let mut q = lock.lock().unwrap();
        loop {
            while !q.wake_due && !q.closed {
                q = cv.wait(q).unwrap()
            }
            if q.closed {
                return;
            }
            let due = q.last_wake.map_or(Instant::now(), |t| t + FLUSH);
            let wait = due.saturating_duration_since(Instant::now());
            if !wait.is_zero() {
                q = cv.wait_timeout(q, wait).unwrap().0;
                continue;
            }
            q.wake_due = false;
            q.last_wake = Some(Instant::now());
            drop(q);
            (self.wake)();
            q = lock.lock().unwrap();
        }
    }
}

/// Stops the flush thread when the window's inbox goes away.
pub struct InboxGuard(pub Inbox);
impl Drop for InboxGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*self.0.inner;
        lock.lock().unwrap().closed = true;
        cv.notify_all();
    }
}

/// `mlxl3 list --json` on a worker thread; the answer arrives as [`Event::Models`].
pub fn list_models(inbox: &Inbox) {
    let inbox = inbox.clone();
    std::thread::spawn(move || {
        let result = (|| {
            let exe = executable().ok_or(
                "Trellis runtime not found. Install Trellis Desktop or set MLXL3_EXECUTABLE.",
            )?;
            let out = Command::new(exe)
                .args(["list", "--json"])
                .stdin(Stdio::null())
                .output()
                .map_err(|e| e.to_string())?;
            if !out.status.success() {
                return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
            }
            serde_json::from_slice::<Vec<LocalModel>>(&out.stdout).map_err(|e| {
                format!(
                    "{} {e}",
                    crate::i18n::l(
                        "La commande mlxl3 a renvoyé une réponse illisible.",
                        "The mlxl3 command returned an unreadable response."
                    )
                )
            })
        })();
        inbox.push(Event::Models(result));
    });
}

/// `CLIResolver.workingDirectory(for:)`: a development `.venv`'s parent, else the home folder.
pub fn working_directory(exe: &std::path::Path) -> PathBuf {
    let env = exe.parent().and_then(|bin| bin.parent());
    match env {
        Some(env) if env.file_name().is_some_and(|n| n == ".venv") => {
            env.parent().map(PathBuf::from).unwrap_or_default()
        }
        _ => std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_default(),
    }
}

/// A running `mlxl3` head or draft command (`CLICommand`); dropping it does not stop it.
#[derive(Clone, Default)]
pub struct CommandHandle {
    inner: Arc<Mutex<(bool, Option<u32>)>>,
}

impl CommandHandle {
    /// SIGTERM, then SIGKILL after 2 s, like `CLICommand.cancel()`.
    pub fn cancel(&self) {
        let mut g = self.inner.lock().unwrap();
        g.0 = true;
        if let Some(pid) = g.1.take() {
            unsafe { libc::kill(pid as i32, libc::SIGTERM) };
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(2));
                unsafe { libc::kill(pid as i32, libc::SIGKILL) };
            });
        }
    }
}

/// `CLICommand().output(arguments, onLine:)` on a worker thread. With `lines`, each stdout
/// line that is a `progress` event arrives as [`Event::InstallProgress`] and the result is the
/// last line; without, the whole output. A failure carries the stderr tail.
pub fn run_command(op: String, args: Vec<String>, lines: bool, inbox: &Inbox) -> CommandHandle {
    run_program(executable(), op, args, lines, None, inbox)
}

/// [`run_command`] with bytes written to the command's standard input, which is then closed
/// (`CLICommand().output(arguments, input:)`).
pub fn run_command_with_input(
    op: String,
    args: Vec<String>,
    input: Vec<u8>,
    inbox: &Inbox,
) -> CommandHandle {
    run_program(executable(), op, args, false, Some(input), inbox)
}

fn progress_event(op: &str, v: &Value) -> Event {
    Event::InstallProgress {
        op: op.to_string(),
        completed: v.get("completed").and_then(Value::as_f64),
        total: v.get("total").and_then(Value::as_f64),
        phase: v.get("phase").and_then(Value::as_str).map(String::from),
    }
}

fn run_program(
    exe: Option<PathBuf>,
    op: String,
    args: Vec<String>,
    lines: bool,
    input: Option<Vec<u8>>,
    inbox: &Inbox,
) -> CommandHandle {
    let handle = CommandHandle::default();
    let (inbox, h) = (inbox.clone(), handle.clone());
    std::thread::spawn(move || {
        let result = (|| -> Result<Vec<u8>, String> {
            let exe = exe.ok_or(crate::i18n::l(
                "Runtime Trellis introuvable. Réinstalle Trellis Desktop depuis le DMG.",
                "Trellis runtime not found. Reinstall Trellis Desktop from the DMG.",
            ))?;
            let mut child = {
                let mut g = h.inner.lock().unwrap();
                if g.0 {
                    return Err(String::new());
                }
                let child = Command::new(&exe)
                    .args(&args)
                    .current_dir(working_directory(&exe))
                    .stdin(if input.is_some() {
                        Stdio::piped()
                    } else {
                        Stdio::null()
                    })
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .map_err(|e| e.to_string())?;
                g.1 = Some(child.id());
                child
            };
            if let (Some(input), Some(mut stdin)) = (input, child.stdin.take()) {
                use std::io::Write;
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
                        if let Ok(v) = serde_json::from_slice::<Value>(&line)
                            && v.get("type").and_then(Value::as_str) == Some("progress")
                        {
                            inbox.push(progress_event(&op, &v));
                        }
                        result = line;
                    }
                } else {
                    result.extend_from_slice(&buf[..n]);
                }
                if result.len() + pending.len() > 8_000_000 {
                    h.cancel();
                    return Err(crate::i18n::l(
                        "La commande mlxl3 a renvoyé une réponse illisible.",
                        "The mlxl3 command returned an unreadable response.",
                    )
                    .into());
                }
            }
            let status = child.wait().map_err(|e| e.to_string())?;
            let err = errors.join().unwrap_or_default();
            let cancelled = {
                let mut g = h.inner.lock().unwrap();
                g.1 = None;
                g.0
            };
            if cancelled {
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
                if let Ok(v) = serde_json::from_slice::<Value>(&pending)
                    && v.get("type").and_then(Value::as_str) == Some("progress")
                {
                    inbox.push(progress_event(&op, &v));
                }
                result = pending;
            }
            Ok(result)
        })();
        let cancelled = h.inner.lock().unwrap().0;
        // A cancelled command only says that it stopped; its result is never used.
        inbox.push(if cancelled {
            Event::InstallCancelled { op }
        } else {
            Event::InstallDone { op, result }
        });
    });
    handle
}

/// One running `mlxl3 bridge` process.
pub struct Bridge {
    child: Child,
    stdin: Option<ChildStdin>,
    stopping: Arc<Mutex<bool>>,
}

/// `QwenRuntimeProfile.environmentKey`.
pub const QWEN_PROFILE_VARIABLE: &str = "MLXL3_NATIVE_QWEN_PROFILE";
static QWEN_PROFILE: Mutex<&'static str> = Mutex::new("reference");

/// `QwenRuntimeProfile.requested`: the saved `studio.nativeQwenProfile`, else `reference`.
pub fn set_qwen_profile(requested: Option<&str>) {
    *QWEN_PROFILE.lock().unwrap() = if requested == Some("optimized") {
        "optimized"
    } else {
        "reference"
    }
}

/// `QwenRuntimeProfile.environment`: what the engine process gets, unless the app's own
/// environment already names a profile.
pub fn qwen_profile_env(
    inherited: Option<&std::ffi::OsStr>,
) -> Option<(&'static str, &'static str)> {
    inherited
        .is_none()
        .then(|| (QWEN_PROFILE_VARIABLE, *QWEN_PROFILE.lock().unwrap()))
}

pub fn with_qwen_profile(c: &mut Command) -> &mut Command {
    if let Some((k, v)) = qwen_profile_env(std::env::var_os(QWEN_PROFILE_VARIABLE).as_deref()) {
        c.env(k, v);
    }
    c
}

impl Bridge {
    pub fn start(model: &str, context_length: u32, inbox: &Inbox) -> Result<Bridge, String> {
        Bridge::start_in(
            model,
            context_length,
            inbox,
            &crate::engine_store::root(),
            executable,
        )
    }

    /// `start(model:contextLength:registry:allowRuntimeFallback:)`: a managed engine that cannot be
    /// executed is disabled and the next executable (the bundled one) is tried once.
    pub fn start_in(
        model: &str,
        context_length: u32,
        inbox: &Inbox,
        root: &std::path::Path,
        find: fn() -> Option<PathBuf>,
    ) -> Result<Bridge, String> {
        let args = [
            "bridge".into(),
            model.into(),
            "--context-length".into(),
            context_length.to_string(),
        ];
        let missing = || {
            "Trellis runtime not found. Install Trellis Desktop or set MLXL3_EXECUTABLE."
                .to_string()
        };
        let exe = find().ok_or_else(missing)?;
        match Bridge::spawn(&exe, &args, inbox, Some(root)) {
            Err(e)
                if crate::engine_store::is_executable_launch_failure(&e)
                    && crate::engine_store::reject(&exe, root) =>
            {
                let exe = find().ok_or_else(missing)?;
                Bridge::spawn(&exe, &args, inbox, None).map_err(|e| e.to_string())
            }
            other => other.map_err(|e| e.to_string()),
        }
    }

    /// Any process that speaks the bridge's JSON lines (tests give a recorder).
    pub fn launch(exe: &std::path::Path, args: &[String], inbox: &Inbox) -> Result<Bridge, String> {
        Bridge::spawn(exe, args, inbox, None).map_err(|e| e.to_string())
    }

    /// `root`: the managed engines, for the quarantine of one that speaks another protocol.
    fn spawn(
        exe: &std::path::Path,
        args: &[String],
        inbox: &Inbox,
        root: Option<&std::path::Path>,
    ) -> std::io::Result<Bridge> {
        // The Shelf experiment is CLI-only. Even a stale head path inherited
        // from the launching shell would otherwise abort load before ready.
        let mut child = with_qwen_profile(Command::new(exe).args(args))
            .env_remove("MLXL3_NEMO_MTP_HEAD")
            .env_remove("MLXL3_NEMO_MTP_WINDOW")
            .env_remove("MLXL3_NEMO_MTP_TILES")
            .env_remove("MLXL3_NEMO_MTP_JOINT")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let pid = child.id();
        let stopping = Arc::new(Mutex::new(false));
        let tail = Arc::new(Mutex::new(Vec::<u8>::new()));
        {
            let tail = tail.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 4096];
                while let Ok(n) = stderr.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let mut t = tail.lock().unwrap();
                    t.extend_from_slice(&buf[..n]);
                    if t.len() > 64_000 {
                        let cut = t.len() - 64_000;
                        t.drain(..cut);
                    }
                }
            });
        }
        let (inbox, stop) = (inbox.clone(), stopping.clone());
        let (exe, root) = (exe.to_path_buf(), root.map(std::path::Path::to_path_buf));
        std::thread::Builder::new()
            .name("mlxl3-bridge".into())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = String::new();
                let (mut received_ready, mut mismatch) = (false, false);
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                    // A frame over the app's 8 MB bound is refused rather than kept.
                    if line.len() > 8_000_000 {
                        inbox.push(Event::Error {
                            request_id: None,
                            message: "engine frame too large".into(),
                        });
                        break;
                    }
                    // `ready` with another bridge protocol: the process is ended, the event dropped.
                    if let Ok(v) = serde_json::from_str::<Value>(line.trim())
                        && v.get("type").and_then(Value::as_str) == Some("ready")
                    {
                        if let Some(p) = int(&v, "bridge_protocol")
                            && p != crate::engine_store::PROTOCOL_VERSION
                        {
                            mismatch = true;
                            // SAFETY: our child, not yet reaped.
                            unsafe { libc::kill(pid as i32, libc::SIGTERM) };
                            continue;
                        }
                        received_ready = true;
                    }
                    if let Some(event) = parse(line.trim()) {
                        inbox.push(event)
                    }
                }
                std::thread::sleep(Duration::from_millis(50));
                let asked = *stop.lock().unwrap();
                // `shouldQuarantine`: refused before `ready`, and the managed engine is the one that ran.
                if !asked
                    && !received_ready
                    && mismatch
                    && root
                        .as_deref()
                        .is_some_and(|r| crate::engine_store::reject(&exe, r))
                {
                    inbox.push(Event::RuntimeFallback { pid });
                    return;
                }
                let message = (!asked).then(|| {
                    let t = String::from_utf8_lossy(&tail.lock().unwrap())
                        .trim()
                        .to_string();
                    if t.is_empty() {
                        crate::i18n::l(
                            "Le moteur Trellis s’est arrêté de façon inattendue.",
                            "The Trellis engine stopped unexpectedly.",
                        )
                        .to_string()
                    } else {
                        t
                    }
                });
                inbox.push(Event::Exited { pid, message });
            })?;
        let stdin = child.stdin.take();
        Ok(Bridge {
            child,
            stdin,
            stopping,
        })
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    pub fn send(&mut self, request: &Value) -> Result<(), String> {
        let stdin = self.stdin.as_mut().ok_or(crate::i18n::l(
            "Le moteur Trellis n’est pas prêt.",
            "The Trellis engine is not ready.",
        ))?;
        let mut line = serde_json::to_vec(request).map_err(|e| e.to_string())?;
        line.push(b'\n');
        stdin
            .write_all(&line)
            .and_then(|_| stdin.flush())
            .map_err(|e| e.to_string())
    }

    /// SIGUSR1: the engine ends the generation and answers `cancelled`.
    pub fn cancel(&self) -> bool {
        unsafe { libc::kill(self.child.id() as i32, libc::SIGUSR1) == 0 }
    }

    /// Closes stdin and terminates the process, killing it after 2 s like the app.
    /// SIGTERM, SIGKILL after 2 s. The flag goes up once the process has gone (`stopAndWait`).
    pub fn stop(mut self) -> Arc<std::sync::atomic::AtomicBool> {
        *self.stopping.lock().unwrap() = true;
        self.stdin = None;
        let pid = self.child.id() as i32;
        let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = gone.clone();
        unsafe { libc::kill(pid, libc::SIGTERM) };
        std::thread::spawn(move || {
            let reaped = (0..40).any(|_| {
                if let Ok(Some(_)) = self.child.try_wait() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(50));
                false
            });
            if !reaped {
                let _ = self.child.kill();
                let _ = self.child.wait();
            }
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        gone
    }
}

/// The app's generation request (`GenerationRequest` in Domain.swift), with its defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f64,
    pub top_k: i64,
    pub top_p: f64,
    pub repetition_penalty: f64,
    pub presence_penalty: f64,
    /// -1: no limit, as the app sends for chat.
    pub max_tokens: i64,
    /// None keeps the chat template's level.
    pub reasoning_effort: Option<&'static str>,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            temperature: 0.2,
            top_k: 80,
            top_p: 1.0,
            repetition_penalty: 1.05,
            presence_penalty: 0.0,
            max_tokens: -1,
            reasoning_effort: None,
        }
    }
}

pub fn generate_request(
    request_id: &str,
    conversation_id: &str,
    messages: &[(String, String)],
    sampling: &Sampling,
) -> Value {
    let mut v = json!({
        "type": "generate", "request_id": request_id, "conversation_id": conversation_id,
        "messages": messages.iter().map(|(role, content)| json!({"role": role, "content": content})).collect::<Vec<_>>(),
        "max_tokens": sampling.max_tokens, "temperature": sampling.temperature, "top_k": sampling.top_k,
        "repetition_penalty": sampling.repetition_penalty, "top_p": sampling.top_p,
        "presence_penalty": sampling.presence_penalty, "mcp_enabled": false, "dflash2": false, "dflash_draft_path": "",
        "dflash_mode": 1, "mtp": false, "mtp_head_path": "", "mtp_depth": 1, "memory_saver": false, "dspark": true,
    });
    if let Some(effort) = sampling.reasoning_effort {
        v["reasoning_effort"] = json!(effort)
    }
    v
}

/// One line of the bridge's stdout; lines that are not an event the window uses are skipped.
/// A JSON integer, as Foundation decodes an `Int` (an integral double too).
fn int(v: &Value, key: &str) -> Option<i64> {
    let n = v.get(key)?;
    n.as_i64().or_else(|| {
        n.as_f64()
            .filter(|x| x.fract() == 0.0 && x.abs() < 9.0e15)
            .map(|x| x as i64)
    })
}

pub fn parse(line: &str) -> Option<Event> {
    if line.is_empty() {
        return None;
    }
    let Ok(v) = serde_json::from_str::<Value>(line) else {
        return Some(Event::Error {
            request_id: None,
            message: format!(
                "unreadable engine output: {}",
                line.chars().take(200).collect::<String>()
            ),
        });
    };
    let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
    let rid = s("request_id");
    Some(match v.get("type").and_then(Value::as_str)? {
        "loading" => Event::Loading(s("model").unwrap_or_default()),
        "ready" => Event::Ready {
            model: s("model").unwrap_or_default(),
            load_seconds: v.get("load_seconds").and_then(Value::as_f64).unwrap_or(0.0),
            context_limit: v.get("context_limit").and_then(Value::as_u64),
            info: ReadyInfo {
                model_context_limit: v.get("model_context_limit").and_then(Value::as_u64),
                resident_gb: v.get("resident_gb").and_then(Value::as_f64),
                modules: v.get("modules").and_then(Value::as_i64),
                runtime: [
                    s("backend"),
                    s("runtime_version"),
                    s("qwen_profile").map(|q| format!("Qwen profile {q}")),
                    Some(effective_options(&v)).filter(|o| !o.is_empty()),
                    s("runtime_commit"),
                    s("runtime_profile"),
                    s("mlx_version").map(|m| format!("MLX {m}")),
                ]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(" · "),
                context_memory: v
                    .get("context_memory")
                    .or_else(|| v.get("context_memory_profile"))
                    .and_then(|m| serde_json::from_value(m.clone()).ok()),
                reasoning_supported: v
                    .get("reasoning_effort_supported")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                reasoning_levels: v
                    .get("reasoning_effort_levels")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().and_then(crate::reasoning::Effort::parse))
                            .collect()
                    }),
                memory_saver_supported: v.get("memory_saver_supported").and_then(Value::as_bool)
                    == Some(true),
                images_supported: v.get("images_supported").and_then(Value::as_bool) == Some(true),
                accel: crate::accel::Caps::parse(&v),
                version: s("version"),
                agent_loop: v.get("agent_loop_supported").and_then(Value::as_bool) == Some(true),
            },
        },
        "context_usage" => Event::ContextUsage {
            request_id: rid?,
            used: v.get("used_tokens").and_then(Value::as_i64)?,
            limit: v.get("context_limit").and_then(Value::as_i64)?,
        },
        "delta" => Event::Delta {
            request_id: rid?,
            phase: if s("phase").as_deref() == Some("thinking") {
                Phase::Thinking
            } else {
                Phase::Answer
            },
            text: s("text")?,
        },
        "generation_status" => Event::Status {
            request_id: rid?,
            text: s("text").unwrap_or_default(),
            phase: s("phase"),
        },
        "tool_start" => Event::ToolStart {
            request_id: rid?,
            id: s("tool_call_id")?,
            server: s("server_name"),
            name: s("tool_name")?,
            arguments: v.get("arguments").map(crate::tool_call::arguments_text),
        },
        "tool_result" => Event::ToolResult {
            request_id: rid?,
            id: s("tool_call_id")?,
            result: s("text"),
            error: v.get("is_error").and_then(Value::as_bool) == Some(true),
        },
        "mcp_status" => Event::McpStatus {
            request_id: rid,
            servers: int(&v, "mcp_servers").unwrap_or(0),
            tools: int(&v, "mcp_tools").unwrap_or(0),
            errors: v
                .get("mcp_errors")
                .and_then(Value::as_object)
                .map(|o| {
                    o.iter()
                        .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
                        .collect()
                })
                .unwrap_or_default(),
            catalog: v
                .get("mcp_tool_catalog")
                .filter(|c| c.is_array())
                .map(crate::mcp::tools_of),
        },
        "complete" => Event::Complete {
            request_id: rid?,
            stats: v.get("stats").cloned(),
            answer: s("assistant_context"),
            stop_reason: s("stop_reason"),
            context_full: v.get("context_full").and_then(Value::as_bool) == Some(true),
        },
        "cancelled" => Event::Cancelled { request_id: rid? },
        "mtp_tune_progress" | "dflash_tune_progress" => Event::TuneProgress {
            request_id: rid?,
            depth: int(&v, "depth"),
            phase: s("phase"),
            completed: int(&v, "completed"),
            total: int(&v, "total"),
        },
        "mtp_tune_complete" | "dflash_tune_complete" => Event::TuneComplete {
            request_id: rid?,
            rows: v
                .get("rows")
                .and_then(|r| serde_json::from_value(r.clone()).ok()),
            best_depth: int(&v, "best_depth"),
            tuning_key: s("tuning_key"),
        },
        "mtp_status" => Event::MtpStatus {
            request_id: rid?,
            active: v.get("mtp_active").and_then(Value::as_bool),
        },
        "dflash_status" => Event::DFlashStatus {
            request_id: rid?,
            active: v.get("dflash_active").and_then(Value::as_bool),
        },
        "generation_mode" => Event::GenerationMode {
            request_id: rid?,
            dflash_active: v.get("dflash_active").and_then(Value::as_bool),
            mtp_active: v.get("mtp_active").and_then(Value::as_bool),
            mtp_reason: s("mtp_reason"),
        },
        "error" => Event::Error {
            request_id: rid,
            message: s("message").unwrap_or_else(|| "engine error".into()),
        },
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn parses_the_bridge_events_the_window_uses() {
        assert_eq!(
            parse(r#"{"type":"delta","request_id":"r","phase":"thinking","text":"a"}"#),
            Some(Event::Delta {
                request_id: "r".into(),
                phase: Phase::Thinking,
                text: "a".into()
            })
        );
        assert_eq!(
            parse(r#"{"type":"delta","request_id":"r","phase":"answer","text":"b"}"#),
            Some(Event::Delta {
                request_id: "r".into(),
                phase: Phase::Answer,
                text: "b".into()
            })
        );
        assert!(
            matches!(parse(r#"{"type":"ready","model":"m","load_seconds":1.5,"context_limit":32768}"#),
            Some(Event::Ready { load_seconds, context_limit: Some(32768), .. }) if load_seconds == 1.5)
        );
        assert_eq!(
            parse(r#"{"type":"cancelled","request_id":"r"}"#),
            Some(Event::Cancelled {
                request_id: "r".into()
            })
        );
        assert_eq!(
            parse(r#"{"type":"mcp_hello"}"#),
            None,
            "unknown events are skipped"
        );
        assert_eq!(
            parse(
                r#"{"type":"mcp_status","request_id":"m","mcp_servers":2,"mcp_tools":5.0,"mcp_errors":{"exa":"down","x":1},"mcp_tool_catalog":[{"function":{"name":"a","description":"d"}},{"function":{}}]}"#
            ),
            Some(Event::McpStatus {
                request_id: Some("m".into()),
                servers: 2,
                tools: 5,
                errors: [("exa".to_string(), "down".to_string())].into(),
                catalog: Some(vec![crate::mcp::Tool {
                    name: "a".into(),
                    description: Some("d".into())
                }])
            })
        );
        assert_eq!(
            parse(
                r#"{"type":"tool_start","request_id":"r","tool_call_id":"c","tool_name":"js","server_name":"sandbox","arguments":{"code":"return 1"}}"#
            ),
            Some(Event::ToolStart {
                request_id: "r".into(),
                id: "c".into(),
                server: Some("sandbox".into()),
                name: "js".into(),
                arguments: Some("return 1".into())
            })
        );
        assert_eq!(
            parse(
                r#"{"type":"tool_start","request_id":"r","tool_call_id":"c","tool_name":"s","arguments":{"query":"a/b","n":3,"z":[],"o":{}}}"#
            ),
            Some(Event::ToolStart {
                request_id: "r".into(),
                id: "c".into(),
                server: None,
                name: "s".into(),
                arguments: Some(r#"{"n":3,"o":{},"query":"a/b","z":[]}"#.into())
            })
        );
        assert_eq!(
            parse(
                r#"{"type":"tool_result","request_id":"r","tool_call_id":"c","text":"out","is_error":true}"#
            ),
            Some(Event::ToolResult {
                request_id: "r".into(),
                id: "c".into(),
                result: Some("out".into()),
                error: true
            })
        );
        assert_eq!(
            parse(r#"{"type":"tool_start","request_id":"r","tool_name":"s"}"#),
            None,
            "a call without its id is skipped"
        );
        assert_eq!(
            parse(r#"{"type":"delta","phase":"answer","text":"x"}"#),
            None,
            "a delta without a request is dropped"
        );
        assert!(matches!(parse("not json"), Some(Event::Error { .. })));
    }

    #[test]
    fn ready_carries_the_inspectors_details_and_usage_needs_its_fields() {
        let line = r#"{"type":"ready","model":"m","context_limit":8192,"model_context_limit":262144,"resident_gb":19.2,"modules":40,
            "backend":"mlxl3","runtime_version":"2.5.20","qwen_profile":"fast","qwen_effective_flags":{"device_kv":true,"a":false},
            "mlx_version":"0.31.0","context_memory_profile":{"layers":[{"bytes_per_token":8,"step":256}],"fixed_bytes":0},
            "reasoning_effort_supported":true,"reasoning_effort_levels":["none","high","bogus"]}"#;
        let Some(Event::Ready {
            info,
            context_limit,
            ..
        }) = parse(line)
        else {
            panic!("ready")
        };
        assert_eq!(context_limit, Some(8192));
        assert_eq!(
            (info.model_context_limit, info.resident_gb, info.modules),
            (Some(262_144), Some(19.2), Some(40))
        );
        assert_eq!(
            info.runtime,
            "mlxl3 · 2.5.20 · Qwen profile fast · qwen_a=false,qwen_device_kv=true · MLX 0.31.0"
        );
        assert_eq!(
            info.context_memory.unwrap().layers[0].bytes_per_token,
            8,
            "the native profile is the fallback"
        );
        assert!(info.reasoning_supported);
        assert_eq!(
            info.reasoning_levels,
            Some(vec![
                crate::reasoning::Effort::None,
                crate::reasoning::Effort::High
            ]),
            "unknown names drop"
        );
        // Older engines: individual flags, no profile, no reasoning.
        let Some(Event::Ready { info, .. }) =
            parse(r#"{"type":"ready","model":"m","qwen_device_kv":true}"#)
        else {
            panic!()
        };
        assert_eq!(info.runtime, "qwen_device_kv=true");
        assert!(
            info.context_memory.is_none()
                && !info.reasoning_supported
                && info.reasoning_levels.is_none()
        );
        assert_eq!(
            parse(
                r#"{"type":"context_usage","request_id":"r","used_tokens":12,"context_limit":100}"#
            ),
            Some(Event::ContextUsage {
                request_id: "r".into(),
                used: 12,
                limit: 100
            })
        );
        assert_eq!(
            parse(r#"{"type":"context_usage","request_id":"r","used_tokens":12}"#),
            None,
            "no limit, no usage"
        );
    }

    #[test]
    #[ignore = "requires an Apple GPU, MLXL3_TEST_DESKTOP_APP and MLXL3_TEST_CHECKPOINT"]
    fn packaged_model_generates_through_rune_bridge() {
        use std::time::{Duration, Instant};
        let exe = PathBuf::from(std::env::var_os("MLXL3_TEST_DESKTOP_APP").unwrap())
            .join("Contents/Resources/runtime/mlxl3");
        let checkpoint = std::env::var("MLXL3_TEST_CHECKPOINT").unwrap();
        let inbox = Inbox::new(Arc::new(|| {}));
        let _guard = InboxGuard(inbox.clone());
        let mut bridge = Bridge::launch(
            &exe,
            &[
                "bridge".into(),
                checkpoint,
                "--context-length".into(),
                "4096".into(),
            ],
            &inbox,
        )
        .unwrap();
        let result = (|| -> Result<(), String> {
            let start = Instant::now();
            let mut sent = false;
            let mut response = String::new();
            while start.elapsed() < Duration::from_secs(120) {
                for event in inbox.drain() {
                    match event {
                        Event::Ready { .. } if !sent => {
                            bridge.send(&generate_request(
                                "r1",
                                "c1",
                                &[(
                                    "user".into(),
                                    "Answer with the number only. What is two plus two?".into(),
                                )],
                                &Sampling {
                                    temperature: 0.,
                                    max_tokens: 96,
                                    ..Sampling::default()
                                },
                            ))?;
                            sent = true;
                        }
                        Event::Delta {
                            request_id, text, ..
                        } if request_id == "r1" => response.push_str(&text),
                        Event::Complete {
                            request_id,
                            stats,
                            answer,
                            context_full,
                            ..
                        } if sent && request_id == "r1" => {
                            let tokens = stats
                                .as_ref()
                                .and_then(|v| v["generated_tokens"].as_u64())
                                .unwrap_or_default();
                            let output = answer.as_deref().unwrap_or(&response);
                            if context_full
                                || !(1..=96).contains(&tokens)
                                || output.trim().is_empty()
                            {
                                return Err(format!(
                                    "Missing or incomplete answer ({tokens} tokens)"
                                ));
                            }
                            println!("Generated {tokens} tokens. Output: {output}");
                            return Ok(());
                        }
                        Event::Error { message, .. } => return Err(message),
                        Event::Exited { message, .. } => {
                            return Err(format!("Engine exited: {message:?}"));
                        }
                        _ => {}
                    }
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err("Timed out waiting for packaged engine".into())
        })();
        let stopped = bridge.stop();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !stopped.load(std::sync::atomic::Ordering::SeqCst) {
            assert!(Instant::now() < deadline, "engine still running");
            std::thread::sleep(Duration::from_millis(20));
        }
        result.unwrap();
    }

    #[test]
    fn the_request_carries_the_apps_defaults() {
        let v = generate_request(
            "r1",
            "c1",
            &[("user".into(), "hi".into())],
            &Sampling::default(),
        );
        assert_eq!(v["type"], "generate");
        assert_eq!(v["max_tokens"], -1);
        assert_eq!(v["temperature"], 0.2);
        assert_eq!(v["top_k"], 80);
        assert_eq!(v["repetition_penalty"], 1.05);
        assert_eq!(v["messages"][0]["content"], "hi");
        assert!(v.get("reasoning_effort").is_none());
    }

    #[test]
    fn deltas_merge_and_reach_the_window_at_most_every_flush() {
        let wakes = Arc::new(AtomicUsize::new(0));
        let w = wakes.clone();
        let inbox = Inbox::new(Arc::new(move || {
            w.fetch_add(1, Ordering::SeqCst);
        }));
        let _guard = InboxGuard(inbox.clone());
        let start = Instant::now();
        // 200 deltas over ~400 ms: at most one wake per frame, plus the first.
        for i in 0..200 {
            inbox.push(Event::Delta {
                request_id: "r".into(),
                phase: Phase::Answer,
                text: format!("{i} "),
            });
            std::thread::sleep(Duration::from_millis(2));
        }
        std::thread::sleep(FLUSH * 2);
        let elapsed = start.elapsed().as_secs_f64();
        let n = wakes.load(Ordering::SeqCst);
        let bound = (elapsed / FLUSH.as_secs_f64()).ceil() as usize + 1;
        assert!(
            n >= 2 && n <= bound,
            "{n} wakes in {elapsed:.3} s (bound {bound})"
        );
        let events = inbox.drain();
        assert_eq!(events.len(), 1, "consecutive deltas of one phase merge");
        let Event::Delta { text, .. } = &events[0] else {
            panic!()
        };
        assert!(text.starts_with("0 1 2 ") && text.ends_with("199 "));
        // A non-delta event wakes at once and keeps order.
        let before = wakes.load(Ordering::SeqCst);
        inbox.push(Event::Delta {
            request_id: "r".into(),
            phase: Phase::Thinking,
            text: "t".into(),
        });
        inbox.push(Event::Cancelled {
            request_id: "r".into(),
        });
        assert!(wakes.load(Ordering::SeqCst) > before);
        assert!(matches!(
            inbox.drain().as_slice(),
            [Event::Delta { .. }, Event::Cancelled { .. }]
        ));
        let before = wakes.load(Ordering::SeqCst);
        inbox.push(Event::Delta {
            request_id: "next".into(),
            phase: Phase::Answer,
            text: "first".into(),
        });
        assert_eq!(wakes.load(Ordering::SeqCst), before + 1);
    }

    #[test]
    fn tune_events_decode_as_the_app_decodes_them() {
        assert_eq!(
            parse(
                r#"{"type":"dflash_tune_progress","request_id":"t","depth":2,"phase":"warmup","completed":3.0,"total":8}"#
            ),
            Some(Event::TuneProgress {
                request_id: "t".into(),
                depth: Some(2),
                phase: Some("warmup".into()),
                completed: Some(3),
                total: Some(8)
            })
        );
        assert_eq!(
            parse(r#"{"type":"mtp_tune_progress","request_id":"t","completed":2.5,"total":"8"}"#),
            Some(Event::TuneProgress {
                request_id: "t".into(),
                depth: None,
                phase: None,
                completed: None,
                total: None
            })
        );
        let row = r#"{"depth":1,"decode_tps":80.5,"decode_tokens":256,"decode_seconds":3.18,"accepted_tokens":100,"proposed_tokens":150,"eligible":true,"token_hashes":["a"]}"#;
        let Some(Event::TuneComplete {
            rows: Some(rows),
            best_depth: Some(1),
            tuning_key: Some(k),
            ..
        }) = parse(&format!(
            r#"{{"type":"mtp_tune_complete","request_id":"t","rows":[{row}],"best_depth":1,"tuning_key":"rt"}}"#
        ))
        else {
            panic!()
        };
        assert_eq!(
            (rows.len(), rows[0].proposed_tokens, k.as_str()),
            (1, 150, "rt")
        );
        // A row that does not decode makes the whole list unusable, never a partial one.
        assert_eq!(
            parse(&format!(
                r#"{{"type":"dflash_tune_complete","request_id":"t","rows":[{row},{{"depth":2}}],"best_depth":1}}"#
            )),
            Some(Event::TuneComplete {
                request_id: "t".into(),
                rows: None,
                best_depth: Some(1),
                tuning_key: None
            })
        );
        assert_eq!(
            parse(r#"{"type":"mtp_tune_complete","rows":[]}"#),
            None,
            "no request id"
        );
    }

    #[test]
    fn head_and_draft_commands_report_progress_their_last_line_and_their_errors() {
        let dir = std::env::temp_dir().join(format!("rune-cmd-{}", crate::store::uuid()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("mlxl3");
        std::fs::write(&script, "#!/bin/sh\ncase \"$1\" in\n\
            ok) printf '{\"type\":\"progress\",\"completed\":1,\"total\":4}\\n'; printf '{\"type\":\"progress\",\"completed\":4,\"phase\":\"verify\"}\\n'; printf '{\"type\":\"installed\",\"path\":\"/h\"}' ;;\n\
            whole) printf '{\"type\":\"installed\",\\n\"path\":\"/w\"}\\n' ;;\n\
            fail) echo partial; echo 'no space left' >&2; exit 3 ;;\n\
            slow) exec sleep 30 ;;\n\
            echo) read t; printf 'got %s\\n' \"$t\" ;;\n\
            esac\n").unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let inbox = Inbox::new(Arc::new(|| {}));
        let _guard = InboxGuard(inbox.clone());
        let wait_done = |op: &str| {
            let t = Instant::now();
            let mut seen = Vec::new();
            while t.elapsed() < Duration::from_secs(5) {
                seen.extend(inbox.drain());
                if seen
                    .iter()
                    .any(|e| matches!(e, Event::InstallDone { op: o, .. } if o == op))
                {
                    return seen;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("no result for {op}: {seen:?}")
        };
        let exe = Some(script.clone());
        run_program(
            exe.clone(),
            "a".into(),
            vec!["ok".into()],
            true,
            None,
            &inbox,
        );
        let seen = wait_done("a");
        let progress: Vec<_> = seen
            .iter()
            .filter_map(|e| match e {
                Event::InstallProgress {
                    completed,
                    total,
                    phase,
                    ..
                } => Some((*completed, *total, phase.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            progress,
            vec![
                (Some(1.0), Some(4.0), None),
                (Some(4.0), None, Some("verify".into()))
            ]
        );
        assert!(
            matches!(seen.last(), Some(Event::InstallDone { result: Ok(r), .. }) if r == br#"{"type":"installed","path":"/h"}"#),
            "{seen:?}"
        );
        // Without progress lines the whole output is the result.
        run_program(
            exe.clone(),
            "b".into(),
            vec!["whole".into()],
            false,
            None,
            &inbox,
        );
        assert!(
            matches!(wait_done("b").last(), Some(Event::InstallDone { result: Ok(r), .. }) if r.starts_with(b"{\"type\":\"installed\",\n"))
        );
        // A failure carries stderr.
        run_program(
            exe.clone(),
            "c".into(),
            vec!["fail".into()],
            true,
            None,
            &inbox,
        );
        assert!(
            matches!(wait_done("c").last(), Some(Event::InstallDone { result: Err(e), .. }) if e.trim() == "no space left")
        );
        // Standard input reaches the command, then closes.
        run_program(
            exe.clone(),
            "i".into(),
            vec!["echo".into()],
            false,
            Some(b"hf_secret\n".to_vec()),
            &inbox,
        );
        assert!(
            matches!(wait_done("i").last(), Some(Event::InstallDone { result: Ok(r), .. }) if r == b"got hf_secret\n")
        );
        // A cancelled command ends quickly and only says that it stopped.
        let handle = run_program(exe, "d".into(), vec!["slow".into()], true, None, &inbox);
        std::thread::sleep(Duration::from_millis(200));
        let t = Instant::now();
        handle.cancel();
        // The process is gone (its pipe closed) and the worker reported the stop, not a result.
        std::thread::sleep(Duration::from_millis(500));
        assert!(t.elapsed() < Duration::from_secs(2));
        assert!(
            handle.inner.lock().unwrap().1.is_none(),
            "the worker finished"
        );
        let after = inbox.drain();
        assert!(
            !after
                .iter()
                .any(|e| matches!(e, Event::InstallDone { op, .. } if op == "d"))
        );
        assert!(
            after
                .iter()
                .any(|e| matches!(e, Event::InstallCancelled { op } if op == "d")),
            "{after:?}"
        );
        // No runtime: the app's message.
        run_program(None, "e".into(), vec![], true, None, &inbox);
        assert!(
            matches!(wait_done("e").last(), Some(Event::InstallDone { result: Err(e), .. }) if e.contains("introuvable") || e.contains("not found"))
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The real protocol end to end against the fake engine in `bench/`.
    #[test]
    fn a_turn_against_the_fake_engine_streams_and_completes() {
        let fake = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/fake-engine.py");
        if !fake.exists() {
            panic!("missing {fake:?}")
        }
        // SAFETY: tests touching MLXL3_EXECUTABLE run in this one test only.
        unsafe {
            std::env::set_var("MLXL3_EXECUTABLE", &fake);
            std::env::set_var("FAKE_TPS", "2000");
        }
        let inbox = Inbox::new(Arc::new(|| {}));
        let _guard = InboxGuard(inbox.clone());
        let mut bridge = Bridge::start("fake", 0, &inbox).unwrap();
        let wait = |pred: &dyn Fn(&Event) -> bool, seen: &mut Vec<Event>| {
            let t = Instant::now();
            while t.elapsed() < Duration::from_secs(10) {
                seen.extend(inbox.drain());
                if seen.iter().any(pred) {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            false
        };
        let mut seen = Vec::new();
        assert!(
            wait(&|e| matches!(e, Event::Ready { .. }), &mut seen),
            "{seen:?}"
        );
        bridge
            .send(&generate_request(
                "r1",
                "c",
                &[("user".into(), "hi".into())],
                &Sampling::default(),
            ))
            .unwrap();
        assert!(
            wait(&|e| matches!(e, Event::Complete { .. }), &mut seen),
            "{seen:?}"
        );
        let answer: String = seen
            .iter()
            .filter_map(|e| match e {
                Event::Delta {
                    phase: Phase::Answer,
                    text,
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let Some(Event::Complete {
            answer: Some(full),
            stats: Some(stats),
            ..
        }) = seen.iter().find(|e| matches!(e, Event::Complete { .. }))
        else {
            panic!()
        };
        assert_eq!(&answer, full, "the streamed answer is the whole answer");
        assert!(stats["generated_tokens"].as_u64().unwrap() > 100);
        // Cancellation.
        unsafe { std::env::set_var("FAKE_TPS", "20") }
        let pid = bridge.pid();
        bridge.stop();
        let t = Instant::now();
        while unsafe { libc::kill(pid as i32, 0) } == 0 && t.elapsed() < Duration::from_secs(4) {
            std::thread::sleep(Duration::from_millis(20))
        }
        std::thread::sleep(Duration::from_millis(150));
        let first: Vec<Event> = inbox.drain();
        assert!(
            first
                .iter()
                .any(|e| matches!(e, Event::Exited { message: None, .. })),
            "{first:?}"
        );
        let mut slow = Bridge::start("fake", 0, &inbox).unwrap();
        let mut seen = Vec::new();
        assert!(wait(&|e| matches!(e, Event::Ready { .. }), &mut seen));
        slow.send(&generate_request("r2", "c", &[], &Sampling::default()))
            .unwrap();
        assert!(wait(&|e| matches!(e, Event::Delta { .. }), &mut seen));
        assert!(slow.cancel());
        assert!(
            wait(
                &|e| matches!(e, Event::Cancelled { request_id } if request_id == "r2"),
                &mut seen
            ),
            "{seen:?}"
        );
        slow.stop();
        assert!(
            wait(
                &|e| matches!(e, Event::Exited { message: None, .. }),
                &mut seen
            ),
            "an asked stop is not an error: {seen:?}"
        );
    }
}
