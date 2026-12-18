//! MTP, DFlash2 and DSpark, driven as MLXL3 Desktop drives them (`StudioModel`,
//! `MTPTuning.swift`, `DesktopExperience.swift`): what the engine says at `ready`, the choices
//! kept in the shared defaults (same keys and encodings), the `mtp-head` / `dflash-draft`
//! commands, `set_mtp` / `set_dflash`, and the fields of each `generate` request.
//! « Comparer les vitesses » (`tune_mtp` / `tune_dflash`) and the automatic MTP Tune
//! (`MTPAutoTuneLedger`, MTP-AUTOTUNE-20261115) run as in the app.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::defaults::Defaults;
use crate::engine::{self, CommandHandle};
use crate::i18n::{l, ls};
use crate::{EngineState, State, store};

/// What `ready` reports about speculative decoding (`BridgeEvent`).
#[derive(Clone, Debug, PartialEq)]
pub struct Caps {
    pub dflash_supported: Option<bool>,
    pub dflash_tune_supported: bool,
    pub dflash_configure_supported: bool,
    pub dflash_tuning_key: Option<String>,
    pub dflash_sampling_supported: Option<bool>,
    pub mtp_supported: Option<bool>,
    pub mtp_sampling_supported: Option<bool>,
    pub mtp_auto_download_supported: Option<bool>,
    pub mtp_configure_supported: bool,
    /// The checkpoint carries its own head (`mtp_builtin`, Qwen4 35B).
    pub mtp_builtin: bool,
    /// 1 to 3.
    pub mtp_max_depth: i64,
    pub mtp_tune_supported: bool,
    pub mtp_tuning_key: Option<String>,
    /// The model ships a DSpark drafter (Inkling 2).
    pub dspark_supported: Option<bool>,
    /// A DFlash2 drafter is installed for it, so the acceleration is on unless turned off.
    pub dspark_default: Option<bool>,
}

impl Default for Caps {
    fn default() -> Self {
        Caps {
            dflash_supported: None,
            dflash_tune_supported: false,
            dflash_configure_supported: false,
            dflash_tuning_key: None,
            dflash_sampling_supported: None,
            mtp_supported: None,
            mtp_sampling_supported: None,
            mtp_auto_download_supported: None,
            mtp_configure_supported: false,
            mtp_builtin: false,
            mtp_max_depth: 1,
            mtp_tune_supported: false,
            mtp_tuning_key: None,
            dspark_supported: None,
            dspark_default: None,
        }
    }
}

impl Caps {
    pub fn parse(v: &Value) -> Caps {
        let b = |k: &str| v.get(k).and_then(Value::as_bool);
        let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
        let max_depth = v
            .get("mtp_max_depth")
            .and_then(Value::as_i64)
            .unwrap_or(1)
            .clamp(1, 3);
        Caps {
            dflash_supported: b("dflash_supported"),
            dflash_tune_supported: b("dflash_tune_supported") == Some(true),
            dflash_configure_supported: b("dflash_configure_supported") == Some(true),
            dflash_tuning_key: s("dflash_tuning_key"),
            dflash_sampling_supported: b("dflash_sampling_supported"),
            mtp_supported: b("mtp_supported"),
            mtp_sampling_supported: b("mtp_sampling_supported"),
            mtp_auto_download_supported: b("mtp_auto_download_supported"),
            mtp_configure_supported: b("mtp_configure_supported") == Some(true),
            mtp_builtin: b("mtp_builtin") == Some(true),
            mtp_max_depth: max_depth,
            mtp_tune_supported: b("mtp_tune_supported") == Some(true) && max_depth == 3,
            mtp_tuning_key: s("mtp_tuning_key"),
            dspark_supported: b("dspark_supported"),
            dspark_default: b("dspark_default"),
        }
    }
}

// MARK: saved Tune results and depths (`MTPTuning.swift`)

/// `MTPConfigurationKey`: the model, the head or draft and its files, and the engine build.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Key {
    #[serde(rename = "modelPath")]
    pub model_path: String,
    #[serde(rename = "headPath")]
    pub head_path: String,
    #[serde(rename = "headRevision")]
    pub head_revision: String,
    pub runtime: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NearTie {
    pub prompt: i64,
    pub position: i64,
    pub gap: f64,
}

/// `MTPTuningRow`: one measured mode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub depth: i64,
    pub decode_tps: f64,
    pub decode_tokens: i64,
    pub decode_seconds: f64,
    pub accepted_tokens: i64,
    pub proposed_tokens: i64,
    pub eligible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub token_hashes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub near_ties: Option<Vec<NearTie>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampled: Option<bool>,
}

impl Row {
    /// `score`: decode speed in thousandths of a token per second, for a sound measurement only.
    pub fn score(&self) -> Option<u64> {
        let sound = self.eligible
            && (0..=3).contains(&self.depth)
            && self.decode_tps.is_finite()
            && self.decode_tps > 0.0
            && self.decode_tps < u64::MAX as f64 / 1000.0
            && self.decode_tokens >= 62
            && self.decode_seconds.is_finite()
            && self.decode_seconds > 0.0
            && (self.decode_tps - self.decode_tokens as f64 / self.decode_seconds).abs()
                < 1e-6f64.max(self.decode_tps * 1e-6)
            && self.accepted_tokens >= 0
            && self.proposed_tokens >= self.accepted_tokens
            && (self.depth == 0 || self.accepted_tokens > 0);
        if !sound {
            return None;
        }
        let scaled = self.decode_tps * 1000.0;
        if scaled.partial_cmp(&(u64::MAX as f64)) != Some(std::cmp::Ordering::Less) {
            return None;
        }
        let score = scaled as u64;
        (score > 0).then_some(score)
    }

    pub fn label(&self, dflash: bool) -> String {
        mode_label(self.depth, dflash)
    }
}

/// `MTPTuningRow.label` / `dflashLabel`.
pub fn mode_label(depth: i64, dflash: bool) -> String {
    if dflash {
        ["Baseline", "Auto", "2 tokens", "7 tokens"][depth.clamp(0, 3) as usize].to_string()
    } else if depth == 0 {
        "Baseline".into()
    } else {
        format!("MTP{depth}")
    }
}

/// `MTPTuning.winner`: the fastest mode more than 3 % above the baseline, else the baseline.
pub fn winner(rows: &[Row]) -> Option<i64> {
    let depths: std::collections::BTreeSet<i64> = rows.iter().map(|r| r.depth).collect();
    if rows.len() != 4 || depths != (0..=3).collect() {
        return None;
    }
    let baseline = rows.iter().find(|r| r.depth == 0)?;
    let base = baseline.score()?;
    if baseline.token_hashes.len() != 2 || baseline.token_hashes.iter().any(String::is_empty) {
        return None;
    }
    let (mut best, mut fastest) = (0, base);
    let mut sorted: Vec<&Row> = rows.iter().collect();
    sorted.sort_by_key(|r| r.depth);
    for row in sorted.into_iter().filter(|r| r.depth > 0) {
        // Sampled rows and verified near ties may differ from the baseline's tokens by design.
        let divergence_allowed =
            row.sampled == Some(true) || row.near_ties.as_ref().is_some_and(|t| !t.is_empty());
        if !(row.token_hashes == baseline.token_hashes || divergence_allowed) {
            continue;
        }
        let Some(score) = row.score() else { continue };
        if score > fastest && score as u128 * 100 > base as u128 * 103 {
            best = row.depth;
            fastest = score
        }
    }
    Some(best)
}

/// `MTPSelection`: the depth (0 = baseline) and the Tune that chose it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Selection {
    pub key: Key,
    pub depth: i64,
    pub rows: Vec<Row>,
    /// `Date`, encoded as seconds since 2001 (`JSONEncoder`'s default).
    #[serde(rename = "tunedAt", default, skip_serializing_if = "Option::is_none")]
    pub tuned_at: Option<f64>,
}

pub const MTP_SELECTIONS: &str = "studio.mtpSelections";
pub const DFLASH_SELECTIONS: &str = "studio.dflashSelections";

fn records(d: &Defaults, storage: &str) -> Option<Vec<Selection>> {
    serde_json::from_slice(&d.data(storage)?).ok()
}

/// `MTPTuning.load`.
pub fn load_selection(d: &Defaults, key: &Key, storage: &str) -> Option<Selection> {
    records(d, storage)?.into_iter().find(|r| {
        &r.key == key
            && (0..=3).contains(&r.depth)
            && (r.rows.is_empty() || winner(&r.rows).is_some())
    })
}

/// `MTPTuning.save`: replaces the key's record and keeps the latest 64.
pub fn save_selection(d: &Defaults, selection: Selection, storage: &str) {
    let mut all = records(d, storage).unwrap_or_default();
    all.retain(|r| r.key != selection.key);
    all.push(selection);
    let start = all.len().saturating_sub(64);
    if let Ok(data) = serde_json::to_vec(&all[start..]) {
        d.set_data(storage, &data)
    }
}

/// `URL(fileURLWithPath:).resolvingSymlinksInPath().path`: links resolved as far as the path
/// exists, `.` and `..` removed, and `/private` dropped when the path also exists without it.
pub fn resolve(path: &str) -> String {
    let p = Path::new(path);
    let absolute = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(p)
    };
    let mut out = PathBuf::from("/");
    let mut parts = absolute.components().peekable();
    while let Some(c) = parts.next() {
        match c {
            Component::RootDir | Component::Prefix(_) | Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(n) => {
                let next = out.join(n);
                match std::fs::canonicalize(&next) {
                    Ok(real) => out = real,
                    Err(_) => {
                        out = next;
                        for rest in parts.by_ref() {
                            match rest {
                                Component::ParentDir => {
                                    out.pop();
                                }
                                Component::Normal(n) => out.push(n),
                                _ => {}
                            }
                        }
                        break;
                    }
                }
            }
        }
    }
    let s = out.display().to_string();
    if let Some(stripped) = s.strip_prefix("/private").filter(|r| r.starts_with('/'))
        && Path::new(stripped).exists()
    {
        return stripped.to_string();
    }
    s
}

/// Swift's `"\(Double)"` for the values a file listing holds (no exponent below 1e16).
fn swift_double(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 1e16 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

/// `headRevision`: each weight or config file's name, size and modification time.
pub fn head_revision(dir: &Path) -> String {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return String::new();
    };
    let mut files: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .map(|e| (e.file_name().to_string_lossy().to_string(), e.path()))
        .filter(|(_, p)| {
            p.extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| ["json", "safetensors", "bin"].contains(&x))
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
        .iter()
        .map(|(name, path)| {
            // Resource values describe a link itself, not what it points to.
            let meta = std::fs::symlink_metadata(path).ok();
            let size = meta
                .as_ref()
                .filter(|m| !m.is_dir())
                .map_or(-1, |m| m.len() as i64);
            let modified = meta.as_ref().map_or(-1.0, |m| {
                use std::os::unix::fs::MetadataExt;
                // Foundation's `Date` from a timespec: seconds since 2001, then back to 1970.
                (m.mtime() as f64 - 978_307_200.0 + 1.0e-9 * m.mtime_nsec() as f64) + 978_307_200.0
            });
            format!("{name}:{size}:{}", swift_double(modified))
        })
        .collect::<Vec<_>>()
        .join("|")
}

/// `MTPConfigurationKey(modelPath:headPath:runtime:packedDraft:)`.
pub fn configuration_key(
    model_path: &str,
    head_path: &str,
    runtime: &str,
    packed_draft: bool,
) -> Key {
    let head = resolve(head_path);
    let dir = if packed_draft {
        Path::new(&head).join("draft")
    } else {
        PathBuf::from(&head)
    };
    Key {
        model_path: resolve(model_path),
        head_revision: head_revision(&dir),
        head_path: head,
        runtime: runtime.to_string(),
    }
}

// MARK: state

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Popover {
    Mtp,
    DSpark,
    DFlash,
}

/// `MTPAutoTuneLedger.Decision` / `.Outcome`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Skip,
    Reuse,
    Tune,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Succeeded,
    Failed,
    Interrupted,
}

/// Automatic Tune bookkeeping for one app run: results persist through the selections;
/// failures and interruptions stay in memory, so a later run, engine or head gets a fresh try.
#[derive(Clone, Debug, Default)]
pub struct Ledger {
    failed: HashSet<Key>,
    interruptions: HashMap<Key, u32>,
}

impl Ledger {
    /// Chat, model switches and unloads may preempt a run; stop retrying after this many.
    pub const INTERRUPTION_LIMIT: u32 = 3;

    /// A stored Tune for exactly this key: measured rows that still elect a winner. A later
    /// manual depth choice keeps the record tuned and is respected.
    pub fn is_tuned(saved: Option<&Selection>, key: &Key) -> bool {
        let Some(saved) = saved else { return false };
        &saved.key == key
            && saved.tuned_at.is_some()
            && (0..=3).contains(&saved.depth)
            && winner(&saved.rows).is_some()
    }

    pub fn decide(&self, key: Option<&Key>, saved: Option<&Selection>, eligible: bool) -> Decision {
        let Some(key) = key else {
            return Decision::Skip;
        };
        if Self::is_tuned(saved, key) {
            return Decision::Reuse;
        }
        if !eligible
            || self.failed.contains(key)
            || self.interruptions.get(key).copied().unwrap_or(0) >= Self::INTERRUPTION_LIMIT
        {
            return Decision::Skip;
        }
        Decision::Tune
    }

    pub fn record(&mut self, outcome: Outcome, key: &Key) {
        match outcome {
            Outcome::Succeeded => {
                self.failed.remove(key);
                self.interruptions.remove(key);
            }
            Outcome::Failed => {
                self.failed.insert(key.clone());
            }
            Outcome::Interrupted => {
                let n = self.interruptions.entry(key.clone()).or_insert(0);
                *n = (*n + 1).min(Self::INTERRUPTION_LIMIT);
            }
        }
    }
}

/// The running Tune (`isTuningMTP` and its companions).
#[derive(Clone, Debug, PartialEq)]
pub struct Tune {
    pub request_id: String,
    pub dflash: bool,
    pub key: Key,
    /// Started by the app; chat preempts it.
    pub automatic: bool,
    pub interrupting: bool,
    pub cancel_requested: bool,
    /// After asking the engine to stop: when to give up and replace it, for this load.
    cancel_deadline: Option<(f64, u64)>,
    pub progress: f64,
    pub status: String,
}

pub const AUTO_TUNE_PREFERENCE: &str = "studio.mtpAutoTune";
pub const AUTO_TUNE_DELAY: f64 = 3.0;
/// After a reply: retry an interrupted automatic Tune only once chat has been idle this long.
pub const AUTO_TUNE_IDLE_DELAY: f64 = 20.0;
pub const TUNE_CANCEL_GRACE: f64 = 3.0;

/// Seconds since 2001 (`Date()` as the selections store it).
fn reference_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
        - 978_307_200.0
}

/// Where an MTP or DFlash2 preparation stands (`mtpDownloadTask`, `dflashDownloadTask`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Inspect,
    Download,
    Configure,
}

/// A wait for `set_mtp` / `set_dflash`: enabling fails the preparation, disabling gives up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    On,
    Off,
}

/// How long the engine has to acknowledge a configuration, as in the app.
pub const CONFIGURE_TIMEOUT: f64 = 30.0;

#[derive(Default)]
pub struct Accel {
    pub caps: Caps,
    /// Applied to the next requests (`mtpEnabled`); the switch shows `mtp_remembered`.
    pub mtp_enabled: bool,
    pub mtp_remembered: bool,
    pub mtp_head_path: String,
    pub mtp_depth: i64,
    pub mtp_rows: Vec<Row>,
    pub mtp_tuned_at: Option<f64>,
    pub mtp_error: Option<String>,
    pub mtp_active: Option<bool>,
    pub mtp_downloading: bool,
    pub mtp_progress: (f64, f64),
    pub mtp_pending: bool,
    pub mtp_op: String,
    pub mtp_stage: Option<Stage>,
    mtp_model: String,
    mtp_deadline: Option<(f64, Wait)>,
    mtp_command: Option<CommandHandle>,
    mtp_legacy_claimed: bool,

    pub dflash_enabled: bool,
    pub dflash_draft_path: String,
    /// 1 Auto, 2 or 3 (7 tokens).
    pub dflash_mode: i64,
    pub dflash_rows: Vec<Row>,
    pub dflash_tuned_at: Option<f64>,
    pub dflash_error: Option<String>,
    pub dflash_active: Option<bool>,
    pub dflash_downloading: bool,
    pub dflash_progress: (f64, f64),
    pub dflash_pending: bool,
    pub dflash_op: String,
    pub dflash_stage: Option<Stage>,
    dflash_model: String,
    dflash_flash: bool,
    dflash_compatible: bool,
    dflash_path: String,
    dflash_deadline: Option<(f64, Wait)>,
    dflash_command: Option<CommandHandle>,

    pub dspark_enabled: bool,
    pub dspark_downloading: bool,
    pub dspark_progress: (f64, f64),
    pub dspark_error: Option<String>,
    pub dspark_op: String,
    dspark_model: String,
    dspark_command: Option<CommandHandle>,

    /// The model selected at launch, which inherits the single legacy head and draft paths.
    pub legacy_model: Option<String>,
    pub open: Option<Popover>,
    /// Open « options avancées » disclosures.
    pub advanced_mtp: bool,
    pub advanced_dflash: bool,
    /// The head and draft commands started, latest last (tests read it).
    pub commands: Vec<Vec<String>>,
    /// Demo scenes: commands are recorded, never started (no real download from a snapshot).
    /// Also the app's `isPreview`: no automatic Tune.
    pub dry_run: bool,

    pub tune: Option<Tune>,
    pub ledger: Ledger,
    /// `modelLoadID`: a new value for every load and unload.
    pub load_id: u64,
    /// The pending automatic Tune: when, for which load.
    pub auto_at: Option<(f64, u64)>,
    /// A message sent during an automatic Tune: (conversation, draft), sent once it stopped.
    pub pending_send: Option<(Option<String>, String)>,
    /// That message, due now (the window's next poll sends it).
    pub resend: Option<(Option<String>, String)>,
    /// (inspector open, tuning) last seen: the inspector scrolls to the Tune when either changes.
    pub scroll_watch: Option<(bool, bool)>,
}

impl Accel {
    pub fn new() -> Accel {
        Accel {
            mtp_depth: 1,
            dflash_mode: 1,
            ..Accel::default()
        }
    }
}

const K_MTP_BY_MODEL: &str = "studio.mtpEnabledByModel";
const K_MTP_LEGACY: &str = "studio.mtpEnabled";
const K_MTP_HEAD: &str = "studio.mtpHeadPath";
const K_DFLASH: &str = "studio.dflash2Enabled";
const K_DFLASH_DRAFT: &str = "studio.dflashDraftPath";
const K_DSPARK: &str = "studio.inklingDFlash2Enabled";

/// `dsparkSwitch`: the user's choice, else on once a DFlash2 drafter is installed.
pub fn dspark_switch(preference: Option<bool>, engine_default: Option<bool>) -> bool {
    preference.unwrap_or(engine_default == Some(true))
}

/// `dsparkDrafterWanted`: Inkling 2 Mini without its drafter, unless turned off.
pub fn dspark_drafter_wanted(
    model_type: &str,
    supported: Option<bool>,
    engine_default: Option<bool>,
    preference: Option<bool>,
) -> bool {
    model_type == "inkling2_loop"
        && supported == Some(true)
        && engine_default == Some(false)
        && preference != Some(false)
}

/// `DFlashInstallEvent` of type `installed` with a path.
fn installed_path(data: &[u8]) -> Option<String> {
    let v: Value = serde_json::from_slice(data).ok()?;
    if v.get("type").and_then(Value::as_str) != Some("installed") {
        return None;
    }
    v.get("path")
        .and_then(Value::as_str)
        .filter(|p| !p.is_empty())
        .map(str::to_string)
}

fn invalid_response() -> String {
    l(
        "La commande mlxl3 a renvoyé une réponse illisible.",
        "The mlxl3 command returned an unreadable response.",
    )
    .into()
}

impl State {
    fn engine_ready(&self) -> bool {
        matches!(self.engine, EngineState::Ready { .. })
    }
    fn model_type(&self) -> String {
        self.selected_model()
            .map(|m| m.model_type.clone())
            .unwrap_or_default()
    }
    fn model_path(&self) -> Option<String> {
        self.selected_model().map(|m| m.path.clone())
    }

    // Capabilities, as the app derives them.

    pub fn mtp_available(&self) -> bool {
        crate::model_controls::mtp_available(&self.model_type(), self.accel.caps.mtp_supported)
    }

    pub fn dflash_available(&self) -> bool {
        if let Some(v) = self.accel.caps.dflash_supported {
            return v;
        }
        let Some(m) = self.selected_model() else {
            return false;
        };
        m.model_type == "qwen3_5_moe"
            && format!("{}{}", m.name, m.path)
                .to_lowercase()
                .contains("qwen3.6-35b-a3b")
    }

    pub fn dspark_visible(&self) -> bool {
        self.accel.caps.dspark_supported == Some(true)
    }
    /// Tune is not ported: no depth Tune ever runs here.
    pub fn mtp_visible(&self) -> bool {
        !(self.dspark_visible() && !self.mtp_available() && !self.tuning_mtp())
    }

    /// `mtpBuiltIn` for both the chat bridge and the Agent model server.
    pub fn mtp_builtin(&self) -> bool {
        crate::model_controls::builtin_mtp(
            &self.model_type(),
            self.accel.caps.mtp_builtin,
            self.pi_agent_active(),
            self.accel.caps.mtp_supported,
        )
    }

    pub fn mtp_effective_head(&self) -> String {
        if self.mtp_builtin() {
            self.model_path().unwrap_or_default()
        } else {
            self.accel.mtp_head_path.clone()
        }
    }

    pub fn mtp_uses_checkpoint(&self) -> bool {
        self.mtp_builtin() && self.accel.caps.mtp_configure_supported
    }
    pub fn mtp_applicable(&self) -> bool {
        self.accel.mtp_enabled && self.mtp_available()
    }
    pub fn dflash_applicable(&self) -> bool {
        self.accel.dflash_enabled && self.dflash_available()
    }
    pub fn flash_next(&self) -> bool {
        self.model_type() == "qwen4_exp"
    }

    /// `dflashDraftIsQwen38Dense`.
    pub fn dflash_draft_is_qwen38_dense(&self) -> bool {
        let Some(m) = self.selected_model().filter(|m| m.model_type == "qwen3_5") else {
            return false;
        };
        let name = format!("{} {}", m.name, m.path).to_lowercase();
        name.contains("qwen3.8-27b") || name.contains("qwen3.8_27b") || name.contains("qwen38-27b")
    }

    /// `samplingLocked`: an engine that cannot sample with the draft decodes greedily.
    pub fn sampling_locked(&self) -> bool {
        (self.dflash_applicable() && self.accel.caps.dflash_sampling_supported != Some(true))
            || (self.mtp_applicable() && self.accel.caps.mtp_sampling_supported != Some(true))
    }

    /// `dsparkEnabled && dsparkDefault == true`: only the DFlash2 drafter, never DSpark's own.
    pub fn dspark_requested(&self) -> bool {
        self.accel.dspark_enabled && self.accel.caps.dspark_default == Some(true)
    }

    fn dspark_preference(&self) -> Option<bool> {
        self.defaults.as_ref().and_then(|d| d.bool(K_DSPARK))
    }

    /// DSpark acceptance of the latest answer in the open conversation that used it.
    pub fn latest_dspark_acceptance(&self) -> Option<(i64, i64, f64)> {
        self.conversation()?
            .messages
            .iter()
            .rev()
            .filter(|m| m.role == "assistant")
            .find_map(|m| {
                let st = m.stats.as_ref()?;
                let g = |k: &str| st.get(k).and_then(Value::as_i64);
                let (accepted, proposed, blocks) = (
                    g("dspark_accepted_tokens")?,
                    g("dspark_proposed_tokens")?,
                    g("dspark_blocks")?,
                );
                (proposed > 0 && blocks > 0 && accepted <= proposed).then(|| {
                    (
                        accepted,
                        proposed,
                        (accepted + blocks) as f64 / blocks as f64,
                    )
                })
            })
    }

    /// The acceleration fields of a `generate` request, and greedy values when locked.
    pub fn apply_acceleration(&self, request: &mut Value) {
        request["dflash2"] = json!(self.dflash_applicable());
        request["dflash_draft_path"] = json!(self.accel.dflash_draft_path);
        request["dflash_mode"] = json!(self.accel.dflash_mode);
        request["mtp"] = json!(self.mtp_applicable());
        request["mtp_head_path"] = json!(self.mtp_effective_head());
        request["mtp_depth"] = json!(self.accel.mtp_depth);
        request["dspark"] = json!(self.dspark_requested());
        if self.sampling_locked() {
            request["temperature"] = json!(0.0);
            request["top_k"] = json!(1);
            request["repetition_penalty"] = json!(1.0);
            request["top_p"] = json!(1.0);
            request["presence_penalty"] = json!(0.0);
        }
    }

    // Preferences.

    /// The app's launch: a remembered DFlash2 without a draft is turned off.
    pub fn accel_launch(&mut self) {
        self.accel.legacy_model = self.ws.model.clone();
        let Some(d) = self.defaults.as_ref() else {
            return;
        };
        let enabled = d.flag(K_DFLASH);
        self.accel.dspark_enabled = d.bool(K_DSPARK).unwrap_or(false);
        self.accel.dflash_draft_path = d.string(K_DFLASH_DRAFT).unwrap_or_default();
        self.accel.mtp_head_path = d.string(K_MTP_HEAD).unwrap_or_default();
        self.accel.dflash_enabled = enabled && !self.accel.dflash_draft_path.is_empty();
        if enabled && self.accel.dflash_draft_path.is_empty() {
            d.set_bool(K_DFLASH, false)
        }
    }

    pub(crate) fn remember_mtp(&mut self, enabled: bool) {
        self.accel.mtp_remembered = enabled;
        let path = self.model_path();
        if let Some(d) = self.defaults.as_ref() {
            d.set_bool(K_MTP_LEGACY, enabled); // legacy compatibility only
            if let Some(path) = path {
                d.set_bool_entry(K_MTP_BY_MODEL, &path, enabled)
            }
        }
    }

    /// `restoreMTPPreference`: the model's own choice, else the old global switch once.
    fn restore_mtp_preference(&mut self) {
        let Some(path) = self.model_path() else {
            self.accel.mtp_enabled = false;
            self.accel.mtp_remembered = false;
            return;
        };
        let name = self.ws.model.clone();
        let (saved, legacy) = match self.defaults.as_ref() {
            Some(d) => (
                d.bool_entry(K_MTP_BY_MODEL, &path),
                !d.has(K_MTP_BY_MODEL)
                    && !self.accel.mtp_legacy_claimed
                    && (self.accel.legacy_model.is_none() || self.accel.legacy_model == name)
                    && d.flag(K_MTP_LEGACY),
            ),
            None => (None, false),
        };
        self.accel.mtp_legacy_claimed = true;
        self.accel.mtp_remembered = saved.unwrap_or(legacy);
        self.accel.mtp_enabled = self.accel.mtp_remembered;
        if let Some(d) = self.defaults.as_ref() {
            d.set_bool_entry(K_MTP_BY_MODEL, &path, self.accel.mtp_remembered)
        }
    }

    fn mtp_key(&self) -> Option<Key> {
        let (model, runtime, head) = (
            self.model_path()?,
            self.accel.caps.mtp_tuning_key.clone()?,
            self.mtp_effective_head(),
        );
        if head.is_empty() {
            return None;
        }
        Some(configuration_key(&model, &head, &runtime, false))
    }

    fn dflash_key(&self) -> Option<Key> {
        let (model, runtime) = (
            self.model_path()?,
            self.accel.caps.dflash_tuning_key.clone()?,
        );
        if self.accel.dflash_draft_path.is_empty() {
            return None;
        }
        Some(configuration_key(
            &model,
            &self.accel.dflash_draft_path,
            &runtime,
            true,
        ))
    }

    fn save_mtp_selection(&self) {
        let (Some(d), Some(key)) = (self.defaults.as_ref(), self.mtp_key()) else {
            return;
        };
        let depth = if self.accel.mtp_enabled {
            self.accel.mtp_depth
        } else {
            0
        };
        save_selection(
            d,
            Selection {
                key,
                depth,
                rows: self.accel.mtp_rows.clone(),
                tuned_at: self.accel.mtp_tuned_at,
            },
            MTP_SELECTIONS,
        );
    }

    fn restore_mtp_selection(&mut self) {
        self.accel.mtp_depth = 1;
        self.accel.mtp_rows.clear();
        self.accel.mtp_tuned_at = None;
        let Some(saved) = self
            .defaults
            .as_ref()
            .zip(self.mtp_key())
            .and_then(|(d, k)| load_selection(d, &k, MTP_SELECTIONS))
        else {
            return;
        };
        if saved.depth > self.accel.caps.mtp_max_depth {
            return;
        }
        self.accel.mtp_depth = saved.depth.max(1);
        // Integrated heads keep their per-model choice; external heads use the switch.
        if self.mtp_builtin() {
            self.accel.mtp_enabled = saved.depth > 0
        }
        self.accel.mtp_rows = saved.rows;
        self.accel.mtp_tuned_at = saved.tuned_at;
    }

    fn save_dflash_selection(&self) {
        let (Some(d), Some(key)) = (self.defaults.as_ref(), self.dflash_key()) else {
            return;
        };
        save_selection(
            d,
            Selection {
                key,
                depth: self.accel.dflash_mode,
                rows: self.accel.dflash_rows.clone(),
                tuned_at: self.accel.dflash_tuned_at,
            },
            DFLASH_SELECTIONS,
        );
    }

    fn restore_dflash_selection(&mut self) {
        self.accel.dflash_mode = 1;
        self.accel.dflash_rows.clear();
        self.accel.dflash_tuned_at = None;
        let Some(saved) = self
            .defaults
            .as_ref()
            .zip(self.dflash_key())
            .and_then(|(d, k)| load_selection(d, &k, DFLASH_SELECTIONS))
        else {
            return;
        };
        self.accel.dflash_mode = saved.depth.max(1);
        self.accel.dflash_rows = saved.rows;
        self.accel.dflash_tuned_at = saved.tuned_at;
    }

    pub fn set_mtp_depth(&mut self, depth: i64) {
        if self.generating() || !(1..=self.accel.caps.mtp_max_depth).contains(&depth) {
            return;
        }
        self.accel.mtp_depth = depth;
        self.save_mtp_selection();
    }

    pub fn set_dflash_mode(&mut self, mode: i64) {
        if self.generating() || !(1..=3).contains(&mode) {
            return;
        }
        self.accel.dflash_mode = mode;
        self.save_dflash_selection();
    }

    // Model lifecycle.

    /// `loadSelectedModel`: the chosen model's switches, head and draft.
    pub fn accel_model_load(&mut self) {
        // The bridge restarts: an automatic Tune is interrupted, not failed.
        self.interrupt_auto_tune();
        self.accel.load_id += 1;
        self.accel.auto_at = None;
        self.cancel_dflash_preparation();
        let path = self.model_path();
        let legacy = self.ws.model.is_some() && self.ws.model == self.accel.legacy_model;
        let (enabled, draft, head) = match self.defaults.as_ref() {
            Some(d) => (
                d.flag(K_DFLASH),
                path.as_ref()
                    .and_then(|p| d.string(&format!("studio.dflashDraft.{p}")))
                    .unwrap_or_else(|| {
                        if legacy {
                            d.string(K_DFLASH_DRAFT).unwrap_or_default()
                        } else {
                            String::new()
                        }
                    }),
                path.as_ref()
                    .and_then(|p| d.string(&format!("studio.mtpHead.{p}")))
                    .unwrap_or_else(|| {
                        if legacy {
                            d.string(K_MTP_HEAD).unwrap_or_default()
                        } else {
                            String::new()
                        }
                    }),
            ),
            None => (
                self.accel.dflash_enabled,
                if legacy {
                    self.accel.dflash_draft_path.clone()
                } else {
                    String::new()
                },
                if legacy {
                    self.accel.mtp_head_path.clone()
                } else {
                    String::new()
                },
            ),
        };
        self.accel.dflash_enabled = enabled;
        self.accel.dflash_draft_path = draft;
        self.accel.dflash_rows.clear();
        self.accel.dflash_mode = 1;
        self.clear_capabilities();
        self.cancel_mtp_preparation();
        self.restore_mtp_preference();
        self.accel.mtp_head_path = head;
        self.accel.mtp_error = None;
    }

    /// `clearSpeculativeCapabilities`.
    fn clear_capabilities(&mut self) {
        self.accel.caps = Caps::default();
        self.accel.dflash_active = None;
        self.accel.mtp_active = None;
        self.cancel_dspark_drafter();
    }

    /// `ejectModel`.
    pub fn accel_eject(&mut self) {
        self.accel.load_id += 1;
        // Unloading interrupts an automatic Tune without counting as a failure.
        self.accel.pending_send = None;
        self.accel.auto_at = None;
        self.finish_tuning(None, None);
        self.clear_capabilities();
        self.accel.mtp_rows.clear();
        self.accel.mtp_tuned_at = None;
        self.accel.mtp_depth = 1;
        self.cancel_mtp_preparation();
        self.accel.open = None;
    }

    /// The `ready` event: the engine's capabilities, the saved depths, then what was on.
    pub fn accel_ready(&mut self, caps: Caps) {
        self.accel.caps = caps;
        // The Agent server already applied the launch arguments and reported its actual state.
        if self.pi_agent_active() {
            self.accel.mtp_depth = 1;
            return;
        }
        self.accel.dspark_enabled =
            dspark_switch(self.dspark_preference(), self.accel.caps.dspark_default);
        if self.mtp_builtin() {
            self.accel.mtp_enabled = false
        }
        self.restore_mtp_selection();
        self.restore_dflash_selection();
        if self.accel.dflash_enabled && self.dflash_available() {
            self.set_dflash_enabled(true, false)
        } else if self.accel.mtp_remembered && self.mtp_available() {
            self.set_mtp_enabled(true)
        } else if !self.mtp_available() {
            self.accel.mtp_enabled = false
        }
        self.schedule_auto_tune(None);
        self.prepare_dspark_drafter();
    }

    fn run(&mut self, op: String, args: Vec<String>, lines: bool) -> Option<CommandHandle> {
        self.accel.commands.push(args.clone());
        if self.accel.commands.len() > 16 {
            self.accel.commands.remove(0);
        }
        if self.accel.dry_run {
            return None;
        }
        self.inbox
            .as_ref()
            .map(|inbox| engine::run_command(op, args, lines, inbox))
    }

    fn send_configure(
        &mut self,
        kind: &str,
        request_id: &str,
        enabled: bool,
        path: &str,
    ) -> Result<(), String> {
        let request = if kind == "mtp" {
            json!({"type": "set_mtp", "request_id": request_id, "enabled": enabled, "mtp_head_path": path})
        } else {
            json!({"type": "set_dflash", "request_id": request_id, "enabled": enabled, "dflash_draft_path": path})
        };
        match self.bridge.as_mut() {
            Some(b) => b.send(&request),
            None => Err(l(
                "Le moteur Trellis n’est pas prêt.",
                "The Trellis engine is not ready.",
            )
            .into()),
        }
    }

    // MTP.

    fn cancel_mtp_preparation(&mut self) {
        self.accel.mtp_op = store::uuid();
        if let Some(c) = self.accel.mtp_command.take() {
            c.cancel()
        }
        self.accel.mtp_stage = None;
        self.accel.mtp_deadline = None;
        self.accel.mtp_downloading = false;
        self.accel.mtp_pending = false;
    }

    /// `configureMTP`: OFF gives up after 30 s on its own; ON is bounded by the preparation.
    fn configure_mtp(&mut self, enabled: bool, head: &str) -> Result<(), String> {
        self.accel.mtp_pending = true;
        let op = self.accel.mtp_op.clone();
        if let Err(e) = self.send_configure("mtp", &op, enabled, head) {
            self.accel.mtp_pending = false;
            return Err(e);
        }
        self.accel.mtp_deadline = Some((
            self.clock + CONFIGURE_TIMEOUT,
            if enabled { Wait::On } else { Wait::Off },
        ));
        Ok(())
    }

    fn activate_mtp(&mut self) {
        self.accel.dflash_enabled = false;
        self.accel.mtp_enabled = true;
        self.remember_mtp(true);
        self.save_mtp_selection();
    }

    /// `setMTPEnabled`.
    pub fn set_mtp_enabled(&mut self, enabled: bool) {
        if self.generating() {
            return;
        }
        if !enabled {
            return self.request_mtp_off();
        }
        if !self.mtp_available() || !self.engine_ready() || self.accel.mtp_downloading {
            return;
        }
        let Some(model) = self.model_path() else {
            return;
        };
        self.cancel_dflash_preparation();
        self.accel.dflash_enabled = false;
        if let Some(d) = self.defaults.as_ref() {
            d.set_bool(K_DFLASH, false)
        }
        self.cancel_mtp_preparation();
        self.remember_mtp(true);
        if self.mtp_builtin() {
            self.accel.mtp_error = None;
            // Flash Next drafts one token; Qwen4 35B keeps the depth chosen for it (1 to 3).
            self.accel.mtp_depth = self
                .accel
                .mtp_depth
                .max(1)
                .min(self.accel.caps.mtp_max_depth);
            self.accel.mtp_head_path = model.clone();
            if let Some(d) = self.defaults.as_ref() {
                d.set_string(K_MTP_HEAD, &model);
                d.set_string(&format!("studio.mtpHead.{model}"), &model)
            }
            self.activate_mtp();
            if self.pi_agent_active() {
                self.load_model();
                return;
            }
            if !self.accel.caps.mtp_configure_supported {
                return;
            }
        }
        self.accel.mtp_error = None;
        self.accel.mtp_progress = (0.0, 0.0);
        self.accel.mtp_downloading = true;
        self.accel.mtp_model = model.clone();
        if self.mtp_builtin() {
            return self.mtp_head_ready(model);
        }
        let head = self.accel.mtp_head_path.clone();
        if !head.is_empty() {
            let mut args = vec!["mtp-head".to_string(), "--inspect".into(), head];
            args.extend(self.mtp_target());
            self.accel.mtp_stage = Some(Stage::Inspect);
            self.accel.mtp_command = self.run(self.accel.mtp_op.clone(), args, false);
        } else {
            self.mtp_download();
        }
    }

    fn mtp_target(&self) -> Vec<String> {
        if self.accel.caps.mtp_configure_supported {
            vec!["--target".into(), self.accel.mtp_model.clone()]
        } else {
            Vec::new()
        }
    }

    fn mtp_download(&mut self) {
        if self.accel.caps.mtp_auto_download_supported != Some(true) {
            return self.mtp_fail(
                l(
                    "Choisis la tête MTP de ce modèle.",
                    "Choose this model’s MTP head.",
                )
                .into(),
            );
        }
        let mut args = vec!["mtp-head".to_string()];
        args.extend(self.mtp_target());
        self.accel.mtp_stage = Some(Stage::Download);
        self.accel.mtp_command = self.run(self.accel.mtp_op.clone(), args, true);
    }

    fn mtp_command_done(&mut self, stage: Stage, result: Result<Vec<u8>, String>) {
        self.accel.mtp_command = None;
        if self.model_path().as_deref() != Some(self.accel.mtp_model.as_str())
            || !self.mtp_available()
        {
            // The preparation no longer applies: it ends without a message.
            self.accel.mtp_stage = None;
            self.accel.mtp_downloading = false;
            return;
        }
        match (stage, result) {
            (_, Ok(data)) => match installed_path(&data) {
                Some(path) => {
                    self.accel.mtp_head_path = path.clone();
                    let model = self.accel.mtp_model.clone();
                    if let Some(d) = self.defaults.as_ref() {
                        d.set_string(K_MTP_HEAD, &path);
                        d.set_string(&format!("studio.mtpHead.{model}"), &path)
                    }
                    self.mtp_head_ready(path)
                }
                None => self.mtp_fail(invalid_response()),
            },
            (Stage::Inspect, Err(_))
                if self.accel.caps.mtp_auto_download_supported == Some(true) =>
            {
                self.mtp_download()
            }
            (_, Err(e)) => self.mtp_fail(e),
        }
    }

    fn mtp_head_ready(&mut self, path: String) {
        self.activate_mtp();
        if self.pi_agent_active() {
            self.load_model();
            return;
        }
        if self.accel.caps.mtp_configure_supported {
            match self.configure_mtp(true, &path) {
                Ok(()) => self.accel.mtp_stage = Some(Stage::Configure),
                Err(e) => self.mtp_fail(e),
            }
        } else {
            self.accel.mtp_stage = None;
            self.accel.mtp_downloading = false;
            self.schedule_auto_tune(None);
        }
    }

    fn mtp_fail(&mut self, message: String) {
        self.accel.mtp_enabled = false;
        self.accel.mtp_active = Some(false);
        self.accel.mtp_error = Some(message);
        self.cancel_mtp_preparation();
        if self.accel.caps.mtp_configure_supported && self.bridge.is_some() {
            let _ = self.configure_mtp(false, "");
        }
    }

    fn request_mtp_off(&mut self) {
        self.cancel_mtp_preparation();
        self.accel.mtp_enabled = false;
        self.remember_mtp(false);
        self.save_mtp_selection();
        if self.pi_agent_active() {
            self.load_model();
            return;
        }
        if self.accel.caps.mtp_configure_supported
            && self.bridge.is_some()
            && let Err(e) = self.configure_mtp(false, "")
        {
            self.accel.mtp_error = Some(e)
        }
    }

    /// `chooseMTPHead`.
    pub fn choose_mtp_head(&mut self, path: String) {
        if self.generating() || self.accel.mtp_downloading || self.mtp_builtin() {
            return;
        }
        self.accel.mtp_enabled = false;
        if let Some(d) = self.defaults.as_ref() {
            d.set_string(K_MTP_HEAD, &path)
        }
        self.accel.mtp_head_path = path;
        self.accel.mtp_depth = 1;
        self.accel.mtp_rows.clear();
        self.accel.mtp_tuned_at = None;
        self.set_mtp_enabled(true);
    }

    // DFlash2.

    fn cancel_dflash_preparation(&mut self) {
        self.accel.dflash_op = store::uuid();
        if let Some(c) = self.accel.dflash_command.take() {
            c.cancel()
        }
        self.accel.dflash_stage = None;
        self.accel.dflash_deadline = None;
        self.accel.dflash_downloading = false;
        self.accel.dflash_pending = false;
    }

    /// `setDFlash2Enabled(_:downloadCompatible:)`.
    pub fn set_dflash_enabled(&mut self, enabled: bool, download_compatible: bool) {
        if self.generating() {
            return;
        }
        if !enabled {
            self.cancel_dflash_preparation();
            self.accel.dflash_enabled = false;
            if let Some(d) = self.defaults.as_ref() {
                d.set_bool(K_DFLASH, false)
            }
            self.save_dflash_selection();
            if self.accel.caps.dflash_configure_supported && self.bridge.is_some() {
                self.accel.dflash_pending = true;
                let op = self.accel.dflash_op.clone();
                match self.send_configure("dflash", &op, false, "") {
                    Ok(()) => {
                        self.accel.dflash_deadline =
                            Some((self.clock + CONFIGURE_TIMEOUT, Wait::Off))
                    }
                    Err(e) => {
                        self.accel.dflash_error = Some(e);
                        self.accel.dflash_active = None;
                        self.cancel_dflash_preparation()
                    }
                }
            }
            return;
        }
        if !self.dflash_available() || !self.engine_ready() || self.accel.dflash_downloading {
            return;
        }
        let Some(model) = self.model_path() else {
            return;
        };
        self.cancel_dflash_preparation();
        self.accel.dflash_error = None;
        self.accel.dflash_progress = (0.0, 0.0);
        let flash = self.flash_next();
        let configure = self.accel.caps.dflash_configure_supported;
        if flash
            && (!configure
                || (!download_compatible && self.accel.dflash_draft_path.trim().is_empty()))
        {
            self.accel.dflash_enabled = false;
            if let Some(d) = self.defaults.as_ref() {
                d.set_bool(K_DFLASH, false)
            }
            self.accel.dflash_error = Some(if !configure {
                l("Mets le moteur à jour pour charger un draft Flash Next.", "Update the engine to load a Flash Next draft.")
            } else {
                l("Télécharge le draft compatible avec le bouton ci-dessous, ou choisis son dossier local.", "Download the compatible draft with the button below, or choose its local folder.")
            }.into());
            return;
        }
        self.accel.dflash_downloading = true;
        self.accel.dflash_model = model.clone();
        self.accel.dflash_flash = flash;
        self.accel.dflash_compatible = download_compatible;
        if flash && !download_compatible {
            // Raw Flash drafts are validated by the resident loader and its acknowledgement.
            let path = self.accel.dflash_draft_path.clone();
            return self.dflash_draft_ready(path);
        }
        let draft = self.accel.dflash_draft_path.clone();
        if !download_compatible && !draft.is_empty() {
            self.accel.dflash_stage = Some(Stage::Inspect);
            let args = vec![
                "dflash-draft".to_string(),
                "--target".into(),
                model,
                "--inspect".into(),
                draft,
            ];
            self.accel.dflash_command = self.run(self.accel.dflash_op.clone(), args, false);
        } else {
            self.dflash_download();
        }
    }

    fn dflash_download(&mut self) {
        self.accel.dflash_stage = Some(Stage::Download);
        let args = vec![
            "dflash-draft".to_string(),
            "--target".into(),
            self.accel.dflash_model.clone(),
        ];
        self.accel.dflash_command = self.run(self.accel.dflash_op.clone(), args, true);
    }

    fn dflash_command_done(&mut self, stage: Stage, result: Result<Vec<u8>, String>) {
        self.accel.dflash_command = None;
        if self.model_path().as_deref() != Some(self.accel.dflash_model.as_str()) {
            self.accel.dflash_stage = None;
            self.accel.dflash_downloading = false;
            self.accel.dflash_pending = false;
            return;
        }
        match (stage, result) {
            (_, Ok(data)) => match installed_path(&data) {
                Some(path) => self.dflash_draft_ready(path),
                None => self.dflash_fail(invalid_response()),
            },
            // `try?`: a draft that does not inspect is downloaded instead.
            (Stage::Inspect, Err(_)) => self.dflash_download(),
            (_, Err(e)) => self.dflash_fail(e),
        }
    }

    fn commit_dflash_draft(&mut self, path: &str, model: &str) {
        self.accel.dflash_draft_path = path.to_string();
        if let Some(d) = self.defaults.as_ref() {
            d.set_string(K_DFLASH_DRAFT, path);
            d.set_string(&format!("studio.dflashDraft.{model}"), path)
        }
        self.restore_dflash_selection();
    }

    fn dflash_draft_ready(&mut self, path: String) {
        let model = self.accel.dflash_model.clone();
        if !self.accel.dflash_compatible {
            self.commit_dflash_draft(&path, &model)
        }
        self.cancel_mtp_preparation();
        self.accel.mtp_enabled = false;
        self.remember_mtp(false);
        if self.accel.caps.dflash_configure_supported {
            self.accel.dflash_pending = true;
            let op = self.accel.dflash_op.clone();
            match self.send_configure("dflash", &op, true, &path) {
                Ok(()) => {
                    self.accel.dflash_stage = Some(Stage::Configure);
                    self.accel.dflash_path = path;
                    self.accel.dflash_deadline = Some((self.clock + CONFIGURE_TIMEOUT, Wait::On));
                }
                Err(e) => self.dflash_fail(e),
            }
        } else {
            self.dflash_finish(path)
        }
    }

    fn dflash_finish(&mut self, path: String) {
        let model = self.accel.dflash_model.clone();
        if self.accel.dflash_compatible {
            self.commit_dflash_draft(&path, &model)
        }
        // `enableDFlashGreedy`.
        self.accel.mtp_enabled = false;
        self.remember_mtp(false);
        self.accel.dflash_enabled = true;
        if let Some(d) = self.defaults.as_ref() {
            d.set_bool(K_DFLASH, true)
        }
        self.save_dflash_selection();
        self.dflash_settled();
    }

    fn dflash_fail(&mut self, message: String) {
        let prefix = if !self.accel.dflash_compatible {
            ""
        } else if self.accel.dflash_flash {
            l(
                "Impossible de préparer le draft Flash Next : ",
                "Unable to prepare the Flash Next draft: ",
            )
        } else {
            l(
                "Impossible de préparer le draft DFlash2 : ",
                "Unable to prepare the DFlash2 draft: ",
            )
        };
        self.accel.dflash_error = Some(format!("{prefix}{message}"));
        self.accel.dflash_enabled = false;
        self.dflash_settled();
    }

    fn dflash_settled(&mut self) {
        self.accel.dflash_downloading = false;
        self.accel.dflash_pending = false;
        self.accel.dflash_stage = None;
        self.accel.dflash_deadline = None;
        self.accel.dflash_command = None;
    }

    /// `downloadCompatibleDFlashDraft`.
    pub fn download_compatible_dflash_draft(&mut self) {
        if self.flash_next() || self.dflash_available() {
            self.set_dflash_enabled(true, true)
        }
    }

    /// `chooseDFlashDraft`.
    pub fn choose_dflash_draft(&mut self, path: String) {
        self.accel.dflash_draft_path = path.clone();
        let model = self.model_path();
        if let Some(d) = self.defaults.as_ref() {
            if let Some(m) = model {
                d.set_string(&format!("studio.dflashDraft.{m}"), &path)
            }
            d.set_string(K_DFLASH_DRAFT, &path);
        }
        self.set_dflash_enabled(true, false);
    }

    // DSpark.

    /// `setDSparkEnabled`: the choice is kept; on starts the drafter download when it is missing.
    pub fn set_dspark_enabled(&mut self, enabled: bool) {
        self.accel.dspark_enabled = enabled;
        if let Some(d) = self.defaults.as_ref() {
            d.set_bool(K_DSPARK, enabled)
        }
        if enabled {
            self.prepare_dspark_drafter()
        } else {
            self.cancel_dspark_drafter();
            self.accel.dspark_error = None
        }
    }

    fn prepare_dspark_drafter(&mut self) {
        let Some(model) = self.model_path() else {
            return;
        };
        if !self.engine_ready()
            || self.accel.dspark_downloading
            || !dspark_drafter_wanted(
                &self.model_type(),
                self.accel.caps.dspark_supported,
                self.accel.caps.dspark_default,
                self.dspark_preference(),
            )
        {
            return;
        }
        self.cancel_dspark_drafter();
        self.accel.dspark_error = None;
        self.accel.dspark_progress = (0.0, 0.0);
        self.accel.dspark_downloading = true;
        self.accel.dspark_model = model.clone();
        let args = vec!["dflash-draft".to_string(), "--target".into(), model];
        self.accel.dspark_command = self.run(self.accel.dspark_op.clone(), args, true);
    }

    fn cancel_dspark_drafter(&mut self) {
        self.accel.dspark_op = store::uuid();
        if let Some(c) = self.accel.dspark_command.take() {
            c.cancel()
        }
        self.accel.dspark_downloading = false;
    }

    pub fn retry_dspark_drafter(&mut self) {
        self.accel.dspark_error = None;
        self.prepare_dspark_drafter();
    }

    fn dspark_command_done(&mut self, result: Result<Vec<u8>, String>) {
        self.accel.dspark_command = None;
        if self.model_path().as_deref() != Some(self.accel.dspark_model.as_str()) {
            return;
        }
        match result.and_then(|data| installed_path(&data).ok_or_else(invalid_response)) {
            Ok(_) => {
                self.accel.dspark_downloading = false;
                self.accel.caps.dspark_default = Some(true);
                self.accel.dspark_enabled = dspark_switch(self.dspark_preference(), Some(true));
            }
            Err(e) => {
                self.accel.dspark_downloading = false;
                self.accel.dspark_error = Some(e)
            }
        }
    }

    // Tune (« Comparer les vitesses »).

    pub fn tuning(&self) -> bool {
        self.accel.tune.is_some()
    }
    /// `isTuningMTPDepth` / `isTuningDFlash`.
    pub fn tuning_mtp(&self) -> bool {
        self.accel.tune.as_ref().is_some_and(|t| !t.dflash)
    }
    pub fn tuning_dflash(&self) -> bool {
        self.accel.tune.as_ref().is_some_and(|t| t.dflash)
    }
    /// `mtpAutoTuneActive`.
    pub fn auto_tune_active(&self) -> bool {
        self.accel.tune.as_ref().is_some_and(|t| t.automatic)
    }
    /// `composerBusy`: the composer stays usable during an automatic Tune; sending preempts it.
    pub fn composer_busy(&self) -> bool {
        self.generating() && !self.auto_tune_active()
    }

    pub fn can_tune_mtp(&self) -> bool {
        let a = &self.accel;
        self.mtp_available()
            && a.caps.mtp_tune_supported
            && self.engine_ready()
            && !self.generating()
            && !a.mtp_downloading
            && !a.dflash_downloading
            && !a.dflash_pending
            && self.mtp_key().is_some()
    }

    pub fn can_tune_dflash(&self) -> bool {
        let a = &self.accel;
        self.dflash_available()
            && a.caps.dflash_tune_supported
            && self.engine_ready()
            && !self.generating()
            && !a.dflash_downloading
            && !a.dflash_pending
            && !a.mtp_downloading
            && !a.mtp_pending
            && self.dflash_key().is_some()
    }

    /// `tuneSampling`: the effective chat settings (greedy when locked).
    fn tune_request(&self, kind: &str, request_id: &str, path_key: &str, path: &str) -> Value {
        let locked = self.sampling_locked();
        let s = &self.sampling;
        let memory_saver =
            self.prefs.memory_saver && self.ready_info().is_some_and(|i| i.memory_saver_supported);
        json!({
            "type": kind, "request_id": request_id, path_key: path, "memory_saver": memory_saver,
            "temperature": if locked { 0.0 } else { s.temperature }, "top_k": if locked { 1 } else { s.top_k },
            "top_p": if locked { 1.0 } else { s.top_p }, "repetition_penalty": if locked { 1.0 } else { s.repetition_penalty },
            "presence_penalty": if locked { 0.0 } else { s.presence_penalty },
        })
    }

    fn send_tune(&mut self, request: &Value) -> Result<(), String> {
        match self.bridge.as_mut() {
            Some(b) => b.send(request),
            None => Err(l(
                "Le moteur Trellis n’est pas prêt.",
                "The Trellis engine is not ready.",
            )
            .into()),
        }
    }

    pub fn tune_mtp(&mut self) {
        self.start_mtp_tuning(false)
    }

    fn start_mtp_tuning(&mut self, automatic: bool) {
        if !self.can_tune_mtp() {
            return;
        }
        let Some(key) = self.mtp_key() else { return };
        self.accel.auto_at = None;
        let request_id = store::uuid();
        self.accel.tune = Some(Tune {
            request_id: request_id.clone(),
            dflash: false,
            key,
            automatic,
            interrupting: false,
            cancel_requested: false,
            cancel_deadline: None,
            progress: 0.0,
            status: if automatic {
                l("Réglage automatique…", "Automatic tuning…")
            } else {
                l("Préparation du test…", "Preparing test…")
            }
            .into(),
        });
        if !automatic {
            self.accel.mtp_error = None
        }
        // A manual Tune closes the MTP popover; the inspector shows its progress.
        if !automatic && self.accel.open == Some(Popover::Mtp) {
            self.accel.open = None
        }
        let request = self.tune_request(
            "tune_mtp",
            &request_id,
            "mtp_head_path",
            &self.accel.mtp_head_path.clone(),
        );
        if let Err(e) = self.send_tune(&request) {
            self.finish_tuning(Some(e), Some(Outcome::Failed))
        }
    }

    pub fn tune_dflash(&mut self) {
        if !self.can_tune_dflash() {
            return;
        }
        let Some(key) = self.dflash_key() else { return };
        let request_id = store::uuid();
        self.accel.tune = Some(Tune {
            request_id: request_id.clone(),
            dflash: true,
            key,
            automatic: false,
            interrupting: false,
            cancel_requested: false,
            cancel_deadline: None,
            progress: 0.0,
            status: l("Préparation du test…", "Preparing test…").into(),
        });
        self.accel.dflash_error = None;
        if self.accel.open == Some(Popover::DFlash) {
            self.accel.open = None
        }
        let request = self.tune_request(
            "tune_dflash",
            &request_id,
            "dflash_draft_path",
            &self.accel.dflash_draft_path.clone(),
        );
        if let Err(e) = self.send_tune(&request) {
            self.finish_tuning(Some(e), None)
        }
    }

    pub fn set_auto_calibration(&mut self, enabled: bool) {
        let Some(d) = &self.defaults else { return };
        d.set_bool(AUTO_TUNE_PREFERENCE, enabled);
        if enabled {
            self.schedule_auto_tune(None);
        } else {
            self.accel.auto_at = None;
            if self.auto_tune_active() {
                self.cancel_tuning()
            }
        }
    }

    pub fn auto_tune_enabled(&self) -> bool {
        self.defaults
            .as_ref()
            .and_then(|d| d.bool(AUTO_TUNE_PREFERENCE))
            .unwrap_or(true)
    }

    /// Every condition a manual Tune needs, plus an idle chat: it never queues behind a request.
    fn auto_tune_eligible(&self) -> bool {
        self.auto_tune_enabled()
            && !self.activity.pressure
            && !self.accel.dry_run
            && self.accel.mtp_enabled
            && self.mtp_available()
            && self.can_tune_mtp()
            && !self.accel.dflash_enabled
            && !self.accel.mtp_pending
            && self.active.is_none()
            && !self.pending_send
            && !self.serve.server.active()
            && !self.serve.transition()
    }

    pub fn auto_tune_decision(&self) -> Decision {
        let key = self.mtp_key();
        let saved = self
            .defaults
            .as_ref()
            .zip(key.as_ref())
            .and_then(|(d, k)| load_selection(d, k, MTP_SELECTIONS));
        self.accel
            .ledger
            .decide(key.as_ref(), saved.as_ref(), self.auto_tune_eligible())
    }

    /// Debounced: the latest trigger wins and the decision is made again when it fires.
    pub fn schedule_auto_tune(&mut self, delay: Option<f64>) {
        self.accel.auto_at = None;
        if !self.auto_tune_enabled() || self.accel.dry_run || self.auto_tune_active() {
            return;
        }
        self.accel.auto_at = Some((
            self.clock + delay.unwrap_or(AUTO_TUNE_DELAY),
            self.accel.load_id,
        ));
    }

    /// Sending during an automatic Tune: stop it, then send once the engine acknowledges.
    /// True when the message waits for that.
    pub fn preempt_auto_tune_for_send(&mut self) -> bool {
        if !self.auto_tune_active() {
            return false;
        }
        self.accel.pending_send = Some((self.selected.clone(), self.draft.text.clone()));
        let Some(t) = self.accel.tune.as_mut().filter(|t| !t.cancel_requested) else {
            return true;
        };
        t.interrupting = true;
        t.cancel_requested = true;
        t.status = l("Réglage automatique suspendu…", "Pausing automatic tuning…").into();
        if !self.bridge.as_ref().is_some_and(|b| b.cancel()) {
            self.finish_tuning(None, Some(Outcome::Interrupted));
            return true;
        }
        let deadline = (self.clock + TUNE_CANCEL_GRACE, self.accel.load_id);
        if let Some(t) = self.accel.tune.as_mut() {
            t.cancel_deadline = Some(deadline)
        }
        true
    }

    /// For paths that replace the bridge process: the Tune dies with it.
    fn interrupt_auto_tune(&mut self) {
        if !self.auto_tune_active() {
            return;
        }
        self.accel.pending_send = None;
        if let Some(b) = self.bridge.as_ref() {
            b.cancel();
        }
        self.finish_tuning(None, Some(Outcome::Interrupted));
    }

    /// The Stop button of a manual Tune (`cancelMTPTuning`).
    pub fn cancel_tuning(&mut self) {
        let Some(t) = self.accel.tune.as_mut().filter(|t| !t.cancel_requested) else {
            return;
        };
        t.cancel_requested = true;
        t.status = l("Arrêt du test…", "Stopping test…").into();
        if !self.bridge.as_ref().is_some_and(|b| b.cancel()) {
            self.finish_tuning(
                Some(
                    l(
                        "Test arrêté. Réglage conservé.",
                        "Test stopped. Setting preserved.",
                    )
                    .into(),
                ),
                None,
            );
            return;
        }
        let deadline = (self.clock + TUNE_CANCEL_GRACE, self.accel.load_id);
        if let Some(t) = self.accel.tune.as_mut() {
            t.cancel_deadline = Some(deadline)
        }
    }

    /// The engine did not stop within the grace period: replace it, as the app does.
    fn tune_cancel_timed_out(&mut self, load: u64) {
        let Some(t) = self.accel.tune.as_ref() else {
            return;
        };
        if !t.cancel_requested || load != self.accel.load_id {
            return;
        }
        let preempted = t.interrupting;
        self.retire_bridge();
        if preempted {
            self.accel.pending_send = None;
            self.finish_tuning(None, Some(Outcome::Interrupted));
        } else {
            self.finish_tuning(
                Some(
                    l(
                        "Test arrêté. Réglage conservé.",
                        "Test stopped. Setting preserved.",
                    )
                    .into(),
                ),
                None,
            );
        }
        self.eject();
    }

    /// `finishMTPTuning`: `outcome` defaults to interrupted without an error, failed with one.
    pub fn finish_tuning(&mut self, error: Option<String>, outcome: Option<Outcome>) {
        let Some(t) = self.accel.tune.take() else {
            return;
        };
        let resolved = outcome.unwrap_or(if error.is_none() {
            Outcome::Interrupted
        } else {
            Outcome::Failed
        });
        if t.automatic {
            self.accel.ledger.record(resolved, &t.key)
        }
        // Fail closed: the current depth stays; an automatic interruption is not an error.
        if let Some(error) = error
            && !(t.automatic && resolved == Outcome::Interrupted)
        {
            if t.dflash {
                self.accel.dflash_error = Some(error)
            } else {
                self.accel.mtp_error = Some(if t.automatic {
                    format!(
                        "{}{error}",
                        l(
                            "Réglage automatique impossible. Réglage conservé. ",
                            "Automatic tuning failed. Setting preserved. "
                        )
                    )
                } else {
                    error
                });
            }
        }
        if let Some(pending) = self.accel.pending_send.take() {
            self.accel.resend = Some(pending)
        }
    }

    /// Where the inspector scrolls when it opens or a Tune starts or ends (`onChange(of:
    /// isTuningMTP, initial: true)`): the running or last Tune's card.
    pub fn inspector_tuning_target(&self) -> Option<&'static str> {
        let a = &self.accel;
        let running = self.tuning();
        if self.tuning_dflash()
            || (!running && (a.dflash_error.is_some() || !a.dflash_rows.is_empty()))
        {
            return Some("dflash-tuning");
        }
        if running || a.mtp_error.is_some() || !a.mtp_rows.is_empty() {
            return Some("mtp-tuning");
        }
        None
    }

    /// The message held during an automatic Tune, sent if nothing changed meanwhile.
    pub fn take_resend(&mut self) -> bool {
        let Some((conversation, draft)) = self.accel.resend.take() else {
            return false;
        };
        self.selected == conversation && self.draft.text == draft && self.engine_ready()
    }

    /// Progress of the running Tune; false when the event is not its.
    pub fn accel_tune_progress(
        &mut self,
        request_id: &str,
        depth: Option<i64>,
        phase: Option<&str>,
        completed: Option<i64>,
        total: Option<i64>,
    ) -> bool {
        let Some(t) = self
            .accel
            .tune
            .as_mut()
            .filter(|t| t.request_id == request_id)
        else {
            return false;
        };
        if t.cancel_requested {
            return true;
        }
        if let (Some(c), Some(n)) = (completed, total)
            && n > 0
        {
            t.progress = (c as f64 / n as f64).clamp(0.0, 1.0)
        }
        let mode = depth.map_or_else(
            || "Tune".to_string(),
            |d| {
                if t.dflash {
                    ["Baseline", "Auto", "2 tokens", "7 tokens"][d.clamp(0, 3) as usize].into()
                } else if d == 0 {
                    "Baseline".into()
                } else {
                    format!("MTP{d}")
                }
            },
        );
        let prefix = if t.automatic {
            l("Auto · ", "Auto · ")
        } else {
            ""
        };
        t.status = match phase {
            Some("warmup") => format!("{prefix}{}{mode}", l("Échauffement · ", "Warmup · ")),
            Some("loading_head") => format!(
                "{prefix}{}",
                l("Chargement de la tête MTP…", "Loading MTP head…")
            ),
            _ => format!("{prefix}{}{mode}", l("Mesure · ", "Measuring · ")),
        };
        true
    }

    /// The finished Tune: its winner becomes the setting only if every check holds.
    pub fn accel_tune_complete(
        &mut self,
        request_id: &str,
        rows: Option<Vec<Row>>,
        best_depth: Option<i64>,
        tuning_key: Option<&str>,
    ) -> bool {
        let Some(t) = self
            .accel
            .tune
            .clone()
            .filter(|t| t.request_id == request_id)
        else {
            return false;
        };
        let current = if t.dflash {
            self.dflash_key()
        } else {
            self.mtp_key()
        };
        let best = rows.as_deref().and_then(winner);
        let sound = !t.cancel_requested
            && current.as_ref() == Some(&t.key)
            && tuning_key == Some(t.key.runtime.as_str())
            && best.is_some()
            && best == best_depth;
        let (Some(mut rows), Some(best), true) = (rows, best, sound) else {
            self.finish_tuning(
                Some(
                    l(
                        "Test incomplet ou annulé. Réglage conservé.",
                        "Incomplete or cancelled test. Setting preserved.",
                    )
                    .into(),
                ),
                Some(if t.interrupting {
                    Outcome::Interrupted
                } else {
                    Outcome::Failed
                }),
            );
            return true;
        };
        rows.sort_by_key(|r| r.depth);
        if t.dflash {
            self.accel.dflash_mode = best.max(1);
            self.accel.dflash_enabled = best > 0;
            self.accel.dflash_rows = rows;
            self.accel.dflash_tuned_at = Some(reference_now());
            self.accel.mtp_enabled = false;
            self.remember_mtp(false);
            if let Some(d) = self.defaults.as_ref() {
                d.set_bool(K_DFLASH, self.accel.dflash_enabled)
            }
            self.save_dflash_selection();
            if best == 0 {
                let off = json!({"type": "set_dflash", "request_id": store::uuid(), "enabled": false, "dflash_draft_path": ""});
                let _ = self.send_tune(&off);
            }
        } else {
            self.accel.mtp_depth = best.max(1);
            self.accel.mtp_enabled = best > 0;
            self.accel.mtp_rows = rows;
            self.accel.mtp_tuned_at = Some(reference_now());
            self.accel.dflash_enabled = false;
            if let Some(d) = self.defaults.as_ref() {
                d.set_bool(K_DFLASH, false)
            }
            let enabled = self.accel.mtp_enabled;
            self.remember_mtp(enabled);
            self.save_mtp_selection();
        }
        if let Some(t) = self.accel.tune.as_mut() {
            t.progress = 1.0
        }
        self.finish_tuning(None, Some(Outcome::Succeeded));
        true
    }

    /// `cancelled` for the running Tune: a chat preemption is retried later, a stop is not.
    pub fn accel_tune_cancelled(&mut self, request_id: &str) -> bool {
        let Some(t) = self
            .accel
            .tune
            .as_ref()
            .filter(|t| t.request_id == request_id)
        else {
            return false;
        };
        let outcome = if t.interrupting {
            Outcome::Interrupted
        } else {
            Outcome::Failed
        };
        self.finish_tuning(
            Some(
                l(
                    "Test arrêté. Réglage conservé.",
                    "Test stopped. Setting preserved.",
                )
                .into(),
            ),
            Some(outcome),
        );
        true
    }

    /// An `error` for the running Tune, or one naming no request while it runs.
    pub fn accel_tune_error(&mut self, request_id: Option<&str>, message: &str) -> bool {
        let Some(t) = self.accel.tune.as_ref() else {
            return false;
        };
        let uncorrelated = request_id.is_none_or(str::is_empty);
        if !uncorrelated && request_id != Some(t.request_id.as_str()) {
            return false;
        }
        if uncorrelated && let Some(b) = self.bridge.as_ref() {
            b.cancel();
        }
        let fallback = if uncorrelated {
            l(
                "Réponse du moteur illisible. Réglage conservé.",
                "Unreadable engine response. Setting preserved.",
            )
        } else {
            l(
                "Le test MTP a échoué. Réglage conservé.",
                "MTP test failed. Setting preserved.",
            )
        };
        self.finish_tuning(
            Some(if message.is_empty() {
                fallback.into()
            } else {
                message.into()
            }),
            None,
        );
        true
    }

    /// Demo scenes: a Tune in progress, as the engine reports it halfway.
    pub fn demo_tune(&mut self, dflash: bool, automatic: bool) {
        let Some(key) = (if dflash {
            self.dflash_key()
        } else {
            self.mtp_key()
        }) else {
            return;
        };
        self.accel.tune = Some(Tune {
            request_id: "demo".into(),
            dflash,
            key,
            automatic,
            interrupting: false,
            cancel_requested: false,
            cancel_deadline: None,
            progress: 0.0,
            status: String::new(),
        });
        self.accel_tune_progress("demo", Some(2), Some("measure"), Some(5), Some(8));
    }

    #[cfg(test)]
    pub fn cancel_preparations_for_tests(&mut self) {
        self.cancel_mtp_preparation();
        self.cancel_dflash_preparation();
    }

    // Engine events.

    /// The head and draft commands' progress and results.
    pub fn accel_progress(&mut self, op: &str, completed: Option<f64>, total: Option<f64>) {
        let a = &mut self.accel;
        let target = if op == a.mtp_op && a.mtp_stage == Some(Stage::Download) {
            &mut a.mtp_progress
        } else if op == a.dflash_op && a.dflash_stage == Some(Stage::Download) {
            &mut a.dflash_progress
        } else if op == a.dspark_op && a.dspark_downloading {
            &mut a.dspark_progress
        } else {
            return;
        };
        *target = (completed.unwrap_or(target.0), total.unwrap_or(target.1));
    }

    pub fn accel_command_done(&mut self, op: &str, result: Result<Vec<u8>, String>) {
        if op == self.accel.mtp_op
            && let Some(stage @ (Stage::Inspect | Stage::Download)) = self.accel.mtp_stage
        {
            self.mtp_command_done(stage, result)
        } else if op == self.accel.dflash_op
            && let Some(stage @ (Stage::Inspect | Stage::Download)) = self.accel.dflash_stage
        {
            self.dflash_command_done(stage, result)
        } else if op == self.accel.dspark_op && self.accel.dspark_downloading {
            self.dspark_command_done(result)
        }
    }

    /// `mtp_status` / `dflash_status` / an error naming a configuration; true when consumed.
    pub fn accel_acknowledge(
        &mut self,
        request_id: &str,
        status: Option<Option<bool>>,
        error: Option<&str>,
        mtp: bool,
    ) -> bool {
        if mtp {
            if request_id != self.accel.mtp_op {
                return false;
            }
            self.accel.mtp_pending = false;
            self.accel.mtp_deadline = None;
            if let Some(c) = self.accel.mtp_command.take() {
                c.cancel()
            }
            self.accel.mtp_stage = None;
            self.accel.mtp_downloading = false;
            match status {
                Some(active) => {
                    self.accel.mtp_active = active;
                    if active == Some(true) {
                        self.schedule_auto_tune(None)
                    }
                }
                None => {
                    self.accel.mtp_enabled = false;
                    self.accel.mtp_active = Some(false);
                    self.accel.mtp_error = error.map(str::to_string)
                }
            }
            return true;
        }
        if request_id != self.accel.dflash_op {
            return false;
        }
        self.accel.dflash_pending = false;
        self.accel.dflash_active = status.unwrap_or(Some(false));
        if status.is_none() {
            self.accel.dflash_error = error.map(str::to_string)
        } else if self.accel.dflash_active != Some(self.accel.dflash_downloading) {
            self.accel.dflash_error = Some(
                l(
                    "Réponse de configuration DFlash invalide.",
                    "Invalid DFlash configuration response.",
                )
                .into(),
            );
        }
        if !self.accel.dflash_downloading {
            self.accel.dflash_deadline = None
        }
        if self.accel.dflash_stage == Some(Stage::Configure) {
            // The preparation was waiting for this answer.
            if self.accel.dflash_active == Some(true) {
                let path = std::mem::take(&mut self.accel.dflash_path);
                self.dflash_finish(path)
            } else {
                let message = self
                    .accel
                    .dflash_error
                    .clone()
                    .unwrap_or_else(|| "DFlash loading failed".into());
                self.dflash_fail(message)
            }
        }
        true
    }

    /// An error that names no request while a configuration waits.
    pub fn accel_uncorrelated_error(&mut self, message: &str) {
        if self.accel.dflash_pending {
            self.accel.dflash_error = Some(if message.is_empty() {
                l(
                    "La configuration DFlash a échoué.",
                    "DFlash configuration failed.",
                )
                .into()
            } else {
                message.into()
            });
            self.accel.dflash_enabled = false;
            self.accel.dflash_active = None;
            self.cancel_dflash_preparation();
        }
        if self.accel.mtp_pending {
            self.accel.mtp_error = Some(if message.is_empty() {
                l(
                    "La configuration MTP a échoué.",
                    "MTP configuration failed.",
                )
                .into()
            } else {
                message.into()
            });
            self.accel.mtp_enabled = false;
            self.accel.mtp_active = None;
            self.cancel_mtp_preparation();
        }
    }

    /// Configuration waits that ran out; the seconds until the next one otherwise.
    pub fn accel_tick(&mut self) -> Option<f64> {
        let now = self.clock;
        if let Some((t, wait)) = self.accel.mtp_deadline
            && now >= t
        {
            self.accel.mtp_deadline = None;
            match wait {
                Wait::On => self.mtp_fail(
                    l(
                        "Le chargement MTP ne répond pas.",
                        "MTP loading did not respond.",
                    )
                    .into(),
                ),
                Wait::Off => {
                    if self.accel.mtp_pending {
                        self.accel.mtp_error = Some(
                            l(
                                "La configuration MTP ne répond pas.",
                                "MTP configuration did not respond.",
                            )
                            .into(),
                        );
                        self.accel.mtp_active = None;
                        self.cancel_mtp_preparation();
                    }
                }
            }
        }
        if let Some((t, wait)) = self.accel.dflash_deadline
            && now >= t
        {
            self.accel.dflash_deadline = None;
            match wait {
                Wait::On => self.dflash_fail(
                    l("Le draft ne répond pas.", "Draft loading did not respond.").into(),
                ),
                Wait::Off => {
                    if self.accel.dflash_pending {
                        self.accel.dflash_error = Some(
                            l(
                                "La configuration DFlash ne répond pas.",
                                "DFlash configuration did not respond.",
                            )
                            .into(),
                        );
                        self.accel.dflash_active = None;
                        self.cancel_dflash_preparation();
                    }
                }
            }
        }
        if let Some((t, load)) = self.accel.auto_at
            && now >= t
        {
            self.accel.auto_at = None;
            if load == self.accel.load_id && self.auto_tune_decision() == Decision::Tune {
                self.start_mtp_tuning(true)
            }
        }
        if let Some((t, load)) = self.accel.tune.as_ref().and_then(|t| t.cancel_deadline)
            && now >= t
        {
            self.tune_cancel_timed_out(load);
        }
        let cancel = self
            .accel
            .tune
            .as_ref()
            .and_then(|t| t.cancel_deadline)
            .map(|(t, _)| t);
        [
            self.accel.mtp_deadline.map(|(t, _)| t),
            self.accel.dflash_deadline.map(|(t, _)| t),
            self.accel.auto_at.map(|(t, _)| t),
            cancel,
        ]
        .into_iter()
        .flatten()
        .map(|t| t - now)
        .reduce(f64::min)
    }

    /// `generation_mode` for the running turn.
    pub fn accel_generation_mode(
        &mut self,
        dflash: Option<bool>,
        mtp: Option<bool>,
        reason: Option<String>,
    ) {
        self.accel.dflash_active = dflash;
        self.accel.mtp_active = mtp;
        if let Some(r) = reason {
            self.accel.mtp_error = Some(r)
        }
    }

    // Status lines.

    pub fn mtp_status(&self) -> String {
        let a = &self.accel;
        if let Some(t) = a.tune.as_ref().filter(|t| !t.dflash) {
            return t.status.clone();
        }
        if a.mtp_downloading {
            return l("Préparation en cours…", "Preparing…").into();
        }
        if a.mtp_error.is_some() {
            return l("Activation à vérifier", "Activation needs attention").into();
        }
        if self.generating() {
            return if a.mtp_active == Some(true) {
                l("Actif", "Active")
            } else {
                l("Décodage normal", "Ordinary decoding")
            }
            .into();
        }
        if self.pi.load.is_some() && a.mtp_remembered {
            return l("Activation en cours…", "Enabling…").into();
        }
        if a.mtp_enabled {
            return l("Prêt", "Ready").into();
        }
        if a.mtp_remembered {
            return l("Sera activé au chargement", "Will enable on model load").into();
        }
        l("Désactivé", "Off").into()
    }

    pub fn dspark_status(&self) -> String {
        let on = self.accel.dspark_enabled;
        if self.generating() {
            return if on {
                l("Actif", "Active")
            } else {
                l("Décodage normal", "Ordinary decoding")
            }
            .into();
        }
        if on {
            l("Prêt", "Ready")
        } else {
            l("Désactivé", "Off")
        }
        .into()
    }

    pub fn dflash_status(&self) -> String {
        let a = &self.accel;
        if let Some(t) = a.tune.as_ref().filter(|t| t.dflash) {
            return t.status.clone();
        }
        if a.dflash_downloading {
            return l("Préparation du draft…", "Preparing the draft…").into();
        }
        if a.dflash_error.is_some() {
            // A Tune error leaves an active draft untouched.
            return if a.dflash_enabled && a.dflash_active == Some(true) {
                l(
                    "Actif · dernier Tune à vérifier",
                    "Active · last Tune needs attention",
                )
            } else {
                l("Activation à vérifier", "Activation needs attention")
            }
            .into();
        }
        if !self.dflash_available() {
            return if a.dflash_enabled {
                l(
                    "Préférence conservée ; indisponible pour ce modèle",
                    "Preference saved; unavailable for this model",
                )
            } else {
                l("Indisponible pour ce modèle", "Unavailable for this model")
            }
            .into();
        }
        if self.generating() {
            return if a.dflash_active == Some(true) {
                l("Actif", "Active")
            } else {
                l("Décodage normal", "Ordinary decoding")
            }
            .into();
        }
        if a.dflash_enabled {
            l("Prêt", "Ready")
        } else {
            l("Désactivé", "Off")
        }
        .into()
    }

    /// The latest DSpark acceptance, as the card words it.
    pub fn dspark_latest_text(&self) -> Option<String> {
        let (accepted, proposed, per_block) = self.latest_dspark_acceptance()?;
        let percent = 100.0 * accepted as f64 / proposed as f64;
        Some(ls(
            format!(
                "Dernière réponse : {accepted}/{proposed} propositions acceptées ({percent:.0} %) · {per_block:.2} tokens par bloc"
            ),
            format!(
                "Latest answer: {accepted}/{proposed} proposals accepted ({percent:.0}%) · {per_block:.2} tokens per block"
            ),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nano_does_not_inherit_mtp_from_another_model() {
        let mut s = State::default();
        s.models.push(
            serde_json::from_value(json!({
                "name": "nano", "path": "/test/nano", "model_type": "mistral_large5"
            }))
            .unwrap(),
        );
        s.ws.model = Some("nano".into());
        s.accel.mtp_enabled = true;
        s.accel.caps.mtp_supported = Some(true);
        let mut request = json!({});
        s.apply_acceleration(&mut request);
        assert_eq!(request["mtp"], false);
        s.models[0].model_type = "qwen4_moe".into();
        s.apply_acceleration(&mut request);
        assert_eq!(request["mtp"], true);
    }

    fn row(depth: i64, tps: f64, hashes: &[&str]) -> Row {
        let tokens = 64;
        Row {
            depth,
            decode_tps: tps,
            decode_tokens: tokens,
            decode_seconds: tokens as f64 / tps,
            accepted_tokens: if depth == 0 { 0 } else { 40 },
            proposed_tokens: if depth == 0 { 0 } else { 60 },
            eligible: true,
            reason: None,
            token_hashes: hashes.iter().map(|h| h.to_string()).collect(),
            near_ties: None,
            sampled: None,
        }
    }

    #[test]
    fn the_winner_needs_a_three_percent_gain_and_the_baselines_tokens() {
        let h = ["a", "b"];
        let rows = vec![
            row(0, 50.0, &h),
            row(1, 51.0, &h),
            row(2, 60.0, &h),
            row(3, 55.0, &h),
        ];
        assert_eq!(winner(&rows), Some(2));
        // 3 % exactly is not enough; just above is.
        assert_eq!(
            winner(&[
                row(0, 100.0, &h),
                row(1, 103.0, &h),
                row(2, 90.0, &h),
                row(3, 80.0, &h)
            ]),
            Some(0)
        );
        assert_eq!(
            winner(&[
                row(0, 100.0, &h),
                row(1, 103.01, &h),
                row(2, 90.0, &h),
                row(3, 80.0, &h)
            ]),
            Some(1)
        );
        // Different tokens disqualify a row unless it was sampled or a verified near tie.
        let mut other = rows.clone();
        other[2].token_hashes = vec!["x".into(), "b".into()];
        assert_eq!(winner(&other), Some(3));
        other[2].near_ties = Some(vec![NearTie {
            prompt: 0,
            position: 3,
            gap: 0.01,
        }]);
        assert_eq!(winner(&other), Some(2));
        other[2].near_ties = Some(vec![]);
        other[2].sampled = Some(true);
        assert_eq!(winner(&other), Some(2));
        // Incomplete or unsound measurements elect nothing.
        assert_eq!(winner(&rows[..3]), None);
        let mut short = rows.clone();
        short[0].decode_tokens = 61;
        short[0].decode_seconds = 61.0 / 50.0;
        assert_eq!(winner(&short), None);
        let mut one_hash = rows.clone();
        one_hash[0].token_hashes = vec!["a".into()];
        assert_eq!(winner(&one_hash), None);
        // A depth without any accepted proposal has no score.
        let mut zero = rows;
        zero[2].accepted_tokens = 0;
        assert_eq!(zero[2].score(), None);
        assert_eq!(winner(&zero), Some(3));
    }

    #[test]
    fn scores_reject_inconsistent_rates() {
        let mut r = row(1, 50.0, &["a", "b"]);
        assert_eq!(r.score(), Some(50_000));
        r.decode_seconds *= 1.01;
        assert_eq!(r.score(), None);
        let mut nan = row(1, f64::NAN, &["a", "b"]);
        nan.decode_seconds = 1.0;
        assert_eq!(nan.score(), None);
    }

    #[test]
    fn selections_decode_the_apps_json_and_keep_the_latest_64() {
        let dir = std::env::temp_dir().join(format!("rune-accel-{}", store::uuid()));
        std::fs::create_dir_all(dir.join("draft")).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("notes.txt"), "x").unwrap();
        std::fs::write(dir.join("draft/model.safetensors"), "12345").unwrap();
        let key = configuration_key(
            dir.to_str().unwrap(),
            dir.to_str().unwrap(),
            "engine-1",
            false,
        );
        assert!(
            key.head_revision.starts_with("config.json:2:"),
            "{}",
            key.head_revision
        );
        assert!(!key.head_revision.contains("notes.txt"));
        let packed = configuration_key(
            dir.to_str().unwrap(),
            dir.to_str().unwrap(),
            "engine-1",
            true,
        );
        assert!(packed.head_revision.starts_with("model.safetensors:5:"));
        let d =
            Defaults::open(&format!("io.mlxl3.rune.test.{}.accel", std::process::id())).unwrap();
        // The app's encoding: camelCase key, snake_case rows, `tunedAt` as a reference-date double.
        let json = format!(
            r#"[{{"key":{{"modelPath":"{m}","headPath":"{m}","headRevision":"{r}","runtime":"engine-1"}},"depth":2,"tunedAt":786000000.5,"rows":[]}}]"#,
            m = key.model_path,
            r = key.head_revision
        );
        d.set_data(MTP_SELECTIONS, json.as_bytes());
        let loaded = load_selection(&d, &key, MTP_SELECTIONS).unwrap();
        assert_eq!((loaded.depth, loaded.tuned_at), (2, Some(786000000.5)));
        assert!(load_selection(&d, &packed, MTP_SELECTIONS).is_none());
        for i in 0..70 {
            let mut k = key.clone();
            k.runtime = format!("r{i}");
            save_selection(
                &d,
                Selection {
                    key: k,
                    depth: 1,
                    rows: Vec::new(),
                    tuned_at: None,
                },
                MTP_SELECTIONS,
            );
        }
        let all = records(&d, MTP_SELECTIONS).unwrap();
        assert_eq!(
            (
                all.len(),
                all[0].key.runtime.as_str(),
                all[63].key.runtime.as_str()
            ),
            (64, "r6", "r69")
        );
        // Unreadable data starts a new list rather than failing.
        d.set_data(MTP_SELECTIONS, b"not json");
        save_selection(
            &d,
            Selection {
                key: key.clone(),
                depth: 3,
                rows: Vec::new(),
                tuned_at: None,
            },
            MTP_SELECTIONS,
        );
        assert_eq!(
            load_selection(&d, &key, MTP_SELECTIONS).map(|s| s.depth),
            Some(3)
        );
        d.remove_domain();
        let _ = std::fs::remove_dir_all(dir);
    }

    /// `MLXL3_KEY_CASES`: lines `model|head|packed(0/1)`; prints what the Swift oracle prints.
    #[test]
    #[ignore]
    fn write_keys_for_the_swift_oracle() {
        let cases = std::fs::read_to_string(std::env::var("MLXL3_KEY_CASES").unwrap()).unwrap();
        let mut out = String::new();
        for line in cases.lines().filter(|l| !l.is_empty()) {
            let f: Vec<&str> = line.split('|').collect();
            let k = configuration_key(f[0], f[1], "rt", f[2] == "1");
            out += &format!(
                "{} ## {} ## {}\n",
                k.model_path, k.head_path, k.head_revision
            );
        }
        std::fs::write(std::env::var("MLXL3_KEY_OUT").unwrap(), out).unwrap();
    }

    /// `MLXL3_SEL_IN`: the app's encoded selections; writes each winner and the list re-encoded.
    #[test]
    #[ignore]
    fn reencode_selections_for_the_swift_oracle() {
        let all: Vec<Selection> =
            serde_json::from_slice(&std::fs::read(std::env::var("MLXL3_SEL_IN").unwrap()).unwrap())
                .unwrap();
        let winners: Vec<String> = all
            .iter()
            .map(|s| winner(&s.rows).map_or("nil".into(), |w| w.to_string()))
            .collect();
        std::fs::write(
            std::env::var("MLXL3_SEL_WINNERS").unwrap(),
            winners.join("\n"),
        )
        .unwrap();
        std::fs::write(
            std::env::var("MLXL3_SEL_OUT").unwrap(),
            serde_json::to_vec(&all).unwrap(),
        )
        .unwrap();
    }

    /// `MLXL3_LEDGER_STEPS`: `MTPAutoTuneLedger` driven by the app's own code; every decision
    /// replayed here must match.
    #[test]
    #[ignore]
    fn replay_the_apps_ledger_decisions() {
        #[derive(Deserialize)]
        struct Step {
            op: String,
            outcome: Option<String>,
            key: Option<Key>,
            saved: Option<Selection>,
            eligible: Option<bool>,
            expect: Option<String>,
        }
        let text = std::fs::read_to_string(std::env::var("MLXL3_LEDGER_STEPS").unwrap()).unwrap();
        let mut ledger = Ledger::default();
        let (mut decisions, mut seen) = (0, HashSet::new());
        for line in text.lines() {
            let step: Step = serde_json::from_str(line).unwrap();
            match step.op.as_str() {
                "reset" => ledger = Ledger::default(),
                "record" => ledger.record(
                    match step.outcome.as_deref() {
                        Some("succeeded") => Outcome::Succeeded,
                        Some("failed") => Outcome::Failed,
                        Some("interrupted") => Outcome::Interrupted,
                        o => panic!("{o:?}"),
                    },
                    &step.key.unwrap(),
                ),
                _ => {
                    let got = format!(
                        "{:?}",
                        ledger.decide(
                            step.key.as_ref(),
                            step.saved.as_ref(),
                            step.eligible.unwrap()
                        )
                    )
                    .to_lowercase();
                    assert_eq!(Some(got.as_str()), step.expect.as_deref(), "{line}");
                    seen.insert(got);
                    decisions += 1;
                }
            }
        }
        assert!(
            decisions > 1000 && seen.len() == 3,
            "{decisions} decisions, outcomes {seen:?}"
        );
        println!("{decisions} decisions identical");
    }

    #[test]
    fn the_ledger_reuses_a_tune_and_stops_after_three_interruptions() {
        let key = configuration_key("/m", "/h", "rt", false);
        let other = configuration_key("/m", "/h2", "rt", false);
        let tuned = |key: &Key, depth: i64, rows: Vec<Row>, at: Option<f64>| Selection {
            key: key.clone(),
            depth,
            rows,
            tuned_at: at,
        };
        let good: Vec<Row> = [50.0, 80.0, 70.0, 60.0]
            .iter()
            .enumerate()
            .map(|(d, tps)| row(d as i64, *tps, &["a", "b"]))
            .collect();
        assert_eq!(winner(&good), Some(1));
        let mut l = Ledger::default();
        assert_eq!(l.decide(None, None, true), Decision::Skip);
        assert_eq!(
            l.decide(
                Some(&key),
                Some(&tuned(&key, 1, good.clone(), Some(1.0))),
                false
            ),
            Decision::Reuse,
            "even when not eligible"
        );
        for (name, saved) in [
            ("another key", tuned(&other, 1, good.clone(), Some(1.0))),
            ("never tuned", tuned(&key, 1, good.clone(), None)),
            ("depth 4", tuned(&key, 4, good.clone(), Some(1.0))),
            ("no winner", tuned(&key, 1, Vec::new(), Some(1.0))),
        ] {
            assert_eq!(
                l.decide(Some(&key), Some(&saved), true),
                Decision::Tune,
                "{name}"
            );
        }
        assert_eq!(l.decide(Some(&key), None, false), Decision::Skip);
        for n in 1..=3 {
            assert_eq!(l.decide(Some(&key), None, true), Decision::Tune, "{n}");
            l.record(Outcome::Interrupted, &key);
        }
        assert_eq!(l.decide(Some(&key), None, true), Decision::Skip);
        assert_eq!(l.decide(Some(&other), None, true), Decision::Tune);
        l.record(Outcome::Succeeded, &key);
        assert_eq!(l.decide(Some(&key), None, true), Decision::Tune);
        l.record(Outcome::Failed, &key);
        assert_eq!(l.decide(Some(&key), None, true), Decision::Skip);
    }

    #[test]
    fn paths_resolve_like_foundation() {
        let dir = std::env::temp_dir().join(format!("rune-accel-{}", store::uuid()));
        std::fs::create_dir_all(dir.join("real")).unwrap();
        std::os::unix::fs::symlink(dir.join("real"), dir.join("link")).unwrap();
        let resolved = resolve(dir.join("link/./sub/../").to_str().unwrap());
        assert!(resolved.ends_with("/real"), "{resolved}");
        assert!(!resolved.starts_with("/private/"), "{resolved}");
        assert_eq!(
            resolve("/definitely/missing/x/../y"),
            "/definitely/missing/y"
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
