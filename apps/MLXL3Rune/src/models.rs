//! The Models page's state, as `ModelManager.swift`, `ModelLibrary.swift`,
//! `ModelDownloadProgress.swift` and the library parts of `StudioModel.swift`: the installed
//! models, the Hugging Face catalogue (`mlxl3 hub search|details`), downloads with their
//! progress, pause and resume (`hub download|resume|pending`), importing a folder
//! (`mlxl3 register`) and the Hugging Face account (`hub auth`). Storage and removal are in
//! `storage.rs`; the page itself in `models_view.rs`.

use std::collections::{HashMap, HashSet};

use rune::TextEdit;
use serde::{Deserialize, Deserializer};

use crate::engine::{self, CommandHandle, LocalModel};
use crate::i18n::{l, ls};
use crate::{Page, State};

/// `MLXL3BridgeError.invalidResponse`.
pub fn invalid_response() -> String {
    l(
        "La commande mlxl3 a renvoyé une réponse illisible.",
        "The mlxl3 command returned an unreadable response.",
    )
    .into()
}

// MARK: catalogue types (`ModelLibrary.swift`)

/// `HubModel`: `gated` is false when missing or null, a Bool, or the Hub's access mode.
#[derive(Clone, Debug, PartialEq)]
pub struct HubModel {
    pub id: String,
    pub downloads: i64,
    pub likes: i64,
    pub gated: bool,
}

impl<'de> Deserialize<'de> for HubModel {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            id: String,
            downloads: i64,
            likes: i64,
            #[serde(default)]
            gated: Option<serde_json::Value>,
        }
        let raw = Raw::deserialize(d)?;
        let gated = match raw.gated {
            None | Some(serde_json::Value::Null) => false,
            Some(serde_json::Value::Bool(b)) => b,
            Some(serde_json::Value::String(mode)) => match mode.as_str() {
                "auto" | "manual" | "true" => true,
                "false" => false,
                _ => return Err(serde::de::Error::custom("Invalid model access mode")),
            },
            Some(_) => return Err(serde::de::Error::custom("Invalid model access mode")),
        };
        Ok(HubModel {
            id: raw.id,
            downloads: raw.downloads,
            likes: raw.likes,
            gated,
        })
    }
}

/// `HubModelPreview`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct HubModelPreview {
    #[serde(default)]
    pub model_type: Option<String>,
    pub architecture_supported: bool,
    #[serde(default)]
    pub maximum_context: Option<u64>,
    #[serde(default)]
    pub kv_bytes_per_token: Option<u64>,
    #[serde(default)]
    pub recurrent_bytes: Option<u64>,
}

/// `HubVariant`: one checkpoint variant of a repository.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct HubVariant {
    pub id: String,
    pub label: String,
    pub size_bytes: i64,
    #[serde(default)]
    pub preview: Option<HubModelPreview>,
}

fn disk_shortage() -> &'static str {
    l(
        "Espace disque insuffisant. Libérez de la place dans Stockage puis réessayez.",
        "Not enough disk space. Free space in Storage and retry.",
    )
}
impl HubVariant {
    pub fn refusal(&self, free: Option<u64>) -> Option<&'static str> {
        if self.preview.as_ref().is_some_and(|p| {
            !p.architecture_supported
                && p.model_type.is_some()
                && p.model_type.as_deref() != Some("qwen4_exp")
        }) {
            return Some(l(
                "Architecture non prise en charge par ce moteur. Choisissez une autre famille.",
                "This engine does not support this architecture. Choose another family.",
            ));
        }
        free.filter(|n| crate::guidance::insufficient_space(self.size_bytes, 0, *n))
            .map(|_| disk_shortage())
    }
}

/// `HubDetails`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct HubDetails {
    pub id: String,
    pub revision: String,
    pub commit: String,
    pub branches: Vec<String>,
    pub variants: Vec<HubVariant>,
    pub readme: String,
    pub gated: bool,
    pub downloads: i64,
    pub likes: i64,
}

/// `PendingDownload`: an interrupted download the engine can resume.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct PendingDownload {
    pub id: String,
    pub repo: String,
    pub size_bytes: i64,
    pub retained_bytes: i64,
}

/// `RecommendedHubChoice`.
pub struct Choice {
    pub id: &'static str,
    pub label: &'static str,
    pub revision: &'static str,
}

/// `RecommendedHubModel`: `symbol` names the SF Symbol, drawn with a codicon.
pub struct Recommended {
    pub id: &'static str,
    pub title: &'static str,
    pub parameters: &'static str,
    pub quantization: &'static str,
    pub format: &'static str,
    pub symbol: &'static str,
    pub revision: &'static str,
    pub preferred_variant: Option<&'static str>,
    pub choices: &'static [Choice],
}

const fn rec(
    id: &'static str,
    title: &'static str,
    (parameters, quantization): (&'static str, &'static str),
    symbol: &'static str,
    revision: &'static str,
    preferred_variant: Option<&'static str>,
    choices: &'static [Choice],
) -> Recommended {
    Recommended {
        id,
        title,
        parameters,
        quantization,
        format: "EXL3",
        symbol,
        revision,
        preferred_variant,
        choices,
    }
}
const fn ch(id: &'static str, label: &'static str, revision: &'static str) -> Choice {
    Choice {
        id,
        label,
        revision,
    }
}

pub const NEMO: &str = "Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw";

/// `ModelLibrary.recommendedFamilies`, in the app's order and with its pinned revisions.
pub static FAMILIES: &[(&str, &[Recommended])] = &[
    (
        "Mistral",
        &[rec(
            NEMO,
            "Mistral 5 Nano",
            ("95B · A7B · Preview", "2.045 bpw · 128K"),
            "square.stack.3d.up",
            "9ae5d759dc913e1477eb2f6b006c8bad473cc962",
            Some(""),
            &[],
        )],
    ),
    (
        "LFM",
        &[
            rec(
                "0xzknw/LFM3-1.7B-Heretic-NX-EXL3-8bpw",
                "LFM3",
                ("1.7B · Heretic NX", "8 bpw"),
                "waveform.path",
                "25511dcbc1f7c099509361cf1e2e9de034c56e22",
                Some(""),
                &[],
            ),
            rec(
                "0xzknw/LFM3-1.7B-EXL3-8bpw",
                "LFM3",
                ("1.7B · Original", "4 · 4.49 · 8 bpw"),
                "waveform.path",
                "19aa14c461813d7a5abc462bdf2af2d90f7b771f",
                Some(""),
                &[
                    ch(
                        "0xzknw/LFM3-1.7B-EXL3-8bpw",
                        "8 bpw",
                        "19aa14c461813d7a5abc462bdf2af2d90f7b771f",
                    ),
                    ch(
                        "0xzknw/LFM3-1.7B-EXL3-4.49bpw",
                        "4.49 bpw",
                        "783640451c6b960b0db8c79b066c9416d3a782dc",
                    ),
                    ch(
                        "0xzknw/LFM3-1.7B-EXL3-4bpw",
                        "4 bpw",
                        "26f5e42026aab68cd0797207f655748fe760c68c",
                    ),
                ],
            ),
            rec(
                "0xzknw/LFM3-VL-2B-EXL3-8bpw",
                "LFM3-VL",
                ("2B · Vision", "4 · 4.49 · 8 bpw"),
                "photo",
                "1e634d4bf8d3ede00988c1405121e8030b8bcde6",
                Some(""),
                &[
                    ch(
                        "0xzknw/LFM3-VL-2B-EXL3-8bpw",
                        "8 bpw",
                        "1e634d4bf8d3ede00988c1405121e8030b8bcde6",
                    ),
                    ch(
                        "0xzknw/LFM3-VL-2B-EXL3-4.49bpw",
                        "4.49 bpw",
                        "00f0e5078ad49f1ca1afabd7459bcaf07ea85cd3",
                    ),
                    ch(
                        "0xzknw/LFM3-VL-2B-EXL3-4bpw",
                        "4 bpw",
                        "112c47cddfa6929d9c266bc45ed0154ed7665fab",
                    ),
                ],
            ),
            rec(
                "0xzknw/LFM2.5-24B-A2B-EXL3-4bpw",
                "LFM2.5",
                ("24B · A2B", "4 bpw · v2"),
                "waveform.path",
                "649b501fcc29910453eea313a763b7f7a12f4b41",
                None,
                &[],
            ),
        ],
    ),
    (
        "Decision",
        &[
            rec(
                "0xzknw/d1-2B-EXL3-8bpw",
                "d1",
                ("2B · Decision · Vision", "8 bpw"),
                "checklist.checked",
                "0e99f8d8d54789a7dd022814e8844bdf14960d06",
                Some(""),
                &[],
            ),
            rec(
                "0xzknw/d1-Omni-2B-EXL3-8bpw",
                "d1-Omni",
                ("2B · Decision · Vision · Audio", "8 bpw"),
                "waveform",
                "54ded3cfde24661248600f19e713e15f935144c9",
                Some(""),
                &[],
            ),
        ],
    ),
    (
        "Qwen",
        &[
            rec(
                "Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB",
                "Qwen4",
                ("35B · A3B", "2.0 bpw v2 · Engram SSD"),
                "sparkle",
                "9dbd905998147feb5f9ffb3bb1f794cbd6d842a1",
                Some(""),
                &[
                    ch(
                        "Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB",
                        "2.0 bpw · v2",
                        "9dbd905998147feb5f9ffb3bb1f794cbd6d842a1",
                    ),
                    ch(
                        "Mia-AiLab/Qwen4-35B-A3B-EXL3-2.5bpw",
                        "2.5 bpw",
                        "4b07b1e7bfd866da9dfba015050ce1fc77465528",
                    ),
                    ch(
                        "Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB",
                        "16 GB",
                        "7bcdef51fda6862f8fbf13c7f3f2928d0b5c5ad5",
                    ),
                    ch(
                        "Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw",
                        "3.0 bpw",
                        "4a31d1e49db5238f681422d20cdde046bf132a46",
                    ),
                    ch(
                        "Mia-AiLab/Qwen4-35B-A3B-EXL3-3.5bpw",
                        "3.5 bpw",
                        "df3d72290f7ea7bacfc71d673806552536b80e21",
                    ),
                    ch(
                        "Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB",
                        "24 GB",
                        "9db95bc0262e15e2eb0d1efe5330fbe5aebd86b1",
                    ),
                ],
            ),
            rec(
                "Mia-AiLab/Cyber-Frost-35B-EXL3-v2-12GB",
                "Cyber-Frost",
                ("35B · A3B · Qwen4", "2.0 bpw v2 · Engram SSD"),
                "shield.lefthalf.filled",
                "148b467512ca5fe8b8704c3901cf480af968c8d0",
                Some(""),
                &[
                    ch(
                        "Mia-AiLab/Cyber-Frost-35B-EXL3-v2-12GB",
                        "2.0 bpw · v2",
                        "148b467512ca5fe8b8704c3901cf480af968c8d0",
                    ),
                    ch(
                        "Mia-AiLab/Cyber-Frost-35B-EXL3-2.5bpw",
                        "2.5 bpw",
                        "e1fb9eb2832f265483b9be4dab2a3588058ab8e3",
                    ),
                    ch(
                        "Mia-AiLab/Cyber-Frost-35B-EXL3-16GB",
                        "16 GB",
                        "914f7cdc0c3fb365809c3186b3d2234442fe4e6c",
                    ),
                    ch(
                        "Mia-AiLab/Cyber-Frost-35B-EXL3-3.0bpw",
                        "3.0 bpw",
                        "39e5f79b7eed5ec54cab1275b62c5ef5c2bbecd9",
                    ),
                    ch(
                        "Mia-AiLab/Cyber-Frost-35B-EXL3-3.5bpw",
                        "3.5 bpw",
                        "297ce0b3b9ee94b34f59fe441c65da8cc33548f6",
                    ),
                    ch(
                        "Mia-AiLab/Cyber-Frost-35B-EXL3-24GB",
                        "24 GB",
                        "a6926b7e733dc832dd752a706078f3545ac72f99",
                    ),
                ],
            ),
            rec(
                "UnstableLlama/Qwen3.6-35B-A3B-exl3-2.49bpw",
                "Qwen3.6",
                ("35B · A3B", "2.49 bpw"),
                "sparkles",
                "91a4efc46c1fece6426ece167f127d29d075f392",
                None,
                &[],
            ),
            rec(
                "turboderp/Qwen3.8-27B-exl3",
                "Qwen3.8",
                ("27B", "2.00 bpw"),
                "square.stack.3d.up",
                "e5e1f4b37c77641e465e24adf5f44d01bdd48de2",
                None,
                &[],
            ),
            rec(
                "turboderp/Qwen3.8-Flash-Next-exl3",
                "Qwen3.8",
                ("Flash Next", "2.05 bpw · SSD"),
                "bolt",
                "65c895314393431c09050b2e04e250836b3a6eb4",
                None,
                &[],
            ),
        ],
    ),
    (
        "Inkling",
        &[rec(
            "0xzknw/Inkling-2-Mini-EXL3-3.33bpw",
            "Inkling 2 Mini",
            ("26B · A3.4B · Loop", "3.33 bpw · DFlash2 · Vision"),
            "repeat",
            "deac6c50ece340a4096a0e26f86664ed50cf0274",
            Some(""),
            &[],
        )],
    ),
    (
        "MiniCPM",
        &[rec(
            "0xzknw/MiniCPM5-15B-A2.5B-EXL3-4.55bpw",
            "MiniCPM5",
            ("15B · A2.5B", "4.55 bpw"),
            "cpu",
            "abdd8e725185ac63e04c74388adab657aa088679",
            Some(""),
            &[],
        )],
    ),
    (
        "QTIP · GLQ · EXLR8 · FITQ",
        &[
            Recommended {
                format: "QTIP",
                ..rec(
                    "relaxml/Llama-2-7b-QTIP-2Bit",
                    "Llama 2",
                    ("7B · Base", "2 bpw"),
                    "square.stack.3d.up",
                    "392a351a81d19c2af0ab0da9203e641cd8e441f9",
                    Some(""),
                    &[],
                )
            },
            Recommended {
                format: "GLQ",
                ..rec(
                    "xv0y5ncu/SmolLM2-360M-Instruct-GLQ-trellis-3inst-6bpw",
                    "SmolLM2",
                    ("360M · Instruct", "6 bpw · 3inst"),
                    "square.stack.3d.up",
                    "533a7d32edc76fb99ea6dcad6beeca08c1c863b4",
                    Some(""),
                    &[],
                )
            },
            Recommended {
                format: "EXLR8",
                ..rec(
                    "kindlingai/qwen3.8-27b-exlr8-bit235",
                    "Qwen3.8",
                    ("27B", "bit235"),
                    "square.stack.3d.up",
                    "f107b46b49451e785425f5bc4eee62289b5d5a1e",
                    Some("manifests/exlr8-manifest-bit235.json"),
                    &[],
                )
            },
            Recommended {
                format: "FITQ",
                ..rec(
                    "needmorevramog/LFM3-1.7B-FITQ-4.0bpw",
                    "LFM3",
                    ("1.7B", "4 bpw"),
                    "waveform.path",
                    "a2b4aa06efc6cc295d91a09062fb2ba54291fbfc",
                    Some(""),
                    &[],
                )
            },
        ],
    ),
];

/// `recommendedChoices(for:)`: the quantizations offered with the card a repository belongs to.
pub fn recommended_choices(repo: &str) -> &'static [Choice] {
    FAMILIES
        .iter()
        .flat_map(|(_, models)| models.iter())
        .find(|m| m.choices.iter().any(|c| c.id == repo))
        .map_or(&[], |m| m.choices)
}

// MARK: download progress (`ModelDownloadProgress.swift`)

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DownloadStatus {
    #[default]
    Idle,
    Transferring,
    Paused,
    Complete,
    Failed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Download,
    Verify,
    Publication,
    Install,
    Processing,
}

impl Phase {
    /// Older engines omit the phase; unknown work must not show a stale transfer rate.
    pub fn from_wire(value: Option<&str>) -> Phase {
        match value {
            None | Some("download") => Phase::Download,
            Some("verify") => Phase::Verify,
            Some("publication") | Some("publish") => Phase::Publication,
            Some("install") => Phase::Install,
            Some(_) => Phase::Processing,
        }
    }
}

/// The transfer rate uses monotonic time and counts only newly received bytes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Progress {
    pub phase: Phase,
    pub completed: f64,
    pub total: f64,
    pub bytes_per_second: Option<f64>,
    sample: Option<(f64, f64)>,
}

impl Progress {
    pub fn new(total: f64) -> Progress {
        Progress {
            total: if total.is_finite() {
                total.max(0.0)
            } else {
                0.0
            },
            ..Default::default()
        }
    }

    pub fn fraction(&self) -> Option<f64> {
        (self.phase == Phase::Download && self.total > 0.0)
            .then(|| (self.completed / self.total).min(1.0))
    }

    pub fn update(&mut self, completed: f64, total: f64, time: f64, phase: Option<&str>) {
        if !(completed.is_finite()
            && completed >= 0.0
            && total.is_finite()
            && total >= 0.0
            && time.is_finite()
            && time >= 0.0)
        {
            return;
        }
        let next = Phase::from_wire(phase);
        if self.phase != next || next != Phase::Download {
            self.bytes_per_second = None;
            self.sample = None;
        }
        self.phase = next;
        self.completed = completed;
        self.total = total;
        if self.phase != Phase::Download {
            return;
        }
        let Some((bytes, at)) = self.sample else {
            self.sample = Some((completed, time));
            return;
        };
        if completed < bytes || time < at {
            self.bytes_per_second = None;
            self.sample = Some((completed, time));
        } else if time - at >= 0.5 {
            let rate = (completed - bytes) / (time - at);
            self.bytes_per_second = rate.is_finite().then_some(rate);
            self.sample = Some((completed, time));
        }
    }
}

// MARK: page state

/// `ModelInstallState`: importing, relocating or removing a model.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Install {
    #[default]
    Idle,
    Working(String),
    Succeeded(String),
    Failed(String),
}

impl Install {
    pub fn working(&self) -> bool {
        matches!(self, Install::Working(_))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tab {
    #[default]
    Library,
    Hub,
    Quantize,
    Storage,
}

/// `ModelStorageFocus`: the row the storage page opens on.
#[derive(Clone, Debug, PartialEq)]
pub enum Focus {
    Model(String),
    Download(String),
}

const SEARCH_DELAY: f64 = 0.3;
const CACHE_LIFETIME: f64 = 120.0;

/// `ModelLibrary` and `ModelManagerView`'s own state.
pub struct Library {
    pub tab: Tab,
    pub focus: Option<Focus>,
    pub query: TextEdit,
    searched_text: Option<String>,
    pub results: Vec<HubModel>,
    pub detail: Option<HubDetails>,
    pub searching: bool,
    pub loading_detail: bool,
    pub error: Option<String>,
    /// `linkedRepo`: the repository a `trellis://` link opened, shown with a notice.
    pub linked_repo: Option<String>,
    /// The details being loaded were asked for by a link.
    pub link_open: bool,
    pub downloading: Option<String>,
    pub progress: Progress,
    pub status: DownloadStatus,
    pub last_repo: Option<String>,
    pub message: Option<String>,
    pub variant_id: String,
    pub pending: Vec<PendingDownload>,
    pub discarding: Option<String>,
    pub auth_message: Option<String>,
    pub install: Install,
    /// `DownloadNotificationButton`'s popover, the planned context of `ModelAdviceView`.
    pub downloads_open: bool,
    pub advice_open: bool,
    pub advice_context: u64,
    pub free_disk: Option<u64>,
    result_limit: usize,
    cache_at: f64,
    search_cache: HashMap<String, Vec<HubModel>>,
    detail_cache: HashMap<String, HubDetails>,
    /// The search waiting for its 300 ms (`Task.sleep`), then the one running.
    search_due: Option<(f64, String)>,
    search_op: Option<(String, String)>,
    detail_op: Option<(String, String, Option<String>)>,
    download_op: Option<String>,
    register_op: Option<(String, String)>,
    serial: u64,
    handles: HashMap<String, CommandHandle>,
    /// Paths of the registered models that load in the Decision mode (`registeredPaths`).
    pub decision_paths: HashSet<String>,
}

impl Default for Library {
    fn default() -> Self {
        Library {
            tab: Tab::Library,
            focus: None,
            query: TextEdit::new(""),
            searched_text: None,
            results: Vec::new(),
            detail: None,
            searching: false,
            loading_detail: false,
            error: None,
            downloading: None,
            progress: Progress::default(),
            status: DownloadStatus::Idle,
            last_repo: None,
            message: None,
            variant_id: String::new(),
            pending: Vec::new(),
            discarding: None,
            auth_message: None,
            install: Install::Idle,
            downloads_open: false,
            advice_open: false,
            advice_context: 4096,
            free_disk: None,
            result_limit: 60,
            cache_at: 0.0,
            search_cache: HashMap::new(),
            detail_cache: HashMap::new(),
            linked_repo: None,
            link_open: false,
            search_due: None,
            search_op: None,
            detail_op: None,
            download_op: None,
            register_op: None,
            serial: 0,
            handles: HashMap::new(),
            decision_paths: HashSet::new(),
        }
    }
}

impl Library {
    pub fn selected_variant(&self) -> Option<&HubVariant> {
        self.detail
            .as_ref()?
            .variants
            .iter()
            .find(|v| v.id == self.variant_id)
    }

    fn next_op(&mut self, kind: &str) -> String {
        self.serial += 1;
        format!("hub:{kind}:{}", self.serial)
    }

    fn cancel(&mut self, op: Option<&str>) {
        if let Some(op) = op
            && let Some(h) = self.handles.remove(op)
        {
            h.cancel()
        }
    }

    fn expire_caches(&mut self, now: f64) {
        if now - self.cache_at > CACHE_LIFETIME {
            self.search_cache.clear();
            self.detail_cache.clear();
            self.cache_at = now
        }
    }
}

/// `DecisionModelEntry.inspect`: a Liquid d1 checkpoint (its config names `d1_attention`).
pub fn is_decision_folder(path: &str) -> bool {
    let dir = std::path::Path::new(path);
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
        return false;
    };
    let Ok(serde_json::Value::Object(config)) = serde_json::from_slice::<serde_json::Value>(&bytes)
    else {
        return false;
    };
    config.contains_key("d1_attention") && dir.join("quantization_config.json").exists()
}

/// `registerModelFolder`'s name: runs of other characters become one hyphen, then dots and
/// hyphens are trimmed from both ends.
pub fn folder_model_name(folder: &str) -> String {
    let raw = folder_name(folder);
    let mut out = String::new();
    let mut run = false;
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
            out.push(c);
            run = false
        } else if !run {
            out.push('-');
            run = true
        }
    }
    out.trim_matches(|c| c == '.' || c == '-').to_string()
}

/// `URL.lastPathComponent` of a folder path.
pub fn folder_name(folder: &str) -> String {
    let trimmed = folder.trim_end_matches('/');
    if trimmed.is_empty() {
        return if folder.is_empty() {
            String::new()
        } else {
            "/".into()
        };
    }
    trimmed.rsplit('/').next().unwrap_or(trimmed).to_string()
}

/// `HuggingFaceAccountView.validToken`.
pub fn plausible_sign_in_token(token: &str) -> bool {
    token.starts_with("hf_") && token.chars().count() <= 4000
}

impl State {
    /// `openModelManager`, and the page's `onAppear`/`.task`: the library, its list and the
    /// interrupted downloads fresh.
    pub fn open_models(&mut self) {
        // Pages drawn above Models would hide it; none of them holds unsaved work.
        if !self.image.running {
            self.image.shown = false
        }
        if !self.lib.install.working() {
            self.lib.install = Install::Idle
        }
        self.page = Page::Models;
        self.lib.tab = Tab::Library;
        self.lib.focus = None;
        self.lib.downloads_open = false;
        self.refresh_models_with(false);
        if !self.accel.dry_run {
            self.refresh_pending()
        }
    }

    pub fn close_models(&mut self) {
        self.page = self.base_page();
        self.lib.downloads_open = false
    }

    /// A destination of the page's sidebar. The Hugging Face page searches when it opens
    /// with nothing listed; storage scans each time it opens.
    pub fn models_tab(&mut self, tab: Tab) {
        if tab == Tab::Storage {
            return self.open_storage(None);
        }
        self.lib.tab = tab;
        if tab == Tab::Hub && self.lib.results.is_empty() {
            self.hub_search()
        }
    }

    pub fn open_storage(&mut self, focus: Option<Focus>) {
        self.lib.focus = focus;
        self.lib.tab = Tab::Storage;
        self.storage_open();
    }

    /// `storageHasActiveWork`, for what Rune runs: a reply, a Tune, a download.
    pub fn storage_has_active_work(&self) -> bool {
        self.generating()
            || self.lib.downloading.is_some()
            || self.decision.active()
            || self.decision.server.active()
            || self.serve.server.active()
            || self.serve.transition()
            || self.image.running
            || self.svg.running
    }

    pub fn library_working(&self) -> bool {
        self.generating() || self.lib.install.working()
    }

    pub fn removal_blocked(&self) -> bool {
        self.storage_has_active_work()
            || self.lib.install.working()
            || self.lib.discarding.is_some()
    }

    pub fn is_decision_model(&self, model: &LocalModel) -> bool {
        self.lib.decision_paths.contains(&model.path)
    }

    /// `chatModels`: decision models load in the Decision mode, never in chat.
    pub fn chat_models(&self) -> impl Iterator<Item = &LocalModel> {
        self.models
            .iter()
            .filter(|m| !self.lib.decision_paths.contains(&m.path))
    }

    /// `openInDecision`: the model manager closes, the Decision mode opens and loads the
    /// library entry of that name (not an added folder).
    pub fn open_in_decision(&mut self, name: &str) {
        if !self
            .models
            .iter()
            .any(|m| m.name == name && self.is_decision_model(m))
        {
            return;
        }
        self.close_models();
        // `selectMode` refuses while a reply or a Tune runs.
        if self.generating() {
            return;
        }
        self.page = Page::Decision;
        self.decision_follow_page();
        self.decision_refresh();
        if let Some(path) = self
            .decision
            .models
            .iter()
            .find(|e| !e.custom && e.name == name)
            .map(|e| e.path.clone())
        {
            self.decision_open(&path)
        }
    }

    // MARK: Hugging Face search and details

    /// Called each frame: a changed query searches again (`onChange(of: query)`), and a
    /// search runs once its 300 ms have passed. Returns the time left before the next one.
    pub fn models_tick(&mut self) -> Option<f64> {
        if self.page == Page::Models && self.lib.tab == Tab::Hub && self.lib.detail.is_none() {
            let text = self.lib.query.text.clone();
            match &self.lib.searched_text {
                Some(seen) if *seen == text => {}
                Some(_) => {
                    self.lib.searched_text = Some(text);
                    self.hub_search()
                }
                None => self.lib.searched_text = Some(text),
            }
        }
        let (due, text) = self.lib.search_due.clone()?;
        if self.clock < due {
            return Some(due - self.clock);
        }
        self.lib.search_due = None;
        if let Some(cached) = self.lib.search_cache.get(&text) {
            self.lib.results = cached.clone();
            self.lib.searching = false;
            return None;
        }
        let op = self.lib.next_op("search");
        let args = vec![
            "hub".into(),
            "search".into(),
            text.clone(),
            "--limit".into(),
            self.lib.result_limit.to_string(),
        ];
        self.run_hub(&op, args, false);
        self.lib.search_op = Some((op, text));
        None
    }

    /// `ModelLibrary.search`: the latest query wins; cached answers last two minutes.
    pub fn hub_search(&mut self) {
        let previous = self.lib.search_op.take().map(|(op, _)| op);
        self.lib.cancel(previous.as_deref());
        let text = self.lib.query.text.trim().to_string();
        self.lib.searched_text = Some(self.lib.query.text.clone());
        self.lib.searching = true;
        self.lib.error = None;
        let now = self.clock;
        self.lib.expire_caches(now);
        self.lib.search_due = Some((self.clock + SEARCH_DELAY, text));
    }

    pub fn hub_more_results(&mut self) {
        self.lib.result_limit = (self.lib.result_limit + 60).min(600);
        self.lib.search_cache.clear();
        self.hub_search();
    }

    pub fn hub_refresh(&mut self) {
        self.lib.search_cache.clear();
        self.lib.detail_cache.clear();
        match self
            .lib
            .detail
            .as_ref()
            .map(|d| (d.id.clone(), d.revision.clone()))
        {
            Some((id, revision)) => self.hub_open(&id, Some(&revision), None),
            None => self.hub_search(),
        }
    }

    /// `ModelLibrary.open(_:revision:preferredVariant:)`.
    pub fn hub_open(&mut self, repo: &str, revision: Option<&str>, preferred: Option<&str>) {
        self.hub_open_from(repo, revision, preferred, false)
    }

    #[cfg(test)]
    pub fn lib_detail_op(&self) -> Option<String> {
        self.lib.detail_op.as_ref().map(|(op, ..)| op.clone())
    }

    /// `openFromLink`: the search is cleared and the repository opened as a link.
    pub fn hub_open_link(&mut self, link: &crate::deep_link::Link) {
        self.lib.query = TextEdit::new("");
        self.hub_open_from(
            &link.repo.clone(),
            link.revision.clone().as_deref(),
            None,
            true,
        );
    }

    /// `refuseLink`: why a `trellis://` link was refused, on the search page.
    pub fn hub_refuse_link(&mut self, message: String) {
        let previous = self.lib.detail_op.take().map(|(op, ..)| op);
        self.lib.cancel(previous.as_deref());
        self.lib.loading_detail = false;
        self.lib.detail = None;
        self.lib.linked_repo = None;
        self.lib.link_open = false;
        self.lib.error = Some(message);
    }

    fn hub_open_from(
        &mut self,
        repo: &str,
        revision: Option<&str>,
        preferred: Option<&str>,
        from_link: bool,
    ) {
        if !from_link
            && !self
                .lib
                .linked_repo
                .as_ref()
                .is_some_and(|l| l.to_lowercase() == repo.to_lowercase())
        {
            self.lib.linked_repo = None
        }
        self.lib.link_open = from_link;
        let previous = self.lib.detail_op.take().map(|(op, ..)| op);
        self.lib.cancel(previous.as_deref());
        self.lib.loading_detail = true;
        self.lib.error = None;
        let now = self.clock;
        self.lib.expire_caches(now);
        let key = format!("{repo}@{}", revision.unwrap_or("auto"));
        if let Some(cached) = self.lib.detail_cache.get(&key).cloned() {
            self.hub_show(cached, preferred.map(String::from));
            return;
        }
        let op = self.lib.next_op("details");
        let mut args = vec!["hub".into(), "details".into(), repo.to_string()];
        if let Some(r) = revision {
            args.extend(["--revision".into(), r.to_string()])
        }
        self.run_hub(&op, args, false);
        self.lib.detail_op = Some((op, key, preferred.map(String::from)));
    }

    fn hub_show(&mut self, value: HubDetails, preferred: Option<String>) {
        if let Some(p) = &preferred
            && !value.variants.iter().any(|v| &v.id == p)
        {
            self.lib.error = Some(invalid_response());
            self.lib.loading_detail = false;
            return;
        }
        if std::mem::take(&mut self.lib.link_open) {
            let support = crate::deep_link::support(
                &value
                    .variants
                    .iter()
                    .map(|v| v.preview.as_ref().map(|p| p.architecture_supported))
                    .collect::<Vec<_>>(),
            );
            if let Some(refusal) = crate::deep_link::refusal(support, &value.id) {
                return self.hub_refuse_link(refusal);
            }
            self.lib.linked_repo = Some(value.id.clone());
        }
        self.lib.variant_id = preferred
            .or_else(|| value.variants.first().map(|v| v.id.clone()))
            .unwrap_or_default();
        self.lib.free_disk = crate::storage::free_disk();
        self.lib.detail = Some(value);
        self.lib.loading_detail = false;
    }

    /// `selectRecommendedChoice`: another quantization of the same card.
    pub fn hub_choose(&mut self, repo: &str) {
        let Some(current) = self.lib.detail.as_ref().map(|d| d.id.clone()) else {
            return;
        };
        if let Some(c) = recommended_choices(&current).iter().find(|c| c.id == repo) {
            self.hub_open(c.id, Some(c.revision), Some(""))
        }
    }

    pub fn hub_back(&mut self) {
        let previous = self.lib.detail_op.take().map(|(op, ..)| op);
        self.lib.cancel(previous.as_deref());
        self.lib.loading_detail = false;
        self.lib.detail = None;
        self.lib.linked_repo = None;
        self.lib.link_open = false;
        self.lib.error = None;
        self.lib.searched_text = Some(self.lib.query.text.clone());
    }

    // MARK: downloads

    /// `ModelLibrary.download(studio:)`: the selected variant at the commit shown.
    pub fn hub_download(&mut self) {
        if self.lib.downloading.is_some() {
            return;
        }
        let (Some(detail), Some(variant)) = (
            self.lib.detail.clone(),
            self.lib.selected_variant().cloned(),
        ) else {
            return;
        };
        self.lib.free_disk = crate::storage::free_disk();
        if let Some(reason) = variant.refusal(self.lib.free_disk) {
            self.lib.error = Some(reason.into());
            return;
        }
        let args = vec![
            "hub".into(),
            "download".into(),
            detail.id.clone(),
            "--revision".into(),
            detail.commit.clone(),
            "--folder".into(),
            variant.id,
        ];
        self.start_download(&detail.id, variant.size_bytes, args);
    }

    /// `ModelLibrary.resume`.
    pub fn hub_resume(&mut self, id: &str) {
        let Some(job) = self.lib.pending.iter().find(|j| j.id == id).cloned() else {
            return;
        };
        if crate::storage::free_disk().is_some_and(|free| {
            crate::guidance::insufficient_space(job.size_bytes, job.retained_bytes, free)
        }) {
            self.lib.error = Some(disk_shortage().into());
            return;
        }
        self.start_download(
            &job.repo,
            job.size_bytes,
            vec!["hub".into(), "resume".into(), job.id],
        );
    }

    fn start_download(&mut self, repo: &str, size: i64, args: Vec<String>) {
        if self.lib.downloading.is_some()
            || self.lib.discarding.is_some()
            || self.lib.install.working()
        {
            return;
        }
        self.lib.downloading = Some(repo.to_string());
        self.lib.last_repo = Some(repo.to_string());
        self.lib.progress = Progress::new(size as f64);
        self.lib.status = DownloadStatus::Transferring;
        self.lib.message = None;
        let op = self.lib.next_op("download");
        self.run_hub(&op, args, true);
        self.lib.download_op = Some(op);
        self.storage_changed();
    }

    /// The pause button (`cancelDownload`): the engine keeps what it has; the download says
    /// it is paused once its process is gone.
    pub fn hub_pause(&mut self) {
        let op = self.lib.download_op.clone();
        if let Some(op) = op
            && let Some(h) = self.lib.handles.get(&op)
        {
            h.cancel()
        }
    }

    fn download_finished(&mut self) {
        self.lib.downloading = None;
        self.lib.download_op = None;
        self.refresh_pending();
        self.storage_changed();
    }

    /// `refreshPending`: every answer is applied, as the app's independent tasks are.
    pub fn refresh_pending(&mut self) {
        let op = self.lib.next_op("pending");
        self.run_hub(
            &op,
            vec!["hub".into(), "pending".into(), String::new()],
            false,
        );
    }

    // MARK: account

    /// `ModelLibrary.authenticate(token:)`: the token goes on standard input, never as an argument.
    pub fn hub_authenticate(&mut self, token: Option<String>) {
        let op = self
            .lib
            .next_op(if token.is_some() { "login" } else { "logout" });
        let args = vec![
            "hub".into(),
            "auth".into(),
            if token.is_some() { "login" } else { "logout" }.into(),
        ];
        if self.accel.dry_run {
            return;
        }
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let input = token
            .map(|t| format!("{t}\n").into_bytes())
            .unwrap_or_default();
        let h = engine::run_command_with_input(op.clone(), args, input, &inbox);
        self.lib.handles.insert(op, h);
    }

    /// The Settings field's Sign in: a plausible token only, then the field empties.
    pub fn hub_sign_in(&mut self) {
        let token = self.settings.hf_token.text.clone();
        if !plausible_sign_in_token(&token) {
            return;
        }
        self.hub_authenticate(Some(token));
        self.settings.hf_token = TextEdit::new("");
    }

    pub fn hub_sign_out(&mut self) {
        self.hub_authenticate(None);
        self.settings.hf_token = TextEdit::new("");
    }

    // MARK: import

    /// `importModelFolder` / `relocateModel`: a folder picker, then `mlxl3 register`.
    pub fn import_model_folder(&mut self, replacing: Option<String>) {
        if self.accel.dry_run || self.lib.install.working() || self.generating() {
            return;
        }
        #[cfg(target_os = "macos")]
        if let Some(path) = crate::macos::pick_folder(l("Importer", "Import"), false) {
            self.register_model_folder(&path, replacing)
        }
        #[cfg(not(target_os = "macos"))]
        let _ = replacing;
    }

    /// `registerModelFolder`: registered under a clean name (or the relocated model's), then
    /// selected and loaded.
    pub fn register_model_folder(&mut self, path: &str, replacing: Option<String>) {
        if self.generating() {
            return;
        }
        let raw = folder_name(path);
        let name = replacing.unwrap_or_else(|| folder_model_name(path));
        if name.is_empty() {
            self.lib.install = Install::Failed(
                l(
                    "Le dossier n’a pas de nom utilisable.",
                    "The folder has no usable name.",
                )
                .into(),
            );
            return;
        }
        self.lib.install = Install::Working(ls(
            format!("Validation de {raw}…"),
            format!("Validating {raw}…"),
        ));
        let op = self.lib.next_op("register");
        self.run_hub(
            &op,
            vec![
                "register".into(),
                name.clone(),
                path.to_string(),
                "--force".into(),
            ],
            false,
        );
        self.lib.register_op = Some((op, name));
    }

    // MARK: commands

    fn run_hub(&mut self, op: &str, args: Vec<String>, lines: bool) {
        if self.accel.dry_run {
            return;
        }
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let h = engine::run_command(op.to_string(), args, lines, &inbox);
        self.lib.handles.insert(op.to_string(), h);
    }

    /// A `hub:` command's progress line.
    pub fn hub_progress(
        &mut self,
        op: &str,
        completed: Option<f64>,
        total: Option<f64>,
        phase: Option<&str>,
    ) {
        if self.lib.download_op.as_deref() != Some(op) || self.lib.downloading.is_none() {
            return;
        }
        let (c, t) = (
            completed.unwrap_or(self.lib.progress.completed),
            total.unwrap_or(self.lib.progress.total),
        );
        let now = self.clock;
        self.lib.progress.update(c, t, now, phase);
    }

    /// A `hub:` command stopped by its handle.
    pub fn hub_cancelled(&mut self, op: &str) {
        self.lib.handles.remove(op);
        if self.lib.download_op.as_deref() == Some(op) {
            self.lib.status = DownloadStatus::Paused;
            self.lib.message = Some(
                l(
                    "Téléchargement suspendu. Relance la même variante pour reprendre.",
                    "Download paused. Download the same variant again to resume.",
                )
                .into(),
            );
            self.download_finished();
        }
    }

    /// A `hub:` command's result. Returns false for an operation that is not the library's.
    pub fn hub_done(&mut self, op: &str, result: Result<Vec<u8>, String>) -> bool {
        if !op.starts_with("hub:") {
            return false;
        }
        self.lib.handles.remove(op);
        let kind = op.split(':').nth(1).unwrap_or_default();
        match kind {
            "search" => {
                let Some((_, text)) = self.lib.search_op.take_if(|(o, _)| o == op) else {
                    return true;
                };
                match result.and_then(|b| {
                    serde_json::from_slice::<Vec<HubModel>>(&b).map_err(|_| invalid_response())
                }) {
                    Ok(values) => {
                        if self.lib.search_cache.len() >= 30 {
                            self.lib.search_cache.clear()
                        }
                        self.lib.search_cache.insert(text, values.clone());
                        self.lib.results = values;
                    }
                    Err(e) => self.lib.error = Some(e),
                }
                self.lib.searching = false;
            }
            "details" => {
                let Some((_, key, preferred)) = self.lib.detail_op.take_if(|(o, ..)| o == op)
                else {
                    return true;
                };
                match result.and_then(|b| {
                    serde_json::from_slice::<HubDetails>(&b).map_err(|_| invalid_response())
                }) {
                    Ok(value) => {
                        if self.lib.detail_cache.len() >= 20 {
                            self.lib.detail_cache.clear()
                        }
                        self.lib.detail_cache.insert(key, value.clone());
                        self.hub_show(value, preferred);
                    }
                    // A link that fails must not leave the previous repository's page on screen.
                    Err(e) if self.lib.link_open => self.hub_refuse_link(e),
                    Err(e) => {
                        self.lib.error = Some(e);
                        self.lib.loading_detail = false
                    }
                }
            }
            "download" => {
                if self.lib.download_op.as_deref() != Some(op) {
                    return true;
                }
                self.download_done(result);
                self.download_finished();
            }
            "pending" => match result.and_then(|b| {
                serde_json::from_slice::<Vec<PendingDownload>>(&b).map_err(|_| invalid_response())
            }) {
                Ok(pending) => {
                    if pending != self.lib.pending {
                        self.lib.pending = pending;
                        self.storage_changed()
                    }
                }
                Err(e) => self.lib.error = Some(e),
            },
            "login" | "logout" => match result {
                Ok(_) => {
                    self.lib.auth_message = Some(
                        if kind == "login" {
                            l("Connecté à Hugging Face", "Signed in to Hugging Face")
                        } else {
                            l("Déconnecté", "Signed out")
                        }
                        .into(),
                    );
                    self.hub_refresh();
                }
                Err(e) => self.lib.auth_message = Some(e),
            },
            "register" => {
                let Some((_, name)) = self.lib.register_op.take_if(|(o, _)| o == op) else {
                    return true;
                };
                match result {
                    Ok(_) => {
                        self.switch_sampling_model(Some(name.clone()));
                        let name = self.model_label(&name);
                        self.lib.install = Install::Succeeded(ls(
                            format!("{name} est prêt."),
                            format!("{name} is ready."),
                        ));
                        self.refresh_models_with(true);
                    }
                    Err(e) => self.lib.install = Install::Failed(e),
                }
                self.storage_changed();
            }
            _ => self.storage_command_done(op, result),
        }
        true
    }

    fn download_done(&mut self, result: Result<Vec<u8>, String>) {
        #[derive(Deserialize)]
        struct Installed {
            #[serde(rename = "type")]
            kind: String,
            model: Option<LocalModel>,
        }
        let model = result.and_then(|b| {
            let event: Installed = serde_json::from_slice(&b).map_err(|_| invalid_response())?;
            match event.model {
                Some(m) if event.kind == "installed" => Ok(m),
                _ => Err(invalid_response()),
            }
        });
        match model {
            Ok(model) => {
                let total = self.lib.progress.total;
                let now = self.clock;
                self.lib.progress.update(total, total, now, None);
                self.lib.status = DownloadStatus::Complete;
                self.notify_task_finished("download");
                self.lib.message = Some(if is_decision_folder(&model.path) {
                    ls(
                        format!("{} ajouté. Chargez-le dans le mode Décision.", model.name),
                        format!("{} added. Load it in the Decision mode.", model.name),
                    )
                } else {
                    ls(
                        format!("{} ajouté à la bibliothèque.", model.name),
                        format!("{} added to your library.", model.name),
                    )
                });
                self.refresh_models_with(false);
            }
            Err(e) => {
                self.lib.status = DownloadStatus::Failed;
                self.lib.message = Some(e)
            }
        }
    }

    /// The decision models among those just listed (`decision.refresh(registered:)`).
    pub fn note_decision_models(&mut self) {
        self.lib.decision_paths = self
            .models
            .iter()
            .filter(|m| is_decision_folder(&m.path))
            .map(|m| m.path.clone())
            .collect();
    }
}

/// `statusDescription` of the downloads button, for VoiceOver.
pub fn status_description(lib: &Library) -> String {
    match lib.status {
        DownloadStatus::Idle => l("Aucun téléchargement", "No downloads").into(),
        DownloadStatus::Transferring => match lib.progress.fraction() {
            Some(f) => {
                let p = percent(f);
                ls(format!("En cours, {p}"), format!("In progress, {p}"))
            }
            None => l("En cours", "In progress").into(),
        },
        DownloadStatus::Paused => l("En pause", "Paused").into(),
        DownloadStatus::Complete => l("Terminé", "Complete").into(),
        DownloadStatus::Failed => l("Interrompu", "Interrupted").into(),
    }
}

/// `DownloadProgressCard.title`.
pub fn card_title(lib: &Library) -> &'static str {
    match lib.status {
        DownloadStatus::Complete => l("Terminé", "Complete"),
        DownloadStatus::Paused => l("En pause", "Paused"),
        DownloadStatus::Failed => l("Interrompu", "Interrupted"),
        _ => match lib.progress.phase {
            Phase::Download => l("Téléchargement", "Downloading"),
            Phase::Verify => l("Vérification", "Verifying"),
            Phase::Publication => l("Publication", "Publishing"),
            Phase::Install => l("Installation", "Installing"),
            Phase::Processing => l("Préparation", "Preparing"),
        },
    }
}

/// `DownloadProgressCard.volume`: Go/Mo with 2 and 1 decimals, in the system's number format.
pub fn volume(bytes: f64) -> String {
    if bytes >= 1_000_000_000.0 {
        return format!("{} {}", number(bytes / 1_000_000_000.0, 2), l("Go", "GB"));
    }
    format!("{} {}", number(bytes / 1_000_000.0, 1), l("Mo", "MB"))
}

/// `.percent.precision(.fractionLength(0))`.
pub fn percent(fraction: f64) -> String {
    #[cfg(target_os = "macos")]
    {
        crate::macos::format_percent(fraction)
    }
    #[cfg(not(target_os = "macos"))]
    {
        format!("{}%", (fraction * 100.0).round())
    }
}

/// `.number.precision(.fractionLength(n))`.
pub fn number(value: f64, digits: usize) -> String {
    #[cfg(target_os = "macos")]
    {
        crate::macos::format_number(value, digits)
    }
    #[cfg(not(target_os = "macos"))]
    {
        format!("{value:.digits$}")
    }
}

/// `ByteCountFormatter.string(fromByteCount:countStyle: .file)`.
pub fn byte_count(bytes: i64) -> String {
    #[cfg(target_os = "macos")]
    {
        crate::macos::format_byte_count(bytes)
    }
    #[cfg(not(target_os = "macos"))]
    {
        format!("{:.2} GB", bytes as f64 / 1e9)
    }
}

/// `Int.formatted()`: grouped digits.
pub fn count(value: i64) -> String {
    number(value as f64, 0)
}

/// `ModelAdvice`: how the weights compare with the Mac's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    Comfortable,
    Tight,
    Exceeds,
    Unknown,
}

pub fn fit(weights: i64, memory: u64) -> Fit {
    if weights <= 0 || memory == 0 {
        return Fit::Unknown;
    }
    let ratio = weights as f64 / memory as f64;
    if ratio < 0.55 {
        Fit::Comfortable
    } else if ratio < 0.75 {
        Fit::Tight
    } else {
        Fit::Exceeds
    }
}

pub fn fit_message(fit: Fit) -> &'static str {
    match fit {
        Fit::Comfortable => l(
            "Poids compatibles avec le budget conseillé ; prévoir aussi le cache et le contexte.",
            "Weights fit the suggested budget; also allow for cache and context.",
        ),
        Fit::Tight => l(
            "Marge réduite : préférer un contexte court ou une quantification plus petite.",
            "Limited headroom: prefer a shorter context or a smaller quantization.",
        ),
        Fit::Exceeds => l(
            "Poids trop proches de la RAM totale : une variante plus petite est conseillée.",
            "Weights are too close to total RAM: a smaller variant is recommended.",
        ),
        Fit::Unknown => l(
            "Taille inconnue : budget mémoire non estimé.",
            "Unknown size: memory budget not estimated.",
        ),
    }
}

/// `ModelAdviceView`'s numbers: the tokens planned, the cache, and the estimate it judges.
pub struct Advice {
    pub tokens: u64,
    pub cache: Option<f64>,
    pub estimate: f64,
    pub weights: i64,
}

pub fn advice(size_bytes: i64, preview: Option<&HubModelPreview>, context: u64) -> Advice {
    let tokens = context.min(preview.and_then(|p| p.maximum_context).unwrap_or(context));
    let cache = preview.and_then(|p| {
        p.kv_bytes_per_token
            .map(|kv| kv as f64 * tokens as f64 + p.recurrent_bytes.unwrap_or(0) as f64)
    });
    let estimate = size_bytes.max(0) as f64 + cache.unwrap_or(0.0);
    let cap = (i64::MAX / 2) as f64;
    let weights = if size_bytes > 0 {
        estimate.min(cap) as i64
    } else {
        0
    };
    Advice {
        tokens,
        cache,
        estimate,
        weights,
    }
}

/// `ProcessInfo.physicalMemory`.
pub fn physical_memory() -> u64 {
    let mut size: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let name = c"hw.memsize";
    // SAFETY: `hw.memsize` is a 64-bit integer; `size` and `len` describe its buffer.
    let ok = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut size as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    } == 0;
    if ok { size } else { 0 }
}

// MARK: model card (`ModelCardRenderer`)

pub const CARD_MAXIMUM_BYTES: usize = 256_000;

/// `ModelCardRenderer.content`: the README without its Hugging Face metadata block.
pub fn card_content(source: &str) -> String {
    let mut normalized = source.replace("\r\n", "\n");
    if normalized.starts_with('\u{feff}') {
        normalized.remove(0);
    }
    let lines: Vec<&str> = normalized.split('\n').collect();
    let is_rule = |l: &str| l.trim_matches(|c: char| c == ' ' || c == '\t') == "---";
    if lines.first().is_none_or(|l| !is_rule(l)) {
        return normalized;
    }
    let Some(end) = (1..lines.len()).find(|&i| is_rule(lines[i])) else {
        return normalized;
    };
    if end <= 1 {
        return normalized;
    }
    let keyed = lines[1..end].iter().any(|line| {
        let Some(colon) = line.find(':') else {
            return false;
        };
        let key = line[..colon].trim_matches(|c: char| c == ' ' || c == '\t');
        !key.is_empty()
            && key
                .chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
    });
    if !keyed {
        return normalized;
    }
    lines[end + 1..].join("\n").trim_matches('\n').to_string()
}

/// `ModelCardRenderer.baseURL`: links resolve against the repository at its commit.
pub fn card_base_url(repo: &str, commit: &str) -> Option<String> {
    let parts: Vec<&str> = repo.split('/').collect();
    let allowed = |s: &str| {
        s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    if parts.len() != 2
        || !parts
            .iter()
            .all(|p| !p.is_empty() && *p != "." && *p != ".." && allowed(p))
    {
        return None;
    }
    if commit.len() != 40
        || !commit
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    Some(format!(
        "https://huggingface.co/{}/{}/resolve/{commit}/",
        parts[0], parts[1]
    ))
}

/// `ModelCardRenderer.externalURL`: only web links leave the app.
pub fn card_external_url(url: &str) -> Option<String> {
    let (scheme, rest) = url.split_once(':')?;
    if !matches!(scheme.to_ascii_lowercase().as_str(), "http" | "https") {
        return None;
    }
    let authority = rest
        .strip_prefix("//")?
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    Some(url.to_string())
}

/// A link in the card as the web view would follow it: absolute, or resolved against the
/// repository's files at its commit.
pub fn card_link(href: &str, base: &str) -> Option<String> {
    // A URL with a scheme (RFC 3986: a letter, then letters, digits, `+`, `-`, `.`) stands on
    // its own; only http(s) leaves the app, as `externalURL`.
    let scheme = href.split_once(':').is_some_and(|(s, _)| {
        let mut c = s.chars();
        c.next().is_some_and(|f| f.is_ascii_alphabetic())
            && c.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    });
    if scheme {
        return card_external_url(href);
    }
    if let Some(rest) = href.strip_prefix("//") {
        return card_external_url(&format!("https://{rest}"));
    }
    if href.starts_with('#') {
        return None;
    }
    let path = href.trim_start_matches("./");
    if let Some(rooted) = path.strip_prefix('/') {
        return card_external_url(&format!("https://huggingface.co/{rooted}"));
    }
    card_external_url(&format!("{base}{path}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hub_models_decode_their_access_mode_as_the_app_does() {
        let decode = |g: &str| {
            serde_json::from_str::<HubModel>(&format!(
                r#"{{"id":"a/b","downloads":3,"likes":1{g}}}"#
            ))
            .map(|m| m.gated)
            .ok()
        };
        assert_eq!(decode(""), Some(false));
        assert_eq!(decode(r#","gated":null"#), Some(false));
        assert_eq!(decode(r#","gated":true"#), Some(true));
        for mode in ["auto", "manual", "true"] {
            assert_eq!(
                decode(&format!(r#","gated":"{mode}""#)),
                Some(true),
                "{mode}"
            )
        }
        assert_eq!(decode(r#","gated":"false""#), Some(false));
        assert_eq!(decode(r#","gated":"maybe""#), None);
        assert_eq!(decode(r#","gated":1"#), None);
        assert!(
            serde_json::from_str::<HubModel>(r#"{"id":"a/b","downloads":1.5,"likes":1}"#).is_err(),
            "a fractional count is refused"
        );
        assert!(serde_json::from_str::<HubModel>(r#"{"id":"a/b","likes":1}"#).is_err());
    }

    #[test]
    fn progress_measures_only_new_bytes_over_half_a_second() {
        let mut p = Progress::new(100.0);
        assert_eq!(p.fraction(), Some(0.0));
        p.update(10.0, 100.0, 1.0, None);
        assert_eq!(p.bytes_per_second, None, "one sample is not a rate");
        p.update(20.0, 100.0, 1.4, Some("download"));
        assert_eq!(p.bytes_per_second, None, "under half a second");
        p.update(30.0, 100.0, 1.5, None);
        assert_eq!(p.bytes_per_second, Some(40.0));
        p.update(5.0, 100.0, 2.5, None);
        assert_eq!(
            (p.bytes_per_second, p.completed),
            (None, 5.0),
            "a restart forgets the rate"
        );
        p.update(50.0, 100.0, f64::NAN, None);
        assert_eq!(p.completed, 5.0, "invalid values are ignored");
        p.update(100.0, 100.0, 4.0, Some("verify"));
        assert_eq!(
            (p.phase, p.fraction(), p.bytes_per_second),
            (Phase::Verify, None, None)
        );
        p.update(100.0, 100.0, 5.0, Some("sideways"));
        assert_eq!(p.phase, Phase::Processing);
        assert_eq!(Progress::new(f64::INFINITY).total, 0.0);
        assert_eq!(Progress::new(-3.0).fraction(), None);
        let mut q = Progress::new(10.0);
        q.update(20.0, 10.0, 0.0, None);
        assert_eq!(q.fraction(), Some(1.0), "never past the end");
    }

    #[test]
    fn imported_folders_get_a_clean_name() {
        assert_eq!(
            folder_model_name("/m/Qwen3.6 35B (EXL3) 4bpw"),
            "Qwen3.6-35B-EXL3-4bpw"
        );
        assert_eq!(folder_model_name("/m/..é model--"), "model");
        assert_eq!(folder_model_name("/m/ééé/"), "");
        assert_eq!(folder_model_name("/m/a_b.c-d"), "a_b.c-d");
        assert_eq!(folder_name("/"), "/");
    }

    #[test]
    fn model_cards_drop_their_metadata_and_resolve_links_at_the_commit() {
        assert_eq!(
            card_content("\u{feff}---\r\nlicense: mit\r\n---\r\n\r\n# Title\n\n"),
            "# Title"
        );
        assert_eq!(
            card_content("---\n---\n# T"),
            "---\n---\n# T",
            "an empty block is content"
        );
        assert_eq!(
            card_content("---\nno keys here\n---\n# T"),
            "---\nno keys here\n---\n# T"
        );
        assert_eq!(card_content(" ---\n a-b : 1\n---  \nbody"), "body");
        assert_eq!(
            card_content("---\nlicense: mit\nno end"),
            "---\nlicense: mit\nno end"
        );
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let base = card_base_url("org/repo.v1", commit).unwrap();
        assert_eq!(
            base,
            format!("https://huggingface.co/org/repo.v1/resolve/{commit}/")
        );
        assert_eq!(card_base_url("org/../x", commit), None);
        assert_eq!(card_base_url("org/re po", commit), None);
        assert_eq!(card_base_url("org/repo", &commit.to_uppercase()), None);
        assert_eq!(
            card_link("docs/a.md", &base).unwrap(),
            format!("{base}docs/a.md")
        );
        assert_eq!(card_link("https://user@evil.example/", &base), None);
        assert_eq!(card_link("javascript:alert(1)", &base), None);
        assert_eq!(card_link("JavaScript:alert(1)", &base), None);
        assert_eq!(card_link("mailto:a@b.c", &base), None);
        assert_eq!(card_link("file:///etc/passwd", &base), None);
        assert_eq!(
            card_link("//cdn.example/x.png", &base).as_deref(),
            Some("https://cdn.example/x.png")
        );
        assert_eq!(
            card_link("/org/other", &base).as_deref(),
            Some("https://huggingface.co/org/other")
        );
        assert_eq!(
            card_link("a:b/c.md", &base).as_deref(),
            None,
            "a scheme, not a path"
        );
        assert_eq!(
            card_link("https://arxiv.org/abs/1", &base).as_deref(),
            Some("https://arxiv.org/abs/1")
        );
    }

    #[test]
    fn advice_judges_weights_and_cache_against_memory() {
        assert_eq!(fit(0, 16), Fit::Unknown);
        assert_eq!(fit(54, 100), Fit::Comfortable);
        assert_eq!(fit(55, 100), Fit::Tight);
        assert_eq!(fit(75, 100), Fit::Exceeds);
        let preview = HubModelPreview {
            model_type: Some("x".into()),
            architecture_supported: true,
            maximum_context: Some(2048),
            kv_bytes_per_token: Some(10),
            recurrent_bytes: Some(5),
        };
        let a = advice(1000, Some(&preview), 4096);
        assert_eq!((a.tokens, a.cache, a.weights), (2048, Some(20485.0), 21485));
        let b = advice(0, None, 4096);
        assert_eq!((b.cache, b.weights), (None, 0));
        assert!(physical_memory() > 1_000_000_000);
    }

    #[test]
    fn every_quantization_choice_opens_its_own_card() {
        assert_eq!(recommended_choices("0xzknw/LFM3-1.7B-EXL3-4bpw").len(), 3);
        assert!(recommended_choices("turboderp/Qwen3.8-27B-exl3").is_empty());
        let all: Vec<&Recommended> = FAMILIES.iter().flat_map(|(_, m)| m.iter()).collect();
        assert_eq!(
            all.len(),
            18,
            "Mistral, 4 LFM, 2 Decision, 5 Qwen, Inkling, MiniCPM and 4 native format cards"
        );
        let nano = all.iter().find(|m| m.id == NEMO).unwrap();
        assert_eq!(nano.title, "Mistral 5 Nano");
        assert_eq!(nano.revision, "9ae5d759dc913e1477eb2f6b006c8bad473cc962");
        assert_eq!(nano.preferred_variant, Some(""));
        for m in &all {
            assert_eq!(m.revision.len(), 40, "{}", m.id);
            assert!(
                m.choices.is_empty() || m.choices[0].id == m.id,
                "{} leads with itself",
                m.id
            );
        }
    }
}

#[cfg(test)]
mod flow_tests {
    use super::*;
    use crate::engine::Event;

    fn state() -> State {
        let mut s = State::default();
        s.accel.dry_run = true;
        s.page = Page::Models;
        s
    }
    fn ok(v: &str) -> Result<Vec<u8>, String> {
        Ok(v.as_bytes().to_vec())
    }
    fn tick_after(s: &mut State, seconds: f64) -> Option<f64> {
        s.clock += seconds;
        s.models_tick()
    }
    fn details(id: &str, variants: &[(&str, i64)]) -> String {
        let v: Vec<String> = variants
            .iter()
            .map(|(id, size)| format!(r#"{{"id":"{id}","label":"{id}","size_bytes":{size}}}"#))
            .collect();
        format!(
            r#"{{"id":"{id}","revision":"main","commit":"{c}","branches":["main"],"variants":[{}],"readme":"","gated":false,"downloads":1,"likes":0}}"#,
            v.join(","),
            c = "0".repeat(40)
        )
    }

    #[test]
    fn a_search_waits_300_ms_and_only_the_latest_query_answers() {
        let mut s = state();
        s.lib.tab = Tab::Hub;
        s.lib.query = TextEdit::new("qwen");
        s.hub_search();
        assert!(s.lib.searching && s.lib.search_op.is_none());
        let left = tick_after(&mut s, 0.1).unwrap();
        assert!((left - 0.2).abs() < 1e-9, "{left}");
        assert!(tick_after(&mut s, 0.2).is_none());
        let (first, text) = s.lib.search_op.clone().unwrap();
        assert_eq!(text, "qwen");
        // Typing again: the first answer no longer counts.
        s.lib.query = TextEdit::new("lfm ");
        s.models_tick();
        assert!(s.lib.search_op.is_none(), "the edit restarted the wait");
        tick_after(&mut s, 0.3);
        let (second, text) = s.lib.search_op.clone().unwrap();
        assert_eq!(text, "lfm", "trimmed");
        s.apply(Event::InstallDone {
            op: first,
            result: ok(r#"[{"id":"a/stale","downloads":1,"likes":0}]"#),
        });
        assert!(s.lib.results.is_empty() && s.lib.searching);
        s.apply(Event::InstallDone {
            op: second.clone(),
            result: ok(r#"[{"id":"a/lfm","downloads":1,"likes":0}]"#),
        });
        assert_eq!(s.lib.results.len(), 1);
        assert!(!s.lib.searching);
        // The same query again comes from the cache for two minutes, then from the engine.
        s.lib.results.clear();
        s.hub_search();
        tick_after(&mut s, 0.3);
        assert!(s.lib.search_op.is_none() && s.lib.results.len() == 1);
        s.clock += 121.0;
        s.hub_search();
        tick_after(&mut s, 0.3);
        assert!(
            s.lib
                .search_op
                .as_ref()
                .is_some_and(|(op, _)| *op != second)
        );
        // A broken answer is the app's error, not results.
        let op = s.lib.search_op.clone().unwrap().0;
        s.apply(Event::InstallDone {
            op,
            result: ok("not json"),
        });
        assert_eq!(s.lib.error.as_deref(), Some(invalid_response().as_str()));
    }

    #[test]
    fn more_results_grow_by_60_up_to_600() {
        let mut s = state();
        for _ in 0..20 {
            s.hub_more_results()
        }
        assert_eq!(s.lib.result_limit, 600);
    }

    #[test]
    fn details_open_the_preferred_variant_or_refuse() {
        let mut s = state();
        s.hub_open("a/b", Some("main"), Some("missing"));
        let op = s.lib.detail_op.clone().unwrap().0;
        s.apply(Event::InstallDone {
            op,
            result: ok(&details("a/b", &[("", 10), ("4bpw", 5)])),
        });
        assert!(s.lib.detail.is_none() && !s.lib.loading_detail);
        assert_eq!(s.lib.error.as_deref(), Some(invalid_response().as_str()));
        s.hub_open("a/b", Some("main"), Some("4bpw"));
        assert!(s.lib.detail.is_some(), "the cache answers at once");
        assert_eq!(s.lib.variant_id, "4bpw");
        s.hub_open("a/c", None, None);
        let op = s.lib.detail_op.clone().unwrap().0;
        s.apply(Event::InstallDone {
            op,
            result: ok(&details("a/c", &[("", 10)])),
        });
        assert_eq!(
            (
                s.lib.detail.as_ref().unwrap().id.as_str(),
                s.lib.variant_id.as_str()
            ),
            ("a/c", ""),
            "the root folder is the empty id"
        );
        s.hub_back();
        assert!(s.lib.detail.is_none());
    }

    fn downloading(s: &mut State) -> String {
        s.hub_open("org/m", Some("main"), None);
        // The second time, the cached card answers without a command.
        if let Some((op, ..)) = s.lib.detail_op.clone() {
            s.apply(Event::InstallDone {
                op,
                result: ok(&details("org/m", &[("", 1000)])),
            })
        }
        s.hub_download();
        s.lib.download_op.clone().unwrap()
    }

    #[test]
    fn native_format_cards_open_the_pinned_variant_for_download() {
        for (format, folder) in [
            ("QTIP", ""),
            ("GLQ", ""),
            ("EXLR8", "manifests/exlr8-manifest-bit235.json"),
            ("FITQ", ""),
        ] {
            let card = FAMILIES
                .iter()
                .flat_map(|(_, cards)| cards.iter())
                .find(|m| m.format == format)
                .unwrap();
            let mut s = state();
            s.hub_open(card.id, Some(card.revision), card.preferred_variant);
            let (op, _, preferred) = s.lib.detail_op.clone().unwrap();
            assert_eq!(preferred.as_deref(), Some(folder));
            let mut response: serde_json::Value =
                serde_json::from_str(&details(card.id, &[("other", 2), (folder, 100)])).unwrap();
            response["commit"] = card.revision.into();
            s.apply(Event::InstallDone {
                op,
                result: ok(&response.to_string()),
            });
            assert_eq!(s.lib.variant_id, folder);
            s.hub_download();
            assert_eq!(s.lib.downloading.as_deref(), Some(card.id));
        }
    }

    #[test]
    fn two_bpw_choices_open_the_pinned_v2_and_keep_the_sampling_presets() {
        for (title, repo, revision, legacy) in [
            (
                "Qwen4",
                "Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB",
                "9dbd905998147feb5f9ffb3bb1f794cbd6d842a1",
                "Qwen4-35B-A3B-EXL3-2.0bpw",
            ),
            (
                "Cyber-Frost",
                "Mia-AiLab/Cyber-Frost-35B-EXL3-v2-12GB",
                "148b467512ca5fe8b8704c3901cf480af968c8d0",
                "Cyber-Frost-35B-EXL3-2.0bpw",
            ),
        ] {
            let card = FAMILIES
                .iter()
                .flat_map(|(_, models)| models.iter())
                .find(|m| m.title == title)
                .unwrap();
            assert_eq!(
                (card.id, card.revision, card.preferred_variant),
                (repo, revision, Some(""))
            );
            let choices = recommended_choices(card.id);
            assert_eq!(choices.len(), 6);
            assert_eq!(
                (choices[0].id, choices[0].revision, choices[0].label),
                (repo, revision, "2.0 bpw · v2")
            );
            let mut s = state();
            s.lib.detail =
                Some(serde_json::from_str(&details(choices[1].id, &[("", 123)])).unwrap());
            s.hub_choose(repo);
            let (op, key, folder) = s.lib.detail_op.clone().unwrap();
            assert_eq!(
                (key, folder.as_deref()),
                (format!("{repo}@{revision}"), Some(""))
            );
            let mut result: serde_json::Value =
                serde_json::from_str(&details(repo, &[("", 456)])).unwrap();
            result["commit"] = serde_json::json!(revision);
            s.apply(Event::InstallDone {
                op,
                result: ok(&result.to_string()),
            });
            s.hub_download();
            assert_eq!(s.lib.downloading.as_deref(), Some(repo));
            let installed = format!("/models/{}-0123abcd", repo.rsplit('/').next().unwrap());
            let presets = crate::presets::presets("local alias", &installed);
            assert_eq!(presets.len(), 2);
            assert_eq!(presets, crate::presets::presets(legacy, ""));
        }
    }

    #[test]
    fn a_download_reports_progress_and_ends_in_the_library() {
        let mut s = state();
        let op = downloading(&mut s);
        assert_eq!(s.lib.status, DownloadStatus::Transferring);
        // A second one waits for the first.
        s.lib.pending = vec![PendingDownload {
            id: "p".into(),
            repo: "x/y".into(),
            size_bytes: 1,
            retained_bytes: 0,
        }];
        s.hub_resume("p");
        assert_eq!(s.lib.download_op.as_deref(), Some(op.as_str()));
        // Progress lines of the library's command reach the card, not the accelerations.
        s.clock = 1.0;
        s.apply(Event::InstallProgress {
            op: op.clone(),
            completed: Some(250.0),
            total: Some(1000.0),
            phase: Some("download".into()),
        });
        assert_eq!(s.lib.progress.fraction(), Some(0.25));
        s.apply(Event::InstallProgress {
            op: "hub:download:999".into(),
            completed: Some(900.0),
            total: None,
            phase: None,
        });
        assert_eq!(s.lib.progress.completed, 250.0, "another command's line");
        let installed = r#"{"type":"installed","model":{"name":"m","path":"/nowhere/m"}}"#;
        s.apply(Event::InstallDone {
            op: op.clone(),
            result: ok(installed),
        });
        assert_eq!(s.lib.status, DownloadStatus::Complete);
        assert_eq!(
            s.lib.message.as_deref(),
            Some("m ajouté à la bibliothèque.")
        );
        assert!(s.lib.downloading.is_none() && s.lib.download_op.is_none());
        assert_eq!(s.lib.progress.fraction(), Some(1.0));
        assert!(!s.models_autoload, "the list is read again without loading");
    }

    #[test]
    fn a_stopped_download_is_paused_and_a_failed_one_says_why() {
        let mut s = state();
        let op = downloading(&mut s);
        s.apply(Event::InstallCancelled { op });
        assert_eq!(s.lib.status, DownloadStatus::Paused);
        assert!(
            s.lib
                .message
                .as_deref()
                .unwrap()
                .starts_with("Téléchargement suspendu")
        );
        assert!(s.lib.downloading.is_none());
        let op = downloading(&mut s);
        s.apply(Event::InstallDone {
            op: op.clone(),
            result: Err("disk full".into()),
        });
        assert_eq!(
            (s.lib.status, s.lib.message.as_deref()),
            (DownloadStatus::Failed, Some("disk full"))
        );
        // An answer that is not an installation is not one.
        let op = downloading(&mut s);
        s.apply(Event::InstallDone {
            op,
            result: ok(r#"{"type":"progress"}"#),
        });
        assert_eq!(s.lib.status, DownloadStatus::Failed);
        // Another command's cancellation leaves the download alone.
        let op = downloading(&mut s);
        s.apply(Event::InstallCancelled {
            op: "hub:search:1".into(),
        });
        assert_eq!(
            (s.lib.status, s.lib.download_op.as_deref()),
            (DownloadStatus::Transferring, Some(op.as_str()))
        );
    }

    #[test]
    fn interrupted_downloads_follow_every_answer() {
        let mut s = state();
        s.refresh_pending();
        s.refresh_pending();
        let first = format!("hub:pending:{}", s.lib.serial - 1);
        let second = format!("hub:pending:{}", s.lib.serial);
        s.apply(Event::InstallDone {
            op: second,
            result: ok(r#"[{"id":"p","repo":"a/b","size_bytes":10,"retained_bytes":4}]"#),
        });
        assert_eq!(s.lib.pending.len(), 1);
        s.apply(Event::InstallDone {
            op: first,
            result: ok("[]"),
        });
        assert!(s.lib.pending.is_empty(), "as the app's independent tasks");
    }

    #[test]
    fn sign_in_takes_a_plausible_token_only_and_clears_the_field() {
        let mut s = state();
        s.settings.hf_token = TextEdit::new("not-a-token");
        let serial = s.lib.serial;
        s.hub_sign_in();
        assert_eq!(s.lib.serial, serial, "nothing ran");
        assert_eq!(s.settings.hf_token.text, "not-a-token");
        s.settings.hf_token = TextEdit::new("hf_abc");
        s.hub_sign_in();
        assert_eq!(s.settings.hf_token.text, "");
        let op = format!("hub:login:{}", s.lib.serial);
        s.apply(Event::InstallDone {
            op,
            result: ok("{}"),
        });
        assert_eq!(
            s.lib.auth_message.as_deref(),
            Some("Connecté à Hugging Face")
        );
        s.hub_sign_out();
        let op = format!("hub:logout:{}", s.lib.serial);
        s.apply(Event::InstallDone {
            op,
            result: Err("network".into()),
        });
        assert_eq!(s.lib.auth_message.as_deref(), Some("network"));
        assert!(
            !plausible_sign_in_token(&format!("hf_{}", "a".repeat(3998))),
            "4001 characters"
        );
        assert!(
            plausible_sign_in_token(&format!("hf_{}", "a".repeat(3997))),
            "4000 characters"
        );
        assert!(
            plausible_sign_in_token(&format!("hf_{}", "é".repeat(3997))),
            "characters, not bytes"
        );
    }

    #[test]
    fn decision_models_stay_out_of_chat() {
        let dir = std::env::temp_dir().join(format!("mlxl3-rune-decision-{}", std::process::id()));
        let d1 = dir.join("d1");
        std::fs::create_dir_all(&d1).unwrap();
        std::fs::write(d1.join("config.json"), r#"{"d1_attention":{}}"#).unwrap();
        std::fs::write(d1.join("quantization_config.json"), "{}").unwrap();
        let mut s = state();
        s.autoload = false;
        let m = |name: &str, path: &std::path::Path| LocalModel {
            name: name.into(),
            path: path.display().to_string(),
            model_type: String::new(),
            format: String::new(),
            bits: None,
            size_bytes: 0,
            size: String::new(),
            modules: 0,
            installation_id: None,
        };
        s.ws.model = Some("d1".into());
        s.apply(Event::Models(Ok(vec![
            m("d1", &d1),
            m("chat", &dir.join("chat")),
        ])));
        assert_eq!(s.ws.model.as_deref(), Some("chat"));
        assert_eq!(
            s.chat_models().map(|m| m.name.as_str()).collect::<Vec<_>>(),
            ["chat"]
        );
        assert!(s.is_decision_model(&s.models[0]));
        s.open_in_decision("chat");
        assert_eq!(s.page, Page::Models, "not a decision model");
        s.open_in_decision("d1");
        assert_eq!(s.page, Page::Decision);
        // Only a decision model left: nothing is selected for chat.
        s.apply(Event::Models(Ok(vec![m("d1", &d1)])));
        assert_eq!(s.ws.model, None);
        // An incomplete folder is not one.
        std::fs::remove_file(d1.join("quantization_config.json")).unwrap();
        assert!(!is_decision_folder(&d1.display().to_string()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_page_opens_on_the_library_and_hub_searches_once_empty() {
        let mut s = state();
        s.page = Page::Agent;
        s.lib.tab = Tab::Hub;
        s.open_models();
        assert_eq!((s.page, s.lib.tab), (Page::Models, Tab::Library));
        s.models_tab(Tab::Hub);
        assert!(s.lib.searching && s.lib.search_due.is_some());
        s.lib.results = vec![HubModel {
            id: "a/b".into(),
            downloads: 0,
            likes: 0,
            gated: false,
        }];
        s.lib.search_due = None;
        s.lib.searching = false;
        s.models_tab(Tab::Library);
        s.models_tab(Tab::Hub);
        assert!(!s.lib.searching, "results already shown");
        s.close_models();
        assert_eq!(s.page, Page::Agent);
    }
}

#[test]
fn preflight_rejects_known_mismatches_and_checks_the_remaining_download() {
    let mut v = HubVariant {
        id: String::new(),
        label: String::new(),
        size_bytes: 100,
        preview: None,
    };
    assert!(v.refusal(None).is_none());
    assert!(v.refusal(Some(100)).is_none());
    assert!(v.refusal(Some(99)).is_some());
    assert!(!crate::guidance::insufficient_space(100, 30, 70));
    assert!(crate::guidance::insufficient_space(100, -1, 99));
    v.preview = Some(
        serde_json::from_value(
            serde_json::json!({"model_type":"unknown","architecture_supported":false}),
        )
        .unwrap(),
    );
    assert!(v.refusal(Some(101)).is_some());
    v.preview.as_mut().unwrap().architecture_supported = true;
    assert_eq!(v.refusal(Some(101)), None);
}
