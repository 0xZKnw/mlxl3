//! Hugging Face catalogue and resumable model/draft transfers.
use anyhow::{Context, Result, bail, ensure};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::{
        fs::{OpenOptionsExt, PermissionsExt},
        process::{CommandExt, ExitStatusExt},
    },
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

const API: &str = "https://huggingface.co/api";
#[cfg(test)]
const DFLASH_REPO: &str = "incoai/Qwen3.6-35B-A3B-Splash";
#[cfg(test)]
const DFLASH_COMMIT: &str = "0f4714b2db37b5f3c42a10de07281e74f88e4adc";
const DFLASH_FILES: [&str; 7] = [
    "draft/layer-0.bin",
    "draft/layer-1.bin",
    "draft/layer-2.bin",
    "draft/layer-3.bin",
    "draft/layer-4.bin",
    "draft/layer-5.bin",
    "draft/model.bin",
];

/// FEAT-2026-11-25-INK2M-DFLASH2-APP: `incoai/Inkling-2-Mini-DFlash2` at `ManagedDraft::Inkling2.revision()`.
const DFLASH_INKLING_PINNED: [(&str, u64, &str); 2] = [
    (
        "config.json",
        1311,
        "d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa",
    ),
    (
        "model.safetensors",
        989_975_616,
        "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee",
    ),
];

const DFLASH_FLASH_PINNED: [(&str, u64, &str); 2] = [
    (
        "config.json",
        1236,
        "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9",
    ),
    (
        "model.safetensors",
        1_206_140_008,
        "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f",
    ),
];

const DFLASH_MOE_PINNED: [(&str, u64, &str); 7] = [
    (
        "draft/layer-0.bin",
        34324480,
        "6e49b64d9448bf9965826d6c92badcd40c3321a7b86066c25b7c30852cc4c5b9",
    ),
    (
        "draft/layer-1.bin",
        34324480,
        "755ef7fcf8107c3a2cd5bd24e96ad726aa06174f72d628413e32fa7b7d8ffdda",
    ),
    (
        "draft/layer-2.bin",
        34324480,
        "126cedd11a4b13febc299df0101a096dd6f6761e86bc0ac5db1dc6f2f78c31c1",
    ),
    (
        "draft/layer-3.bin",
        34324480,
        "d96490a76307408fc2d2e42d86481f3061b04a2289193d2e8face84531b68f9e",
    ),
    (
        "draft/layer-4.bin",
        34324480,
        "92103acb13eb656fc46220f07bdc4f1da0233fed8b27ab5f2877544f1147bd93",
    ),
    (
        "draft/layer-5.bin",
        34324480,
        "2de274812de6d8cdf8bdfb2b6edd43da1b7b4b82e5ffe7316e36d6d50404600d",
    ),
    (
        "draft/model.bin",
        273498112,
        "532f9ca34fd57b0d042f79232bea70770c28e23d69eeb2293a46e9640959926f",
    ),
];

const DFLASH_DENSE_PINNED: [(&str, u64, &str); 6] = [
    (
        "draft/layer-0.bin",
        187449344,
        "48250072cd0c121ec449b67a53bb98c73d16135d5d9a7d0366b49b7e4573a29b",
    ),
    (
        "draft/layer-1.bin",
        187449344,
        "b8f1b37e71e25f4cb3ac32d34d4e81be2e0634210cdb64bbee945413e511a664",
    ),
    (
        "draft/layer-2.bin",
        187449344,
        "f232403c4ef212c6e53abe03f0e48aaac355d3612384dd103e29274b5bbe25db",
    ),
    (
        "draft/layer-3.bin",
        187449344,
        "12acda893bc646c02b162ddf09a3af45babc73cf45975974ecc007cf14b05127",
    ),
    (
        "draft/layer-4.bin",
        187449344,
        "db6683f4f30da4639163428fc39e87440e96dc9a3e4dcc617a8ed44ed3701e1f",
    ),
    (
        "draft/model.bin",
        328794112,
        "5cb77c477c32faab66918fe505c96ba5b9d311e91eb519281f54cb9c5bb3a4f2",
    ),
];

fn pinned_dflash_files(
    family: crate::dflash::Family,
) -> &'static [(&'static str, u64, &'static str)] {
    match family {
        crate::dflash::Family::Qwen36Moe => &DFLASH_MOE_PINNED,
        crate::dflash::Family::Qwen38Dense => &DFLASH_DENSE_PINNED,
    }
}

const MTP_MOE_FILES: [(&str, u64, &str); 2] = [
    (
        "config.json",
        3180,
        "7b38a336fa246a285ee23cc990351989bf2ee6c040506a2b793ee24e463f35a7",
    ),
    (
        "model.safetensors",
        475130833,
        "77fbc6594cdd830cae89e0b693f18278dd0a7a7c5749fd33d4bc5817dbb91bad",
    ),
];
const MTP_DENSE_FILES: [(&str, u64, &str); 2] = [
    (
        "config.json",
        3804,
        "16094efa6177985ab3725a9d6d61d6ab248b71e4b42a114efddcdb2aaddc0a55",
    ),
    (
        "model.safetensors",
        238934137,
        "76663c101e7e8ea9c0ae17bcb95183cd7f733ce424c912b8b264a7b1c48e4cc6",
    ),
];

/// The target and tokenizer are never downloaded by this operation.
pub fn download_mtp(
    kind: crate::mtp::ManagedHead,
    mut progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    let (repo, commit, files) = match kind {
        crate::mtp::ManagedHead::Qwen36Moe => (
            "mlx-community/Qwen3.6-35B-A3B-MTP-4bit",
            "0295b81421bf4d0fccca9a7c0fcfb1418dda3516",
            MTP_MOE_FILES,
        ),
        crate::mtp::ManagedHead::Qwen38Dense => (
            "mlx-community/Qwen3.8-27B-MTP-4bit",
            "b643c01b6d3b094e325edb6ebd832e16c486c575",
            MTP_DENSE_FILES,
        ),
    };
    let root = managed_drafts_path()?;
    fs::create_dir_all(&root)?;
    let root = root.canonicalize()?;
    let destination = root.join(
        repo.rsplit('/')
            .next()
            .context("missing MTP package name")?,
    );
    let regular = |path: &Path| {
        !path
            .symlink_metadata()
            .is_ok_and(|m| m.file_type().is_symlink())
    };
    ensure!(regular(&destination), "invalid MTP destination");
    let verified = |directory: &Path| -> Result<bool> {
        for (name, size, hash) in files {
            let file = directory.join(name);
            if !regular(&file)
                || !file
                    .metadata()
                    .is_ok_and(|m| m.is_file() && m.len() == size)
                || !sha256_matches(&file, hash)?
            {
                return Ok(false);
            }
        }
        crate::mtp::inspect(directory)?;
        Ok(true)
    };
    if destination.exists() && verified(&destination)? {
        return Ok(destination);
    }
    let downloads = root.join(".downloads");
    ensure!(regular(&downloads), "invalid MTP downloads directory");
    fs::create_dir_all(&downloads)?;
    let stage = downloads.join(format!("mtp-{commit}"));
    ensure!(regular(&stage), "invalid MTP staging directory");
    fs::create_dir_all(&stage)?;
    let lock_path = downloads.join(format!("mtp-{commit}.lock"));
    ensure!(regular(&lock_path), "invalid MTP download lock");
    let lock = OpenOptions::new()
        .create(true)
        .append(true)
        .open(lock_path)?;
    lock.try_lock_exclusive()
        .context("MTP head is already downloading")?;
    let cancelled = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(&cancelled))?;
    let total = files.iter().map(|(_, size, _)| size).sum();
    for (name, size, hash) in files {
        let file = stage.join(name);
        ensure!(regular(&file), "invalid MTP staging file");
        if file.metadata().is_ok_and(|m| m.len() == size) && sha256_matches(&file, hash)? {
            continue;
        }
        if file.metadata().is_ok_and(|m| m.len() >= size) {
            fs::remove_file(&file)?;
        }
        download_file(
            &format!("https://huggingface.co/{repo}/resolve/{commit}/{name}?download=true"),
            &file,
            &cancelled,
            || progress(directory_bytes(&stage).min(total), total),
        )?;
        ensure!(
            file.metadata()?.len() == size && sha256_matches(&file, hash)?,
            "MTP head integrity check failed for {name}"
        );
    }
    ensure!(verified(&stage)?, "MTP staging verification failed");
    if destination.exists() {
        fs::rename(
            &destination,
            root.join(format!(".invalid-mtp-{commit}-{}", std::process::id())),
        )?;
    }
    fs::rename(&stage, &destination)?;
    progress(total, total);
    Ok(destination)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelSummary {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub gated: Value,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Variant {
    pub id: String,
    pub label: String,
    pub size_bytes: u64,
    pub preview: Option<ModelPreview>,
    #[serde(skip_serializing)]
    pub files: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelPreview {
    pub model_type: Option<String>,
    pub architecture_supported: bool,
    pub maximum_context: Option<u64>,
    pub kv_bytes_per_token: Option<u64>,
    pub recurrent_bytes: Option<u64>,
}

pub fn kv_bytes_per_token(layers: u64, heads: u64, dimension: u64) -> Option<u64> {
    layers
        .checked_mul(heads)?
        .checked_mul(dimension)?
        .checked_mul(4)
}

pub(crate) fn model_type_supported(model_type: Option<&str>) -> bool {
    matches!(
        model_type,
        Some(
            "llama"
                | "qwen3"
                | "qwen3_5"
                | "qwen3_5_moe"
                | "qwen4_moe"
                | "lfm2"
                | "lfm2_moe"
                | "lfm3"
                | "lfm3_vl"
                | "lfm3_omni"
                | "gemma4"
                | "bailing_hybrid"
                | "inkling2_loop"
                | "minicpm5_moe"
        )
    )
}

/// Whether a `config.json` carries the quantizer's own EXL3 summary: the only EXL3 marker of a
/// release that ships no `quantization_config.json` (Mia-AiLab's Qwen4 builds).
fn embedded_exl3(config: &Value) -> bool {
    config["quantization_config"]["quant_method"] == "exl3"
}

fn embedded_trellis(config: &Value) -> bool {
    embedded_exl3(config)
        || crate::checkpoint::is_affine(&config["quantization_config"])
        || crate::checkpoint::is_affine(&config["quantization"])
        || config["quantization_config"]["quant_method"] == "fitq"
        || config["quip_params"]["codebook"] == "bitshift"
        || (config["quantization_config"]["quant_method"] == "glq"
            && config["quantization_config"]["codebook"] == "trellis")
}

fn model_preview(config: &Value) -> ModelPreview {
    let text = config.get("text_config").unwrap_or(config);
    let model_type = config["model_type"].as_str().map(str::to_owned);
    // Only the Nano text checkpoint has an adapter. Do not advertise Flash
    // or other Large 5 formats through the generic architecture allowlist.
    let nano = model_type.as_deref() == Some("mistral_large5")
        && text["hidden_size"] == 3072
        && text["num_hidden_layers"] == 40
        && embedded_exl3(config);
    let architecture_supported = nano || model_type_supported(model_type.as_deref());
    let qwen_cache = || -> Option<(u64, u64)> {
        let kinds = text["layer_types"].as_array()?;
        if kinds.len() as u64 != text["num_hidden_layers"].as_u64()?
            || !kinds
                .iter()
                .all(|kind| matches!(kind.as_str(), Some("full_attention" | "linear_attention")))
        {
            return None;
        }
        let full = kinds
            .iter()
            .filter(|kind| **kind == "full_attention")
            .count() as u64;
        let linear = kinds.len() as u64 - full;
        let kv = kv_bytes_per_token(
            full,
            text["num_key_value_heads"].as_u64()?,
            text["head_dim"].as_u64()?,
        )?;
        if linear == 0 {
            return Some((kv, 0));
        }
        let key_heads = text["linear_num_key_heads"].as_u64()?;
        let value_heads = text["linear_num_value_heads"].as_u64()?;
        let key_dim = text["linear_key_head_dim"].as_u64()?;
        let value_dim = text["linear_value_head_dim"].as_u64()?;
        let recurrence = value_heads
            .checked_mul(key_dim)?
            .checked_mul(value_dim)?
            .checked_mul(4)?;
        let conv_dim = key_heads
            .checked_mul(key_dim)?
            .checked_mul(2)?
            .checked_add(value_heads.checked_mul(value_dim)?)?;
        let conv = text["linear_conv_kernel_dim"]
            .as_u64()?
            .checked_sub(1)?
            .checked_mul(conv_dim)?
            .checked_mul(2)?;
        Some((kv, recurrence.checked_add(conv)?.checked_mul(linear)?))
    };
    // MiniCPM5: every layer is full attention with an F16 K/V cache and no recurrent state.
    let dense_cache = || -> Option<(u64, u64)> {
        let heads = text["num_key_value_heads"].as_u64()?;
        let dimension = match text["head_dim"].as_u64() {
            Some(dimension) => dimension,
            None => text["hidden_size"]
                .as_u64()?
                .checked_div(text["num_attention_heads"].as_u64()?)?,
        };
        Some((
            kv_bytes_per_token(text["num_hidden_layers"].as_u64()?, heads, dimension)?,
            0,
        ))
    };
    let cache = match model_type.as_deref() {
        // Qwen4 MoE adds 1/32 of its K/V bytes as compressed indexer keys; not counted here.
        Some("qwen3_5" | "qwen3_5_moe" | "qwen4_moe") => qwen_cache(),
        Some("minicpm5_moe") => dense_cache(),
        _ => None,
    };
    ModelPreview {
        model_type,
        architecture_supported,
        maximum_context: if nano {
            Some(2048)
        } else {
            text["max_position_embeddings"]
                .as_u64()
                .filter(|value| *value > 0)
        },
        kv_bytes_per_token: cache.map(|value| value.0),
        recurrent_bytes: cache.map(|value| value.1),
    }
}

#[derive(Debug, Serialize)]
pub struct Details {
    pub id: String,
    pub revision: String,
    pub commit: String,
    pub branches: Vec<String>,
    pub variants: Vec<Variant>,
    pub readme: String,
    pub gated: bool,
    pub downloads: u64,
    pub likes: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PendingDownload {
    pub id: String,
    pub repo: String,
    pub commit: String,
    pub folder: String,
    pub name: String,
    pub destination: String,
    pub size_bytes: u64,
    #[serde(default)]
    pub retained_bytes: u64,
}

#[derive(Deserialize)]
struct RepoFile {
    rfilename: String,
    #[serde(default)]
    size: u64,
    lfs: Option<LfsFile>,
    #[serde(default, rename = "blobId")]
    blob_id: Option<String>,
}

/// The LFS oid hashes the payload; a Git blob oid hashes its length-prefixed content.
/// Metadata must come from the same resolved commit as the download URL.

#[derive(Debug, PartialEq, Eq)]
enum ContentIdentityRejection {
    MissingBlob,
    Invalid,
}

/// Allocation-free core of `RepoFile::content_identity`: an LFS SHA-256 wins
/// over the Git blob id, and the chosen hash must be 64 (LFS) or 40 (Git) hex digits.
fn checked_content_identity<'a>(
    lfs_sha256: Option<&'a str>,
    blob_id: Option<&'a str>,
) -> std::result::Result<(&'a str, bool), ContentIdentityRejection> {
    let (hash, lfs) = match lfs_sha256 {
        Some(hash) => (hash, true),
        None => (blob_id.ok_or(ContentIdentityRejection::MissingBlob)?, false),
    };
    if hash.len() == if lfs { 64 } else { 40 } && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        Ok((hash, lfs))
    } else {
        Err(ContentIdentityRejection::Invalid)
    }
}

impl RepoFile {
    fn content_identity(&self) -> Result<(&str, bool)> {
        match checked_content_identity(
            self.lfs.as_ref().map(|lfs| lfs.sha256.as_str()),
            self.blob_id.as_deref(),
        ) {
            Ok(identity) => Ok(identity),
            Err(ContentIdentityRejection::MissingBlob) => bail!("missing Git blob identity"),
            Err(ContentIdentityRejection::Invalid) => bail!("invalid checkpoint content identity"),
        }
    }

    fn matches(&self, path: &Path, cancelled: &AtomicBool) -> Result<bool> {
        use sha2::Digest;
        check_download_cancelled(cancelled)?;
        let (expected, lfs) = self.content_identity()?;
        let mut file = File::open(path)?;
        if file.metadata()?.len() != self.size {
            return Ok(false);
        }
        let mut sha256 = sha2::Sha256::new();
        let mut sha1 = sha1::Sha1::new();
        if !lfs {
            sha1.update(format!("blob {}\0", self.size).as_bytes());
        }
        let mut bytes = [0u8; 64 * 1024];
        let mut remaining = self.size;
        while remaining != 0 {
            check_download_cancelled(cancelled)?;
            let limit = remaining.min(bytes.len() as u64) as usize;
            let read = file.read(&mut bytes[..limit])?;
            if read == 0 {
                return Ok(false);
            }
            if lfs {
                sha256.update(&bytes[..read]);
            } else {
                sha1.update(&bytes[..read]);
            }
            remaining -= read as u64;
        }
        // Reject growth during validation as well as truncated data.
        if file.read(&mut bytes[..1])? != 0 {
            return Ok(false);
        }
        check_download_cancelled(cancelled)?;
        let actual = if lfs {
            format!("{:x}", sha256.finalize())
        } else {
            format!("{:x}", sha1.finalize())
        };
        Ok(actual.eq_ignore_ascii_case(expected))
    }
}

fn check_download_cancelled(cancelled: &AtomicBool) -> Result<()> {
    ensure!(!cancelled.load(Ordering::Relaxed), "download cancelled");
    Ok(())
}

/// Returns true only for a fully verified file. Retain only shorter partials
/// for curl resume; corrupt complete and oversized files must start over.
fn prepare_checkpoint_file(file: &RepoFile, path: &Path, cancelled: &AtomicBool) -> Result<bool> {
    check_download_cancelled(cancelled)?;
    file.content_identity()?;
    match fs::metadata(path) {
        Ok(metadata) => {
            if metadata.len() == file.size && file.matches(path, cancelled)? {
                return Ok(true);
            }
            if metadata.len() >= file.size {
                fs::remove_file(path)?;
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(false)
}

fn ensure_checkpoint_file(
    url: &str,
    file: &RepoFile,
    target: &Path,
    cancelled: &AtomicBool,
    mut report: impl FnMut(&str),
) -> Result<()> {
    report("verify");
    if prepare_checkpoint_file(file, target, cancelled)? {
        return Ok(());
    }
    report("download");
    download_file_bounded(
        url,
        target,
        cancelled,
        || report("download"),
        Some(file.size),
    )?;
    report("verify");
    ensure!(
        file.matches(target, cancelled)?,
        "downloaded file content identity mismatch"
    );
    Ok(())
}

/// Rename is the commit point. Cancellation after it does not undo a successful
/// publication; callers must reconcile registration, never roll it back after an
/// ambiguous error.
fn publish_checkpoint(assembled: &Path, destination: &Path, cancelled: &AtomicBool) -> Result<()> {
    publish_checkpoint_with_sync(assembled, destination, cancelled, |parent| {
        File::open(parent)?.sync_all()?;
        Ok(())
    })
}

fn publish_checkpoint_with_sync(
    assembled: &Path,
    destination: &Path,
    cancelled: &AtomicBool,
    mut sync: impl FnMut(&Path) -> Result<()>,
) -> Result<()> {
    check_download_cancelled(cancelled)?;
    fs::rename(assembled, destination)?;
    sync(destination.parent().context("destination has no parent")?)?;
    sync(assembled.parent().context("assembly has no parent")?)?;
    Ok(())
}

#[derive(Deserialize)]
struct LfsFile {
    sha256: String,
}

#[derive(Deserialize)]
struct RepoInfo {
    id: String,
    sha: String,
    #[serde(default)]
    gated: Value,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default)]
    siblings: Vec<RepoFile>,
}

#[derive(Deserialize)]
struct Reference {
    name: String,
}

#[derive(Deserialize)]
struct References {
    #[serde(default)]
    branches: Vec<Reference>,
    #[serde(default)]
    tags: Vec<Reference>,
}

fn encode(value: &str) -> String {
    value.bytes().fold(String::new(), |mut out, byte| {
        if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
        out
    })
}

fn token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .filter(|value| !value.is_empty())
        .or_else(|| {
            crate::registry::expand_home(std::path::Path::new("~/.cache/huggingface/token"))
                .ok()
                .and_then(|path| std::fs::read_to_string(path).ok())
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        })
}

fn get(url: &str, limit: usize) -> Result<Vec<u8>> {
    let mut command = Command::new("/usr/bin/curl");
    command
        .args(["-fsSL", "--max-time", "30", "--max-filesize"])
        .arg(limit.to_string())
        .arg(url)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let access = url
        .starts_with("https://huggingface.co/")
        .then(token)
        .flatten();
    if let Some(token) = &access {
        ensure!(
            token.starts_with("hf_") && token.bytes().all(|byte| byte.is_ascii_graphic()),
            "invalid Hugging Face token"
        );
    }
    if access.is_some() {
        command.args(["--config", "-"]).stdin(Stdio::piped());
    }
    let mut child = command
        .spawn()
        .context("starting the system HTTPS client")?;
    if let (Some(token), Some(mut input)) = (access, child.stdin.take()) {
        ensure!(
            token.starts_with("hf_") && token.bytes().all(|byte| byte.is_ascii_graphic()),
            "invalid Hugging Face token"
        );
        writeln!(input, "header = \"Authorization: Bearer {token}\"")?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        bail!(
            "Hugging Face request failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    ensure!(
        output.stdout.len() <= limit,
        "Hugging Face response is too large"
    );
    Ok(output.stdout)
}

fn get_json<T: for<'de> Deserialize<'de>>(url: &str, limit: usize) -> Result<T> {
    serde_json::from_slice(&get(url, limit)?).context("invalid Hugging Face response")
}

fn managed_models_path() -> Result<PathBuf> {
    match std::env::var_os("MLXL3_MODELS_DIR").filter(|path| !path.is_empty()) {
        Some(path) => crate::registry::expand_home(Path::new(&path)),
        None => crate::registry::expand_home(Path::new(
            "~/Library/Application Support/io.mlxl3.desktop/Models",
        )),
    }
}

pub(crate) fn managed_drafts_path() -> Result<PathBuf> {
    Ok(managed_models_path()?
        .parent()
        .context("managed models directory has no parent")?
        .join("Drafts"))
}

fn dflash_files(info: &RepoInfo, family: crate::dflash::Family) -> Result<Vec<(&str, u64, &str)>> {
    ensure!(
        info.sha == family.revision(),
        "DFlash draft revision changed"
    );
    let mut result = Vec::with_capacity(7);
    for name in DFLASH_FILES
        .into_iter()
        .filter(|name| family.layers() == 6 || *name != "draft/layer-5.bin")
    {
        let file = info
            .siblings
            .iter()
            .find(|file| file.rfilename == name)
            .with_context(|| format!("DFlash draft file {name} is missing"))?;
        let hash = file
            .lfs
            .as_ref()
            .context("DFlash draft has no LFS checksum")?
            .sha256
            .as_str();
        ensure!(
            file.size > 0 && hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "invalid DFlash draft metadata"
        );
        result.push((file.rfilename.as_str(), file.size, hash));
    }
    Ok(result)
}

fn sha256_matches(path: &Path, expected: &str) -> Result<bool> {
    let output = Command::new("/usr/bin/shasum")
        .args(["-a", "256"])
        .arg(path)
        .output()
        .context("checking DFlash draft checksum")?;
    ensure!(output.status.success(), "DFlash checksum check failed");
    Ok(output
        .stdout
        .get(..64)
        .is_some_and(|hash| hash.eq_ignore_ascii_case(expected.as_bytes())))
}

/// Download the packed draft only, never Splash's target weights.
pub fn download_dflash(
    family: crate::dflash::Family,
    progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    download_managed_dflash(crate::dflash::ManagedDraft::Packed(family), progress)
}

/// Flash uses the raw BF16 ABI; it is not a packed 35B/27B draft.
pub fn download_flash_dflash(progress: impl FnMut(u64, u64)) -> Result<PathBuf> {
    download_managed_dflash(crate::dflash::ManagedDraft::FlashNext, progress)
}

/// FEAT-2026-11-25-INK2M-DFLASH2-APP: the raw BF16 DFlash2 drafter of Inkling 2 Mini, pinned like the Flash one.
pub fn download_inkling_dflash(progress: impl FnMut(u64, u64)) -> Result<PathBuf> {
    download_managed_dflash(crate::dflash::ManagedDraft::Inkling2, progress)
}

/// The managed Inkling 2 Mini DFlash2 drafter when it is installed (its `config.json` present; the files were
/// checked against their pins when installed, and the loader validates the weights).
pub fn installed_inkling_dflash() -> Option<PathBuf> {
    let directory = managed_drafts_path()
        .ok()?
        .join(crate::dflash::ManagedDraft::Inkling2.name());
    directory.join("config.json").is_file().then_some(directory)
}

fn download_managed_dflash(
    draft: crate::dflash::ManagedDraft,
    progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    let files = match draft {
        crate::dflash::ManagedDraft::Packed(family) => pinned_dflash_files(family),
        crate::dflash::ManagedDraft::FlashNext => &DFLASH_FLASH_PINNED,
        crate::dflash::ManagedDraft::Inkling2 => &DFLASH_INKLING_PINNED,
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(&cancelled))?;
    install_dflash(
        &managed_drafts_path()?,
        draft,
        files,
        "https://huggingface.co",
        &cancelled,
        progress,
        |path| draft.inspect(path).map(|_| ()),
    )
}

fn published_dflash_matches(
    metadata: &RepoInfo,
    draft: crate::dflash::ManagedDraft,
    files: &[(&str, u64, &str)],
) -> Result<()> {
    ensure!(
        metadata.sha == draft.revision() && metadata.id == draft.repository(),
        "DFlash draft revision or repository changed"
    );
    if let crate::dflash::ManagedDraft::Packed(family) = draft {
        ensure!(
            dflash_files(metadata, family)? == files,
            "DFlash pinned checksums changed"
        );
        return Ok(());
    }
    for (name, bytes, hash) in files {
        let matches: Vec<_> = metadata
            .siblings
            .iter()
            .filter(|file| file.rfilename == *name)
            .collect();
        ensure!(
            matches.len() == 1,
            "missing or duplicate Flash draft file {name}"
        );
        let published = matches[0];
        ensure!(
            published.size == *bytes,
            "Flash draft size changed for {name}"
        );
        // config.json is a normal Git blob; both downloaded files still require SHA256.
        if let Some(lfs) = &published.lfs {
            ensure!(
                lfs.sha256 == *hash,
                "Flash draft checksum changed for {name}"
            );
        } else {
            ensure!(
                *name == "config.json",
                "Flash draft weights have no LFS checksum"
            );
        }
    }
    Ok(())
}

fn regular_draft_file(directory: &Path, name: &str) -> Result<PathBuf> {
    ensure!(safe_file(name), "unsafe DFlash filename");
    let path = directory.join(name);
    let mut parent = path.parent();
    while let Some(folder) = parent.filter(|folder| *folder != directory) {
        ensure!(
            !folder
                .symlink_metadata()
                .is_ok_and(|meta| meta.file_type().is_symlink()),
            "invalid DFlash parent directory"
        );
        parent = folder.parent();
    }
    if let Ok(metadata) = path.symlink_metadata() {
        ensure!(
            metadata.file_type().is_file(),
            "DFlash file must be regular: {name}"
        );
    }
    Ok(path)
}

fn managed_dflash_entries(
    directory: &Path,
    draft: crate::dflash::ManagedDraft,
    files: &[(&str, u64, &str)],
) -> Result<()> {
    if !matches!(draft, crate::dflash::ManagedDraft::Packed(_)) {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            ensure!(
                entry.file_type()?.is_file()
                    && files.iter().any(|(name, _, _)| entry.file_name() == *name),
                "unexpected file in managed Flash draft"
            );
        }
    } else {
        ensure!(
            !directory
                .join("draft")
                .symlink_metadata()
                .is_ok_and(|meta| meta.file_type().is_symlink()),
            "invalid DFlash draft directory"
        );
    }
    Ok(())
}

fn inspect_managed_dflash(
    directory: &Path,
    draft: crate::dflash::ManagedDraft,
    files: &[(&str, u64, &str)],
    inspect: &impl Fn(&Path) -> Result<()>,
) -> Result<()> {
    managed_dflash_entries(directory, draft, files)?;
    inspect(directory)
}

fn install_dflash(
    root: &Path,
    draft: crate::dflash::ManagedDraft,
    files: &[(&str, u64, &str)],
    host: &str,
    cancelled: &AtomicBool,
    mut progress: impl FnMut(u64, u64),
    inspect: impl Fn(&Path) -> Result<()>,
) -> Result<PathBuf> {
    ensure!(!cancelled.load(Ordering::Relaxed), "download cancelled");
    ensure!(
        !files.is_empty()
            && files.iter().all(|(name, size, hash)| safe_file(name)
                && *size > 0
                && hash.len() == 64
                && hash.bytes().all(|byte| byte.is_ascii_hexdigit())),
        "invalid DFlash pinned manifest"
    );
    fs::create_dir_all(root)?;
    let root = root.canonicalize()?;
    let destination = root.join(draft.name());
    ensure!(
        !destination
            .symlink_metadata()
            .is_ok_and(|meta| meta.file_type().is_symlink()),
        "invalid DFlash destination"
    );
    if destination.exists() {
        for (name, size, hash) in files {
            let path = regular_draft_file(&destination, name)?;
            ensure!(
                path.metadata()?.len() == *size && sha256_matches(&path, hash)?,
                "DFlash installed draft checksum or size mismatch for {name}"
            );
        }
        ensure!(!cancelled.load(Ordering::Relaxed), "download cancelled");
        inspect_managed_dflash(&destination, draft, files, &inspect)?;
        return Ok(destination);
    }
    let downloads = root.join(".downloads");
    ensure!(
        !downloads
            .symlink_metadata()
            .is_ok_and(|meta| meta.file_type().is_symlink()),
        "invalid DFlash downloads directory"
    );
    fs::create_dir_all(&downloads)?;
    let lock_path = downloads.join("dflash.lock");
    ensure!(
        !lock_path
            .symlink_metadata()
            .is_ok_and(|meta| !meta.file_type().is_file()),
        "invalid DFlash download lock"
    );
    let lock = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(lock_path)?;
    lock.try_lock_exclusive()
        .context("DFlash draft is already downloading")?;
    let stage = downloads.join(draft.revision());
    ensure!(
        !stage
            .symlink_metadata()
            .is_ok_and(|meta| meta.file_type().is_symlink()),
        "invalid DFlash staging directory"
    );
    fs::create_dir_all(&stage)?;
    ensure!(!cancelled.load(Ordering::Relaxed), "download cancelled");
    managed_dflash_entries(&stage, draft, files)?;
    let metadata_file = tempfile::NamedTempFile::new_in(&downloads)?;
    download_file_bounded(
        &format!(
            "{host}/api/models/{}/revision/{}?blobs=true",
            encode(draft.repository()),
            draft.revision()
        ),
        metadata_file.path(),
        cancelled,
        || {},
        Some(32 << 20),
    )?;
    let metadata: RepoInfo = serde_json::from_reader(File::open(metadata_file.path())?)
        .context("invalid DFlash repository metadata")?;
    published_dflash_matches(&metadata, draft, files)?;
    let total = files
        .iter()
        .try_fold(0u64, |sum, (_, size, _)| sum.checked_add(*size))
        .context("DFlash size overflow")?;
    progress(directory_bytes(&stage).min(total), total);
    for (name, size, hash) in files {
        ensure!(!cancelled.load(Ordering::Relaxed), "download cancelled");
        let path = regular_draft_file(&stage, name)?;
        if path.metadata().is_ok_and(|meta| meta.len() == *size) && sha256_matches(&path, hash)? {
            continue;
        }
        if path.metadata().is_ok_and(|meta| meta.len() >= *size) {
            fs::remove_file(&path)?;
        }
        download_file_bounded(
            &format!(
                "{host}/{}/resolve/{}/{}?download=true",
                encode(draft.repository()),
                draft.revision(),
                name
            ),
            &path,
            cancelled,
            || progress(directory_bytes(&stage).min(total), total),
            Some(*size),
        )?;
        ensure!(
            path.metadata()?.len() == *size && sha256_matches(&path, hash)?,
            "DFlash draft checksum or size mismatch for {name}"
        );
    }
    ensure!(!cancelled.load(Ordering::Relaxed), "download cancelled");
    inspect_managed_dflash(&stage, draft, files, &inspect)?;
    fs::rename(&stage, &destination)?;
    progress(total, total);
    Ok(destination)
}

fn directory_bytes(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| {
            let path = entry.path();
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => directory_bytes(&path),
                Ok(kind) if kind.is_file() => entry.metadata().map_or(0, |metadata| metadata.len()),
                _ => 0,
            }
        })
        .sum()
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let parent = path.parent().context("JSON path has no parent")?;
    fs::create_dir_all(parent)?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer_pretty(&mut temporary, value)?;
    temporary.write_all(b"\n")?;
    temporary.as_file().sync_all()?;
    temporary.persist(path).context("saving download state")?;
    File::open(parent)?.sync_all()?;
    Ok(())
}

fn download_id(repo: &str, commit: &str, folder: &str) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in repo
        .bytes()
        .chain(b"\n".iter().copied())
        .chain(commit.bytes())
        .chain(b"\n".iter().copied())
        .chain(folder.bytes())
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")[..12].to_owned()
}

fn local_name(repo: &str, folder: &str, id: &str) -> String {
    let source = format!(
        "{}{}-{}",
        repo.rsplit('/').next().unwrap_or("model"),
        if folder.is_empty() { "" } else { "-" },
        if folder.is_empty() { &id[..8] } else { folder }
    );
    let mut result = String::with_capacity(source.len());
    for character in source.chars().take(100) {
        result.push(
            if character.is_ascii_alphanumeric() || "._-".contains(character) {
                character
            } else {
                '-'
            },
        );
    }
    result
}

fn download_file(
    url: &str,
    destination: &Path,
    cancelled: &AtomicBool,
    report: impl FnMut(),
) -> Result<()> {
    download_file_bounded(url, destination, cancelled, report, None)
}

fn download_file_bounded(
    url: &str,
    destination: &Path,
    cancelled: &AtomicBool,
    mut report: impl FnMut(),
    maximum_bytes: Option<u64>,
) -> Result<()> {
    ensure!(!cancelled.load(Ordering::Relaxed), "download cancelled");
    let parent = destination
        .parent()
        .context("download path has no parent")?;
    fs::create_dir_all(parent)?;
    let mut command = Command::new("/usr/bin/curl");
    command
        .args([
            "-fsSL",
            "--retry",
            "3",
            "--retry-all-errors",
            "--connect-timeout",
            "15",
            "--continue-at",
            "-",
            "--output",
        ])
        .arg(destination)
        .arg(url)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let access = url
        .starts_with("https://huggingface.co/")
        .then(token)
        .flatten();
    if let Some(token) = &access {
        ensure!(
            token.starts_with("hf_") && token.bytes().all(|byte| byte.is_ascii_graphic()),
            "invalid Hugging Face token"
        );
    }
    if access.is_some() {
        command.args(["--config", "-"]).stdin(Stdio::piped());
    }
    if let Some(maximum_bytes) = maximum_bytes {
        #[allow(clippy::useless_conversion)] // rlim_t width varies across Unix targets.
        let limit: libc::rlim_t = maximum_bytes
            .try_into()
            .context("download limit exceeds platform range")?;
        // Limit only curl's output file, not intermediate HTTP redirect bodies.
        // SAFETY: pre_exec invokes only async-signal-safe setrlimit, using captured
        // plain integers. This changes only the child, never the host process.
        unsafe {
            command.pre_exec(move || {
                let limits = libc::rlimit {
                    rlim_cur: limit,
                    rlim_max: limit,
                };
                if libc::setrlimit(libc::RLIMIT_FSIZE, &limits) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    let mut child = command.spawn().context("starting model download")?;
    if let (Some(token), Some(mut input)) = (access, child.stdin.take()) {
        ensure!(
            token.starts_with("hf_") && token.bytes().all(|byte| byte.is_ascii_graphic()),
            "invalid Hugging Face token"
        );
        writeln!(input, "header = \"Authorization: Bearer {token}\"")?;
    }
    loop {
        if cancelled.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            bail!("download cancelled");
        }
        if let Some(status) = child.try_wait()? {
            if status.success() {
                report();
                return Ok(());
            }
            let mut error = String::new();
            if let Some(stderr) = child.stderr.take() {
                use std::io::Read;
                let _ = stderr.take(8_000).read_to_string(&mut error);
            }
            if let Some(maximum_bytes) = maximum_bytes
                && (status.signal() == Some(libc::SIGXFSZ)
                    || destination
                        .metadata()
                        .is_ok_and(|m| m.len() == maximum_bytes))
            {
                bail!(
                    "model download failed: output reached file size limit ({} bytes): {}",
                    maximum_bytes,
                    error.trim()
                );
            }
            bail!("model download failed ({status}): {}", error.trim());
        }
        report();
        thread::sleep(Duration::from_millis(150));
    }
}

fn valid_repo(repo: &str) -> bool {
    valid_repo_bytes(repo.as_bytes())
}

fn valid_repo_bytes(repo: &[u8]) -> bool {
    let mut slash = None;
    for (index, &byte) in repo.iter().enumerate() {
        if !(byte.is_ascii_alphanumeric() || b"-._/".contains(&byte)) {
            return false;
        }
        if byte == b'/' && slash.replace(index).is_some() {
            return false;
        }
    }
    slash.is_some_and(|index| index > 0 && index + 1 < repo.len())
}

pub fn search(query: &str, limit: usize) -> Result<Vec<ModelSummary>> {
    let query = query.trim();
    ensure!(query.len() <= 160, "search query is too long");
    let terms: Vec<_> = query
        .to_ascii_lowercase()
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let families = ["exl3", "qtip", "exlr8", "glq", "fitq"];
    let requested = limit.clamp(1, 600);
    let needle = terms
        .iter()
        .map(String::as_str)
        .find(|term| families.contains(term))
        .or_else(|| terms.iter().max_by_key(|t| t.len()).map(String::as_str));
    let searches = needle.map_or_else(|| families.to_vec(), |text| vec![text]);
    let mut found = Vec::new();
    let mut seen = BTreeSet::new();
    for query in searches {
        let url = format!(
            "{API}/models?search={}&sort=downloads&direction=-1&limit={}",
            encode(query),
            (requested * 3).min(600)
        );
        let matches: Vec<ModelSummary> = get_json(&url, 8 * 1024 * 1024)?;
        for model in matches {
            let id = model.id.to_ascii_lowercase();
            let tagged = |family: &str| {
                id.contains(family) || model.tags.iter().any(|t| t.eq_ignore_ascii_case(family))
            };
            if (tagged("exl3")
                || tagged("exlr8")
                || tagged("qtip")
                || tagged("fitq")
                || (tagged("glq") && tagged("trellis")))
                && terms.iter().all(|t| tagged(t))
                && seen.insert(id)
            {
                found.push(model);
            }
        }
    }
    found.sort_by(|left, right| {
        right
            .downloads
            .cmp(&left.downloads)
            .then(left.id.cmp(&right.id))
    });
    found.truncate(requested);
    Ok(found)
}

fn descriptor_label(name: &str) -> Option<Option<String>> {
    let base = name.rsplit('/').next()?;
    if base == "quantization_config.json" {
        return Some(None);
    }
    let label = base
        .strip_prefix("quantization_config")?
        .strip_suffix(".json")?
        .trim_start_matches(['.', '_', '-']);
    (!label.is_empty()).then(|| Some(label.to_owned()))
}

fn safe_file(name: &str) -> bool {
    safe_file_bytes(name.as_bytes())
}

fn safe_file_bytes(name: &[u8]) -> bool {
    if name.is_empty() || name[0] == b'/' || name.contains(&b'\\') {
        return false;
    }
    let mut start = 0;
    for end in 0..=name.len() {
        if end == name.len() || name[end] == b'/' {
            let part = &name[start..end];
            if part.is_empty() || part == b"." || part == b".." {
                return false;
            }
            start = end + 1;
        }
    }
    true
}

fn parent(name: &str) -> &str {
    name.rsplit_once('/').map_or(".", |(folder, _)| folder)
}

fn base(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

fn belongs(name: &str, label: &str) -> bool {
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    stem.match_indices(label).any(|(start, value)| {
        let end = start + value.len();
        let boundary = |byte: Option<&u8>| {
            byte.is_none_or(|byte| !byte.is_ascii_alphanumeric() && *byte != b'.')
        };
        boundary(stem.as_bytes().get(start.wrapping_sub(1))) && boundary(stem.as_bytes().get(end))
    })
}

/// Files downloaded next to the weights of their folder, never weights themselves.
const SIDECARS: [&str; 3] = [
    "ngram_embedding.safetensors",
    "mtp_hyper_connection_mixer_patch.safetensors",
    // Inkling 2 Mini ships its DSpark drafter next to the weights.
    "mtp.safetensors",
];

/// Kindling's routed Qwen4 releases have a common trunk and one calibrated
/// overlay per variant. Include both banks for mixed manifests. The loader
/// resolves the projection map inside the selected overlay at inspection time.
fn routed_exlr8_variants(files: &BTreeMap<String, u64>) -> Vec<Variant> {
    let mut shared = BTreeMap::new();
    for path in [
        "config.json",
        "dense/exlr8-dense.safetensors",
        "dense/exlr8-vocab.safetensors",
        "ple/exlr8-ple-L001.bin",
        "ple/exlr8-ple-L001.json",
        "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/chat_template.jinja",
    ] {
        if !files.contains_key(path) {
            return vec![];
        }
        shared.insert(path.to_owned(), path.to_owned());
    }
    for path in [
        "generation_config.json",
        "tokenizer_config.json",
        "tiktoken.model",
        "tokenizer-compat/tokenizer_config.json",
        "tokenizer-compat/vocab.json",
        "tokenizer-compat/merges.txt",
    ] {
        if files.contains_key(path) {
            shared.insert(path.to_owned(), path.to_owned());
        }
    }
    files
        .keys()
        .filter_map(|path| {
            let name = path
                .strip_prefix("manifests/exlr8-manifest-")?
                .strip_suffix(".safetensors")?;
            let banks: &[&str] = match name {
                "k2" => &["k2"],
                "k3" => &["k3"],
                "k4" => &["k4"],
                "k4.5" => &["k4p5"],
                "bit225" | "bit250" | "bit275" => &["k2", "k3"],
                "bit325" | "bit350" | "bit375" => &["k3", "k4"],
                "bit425" => &["k4", "k4p5"],
                _ => return None,
            };
            let mut selected = shared.clone();
            selected.insert(path.clone(), path.clone());
            for layer in 0..40 {
                for key in std::iter::once("index").chain(banks.iter().copied()) {
                    let file = format!("experts/exlr8-layer-{layer:03}.{key}.safetensors");
                    files.get(&file)?;
                    selected.insert(file.clone(), file);
                }
            }
            let size_bytes = selected
                .values()
                .try_fold(0u64, |sum, n| sum.checked_add(files[n]))?;
            Some(Variant {
                id: path.clone(),
                label: format!("EXLR8 · {name}"),
                files: selected,
                size_bytes,
                preview: None,
            })
        })
        .collect()
}

/// Canonical EXLR8 dense releases keep layer files in dense/ and can publish several selectable manifests.
fn exlr8_variants(files: &BTreeMap<String, u64>) -> Vec<Variant> {
    let dense = if files.contains_key("dense/exlr8-vocab.safetensors") {
        "dense/"
    } else if files.contains_key("exlr8-vocab.safetensors") {
        ""
    } else {
        return vec![];
    };
    if !files.contains_key("config.json") || files.keys().any(|n| n.starts_with("experts/")) {
        return vec![];
    }
    let mut shared = BTreeMap::new();
    for n in files.keys() {
        let layer = n
            .strip_prefix(dense)
            .and_then(|n| n.strip_prefix("exlr8-dense-"))
            .and_then(|n| n.strip_suffix(".safetensors"));
        if n == &format!("{dense}exlr8-vocab.safetensors")
            || layer.is_some_and(|l| l.len() >= 3 && l.bytes().all(|b| b.is_ascii_digit()))
            || (!n.contains('/')
                && (matches!(
                    n.as_str(),
                    "config.json" | "generation_config.json" | "special_tokens_map.json"
                ) || n.starts_with("tokenizer")
                    || n.starts_with("chat_template")))
        {
            shared.insert(n.clone(), n.clone());
        }
    }
    if !shared.contains_key(&format!("{dense}exlr8-dense-000.safetensors")) {
        return vec![];
    }
    let mut manifests: Vec<_> = files
        .keys()
        .filter(|n| {
            (parent(n) == "manifests" || parent(n) == ".")
                && base(n).starts_with("exlr8-manifest-")
                && (n.ends_with(".json") || n.ends_with(".safetensors"))
        })
        .map(Some)
        .collect();
    if manifests.is_empty() {
        manifests.push(None);
    }
    manifests
        .into_iter()
        .map(|m| {
            let mut selected = shared.clone();
            if let Some(m) = m {
                selected.insert(m.clone(), m.clone());
            }
            Variant {
                id: m.cloned().unwrap_or_default(),
                label: m
                    .map_or("EXLR8", |m| {
                        base(m)
                            .trim_start_matches("exlr8-manifest-")
                            .split('.')
                            .next()
                            .unwrap_or("EXLR8")
                    })
                    .to_owned(),
                size_bytes: selected.values().map(|n| files[n]).sum(),
                files: selected,
                preview: None,
            }
        })
        .collect()
}

fn fitq_variants(files: &BTreeMap<String, u64>) -> Vec<Variant> {
    let mut folders: BTreeMap<&str, Vec<&String>> = BTreeMap::new();
    for file in files.keys().filter(|n| n.ends_with(".fitq")) {
        folders.entry(parent(file)).or_default().push(file);
    }
    folders
        .into_iter()
        .filter_map(|(folder, weights)| {
            let [weight] = weights.as_slice() else {
                return None;
            };
            let selected: BTreeMap<_, _> = files
                .keys()
                .filter(|name| {
                    parent(name) == folder
                        && (*name == *weight || crate::trellis::fitq::data_sidecar(base(name)))
                })
                .map(|n| (base(n).to_owned(), n.clone()))
                .collect();
            if !["config.json", "tokenizer.json", "tokenizer_config.json"]
                .iter()
                .all(|n| selected.contains_key(*n))
            {
                return None;
            }
            Some(Variant {
                id: if folder == "." {
                    String::new()
                } else {
                    folder.to_owned()
                },
                label: "FITQ".into(),
                size_bytes: selected.values().map(|n| files[n]).sum(),
                files: selected,
                preview: None,
            })
        })
        .collect()
}

pub fn variants(files: &BTreeMap<String, u64>) -> Vec<Variant> {
    let files: BTreeMap<_, _> = files
        .iter()
        .filter(|(name, _)| safe_file(name))
        .map(|(name, size)| (name.clone(), *size))
        .collect();
    let descriptors: Vec<_> = files
        .keys()
        .filter_map(|name| descriptor_label(name).map(|label| (name, label)))
        .collect();
    // Some repositories put a packed checkpoint next to dense weights or other quantizations.
    // Folders without a separate descriptor must identify their format in their own config.
    let mut anchors: Vec<(&str, Option<&String>, &Option<String>)> = descriptors
        .iter()
        .map(|(descriptor, label)| (parent(descriptor), Some(*descriptor), label))
        .collect();
    let described: BTreeSet<_> = anchors.iter().map(|(folder, _, _)| *folder).collect();
    let standalone: BTreeSet<_> = files
        .keys()
        .filter(|name| {
            matches!(
                base(name),
                "model.safetensors.index.json" | "model.safetensors"
            )
        })
        .map(|name| parent(name))
        .filter(|folder| {
            !described.contains(folder)
                && files.contains_key(&if *folder == "." {
                    "config.json".into()
                } else {
                    format!("{folder}/config.json")
                })
        })
        .collect();
    anchors.extend(standalone.into_iter().map(|folder| (folder, None, &None)));
    let mut result = exlr8_variants(&files);
    result.extend(routed_exlr8_variants(&files));
    result.extend(fitq_variants(&files));
    for (folder, descriptor, quant_label) in anchors {
        let mut weights: Vec<_> = files
            .keys()
            .filter(|name| {
                parent(name) == folder
                    && base(name).starts_with("model")
                    && name.ends_with(".safetensors")
            })
            .filter(|name| {
                quant_label
                    .as_ref()
                    .is_none_or(|label| belongs(name, label))
            })
            .cloned()
            .collect();
        if quant_label.is_none() {
            let other: Vec<_> = descriptors
                .iter()
                .filter(|(name, label)| parent(name) == folder && label.is_some())
                .filter_map(|(_, label)| label.as_deref())
                .collect();
            weights.retain(|name| !other.iter().any(|label| belongs(name, label)));
            // Checkpoints whose shards are not named `model*` (SourceHat Qwen4: `native-model-*`,
            // `experts-k2-*`, `compact-k8-*`) list them in their index: every safetensors file of
            // the folder is then part of the weights, as `checkpoint::inspect` reads them.
            if weights.is_empty()
                && other.is_empty()
                && files.keys().any(|name| {
                    parent(name) == folder && base(name) == "model.safetensors.index.json"
                })
            {
                weights = files
                    .keys()
                    .filter(|name| {
                        parent(name) == folder
                            && name.ends_with(".safetensors")
                            && !SIDECARS.contains(&base(name))
                    })
                    .cloned()
                    .collect();
            }
        }
        if weights.is_empty() {
            continue;
        }
        let mut selected = BTreeMap::new();
        let mut ancestors = vec!["."];
        if folder != "." {
            for (index, byte) in folder.bytes().enumerate() {
                if byte == b'/' {
                    ancestors.push(&folder[..index]);
                }
            }
            ancestors.push(folder);
        }
        for ancestor in ancestors {
            for name in files.keys().filter(|name| parent(name) == ancestor) {
                let base = base(name);
                if matches!(
                    base,
                    "config.json"
                        | "tekken.json"
                        | "params.json"
                        | "generation_config.json"
                        | "merges.txt"
                        | "vocab.json"
                        | "vocab.txt"
                        | "special_tokens_map.json"
                ) || base.starts_with("tokenizer")
                    || base.starts_with("chat_template")
                    || base.starts_with("preprocessor")
                    || base.starts_with("processor")
                    || base.starts_with("LICENSE")
                    || base.starts_with("README")
                    || base.ends_with(".tiktoken")
                    || base.ends_with(".model")
                {
                    selected.insert(base.to_owned(), name.clone());
                }
            }
        }
        for name in files.keys().filter(|name| parent(name) == folder) {
            let file = base(name);
            if weights.contains(name)
                || SIDECARS.contains(&file)
                // d1 decision models read their answer temperatures from here.
                || file == "calibration.json"
                || (quant_label.is_none() && file == "model.safetensors.index.json")
            {
                selected.insert(file.to_owned(), name.clone());
            }
            if let Some(label) = quant_label.as_deref()
                && file.starts_with("config")
                && file.ends_with(".json")
                && belongs(file, label)
            {
                selected.insert("config.json".into(), name.clone());
            }
        }
        if let Some(descriptor) = descriptor {
            selected.insert("quantization_config.json".into(), descriptor.clone());
        }
        if !selected.contains_key("config.json") {
            continue;
        }
        let identity = if folder == "." {
            String::new()
        } else {
            folder.to_owned()
        };
        let id = match (quant_label, descriptor) {
            (Some(_), Some(descriptor)) => format!("{identity}#{}", base(descriptor)),
            _ => identity,
        };
        result.push(Variant {
            id,
            label: quant_label.clone().unwrap_or_else(|| {
                if folder == "." {
                    "Root".into()
                } else {
                    folder.into()
                }
            }),
            size_bytes: selected.values().filter_map(|name| files.get(name)).sum(),
            files: selected,
            preview: None,
        });
    }
    result
}

fn info(repo: &str, revision: &str) -> Result<RepoInfo> {
    ensure!(valid_repo(repo), "invalid Hugging Face repository");
    get_json(
        &format!(
            "{API}/models/{}/revision/{}?blobs=true",
            encode(repo),
            encode(revision)
        ),
        32 * 1024 * 1024,
    )
}

fn is_gated(value: &Value) -> bool {
    value
        .as_bool()
        .unwrap_or_else(|| value.as_str().is_some_and(|value| value != "false"))
}

fn preview_variants(
    variants: &mut Vec<Variant>,
    mut read_config: impl FnMut(&str) -> Option<Value>,
) {
    let mut previews = BTreeMap::new();
    variants.retain_mut(|variant| {
        let Some(path) = variant.files.get("config.json") else {
            return false;
        };
        let fitq = variant.files.keys().any(|n| n.ends_with(".fitq"));
        let described = fitq
            || variant.files.contains_key("quantization_config.json")
            || variant
                .files
                .keys()
                .any(|n| base(n) == "exlr8-vocab.safetensors");
        // Only optional previews are capped. Descriptor-free formats require positive identification.
        if !previews.contains_key(path) && (!described || previews.len() < 8) {
            let config = read_config(path).map(|c| (model_preview(&c), embedded_trellis(&c)));
            previews.insert(path.clone(), config);
        }
        if let Some(Some((preview, packed))) = previews.get(path) {
            let mut preview = preview.clone();
            if preview.model_type.as_deref() == Some("mistral_large5") {
                preview.architecture_supported &= variant.files.contains_key("tekken.json")
                    && variant.files.contains_key("params.json");
            }
            variant.preview = Some(preview);
            return described || *packed;
        }
        described
    });
}

pub fn details(repo: &str, revision: Option<&str>) -> Result<Details> {
    ensure!(valid_repo(repo), "invalid Hugging Face repository");
    let refs: References = get_json(&format!("{API}/models/{}/refs", encode(repo)), 1024 * 1024)?;
    let branches: Vec<_> = refs
        .branches
        .into_iter()
        .chain(refs.tags)
        .map(|item| item.name)
        .collect();
    let mut selected = revision.unwrap_or("main").to_owned();
    let mut model = info(repo, &selected)?;
    let mut files: BTreeMap<_, _> = model
        .siblings
        .iter()
        .map(|file| (file.rfilename.clone(), file.size))
        .collect();
    let mut choices = variants(&files);
    if choices.is_empty()
        && revision.is_none()
        && let Some(candidate) = branches
            .iter()
            .find(|name| name.to_ascii_lowercase().contains("bpw"))
    {
        selected = candidate.clone();
        model = info(repo, &selected)?;
        files = model
            .siblings
            .iter()
            .map(|file| (file.rfilename.clone(), file.size))
            .collect();
        choices = variants(&files);
    }
    preview_variants(&mut choices, |path| {
        get_json::<Value>(
            &format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                encode(repo),
                encode(&model.sha),
                encode(path)
            ),
            1024 * 1024,
        )
        .ok()
    });
    let readme = if files
        .get("README.md")
        .is_some_and(|size| *size > 0 && *size <= 256_000)
    {
        String::from_utf8_lossy(&get(
            &format!(
                "https://huggingface.co/{}/resolve/{}/README.md",
                encode(repo),
                encode(&model.sha)
            ),
            256_000,
        )?)
        .into_owned()
    } else {
        String::new()
    };
    Ok(Details {
        id: model.id,
        revision: selected,
        commit: model.sha,
        branches,
        variants: choices,
        readme,
        gated: is_gated(&model.gated),
        downloads: model.downloads,
        likes: model.likes,
    })
}

#[path = "hub/install_transaction.rs"]
mod install_transaction;
use install_transaction::{InstallTransaction, completed_download, recover_publication};

fn valid_download_id(id: &[u8]) -> bool {
    id.len() == 12 && id.iter().all(u8::is_ascii_hexdigit)
}

fn validate_download_request(request: &PendingDownload, root: &Path) -> Result<()> {
    ensure!(
        valid_download_id(request.id.as_bytes()),
        "invalid download identifier"
    );
    let destination = Path::new(&request.destination);
    ensure!(
        destination.parent() == Some(root) && destination.file_name().is_some(),
        "model destination escaped managed storage"
    );
    Ok(())
}

fn real_download_directory(path: &Path, description: &str) -> Result<()> {
    match path.symlink_metadata() {
        Ok(metadata) => ensure!(metadata.file_type().is_dir(), "invalid {description}"),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

fn download_lock(path: &Path) -> Result<File> {
    if let Ok(metadata) = path.symlink_metadata() {
        ensure!(metadata.file_type().is_file(), "invalid download lock");
    }
    Ok(OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?)
}

fn begin_download_attempt(stage: &Path) -> Result<()> {
    match fs::remove_file(stage.join("completed.json")) {
        Ok(()) => {
            File::open(stage)?.sync_all()?;
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn cleanup_download_stage(stage: &Path, remove: impl FnOnce(&Path) -> std::io::Result<()>) {
    let result = remove(stage).and_then(|()| {
        if let Some(parent) = stage.parent() {
            File::open(parent)?.sync_all()?;
        }
        Ok(())
    });
    if let Err(error) = result {
        eprintln!("checkpoint installed; could not remove download staging: {error}");
    }
}

// ENGINE-2026-12-08-TOKENIZER-COMPANIONS: some EXL3 releases (Mia-AiLab/Cyber-Frost-35B-EXL3-*)
// ship only `tokenizer_config.json`, while the engine always reads `tokenizer.json`. Their model
// card names the source model as `base_model`; walk that chain (Cyber-Frost -> Blackfrost-AI ->
// Qwen/Qwen4-35B-A3B) to the first repository with a `tokenizer.json`, at its root or in the
// `tokenizer-compat/` folder Qwen4 uses, and install it pinned to that commit's content identity.
const COMPANION_HOPS: usize = 3;
const COMPANION_FOLDERS: [&str; 2] = ["", "tokenizer-compat/"];

// The Qwen4 and Cyber-Frost v2 checkpoints ship their own tokenizer.json and this
// exact upstream tokenizer_config.json, which has no inline chat template.
const QWEN4_TOKENIZER_CONFIG_BLOB: &str = "2b41c8b4e2d42db09607c728785cb5e2bb47b60a";

fn needs_qwen4_chat_template(config_identity: Option<(&str, bool)>, has_template: bool) -> bool {
    !has_template
        && matches!(config_identity, Some((oid, false)) if oid.eq_ignore_ascii_case(QWEN4_TOKENIZER_CONFIG_BLOB))
}

/// The `base_model` entries of a model card's YAML front matter, as a scalar or a list.
fn readme_base_models(readme: &str) -> Vec<String> {
    let mut lines = readme.lines();
    if lines.next().map(str::trim_end) != Some("---") {
        return Vec::new();
    }
    let clean = |value: &str| {
        value
            .trim()
            .trim_matches(|c| c == '"' || c == '\'')
            .to_owned()
    };
    let mut result = Vec::new();
    let mut in_list = false;
    for line in lines {
        if line.trim_end() == "---" {
            break;
        }
        if in_list {
            if let Some(item) = line.trim_start().strip_prefix("- ")
                && line.starts_with([' ', '-'])
            {
                result.push(clean(item));
                continue;
            }
            in_list = false;
        }
        if let Some(value) = line.strip_prefix("base_model:") {
            let value = value.trim();
            if value.is_empty() {
                in_list = true;
            } else if let Some(items) = value.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
                result.extend(items.split(',').map(clean));
            } else {
                result.push(clean(value));
            }
        }
    }
    // A model card is remote text: also refuse dot segments, which would walk the API path.
    result.retain(|repo| valid_repo(repo) && repo.split('/').all(|part| !part.starts_with('.')));
    result
}

/// The folder (`""` or `"tokenizer-compat/"`) whose `tokenizer.json` a repository provides.
fn companion_folder<'a>(files: impl Fn(&str) -> bool) -> Option<&'a str> {
    COMPANION_FOLDERS
        .into_iter()
        .find(|folder| files(&format!("{folder}tokenizer.json")))
}

/// Companion files missing from the selected checkpoint: `tokenizer.json`, and the chat template
/// when neither a `chat_template*` file nor a `tokenizer_config.json` string template is present.
fn missing_companions(
    selected: &BTreeMap<String, String>,
    config_has_template: bool,
) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if !selected.contains_key("tokenizer.json") {
        missing.push("tokenizer.json");
        if !config_has_template
            && !selected
                .keys()
                .any(|name| name.starts_with("chat_template"))
        {
            missing.push("chat_template.jinja");
        }
    }
    missing
}

/// `(repository, commit, [(local name, remote file)])`.
type Companions = (String, String, Vec<(&'static str, RepoFile)>);

/// The companions from the first `base_model` ancestor with
/// a `tokenizer.json`; `missing` always starts with `tokenizer.json`.
fn resolve_companions(readme: &str, missing: &[&'static str]) -> Result<Companions> {
    let base = readme_base_models(readme)
        .into_iter()
        .next()
        .context("model card has no base tokenizer repository")?;
    resolve_base_tokenizer(base, "main", missing)
}

fn resolve_base_tokenizer(
    mut base: String,
    mut revision: &str,
    missing: &[&'static str],
) -> Result<Companions> {
    for _ in 0..COMPANION_HOPS {
        let metadata = info(&base, revision)
            .with_context(|| format!("reading the tokenizer of base model {base}"))?;
        let mut files: BTreeMap<_, _> = metadata
            .siblings
            .into_iter()
            .map(|file| (file.rfilename.clone(), file))
            .collect();
        if let Some(folder) = companion_folder(|name| files.contains_key(name)) {
            let companions = missing
                .iter()
                .filter_map(|local| {
                    files
                        .remove(&format!("{folder}{local}"))
                        .map(|file| (*local, file))
                })
                .collect();
            return Ok((base, metadata.sha, companions));
        }
        let readme = match files.get("README.md") {
            Some(file) if file.size > 0 && file.size <= 256_000 => String::from_utf8_lossy(&get(
                &format!(
                    "https://huggingface.co/{}/resolve/{}/README.md",
                    encode(&base),
                    encode(&metadata.sha)
                ),
                256_000,
            )?)
            .into_owned(),
            _ => break,
        };
        let Some(next) = readme_base_models(&readme).into_iter().next() else {
            break;
        };
        base = next;
        revision = "main";
    }
    bail!(
        "this repository has no tokenizer.json and none of its base models (model card `base_model`) provides one"
    )
}

fn run_download(
    request: &PendingDownload,
    registry_path: &Path,
    mut progress: impl FnMut(u64, u64, &str),
) -> Result<(String, crate::registry::ModelEntry)> {
    ensure!(
        valid_download_id(request.id.as_bytes()),
        "invalid download identifier"
    );
    let root = managed_models_path()?;
    fs::create_dir_all(&root)?;
    let root = root.canonicalize()?;
    validate_download_request(request, &root)?;
    let downloads = root.join(".downloads");
    real_download_directory(&downloads, "downloads directory")?;
    let stage = downloads.join(&request.id);
    real_download_directory(&stage, "download directory")?;
    fs::create_dir_all(&stage)?;
    let lock_path = stage
        .parent()
        .context("download stage has no parent")?
        .join(format!("{}.lock", request.id));
    let lock = download_lock(&lock_path)?;
    lock.try_lock_exclusive()
        .context("this variant is already downloading")?;
    if let Some(entry) = recover_publication(&stage, request, registry_path)? {
        cleanup_download_stage(&stage, |path| fs::remove_dir_all(path));
        progress(request.size_bytes, request.size_bytes, "install");
        return Ok((request.name.clone(), entry));
    }
    begin_download_attempt(&stage)?;
    write_json(&stage.join("request.json"), request)?;

    let detail = details(&request.repo, Some(&request.commit))?;
    ensure!(detail.commit == request.commit, "download revision changed");
    let selected = detail
        .variants
        .into_iter()
        .find(|variant| variant.id == request.folder)
        .context("selected checkpoint variant no longer exists")?;
    ensure!(
        selected.size_bytes == request.size_bytes,
        "selected checkpoint variant changed size"
    );
    let metadata = info(&request.repo, &request.commit)?;
    ensure!(
        metadata.sha == request.commit,
        "download metadata revision changed"
    );
    let files: BTreeMap<_, _> = metadata
        .siblings
        .into_iter()
        .map(|file| (file.rfilename.clone(), file))
        .collect();
    // Fail closed before any transfer when the pinned metadata is incomplete.
    for remote in selected.files.values() {
        files
            .get(remote)
            .context("selected checkpoint file disappeared")?
            .content_identity()?;
    }
    let tekken = selected.preview.as_ref().is_some_and(|p| {
        p.model_type.as_deref() == Some("mistral_large5") && p.architecture_supported
    });
    let companions = if tekken
        || selected.files.contains_key("tokenizer.json")
        || selected
            .files
            .contains_key("tokenizer-compat/tokenizer.json")
    {
        None
    } else {
        let missing = [
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ];
        let (base, commit, files) = if readme_base_models(&detail.readme).is_empty() {
            let path = selected
                .files
                .get("config.json")
                .context("missing model config")?;
            let config: Value = get_json(
                &format!(
                    "https://huggingface.co/{}/resolve/{}/{}",
                    encode(&request.repo),
                    encode(&request.commit),
                    encode(path)
                ),
                1024 * 1024,
            )?;
            ensure!(
                config["quip_params"]["codebook"] == "bitshift",
                "checkpoint has no tokenizer or base_model"
            );
            let base = config["_name_or_path"]
                .as_str()
                .filter(|s| valid_repo(s) && s.split('/').all(|p| !p.starts_with('.')))
                .context("QTIP checkpoint has no source tokenizer")?;
            // The original Cornell Llama 2 quants omit their tokenizer. This public Llama 2 base
            // mirror provides the 32k tokenizer and its config at an immutable revision.
            if matches!(
                base,
                "meta-llama/Llama-2-7b-hf"
                    | "meta-llama/Llama-2-13b-hf"
                    | "meta-llama/Llama-2-70b-hf"
            ) && config["vocab_size"] == 32000
            {
                resolve_base_tokenizer(
                    "NousResearch/Llama-2-7b-hf".into(),
                    "8efe6c9b93655b934e27bd9981e3ec13e55aee9d",
                    &missing,
                )?
            } else {
                resolve_base_tokenizer(base.to_owned(), "main", &missing)?
            }
        } else {
            resolve_companions(&detail.readme, &missing)?
        };
        for (_, file) in &files {
            file.content_identity()?;
        }
        Some((base, commit, files))
    };
    let snapshot = stage.join("snapshot");
    let cancelled = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(&cancelled))?;
    progress(
        directory_bytes(&snapshot).min(request.size_bytes),
        request.size_bytes,
        "download",
    );
    for (local, remote) in &selected.files {
        ensure!(
            safe_file(remote) && safe_file(local),
            "unsafe checkpoint file path"
        );
        let target = snapshot.join(remote);
        let file = files
            .get(remote)
            .context("selected checkpoint file disappeared")?;
        ensure_checkpoint_file(
            &format!(
                "https://huggingface.co/{}/resolve/{}/{}?download=true",
                encode(&request.repo),
                encode(&request.commit),
                encode(remote)
            ),
            file,
            &target,
            &cancelled,
            |phase| {
                progress(
                    directory_bytes(&snapshot).min(request.size_bytes),
                    request.size_bytes,
                    phase,
                )
            },
        )?;
    }

    let mut extra = Vec::new();
    if let Some((base, commit, files)) = companions {
        let config_has_template = selected
            .files
            .get("tokenizer_config.json")
            .and_then(|remote| fs::read(snapshot.join(remote)).ok())
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
            .is_some_and(|config| config["chat_template"].is_string());
        let missing = missing_companions(&selected.files, config_has_template);
        let directory = snapshot.join(".companions");
        fs::create_dir_all(&directory)?;
        for (local, file) in files {
            let missing_config =
                local == "tokenizer_config.json" && !selected.files.contains_key(local);
            if !missing_config && !missing.contains(&local) {
                continue;
            }
            let target = directory.join(local);
            ensure_checkpoint_file(
                &format!(
                    "https://huggingface.co/{}/resolve/{}/{}?download=true",
                    encode(&base),
                    encode(&commit),
                    encode(&file.rfilename)
                ),
                &file,
                &target,
                &cancelled,
                |phase| {
                    progress(
                        directory_bytes(&snapshot).min(request.size_bytes),
                        request.size_bytes,
                        phase,
                    )
                },
            )?;
            extra.push((local, file, target));
        }
    }

    progress(request.size_bytes, request.size_bytes, "verify");
    check_download_cancelled(&cancelled)?;
    let assembled = stage.join("model");
    if assembled.exists() {
        fs::remove_dir_all(&assembled)?;
    }
    fs::create_dir(&assembled)?;
    for (local, remote) in &selected.files {
        let source = snapshot.join(remote);
        let target = assembled.join(local);
        fs::create_dir_all(target.parent().context("missing checkpoint parent")?)?;
        ensure!(
            files
                .get(remote)
                .context("missing checkpoint identity")?
                .matches(&source, &cancelled)?,
            "checkpoint content changed before publication"
        );
        fs::hard_link(&source, &target).or_else(|_| fs::copy(&source, &target).map(|_| ()))?;
    }
    for (local, file, source) in &extra {
        ensure!(
            file.matches(source, &cancelled)?,
            "tokenizer companion changed before publication"
        );
        let target = assembled.join(local);
        fs::hard_link(source, &target).or_else(|_| fs::copy(source, &target).map(|_| ()))?;
    }
    let template = assembled.join("chat_template.jinja");
    let tokenizer_config = selected
        .files
        .get("tokenizer_config.json")
        .and_then(|remote| files.get(remote));
    let identity = tokenizer_config
        .map(RepoFile::content_identity)
        .transpose()?;
    if needs_qwen4_chat_template(identity, template.try_exists()?) {
        let file = RepoFile {
            rfilename: "tokenizer-compat/chat_template.jinja".into(),
            size: 11_897,
            lfs: None,
            blob_id: Some("b197b4ac286fe3d94b5958305738eb4467f7fd0c".into()),
        };
        let url = format!(
            "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/{}",
            file.rfilename
        );
        ensure_checkpoint_file(&url, &file, &template, &cancelled, |phase| {
            progress(request.size_bytes, request.size_bytes, phase);
        })?;
    }
    crate::checkpoint::inspect(&assembled)?;
    let destination = PathBuf::from(&request.destination);
    ensure!(!destination.exists(), "model destination already exists");
    ensure!(
        destination.parent() == Some(root.as_path()),
        "model destination escaped managed storage"
    );
    // Persist intent and receipt before rename; any later error is recoverable.
    let transaction = InstallTransaction::prepare(&stage, &assembled, request, registry_path)?;
    progress(request.size_bytes, request.size_bytes, "publication");
    publish_checkpoint(&assembled, &destination, &cancelled)?;
    progress(request.size_bytes, request.size_bytes, "install");
    // Registration may report an error after atomic replacement (e.g. fsync).
    // Never roll back a published directory: restart reconciles its transaction.
    let entry = transaction.register(registry_path, request)?;
    // Publication and registration succeeded; staging cleanup must not turn
    // a committed installation into a reported download failure.
    cleanup_download_stage(&stage, |path| fs::remove_dir_all(path));
    progress(request.size_bytes, request.size_bytes, "install");
    Ok((request.name.clone(), entry))
}

pub fn download(
    repo: &str,
    commit: &str,
    folder: &str,
    registry_path: &Path,
    mut progress: impl FnMut(u64, u64),
) -> Result<(String, crate::registry::ModelEntry)> {
    download_with_phase(repo, commit, folder, registry_path, |done, total, _| {
        progress(done, total)
    })
}

pub fn resume(
    id: &str,
    registry_path: &Path,
    mut progress: impl FnMut(u64, u64),
) -> Result<(String, crate::registry::ModelEntry)> {
    resume_with_phase(id, registry_path, |done, total, _| progress(done, total))
}

pub fn download_with_phase(
    repo: &str,
    commit: &str,
    folder: &str,
    registry_path: &Path,
    progress: impl FnMut(u64, u64, &str),
) -> Result<(String, crate::registry::ModelEntry)> {
    ensure!(
        commit.len() == 40 && commit.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "select a resolved revision before downloading"
    );
    let detail = details(repo, Some(commit))?;
    let selected = detail
        .variants
        .iter()
        .find(|variant| variant.id == folder)
        .context("no complete supported checkpoint in the selected folder")?;
    let id = download_id(repo, commit, folder);
    let root = managed_models_path()?;
    fs::create_dir_all(&root)?;
    let root = root.canonicalize()?;
    let name = local_name(repo, folder, &id);
    let request = PendingDownload {
        id,
        repo: repo.to_owned(),
        commit: commit.to_owned(),
        folder: folder.to_owned(),
        destination: root.join(&name).to_string_lossy().into_owned(),
        name,
        size_bytes: selected.size_bytes,
        retained_bytes: 0,
    };
    run_download(&request, registry_path, progress)
}

pub fn pending_downloads() -> Result<Vec<PendingDownload>> {
    pending_downloads_in(&managed_models_path()?.join(".downloads"))
}

fn pending_downloads_in(downloads: &Path) -> Result<Vec<PendingDownload>> {
    download_requests_in(downloads, true)
}

fn download_requests_in(downloads: &Path, pending_only: bool) -> Result<Vec<PendingDownload>> {
    real_download_directory(downloads, "downloads directory")?;
    let Ok(entries) = fs::read_dir(downloads) else {
        return Ok(Vec::new());
    };
    let root = downloads
        .parent()
        .context("downloads have no root")?
        .canonicalize()?;
    let mut result = Vec::new();
    for entry in entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
    {
        let path = entry.path();
        if !path
            .join("request.json")
            .symlink_metadata()
            .is_ok_and(|metadata| metadata.file_type().is_file())
        {
            continue;
        }
        let Ok(file) = File::open(path.join("request.json")) else {
            continue;
        };
        let Ok(mut request) = serde_json::from_reader::<_, PendingDownload>(file) else {
            continue;
        };
        if entry.file_name() != std::ffi::OsStr::new(&request.id)
            || validate_download_request(&request, &root).is_err()
        {
            continue;
        }
        if pending_only && completed_download(&path, &request) {
            continue;
        }
        request.retained_bytes = directory_bytes(&path.join("snapshot"));
        result.push(request);
    }
    result.sort_by(|left, right| left.repo.cmp(&right.repo));
    Ok(result)
}

pub fn resume_with_phase(
    id: &str,
    registry_path: &Path,
    progress: impl FnMut(u64, u64, &str),
) -> Result<(String, crate::registry::ModelEntry)> {
    ensure!(
        valid_download_id(id.as_bytes()),
        "invalid download identifier"
    );
    // Read retained requests even if already committed: retry must be idempotent.
    let request = download_requests_in(&managed_models_path()?.join(".downloads"), false)?
        .into_iter()
        .find(|request| request.id == id)
        .context("interrupted download not found")?;
    run_download(&request, registry_path, progress)
}

pub fn discard(id: &str) -> Result<()> {
    ensure!(
        valid_download_id(id.as_bytes()),
        "invalid download identifier"
    );
    let managed = managed_models_path()?;
    fs::create_dir_all(&managed)?;
    let root = managed.canonicalize()?.join(".downloads");
    real_download_directory(&root, "downloads directory")?;
    fs::create_dir_all(&root)?;
    let stage = root.join(id);
    real_download_directory(&stage, "download directory")?;
    let lock = download_lock(&root.join(format!("{id}.lock")))?;
    lock.try_lock_exclusive()
        .context("pause the download before removing its partial files")?;
    if stage.is_dir() {
        fs::remove_dir_all(stage)?;
    }
    Ok(())
}

fn token_path() -> Result<PathBuf> {
    crate::registry::expand_home(Path::new("~/.cache/huggingface/token"))
}

pub fn login(value: &str) -> Result<()> {
    ensure!(
        value.starts_with("hf_") && value.bytes().all(|byte| byte.is_ascii_graphic()),
        "invalid Hugging Face token"
    );
    let path = token_path()?;
    fs::create_dir_all(path.parent().context("token path has no parent")?)?;
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .mode(0o600)
        .open(&path)?;
    writeln!(file, "{value}")?;
    file.sync_all()?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    Ok(())
}

pub fn logout() -> Result<()> {
    match fs::remove_file(token_path()?) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn payload_file(lfs: bool) -> RepoFile {
        // Independently published SHA-256("hello") and Git blob("hello") vectors.
        RepoFile {
            rfilename: "model.safetensors".into(),
            size: 5,
            lfs: lfs.then(|| LfsFile {
                sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824".into(),
            }),
            blob_id: (!lfs).then(|| "b6fc4c620b67d95f953a5c1c1230aaab5db5a1b0".into()),
        }
    }

    #[test]
    fn nano_requires_tekken_and_params_and_caps_the_preview() {
        let mut files: BTreeMap<_, _> = [
            "config.json",
            "quantization_config.json",
            "model.safetensors",
            "tekken.json",
            "params.json",
        ]
        .into_iter()
        .map(|n| (n.to_owned(), 1))
        .collect();
        let config = serde_json::json!({"model_type":"mistral_large5","hidden_size":3072,"num_hidden_layers":40,"max_position_embeddings":1048576,"quantization_config":{"quant_method":"exl3"}});
        for missing in [None, Some("params.json"), Some("tekken.json")] {
            if let Some(name) = missing {
                files.remove(name);
            }
            let mut list = variants(&files);
            preview_variants(&mut list, |_| Some(config.clone()));
            assert_eq!(list.len(), 1);
            assert_eq!(list[0].files.len(), files.len());
            let p = list[0].preview.as_ref().unwrap();
            assert_eq!(p.maximum_context, Some(2048));
            assert_eq!(p.architecture_supported, missing.is_none());
            if let Some(name) = missing {
                files.insert(name.into(), 1);
            }
        }
        let mut flash = config;
        flash["hidden_size"] = serde_json::json!(6144);
        assert!(!model_preview(&flash).architecture_supported);
    }

    #[test]
    fn mixed_repository_keeps_only_its_identified_checkpoints() {
        let names = [
            "config.json",
            "model.safetensors",
            "qtip/config.json",
            "qtip/model.safetensors",
            "exl3/config.json",
            "exl3/quantization_config.json",
            "exl3/model.safetensors",
            "e8p/config.json",
            "e8p/model.safetensors",
            "unreadable/config.json",
            "unreadable/model.safetensors",
        ];
        let mut choices = variants(&names.into_iter().map(|n| (n.to_owned(), 1)).collect());
        preview_variants(&mut choices, |p| match p {
            "config.json" => Some(serde_json::json!({"model_type":"llama"})),
            "qtip/config.json" => Some(
                serde_json::json!({"model_type":"llama","quip_params":{"codebook":"bitshift"}}),
            ),
            "e8p/config.json" => Some(
                serde_json::json!({"quantization_config":{"quant_method":"glq","codebook":"e8p"}}),
            ),
            _ => None,
        });
        let ids: Vec<_> = choices.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(ids, ["exl3", "qtip"]);
        assert!(choices[1].preview.as_ref().unwrap().architecture_supported);
    }

    #[test]
    fn routed_variants_isolate_the_selected_overlay_and_all_required_experts() {
        let mut files = BTreeMap::new();
        for n in [
            "config.json",
            "dense/exlr8-dense.safetensors",
            "dense/exlr8-vocab.safetensors",
            "ple/exlr8-ple-L001.bin",
            "ple/exlr8-ple-L001.json",
            "tokenizer-compat/tokenizer.json",
            "tokenizer-compat/chat_template.jinja",
            "manifests/exlr8-manifest-k3.safetensors",
            "manifests/exlr8-manifest-bit250.safetensors",
            "manifests/exlr8-manifest-unknown.safetensors",
            "dense/exlr8-extra-vision.safetensors",
        ] {
            files.insert(n.to_string(), 1);
        }
        for i in 0..40 {
            for k in ["index", "k2", "k3"] {
                files.insert(format!("experts/exlr8-layer-{i:03}.{k}.safetensors"), 1);
            }
        }
        let choices = variants(&files);
        assert_eq!(choices.len(), 2);
        for v in choices {
            assert!(v.files.contains_key(&v.id));
            assert_eq!(v.size_bytes, if v.id.contains("bit250") { 128 } else { 88 });
            assert!(!v.files.contains_key("dense/exlr8-extra-vision.safetensors"));
        }
        files.remove("experts/exlr8-layer-039.k2.safetensors");
        assert_eq!(variants(&files).len(), 1);
        files.remove("experts/exlr8-layer-000.index.safetensors");
        assert!(variants(&files).is_empty());
    }
    #[test]
    fn packed_catalogue_recognizes_only_trellis_profiles_and_keeps_manifest_paths() {
        for (config, expected) in [
            (
                serde_json::json!({"quip_params":{"codebook":"bitshift"}}),
                true,
            ),
            (
                serde_json::json!({"quantization_config":{"quant_method":"glq","codebook":"trellis"}}),
                true,
            ),
            (
                serde_json::json!({"quantization_config":{"quant_method":"glq","codebook":"e8p"}}),
                false,
            ),
            (
                serde_json::json!({"quantization_config":{"quant_method":"gptq"}}),
                false,
            ),
        ] {
            assert_eq!(embedded_trellis(&config), expected);
        }
        assert!(embedded_trellis(
            &serde_json::json!({"quantization":{"bits":5,"group_size":128}})
        ));
        assert!(!embedded_trellis(
            &serde_json::json!({"quantization":{"bits":4,"group_size":32,"mode":"mxfp4"}})
        ));
        let files = BTreeMap::from([
            ("config.json".to_owned(), 2),
            ("dense/exlr8-vocab.safetensors".into(), 100),
            ("dense/exlr8-dense-000.safetensors".into(), 200),
            ("manifests/exlr8-manifest-low.json".into(), 7),
            ("manifests/exlr8-manifest-high.json".into(), 8),
            ("dense/exlr8-extra-vision.safetensors".into(), 1200),
        ]);
        let choices = variants(&files);
        assert_eq!(choices.len(), 2);
        for choice in choices {
            assert!(choice.files.contains_key(&choice.id));
            assert_eq!(choice.files.len(), 4);
            assert!((309..=310).contains(&choice.size_bytes));
        }
    }

    #[test]
    fn fitq_catalogue_selects_one_container_and_its_data_sidecars() {
        let files: BTreeMap<_, _> = [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.fitq",
            "fitq_stats.json",
            "chat_template.jinja",
            "configuration_custom.py",
            "other/other.fitq",
        ]
        .into_iter()
        .map(|p| (p.to_owned(), 10))
        .collect();
        let mut choices = variants(&files);
        assert_eq!(choices.len(), 1);
        assert_eq!(choices[0].label, "FITQ");
        assert_eq!(choices[0].files.len(), 6);
        assert_eq!(choices[0].size_bytes, 60);
        for (model, supported) in [("lfm3", true), ("qwen4_moe", true), ("unknown", false)] {
            preview_variants(&mut choices, |_| {
                Some(serde_json::json!({"model_type": model}))
            });
            assert_eq!(
                choices[0].preview.as_ref().unwrap().architecture_supported,
                supported
            );
        }
        let safetensors = serde_json::json!({"model_type":"qwen3_5_moe","quantization_config":{"quant_method":"fitq"}});
        assert!(embedded_trellis(&safetensors));
        assert!(model_preview(&safetensors).architecture_supported);
        let mut ambiguous = files.clone();
        ambiguous.insert("second.fitq".into(), 20);
        assert!(variants(&ambiguous).is_empty());
        let mut incomplete = files;
        incomplete.remove("tokenizer_config.json");
        assert!(variants(&incomplete).is_empty());
    }

    #[test]
    fn checkpoint_transfer_verifies_resume_corruption_and_late_cancellation() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source");
        let target = dir.path().join("target");
        fs::write(&source, b"hello").unwrap();
        let url = format!("file://{}", source.display());
        let cancelled = AtomicBool::new(false);
        let file = payload_file(true);
        for initial in [b"he".as_slice(), b"jello", b"toolong"] {
            fs::write(&target, initial).unwrap();
            ensure_checkpoint_file(&url, &file, &target, &cancelled, |_| {}).unwrap();
            assert_eq!(fs::read(&target).unwrap(), b"hello");
        }
        fs::remove_file(&target).unwrap();
        fs::write(&source, b"jello").unwrap();
        assert!(ensure_checkpoint_file(&url, &file, &target, &cancelled, |_| {}).is_err());
        fs::remove_file(&target).unwrap();
        fs::write(&source, b"hello").unwrap();
        assert!(
            ensure_checkpoint_file(&url, &file, &target, &cancelled, |_| {
                if target.metadata().is_ok_and(|m| m.len() == 5) {
                    cancelled.store(true, Ordering::Relaxed);
                }
            })
            .is_err()
        );
        assert!(cancelled.load(Ordering::Relaxed));
    }

    #[test]
    fn checkpoint_identity_validates_payload_not_just_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("payload");
        let cancelled = AtomicBool::new(false);
        for lfs in [false, true] {
            let file = payload_file(lfs);
            fs::write(&path, b"hello").unwrap();
            assert!(file.matches(&path, &cancelled).unwrap());
            assert!(prepare_checkpoint_file(&file, &path, &cancelled).unwrap());
            for bad in [b"jello".as_slice(), b"hell", b"hello!"] {
                fs::write(&path, bad).unwrap();
                assert!(!file.matches(&path, &cancelled).unwrap());
            }
            fs::write(&path, b"jello").unwrap();
            assert!(!prepare_checkpoint_file(&file, &path, &cancelled).unwrap());
            assert!(
                !path.exists(),
                "same-length corrupt payload must not be resumed"
            );
        }
    }

    #[test]
    fn checkpoint_resume_keeps_only_shorter_partials() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("payload");
        let file = payload_file(true);
        let cancelled = AtomicBool::new(false);
        for length in 0..8 {
            let data = vec![b'x'; length];
            fs::write(&path, &data).unwrap();
            assert!(!prepare_checkpoint_file(&file, &path, &cancelled).unwrap());
            if length < 5 {
                assert_eq!(fs::read(&path).unwrap(), data);
            } else {
                assert!(!path.exists());
            }
        }
        assert!(!prepare_checkpoint_file(&file, &path, &cancelled).unwrap());
    }

    #[test]
    fn checkpoint_metadata_requires_the_correct_digest_family() {
        let lfs: RepoFile = serde_json::from_str(r#"{"rfilename":"a","size":5,"blobId":"wrong","lfs":{"sha256":"2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"}}"#).unwrap();
        assert!(lfs.content_identity().unwrap().1);
        let git: RepoFile = serde_json::from_str(
            r#"{"rfilename":"a","size":5,"blobId":"b6fc4c620b67d95f953a5c1c1230aaab5db5a1b0"}"#,
        )
        .unwrap();
        assert!(!git.content_identity().unwrap().1);
        for bad in ["", "abc", &"g".repeat(64), &"a".repeat(40)] {
            let mut file = payload_file(true);
            file.lfs.as_mut().unwrap().sha256 = bad.into();
            assert!(file.content_identity().is_err());
        }
        let mut file = payload_file(false);
        file.blob_id = None;
        assert!(file.content_identity().is_err());
    }

    #[test]
    fn cancelled_complete_checkpoint_is_neither_reused_nor_published() {
        let dir = tempfile::tempdir().unwrap();
        let assembled = dir.path().join("assembled");
        let destination = dir.path().join("installed");
        fs::create_dir(&assembled).unwrap();
        let path = assembled.join("payload");
        fs::write(&path, b"hello").unwrap();
        let cancelled = AtomicBool::new(true);
        assert!(prepare_checkpoint_file(&payload_file(true), &path, &cancelled).is_err());
        assert!(payload_file(true).matches(&path, &cancelled).is_err());
        assert!(publish_checkpoint(&assembled, &destination, &cancelled).is_err());
        assert!(!destination.exists());
        assert_eq!(fs::read(&path).unwrap(), b"hello");
        cancelled.store(false, Ordering::Relaxed);
        publish_checkpoint(&assembled, &destination, &cancelled).unwrap();
        assert!(!assembled.exists());
        assert_eq!(fs::read(destination.join("payload")).unwrap(), b"hello");
    }

    #[test]
    fn preview_supports_lfm3_text_and_vision() {
        for (kind, config) in [
            (
                "lfm3",
                serde_json::json!({"model_type":"lfm3","max_position_embeddings":262144}),
            ),
            (
                "lfm3_vl",
                serde_json::json!({"model_type":"lfm3_vl","text_config":{"max_position_embeddings":262144}}),
            ),
        ] {
            let preview = model_preview(&config);
            assert!(
                preview.architecture_supported,
                "{kind} is supported by the runtime"
            );
            assert_eq!(preview.model_type.as_deref(), Some(kind));
            assert_eq!(preview.maximum_context, Some(262144));
            assert_eq!(preview.kv_bytes_per_token, None);
            assert_eq!(preview.recurrent_bytes, None);
        }
        for kind in ["lfm3_unknown", "lfm3_vl_extra", "unknown"] {
            assert!(
                !model_preview(&serde_json::json!({"model_type": kind})).architecture_supported
            );
        }
        assert!(!model_preview(&serde_json::json!({})).architecture_supported);
    }

    #[test]
    fn preview_reports_architecture_and_keeps_hybrid_cache_unknown() {
        let hybrid = model_preview(
            &serde_json::json!({"model_type":"qwen3_5_moe","text_config":{"max_position_embeddings":32768,"num_hidden_layers":40,"num_key_value_heads":4,"head_dim":128}}),
        );
        assert!(hybrid.architecture_supported);
        assert_eq!(hybrid.maximum_context, Some(32768));
        assert_eq!(hybrid.kv_bytes_per_token, None);
        let unknown = model_preview(&serde_json::json!({"model_type":"unknown"}));
        assert!(!unknown.architecture_supported);
        assert_eq!(unknown.kv_bytes_per_token, None);
        let dimensions = serde_json::json!({"model_type":"qwen3_5","text_config":{"num_hidden_layers":2,"layer_types":["full_attention","linear_attention"],"num_key_value_heads":2,"head_dim":128,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":16,"linear_conv_kernel_dim":4}});
        let preview = model_preview(&dimensions);
        assert_eq!(preview.kv_bytes_per_token, Some(1024));
        assert_eq!(preview.recurrent_bytes, Some(2624));
        assert_eq!(kv_bytes_per_token(4, 2, 128), Some(4096));
        assert_eq!(kv_bytes_per_token(u64::MAX, 2, 128), None);
    }

    #[test]
    fn preview_supports_minicpm5_with_its_dense_kv_cache() {
        let release = serde_json::json!({"model_type":"minicpm5_moe","max_position_embeddings":524288,"num_hidden_layers":28,"num_key_value_heads":2,"head_dim":128,"hidden_size":2048,"num_attention_heads":32});
        let preview = model_preview(&release);
        assert!(preview.architecture_supported);
        assert_eq!(preview.maximum_context, Some(524288));
        // 28 layers x 2 KV heads x 128 x (K + V) x 2 bytes
        assert_eq!(preview.kv_bytes_per_token, Some(28 * 2 * 128 * 4));
        assert_eq!(preview.recurrent_bytes, Some(0));
        let mut implied = release.clone();
        implied.as_object_mut().unwrap().remove("head_dim");
        assert_eq!(
            model_preview(&implied).kv_bytes_per_token,
            Some(28 * 2 * 64 * 4)
        );
        let mut broken = release;
        broken["num_key_value_heads"] = serde_json::json!(null);
        let preview = model_preview(&broken);
        assert!(preview.architecture_supported);
        assert_eq!(preview.kv_bytes_per_token, None);
        assert!(
            !model_preview(&serde_json::json!({"model_type":"minicpm5"})).architecture_supported
        );
    }

    /// Network test: run it alone with `-- --ignored`.
    #[test]
    #[ignore = "reads Hugging Face"]
    fn cyber_frost_companions_resolve_to_qwen4_tokenizer_compat() {
        let detail = details(
            "Mia-AiLab/Cyber-Frost-35B-EXL3-2.0bpw",
            Some("5aa672cf18dd901fdde529066e79654e71f5b2a2"),
        )
        .unwrap();
        let variant = &detail.variants[0];
        assert!(!variant.files.contains_key("tokenizer.json"));
        let (base, commit, files) =
            resolve_companions(&detail.readme, &["tokenizer.json", "chat_template.jinja"]).unwrap();
        assert_eq!(base, "Qwen/Qwen4-35B-A3B");
        assert_eq!(commit.len(), 40);
        let names: Vec<_> = files
            .iter()
            .map(|(local, file)| (*local, file.rfilename.as_str()))
            .collect();
        assert_eq!(
            names,
            [
                ("tokenizer.json", "tokenizer-compat/tokenizer.json"),
                (
                    "chat_template.jinja",
                    "tokenizer-compat/chat_template.jinja"
                ),
            ]
        );
        // Same bytes as the tokenizer.json Mia-AiLab ships with its plain Qwen4 builds.
        assert_eq!(
            files[0].1.content_identity().unwrap(),
            (
                "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
                true
            )
        );
    }

    #[test]
    fn only_the_reference_qwen4_config_without_a_template_gets_the_fallback() {
        let reference = "2b41c8b4e2d42db09607c728785cb5e2bb47b60a";
        assert!(needs_qwen4_chat_template(Some((reference, false)), false));
        assert!(needs_qwen4_chat_template(
            Some((&reference.to_ascii_uppercase(), false)),
            false,
        ));
        assert!(!needs_qwen4_chat_template(Some((reference, false)), true));
        assert!(!needs_qwen4_chat_template(Some((reference, true)), false));
        assert!(!needs_qwen4_chat_template(None, false));
        // A reconfigured tokenizer, including one that embeds its own template.
        assert!(!needs_qwen4_chat_template(
            Some(("3d4cff7c4b6ccdd4b1eecebdd23568b6508997ca", false)),
            false,
        ));
    }

    #[test]
    fn tokenizer_companions_follow_the_model_card_and_fill_only_gaps() {
        // The real Mia-AiLab/Cyber-Frost-35B-EXL3-2.0bpw front matter (5aa672cf).
        let card = "---\nbase_model: Blackfrost-AI/Cyber-Frost-35B\nbase_model_relation: quantized\nlicense: apache-2.0\ntags:\n- exl3\n---\n# Cyber-Frost";
        assert_eq!(readme_base_models(card), ["Blackfrost-AI/Cyber-Frost-35B"]);
        assert_eq!(
            readme_base_models(
                "---\nbase_model:\n- 'Qwen/Qwen4-35B-A3B'\n  - \"a/b\"\ntags:\n- c/d\n---"
            ),
            ["Qwen/Qwen4-35B-A3B", "a/b"]
        );
        assert_eq!(
            readme_base_models("---\nbase_model: [x/y, \"z/w\"]\n---"),
            ["x/y", "z/w"]
        );
        // No front matter, a key outside it, or an invalid repository name yields nothing.
        assert!(readme_base_models("base_model: x/y").is_empty());
        assert!(readme_base_models("---\ntitle: t\n---\nbase_model: x/y").is_empty());
        assert!(readme_base_models("---\nbase_model: ../etc\n---").is_empty());
        assert!(readme_base_models("").is_empty());

        // Qwen/Qwen4-35B-A3B keeps its Hugging Face tokenizer in tokenizer-compat/.
        let qwen4 = [
            "tiktoken.model",
            "tokenizer-compat/tokenizer.json",
            "tokenizer_config.json",
        ];
        assert_eq!(
            companion_folder(|name| qwen4.contains(&name)),
            Some("tokenizer-compat/")
        );
        let root = ["tokenizer.json", "tokenizer-compat/tokenizer.json"];
        assert_eq!(companion_folder(|name| root.contains(&name)), Some(""));
        // Blackfrost-AI/Cyber-Frost-35B: tiktoken only, keep walking.
        assert_eq!(companion_folder(|name| name == "tiktoken.model"), None);

        let selected = |names: &[&str]| -> BTreeMap<String, String> {
            names
                .iter()
                .map(|name| (name.to_string(), name.to_string()))
                .collect()
        };
        let cyber = selected(&["config.json", "tokenizer_config.json"]);
        assert_eq!(
            missing_companions(&cyber, false),
            ["tokenizer.json", "chat_template.jinja"]
        );
        // A string template in tokenizer_config.json or a shipped template file is kept.
        assert_eq!(missing_companions(&cyber, true), ["tokenizer.json"]);
        let templated = selected(&["config.json", "chat_template.jinja"]);
        assert_eq!(missing_companions(&templated, false), ["tokenizer.json"]);
        // A complete checkpoint never borrows anything.
        assert!(
            missing_companions(&selected(&["config.json", "tokenizer.json"]), false).is_empty()
        );
    }

    #[test]
    fn preview_supports_qwen4_moe_with_its_hybrid_cache() {
        // SourceHat-Labs/Qwen4-35B-A3B-EXL3-2.0bpw config.json (text_config fields used here)
        let mut kinds = Vec::new();
        for _ in 0..10 {
            kinds.extend([
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ]);
        }
        let release = serde_json::json!({"model_type":"qwen4_moe","text_config":{
            "model_type":"qwen4_moe_text","layer_types":kinds,"num_hidden_layers":40,
            "num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,
            "linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
            "linear_conv_kernel_dim":4,"max_position_embeddings":1048576}});
        let preview = model_preview(&release);
        assert!(preview.architecture_supported);
        assert_eq!(preview.maximum_context, Some(1048576));
        // 10 QSA layers x 2 KV heads x 256 x (K + V) x 2 bytes
        assert_eq!(preview.kv_bytes_per_token, Some(20_480));
        // 30 GDN layers x (32 x 128 x 128 F32 state + 3 x 8192 F16 conv rows)
        assert_eq!(preview.recurrent_bytes, Some(64_389_120));
        assert!(
            !model_preview(&serde_json::json!({"model_type":"qwen4_moe_text"}))
                .architecture_supported
        );
    }

    #[test]
    fn embedded_summary_marks_exl3_only() {
        for (config, expected) in [
            (
                r#"{"quantization_config":{"quant_method":"exl3","bits":2}}"#,
                true,
            ),
            (r#"{"quantization_config":{"quant_method":"gptq"}}"#, false),
            (r#"{"quantization_config":"exl3"}"#, false),
            (r#"{"model_type":"qwen4_moe"}"#, false),
        ] {
            let config: Value = serde_json::from_str(config).unwrap();
            assert_eq!(embedded_exl3(&config), expected, "{config}");
        }
    }

    #[test]
    fn repositories_without_a_descriptor_offer_their_indexed_checkpoint() {
        // Mia-AiLab Qwen4 layout at 6d944388 (sizes shortened, 12 shards reduced to 2).
        let mia = BTreeMap::from([
            ("README.md".into(), 9_000),
            ("assets/kl.png".into(), 9_000),
            ("config.json".into(), 1),
            ("generation_config.json".into(), 2),
            ("chat_template.jinja".into(), 3),
            ("tokenizer.json".into(), 4),
            ("tokenizer_config.json".into(), 5),
            ("preprocessor_config.json".into(), 6),
            ("model.safetensors.index.json".into(), 8),
            ("model-00001-of-00012.safetensors".into(), 400),
            ("model-00012-of-00012.safetensors".into(), 800),
        ]);
        let choices = variants(&mia);
        assert_eq!(choices.len(), 1);
        let root = &choices[0];
        assert!(root.id.is_empty());
        assert!(!root.label.is_empty());
        for file in [
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00012.safetensors",
            "model-00012-of-00012.safetensors",
            "tokenizer.json",
            "chat_template.jinja",
        ] {
            assert!(root.files.contains_key(file), "{file} must download");
        }
        assert!(!root.files.contains_key("quantization_config.json"));
        assert!(!root.files.contains_key("kl.png"));
        assert_eq!(root.size_bytes, 9_000 + 1 + 2 + 3 + 4 + 5 + 6 + 8 + 1200);

        // An index or a config alone does not name a checkpoint.
        for missing in ["config.json", "model.safetensors.index.json"] {
            let mut partial = mia.clone();
            partial.remove(missing);
            assert!(variants(&partial).is_empty(), "without {missing}");
        }
        // No weights, no variant.
        let mut empty = mia.clone();
        empty.retain(|name, _| !name.ends_with(".safetensors"));
        assert!(variants(&empty).is_empty());
        // An unrelated root without a packed declaration must not hide the described variant.
        let mut described = mia;
        described.insert("4bpw/quantization_config.json".into(), 7);
        described.insert("4bpw/config.json".into(), 1);
        described.insert("4bpw/model.safetensors".into(), 70);
        let mut choices = variants(&described);
        preview_variants(&mut choices, |_| {
            Some(serde_json::json!({"model_type":"qwen3_5"}))
        });
        assert_eq!(choices.len(), 1);
        assert_eq!(choices[0].id, "4bpw");
    }

    #[test]
    fn index_named_shards_make_a_variant_only_without_model_weights() {
        // SourceHat Qwen4 layout at d97dfcd4 (sizes shortened, 64 shards reduced to 4).
        let sourcehat = BTreeMap::from([
            ("config.json".into(), 1),
            ("generation_config.json".into(), 2),
            ("chat_template.jinja".into(), 3),
            ("tokenizer.json".into(), 4),
            ("tokenizer_config.json".into(), 5),
            ("tiktoken.model".into(), 6),
            ("quantization_config.json".into(), 7),
            ("model.safetensors.index.json".into(), 8),
            ("compact-k8-projections.safetensors".into(), 100),
            ("experts-k2-00.safetensors".into(), 200),
            ("native-model-00001-of-00033.safetensors".into(), 400),
            ("native-model-00033-of-00033.safetensors".into(), 800),
            ("tokenizer-compat/tokenizer.json".into(), 9_000),
            ("encoding_qwen4.py".into(), 9_000),
            ("video_preprocessor_config.json".into(), 9_000),
        ]);
        let choices = variants(&sourcehat);
        assert_eq!(choices.len(), 1);
        let root = &choices[0];
        assert!(root.id.is_empty());
        for shard in [
            "compact-k8-projections.safetensors",
            "experts-k2-00.safetensors",
            "native-model-00001-of-00033.safetensors",
            "native-model-00033-of-00033.safetensors",
            "model.safetensors.index.json",
        ] {
            assert!(root.files.contains_key(shard), "{shard} must download");
        }
        assert!(!root.files.contains_key("encoding_qwen4.py"));
        assert_eq!(root.size_bytes, 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 1500);

        // Sidecars alone are not weights, even with an index.
        let sidecars_only = BTreeMap::from([
            ("config.json".into(), 1),
            ("quantization_config.json".into(), 7),
            ("model.safetensors.index.json".into(), 8),
            ("ngram_embedding.safetensors".into(), 100),
            ("mtp.safetensors".into(), 100),
            ("mtp_hyper_connection_mixer_patch.safetensors".into(), 100),
        ]);
        assert!(variants(&sidecars_only).is_empty());
        let mut with_sidecar = sourcehat.clone();
        with_sidecar.insert("mtp.safetensors".into(), 30);
        assert_eq!(variants(&with_sidecar)[0].size_bytes, 36 + 1500 + 30);
        // Without an index the extra files are not weights.
        let mut unindexed = sourcehat.clone();
        unindexed.remove("model.safetensors.index.json");
        assert!(variants(&unindexed).is_empty());
        // A `model*` checkpoint keeps its old selection: stray safetensors stay out.
        let mut named = sourcehat.clone();
        named.insert("model-00001-of-00001.safetensors".into(), 50);
        let choices = variants(&named);
        assert_eq!(choices.len(), 1);
        assert!(
            choices[0]
                .files
                .contains_key("model-00001-of-00001.safetensors")
        );
        assert!(!choices[0].files.contains_key("experts-k2-00.safetensors"));
        // A labelled sibling variant also disables the index fallback.
        let mut labelled = sourcehat;
        labelled.insert("quantization_config-4bpw.json".into(), 1);
        labelled.insert("model-4bpw.safetensors".into(), 70);
        assert!(
            variants(&labelled)
                .iter()
                .all(|variant| !variant.files.contains_key("experts-k2-00.safetensors"))
        );
    }

    #[test]
    fn dflash_download_selects_only_pinned_draft_files() {
        let mut siblings: Vec<RepoFile> = DFLASH_FILES
            .iter()
            .map(|name| RepoFile {
                rfilename: (*name).into(),
                size: 12,
                blob_id: None,
                lfs: Some(LfsFile {
                    sha256: "a".repeat(64),
                }),
            })
            .collect();
        siblings.push(RepoFile {
            rfilename: "target/model.bin".into(),
            size: 999_999,
            blob_id: None,
            lfs: Some(LfsFile {
                sha256: "b".repeat(64),
            }),
        });
        let mut info = RepoInfo {
            id: DFLASH_REPO.into(),
            sha: DFLASH_COMMIT.into(),
            gated: Value::Null,
            downloads: 0,
            likes: 0,
            siblings,
        };
        let selected = dflash_files(&info, crate::dflash::Family::Qwen36Moe).unwrap();
        assert_eq!(selected.len(), 7);
        assert_eq!(selected.iter().map(|(_, size, _)| size).sum::<u64>(), 84);
        assert!(
            selected
                .iter()
                .all(|(name, _, _)| name.starts_with("draft/"))
        );
        info.siblings.pop();
        info.siblings.pop();
        assert!(dflash_files(&info, crate::dflash::Family::Qwen36Moe).is_err());
        info.sha = "wrong-revision".into();
        assert!(dflash_files(&info, crate::dflash::Family::Qwen36Moe).is_err());
    }

    #[test]
    fn both_dflash_downloads_match_pinned_geometry_and_reject_bad_metadata() {
        for (family, bytes) in [
            (crate::dflash::Family::Qwen36Moe, 479_444_992),
            (crate::dflash::Family::Qwen38Dense, 1_266_040_832),
        ] {
            let mut info = RepoInfo {
                id: family.repository().into(),
                sha: family.revision().into(),
                gated: Value::Null,
                downloads: 0,
                likes: 0,
                siblings: pinned_dflash_files(family)
                    .iter()
                    .map(|(name, size, hash)| RepoFile {
                        rfilename: (*name).into(),
                        size: *size,
                        blob_id: None,
                        lfs: Some(LfsFile {
                            sha256: (*hash).into(),
                        }),
                    })
                    .collect(),
            };
            assert_eq!(
                dflash_files(&info, family).unwrap(),
                pinned_dflash_files(family)
            );
            assert_eq!(info.siblings.len(), family.layers() + 1);
            assert_eq!(info.siblings.iter().map(|f| f.size).sum::<u64>(), bytes);
            info.siblings[0].lfs = None;
            assert!(dflash_files(&info, family).is_err());
            info.siblings[0].lfs = Some(LfsFile {
                sha256: "g".repeat(64),
            });
            assert!(dflash_files(&info, family).is_err());
            info.siblings.pop();
            assert!(dflash_files(&info, family).is_err());
        }
    }

    #[test]
    fn flash_variants_include_present_sidecars_and_exact_total() {
        for present in 0u8..4 {
            let mut files = BTreeMap::from([
                ("config.json".into(), 10),
                ("tokenizer.json".into(), 20),
                ("quantization_config.json".into(), 5),
                ("model.safetensors".into(), 100),
                ("model.safetensors.index.json".into(), 7),
            ]);
            if present & 1 != 0 {
                files.insert("ngram_embedding.safetensors".into(), 26_240_152_672);
            }
            if present & 2 != 0 {
                files.insert(
                    "mtp_hyper_connection_mixer_patch.safetensors".into(),
                    13_128_048,
                );
            }
            let choices = variants(&files);
            assert_eq!(choices.len(), 1);
            let choice = &choices[0];
            let mut expected = BTreeMap::from([
                ("config.json".into(), "config.json".into()),
                ("tokenizer.json".into(), "tokenizer.json".into()),
                (
                    "quantization_config.json".into(),
                    "quantization_config.json".into(),
                ),
                ("model.safetensors".into(), "model.safetensors".into()),
                (
                    "model.safetensors.index.json".into(),
                    "model.safetensors.index.json".into(),
                ),
            ]);
            let mut bytes = 142;
            if present & 1 != 0 {
                expected.insert(
                    "ngram_embedding.safetensors".into(),
                    "ngram_embedding.safetensors".into(),
                );
                bytes += 26_240_152_672;
            }
            if present & 2 != 0 {
                expected.insert(
                    "mtp_hyper_connection_mixer_patch.safetensors".into(),
                    "mtp_hyper_connection_mixer_patch.safetensors".into(),
                );
                bytes += 13_128_048;
            }
            assert_eq!(choice.files, expected);
            assert_eq!(choice.size_bytes, bytes);
            files.remove("config.json");
            assert!(variants(&files).is_empty());
            files.insert("config.json".into(), 10);
            files.remove("model.safetensors");
            assert!(
                variants(&files).is_empty(),
                "sidecars cannot replace the main weights"
            );
        }
    }

    #[test]
    fn inkling_variant_downloads_its_dspark_drafter_and_is_supported() {
        // the published Inkling 2 Mini layout (sizes shortened)
        let files = BTreeMap::from([
            ("config.json".into(), 10),
            ("generation_config.json".into(), 1),
            ("tokenizer.json".into(), 20),
            ("tokenizer_config.json".into(), 2),
            ("special_tokens_map.json".into(), 1),
            ("chat_template.jinja".into(), 3),
            ("processor_config.json".into(), 1),
            ("quantization_config.json".into(), 5),
            ("quantization_report.json".into(), 9_000),
            ("model.safetensors.index.json".into(), 4),
            ("model-00001-of-00002.safetensors".into(), 100),
            ("model-00002-of-00002.safetensors".into(), 50),
            ("mtp.safetensors".into(), 30),
            ("source_config.json".into(), 9_000),
            ("source_hf_quant_config.json".into(), 9_000),
            ("tiktoken/tokenizer.model".into(), 9_000),
            ("README.md".into(), 2),
            ("NOTICE".into(), 9_000),
        ]);
        let choices = variants(&files);
        assert_eq!(choices.len(), 1);
        let root = &choices[0];
        assert!(root.id.is_empty());
        assert!(
            root.files.contains_key("mtp.safetensors"),
            "the drafter must come with the weights"
        );
        for skipped in [
            "quantization_report.json",
            "source_config.json",
            "source_hf_quant_config.json",
            "NOTICE",
        ] {
            assert!(
                !root.files.contains_key(skipped),
                "{skipped} is not needed to run"
            );
        }
        assert_eq!(
            root.size_bytes,
            10 + 1 + 20 + 2 + 1 + 3 + 1 + 5 + 4 + 100 + 50 + 30 + 2
        );
        assert!(
            model_preview(&serde_json::json!({"model_type": "inkling2_loop", "text_config": {}}))
                .architecture_supported
        );
    }

    #[test]
    fn decision_variants_keep_calibration_and_extra_weights_in_their_folder() {
        let files = BTreeMap::from([
            ("config.json".into(), 10),
            ("tokenizer.json".into(), 20),
            ("processor_config.json".into(), 3),
            ("quantization_config.json".into(), 5),
            ("calibration.json".into(), 4),
            ("model.safetensors".into(), 100),
            ("model-extra.safetensors".into(), 50),
            ("source_config.json".into(), 9_000),
            ("other/calibration.json".into(), 9_000),
            ("sub/config.json".into(), 11),
            ("sub/quantization_config.json".into(), 6),
            ("sub/model.safetensors".into(), 200),
        ]);
        let choices = variants(&files);
        assert_eq!(choices.len(), 2);
        let root = choices.iter().find(|choice| choice.id.is_empty()).unwrap();
        assert_eq!(
            root.files.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "calibration.json",
                "config.json",
                "model-extra.safetensors",
                "model.safetensors",
                "processor_config.json",
                "quantization_config.json",
                "tokenizer.json",
            ]
        );
        assert_eq!(root.size_bytes, 192);
        // A calibration file in a parent folder belongs to another model.
        let sub = choices.iter().find(|choice| choice.id == "sub").unwrap();
        assert!(!sub.files.contains_key("calibration.json"));
        assert!(
            model_preview(&serde_json::json!({"model_type": "lfm3_omni"})).architecture_supported
        );
    }

    #[test]
    fn flash_sidecars_stay_in_the_variant_folder_and_do_not_match_quantized_names() {
        let files = BTreeMap::from([
            ("config.json".into(), 10),
            ("tokenizer.json".into(), 20),
            ("quantization_config.json".into(), 5),
            ("model.safetensors".into(), 100),
            ("ngram_embedding.safetensors".into(), 1_000),
            ("mtp_hyper_connection_mixer_patch.safetensors".into(), 2_000),
            ("sub/config.json".into(), 11),
            ("sub/quantization_config.json".into(), 6),
            ("sub/model.safetensors".into(), 200),
            ("sub/model.safetensors.index.json".into(), 13),
            ("sub/quantization_config-4bpw.json".into(), 7),
            ("sub/config-4bpw.json".into(), 8),
            ("sub/model-4bpw.safetensors".into(), 400),
            ("sub/ngram_embedding.safetensors".into(), 3_000),
            (
                "sub/mtp_hyper_connection_mixer_patch.safetensors".into(),
                4_000,
            ),
            ("sub/ngram_embedding-4bpw.safetensors".into(), 9_000),
            (
                "sub/mtp_hyper_connection_mixer_patch-4bpw.safetensors".into(),
                9_000,
            ),
            ("sub/other.safetensors".into(), 9_000),
            ("sub/draft/ngram_embedding.safetensors".into(), 9_000),
            (
                "other/mtp_hyper_connection_mixer_patch.safetensors".into(),
                9_000,
            ),
            ("../quantization_config.json".into(), 9_000),
            ("../config.json".into(), 9_000),
            ("../model.safetensors".into(), 9_000),
            ("sub/../ngram_embedding.safetensors".into(), 9_000),
            (
                "sub/./mtp_hyper_connection_mixer_patch.safetensors".into(),
                9_000,
            ),
            ("/ngram_embedding.safetensors".into(), 9_000),
            (
                "sub\\mtp_hyper_connection_mixer_patch.safetensors".into(),
                9_000,
            ),
        ]);
        let choices = variants(&files);
        assert_eq!(choices.len(), 3);
        for (id, folder, size, model) in [
            ("", "", 3_135, "model.safetensors"),
            ("sub", "sub/", 7_250, "model.safetensors"),
            (
                "sub#quantization_config-4bpw.json",
                "sub/",
                7_435,
                "model-4bpw.safetensors",
            ),
        ] {
            let choice = choices.iter().find(|choice| choice.id == id).unwrap();
            assert_eq!(choice.size_bytes, size);
            for name in [
                "ngram_embedding.safetensors",
                "mtp_hyper_connection_mixer_patch.safetensors",
            ] {
                assert_eq!(choice.files[name], format!("{folder}{name}"));
            }
            let actual_weights: Vec<_> = choice
                .files
                .keys()
                .filter(|name| name.ends_with(".safetensors"))
                .map(String::as_str)
                .collect();
            let mut expected = vec![
                model,
                "ngram_embedding.safetensors",
                "mtp_hyper_connection_mixer_patch.safetensors",
            ];
            expected.sort_unstable();
            assert_eq!(actual_weights, expected);
            assert!(choice.files.values().all(|name| safe_file(name)));
        }
    }

    #[test]
    fn selected_flash_variant_assembles_into_an_inspectable_checkpoint() {
        fn shard(path: &Path, header: Value, payload: &[u8]) {
            let header = serde_json::to_vec(&header).unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(payload);
            fs::write(path, bytes).unwrap();
        }
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("source");
        let assembled = root.path().join("assembled");
        fs::create_dir(&source).unwrap();
        fs::create_dir(&assembled).unwrap();
        fs::write(source.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();
        fs::write(source.join("tokenizer.json"), "{}").unwrap();
        fs::write(source.join("quantization_config.json"), serde_json::to_vec(&serde_json::json!({
            "quant_method":"exl3", "bits":2.05,
            "tensor_storage":{
                "model.linear":{"quant_format":"exl3"},
                "sidecars":{"stored_tensors":{"ple.sidecar":{"shape":[1]},"mtp.sidecar":{"shape":[1]}}}
            }
        })).unwrap()).unwrap();
        shard(
            &source.join("model.safetensors"),
            serde_json::json!({
                "model.linear.trellis":{"dtype":"U16","shape":[1,1,16],"data_offsets":[0,32]},
                "model.linear.suh":{"dtype":"F16","shape":[16],"data_offsets":[32,64]},
                "model.linear.svh":{"dtype":"F16","shape":[16],"data_offsets":[64,96]}
            }),
            &[0; 96],
        );
        for (name, tensor) in [
            ("ngram_embedding.safetensors", "ple.sidecar"),
            (
                "mtp_hyper_connection_mixer_patch.safetensors",
                "mtp.sidecar",
            ),
        ] {
            shard(
                &source.join(name),
                serde_json::json!({tensor:{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}),
                &[0; 2],
            );
        }
        let files = fs::read_dir(&source)
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                (
                    entry.file_name().into_string().unwrap(),
                    entry.metadata().unwrap().len(),
                )
            })
            .collect();
        let choices = variants(&files);
        assert_eq!(choices.len(), 1);
        for (local, remote) in &choices[0].files {
            fs::copy(source.join(remote), assembled.join(local)).unwrap();
        }
        let checkpoint = crate::checkpoint::inspect(&assembled).unwrap();
        assert_eq!(checkpoint.model_type, "qwen4_exp");
        assert_eq!(checkpoint.tensors.len(), 5);
        for tensor in ["ple.sidecar", "mtp.sidecar"] {
            assert_eq!(checkpoint.tensors[tensor].read_bytes().unwrap(), [0, 0]);
        }
    }

    #[test]
    fn discovers_root_and_named_quantizations() {
        let files = BTreeMap::from([
            ("config.json".into(), 10),
            ("tokenizer.json".into(), 20),
            ("quantization_config.json".into(), 5),
            ("model.safetensors".into(), 100),
            ("quantization_config-4bpw.json".into(), 6),
            ("model-4bpw.safetensors".into(), 200),
        ]);
        let choices = variants(&files);
        assert_eq!(choices.len(), 2);
        let root = choices.iter().find(|choice| choice.id.is_empty()).unwrap();
        let named = choices.iter().find(|choice| !choice.id.is_empty()).unwrap();
        assert_eq!(root.size_bytes, 135);
        assert_eq!(named.id, "#quantization_config-4bpw.json");
        assert_eq!(named.size_bytes, 236);
    }
}

#[cfg(kani)]
mod verification {
    use super::*;

    #[kani::proof]
    #[kani::unwind(45)]
    fn qwen4_template_requires_its_verified_config_and_an_empty_slot() {
        let mut id = *b"2b41c8b4e2d42db09607c728785cb5e2bb47b60a";
        let position = usize::from(kani::any_where(|p: &u8| *p < 40));
        let byte = kani::any::<u8>() & 0x7f;
        let same_digest = id[position].eq_ignore_ascii_case(&byte);
        id[position] = byte;
        // Every byte is ASCII, including the replacement.
        let digest = unsafe { std::str::from_utf8_unchecked(&id) };
        let present: bool = kani::any();
        let lfs: bool = kani::any();
        let own: bool = kani::any();
        let use_reference = needs_qwen4_chat_template(present.then_some((digest, lfs)), own);
        assert_eq!(use_reference, present && same_digest && !lfs && !own);
        kani::cover!(use_reference);
        kani::cover!(present && same_digest && !lfs && own && !use_reference);
        kani::cover!(present && !same_digest && !lfs && !own && !use_reference);
        kani::cover!(!present && !use_reference);
    }

    // Bounded metadata admission only: not a proof of hashing or filesystem I/O.
    // Proves the allocation-free core that `RepoFile::content_identity` wraps.
    // Bounded so that CBMC finishes: the length comes from the lengths around
    // both accepted widths, and every character is a fixed mixed-case hex digit
    // except one symbolic ASCII character at a symbolic position.
    #[kani::proof]
    #[kani::unwind(70)]
    fn checkpoint_digest_family_and_syntax_are_required() {
        const DIGITS: &[u8; 22] = b"0123456789abcdefABCDEF";
        let lfs: bool = kani::any();
        let present: bool = kani::any();
        let length: u8 = [0, 39, 40, 41, 63, 64, 65][kani::any_where(|choice: &usize| *choice < 7)];
        let probe: u8 = kani::any_where(|probe: &u8| *probe < length.max(1));
        let character = kani::any::<u8>() & 0x7f;
        let mut bytes = [0u8; 65];
        let mut hexadecimal = true;
        for (index, slot) in (0u8..).zip(bytes.iter_mut()) {
            *slot = DIGITS[usize::from(index) % DIGITS.len()];
        }
        if length > 0 {
            bytes[usize::from(probe)] = character;
            hexadecimal = character.is_ascii_hexdigit();
        }
        // SAFETY: every byte is below 0x80, so the slice is ASCII and valid UTF-8.
        // Skipping validation keeps CBMC out of the UTF-8 decoder loop.
        let hash = unsafe { core::str::from_utf8_unchecked(&bytes[..usize::from(length)]) };
        let result = checked_content_identity(lfs.then_some(hash), present.then_some(hash));
        let expected = hexadecimal
            && if lfs {
                length == 64
            } else {
                present && length == 40
            };
        assert_eq!(result.is_ok(), expected);
        if let Ok((identity, from_lfs)) = result {
            assert_eq!(from_lfs, lfs);
            assert_eq!(identity.len(), usize::from(length));
        }
        if !lfs && !present {
            assert_eq!(result, Err(ContentIdentityRejection::MissingBlob));
        }
        kani::cover!(lfs && expected);
        kani::cover!(!lfs && expected);
        kani::cover!(length == 64 && !hexadecimal);
        kani::cover!(!expected);
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn repository_names_have_one_nonempty_safe_separator() {
        let bytes: [u8; 8] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= bytes.len());
        let name = &bytes[..len];
        let expected = !name.is_empty()
            && name.iter().filter(|&&byte| byte == b'/').count() == 1
            && name[0] != b'/'
            && name[name.len() - 1] != b'/'
            && name
                .iter()
                .all(|byte| byte.is_ascii_alphanumeric() || b"-._/".contains(byte));
        assert_eq!(valid_repo_bytes(name), expected);
        kani::cover!(valid_repo_bytes(name));
        kani::cover!(!valid_repo_bytes(name));
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn accepted_checkpoint_paths_have_no_traversal_component() {
        let bytes: [u8; 8] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= bytes.len());
        let name = &bytes[..len];
        if safe_file_bytes(name) {
            assert!(!name.is_empty());
            assert_ne!(name[0], b'/');
            assert!(!name.contains(&b'\\'));
            assert!(
                name.split(|&byte| byte == b'/')
                    .all(|part| !part.is_empty() && part != b"." && part != b"..")
            );
        }
        kani::cover!(safe_file_bytes(name));
        kani::cover!(!safe_file_bytes(name));
    }
}

#[cfg(kani)]
mod preview_proofs {
    #[kani::proof]
    #[kani::unwind(20)]
    fn lfm3_text_and_vision_are_supported() {
        let vision: bool = kani::any();
        let unknown: bool = kani::any();
        let kind = match (vision, unknown) {
            (false, false) => "lfm3",
            (true, false) => "lfm3_vl",
            (false, true) => "lfm3_unknown",
            (true, true) => "lfm3_vl_extra",
        };
        assert_eq!(super::model_type_supported(Some(kind)), !unknown);
        assert!(!super::model_type_supported(None));
        kani::cover!(vision && !unknown);
        kani::cover!(!vision && !unknown);
        kani::cover!(vision && unknown);
        kani::cover!(!vision && unknown);
    }

    #[kani::proof]
    fn preview_cache_arithmetic() {
        let layers = u64::from(kani::any::<u8>());
        let heads = u64::from(kani::any::<u8>());
        let dimension = u64::from(kani::any::<u8>());
        let result = super::kv_bytes_per_token(layers, heads, dimension).unwrap();
        assert_eq!(
            u128::from(result),
            u128::from(layers) * u128::from(heads) * u128::from(dimension) * 4
        );
        kani::cover!(layers == 0);
        kani::cover!(layers == 255 && heads == 255 && dimension == 255);
        assert_eq!(super::kv_bytes_per_token(u64::MAX, 2, 1), None);
    }
}

#[cfg(test)]
#[path = "hub/dflash_download_tests.rs"]
mod dflash_download_tests;

#[cfg(test)]
#[path = "hub/redirect_download_tests.rs"]
mod redirect_download_tests;
