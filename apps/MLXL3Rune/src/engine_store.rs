//! Engine updates outside the signed application (`EngineRuntimeStore.swift`), in the folder the
//! SwiftUI app uses (`~/Library/Application Support/io.mlxl3.desktop/Engines`). Activation changes one
//! atomic pointer (`current.json`) only after every file and the executable itself pass.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::i18n::l;
use crate::updater::{EngineIdentity, Release, Version, run_process, sha256_file, valid_digest};

pub const PROTOCOL_VERSION: i64 = 1;
const RUNTIME_FILES: [&str; 4] = ["mlxl3", "libmlx.dylib", "libjaccl.dylib", "mlx.metallib"];
pub const MAXIMUM_FILE_BYTES: u64 = 256 * 1_024 * 1_024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineError {
    Incompatible,
    InvalidArchive,
    Integrity,
}

impl EngineError {
    pub fn message(self) -> &'static str {
        match self {
            EngineError::Incompatible => l(
                "Ce moteur est incompatible avec cette app ou ce Mac. Le moteur embarqué reste disponible.",
                "This engine is incompatible with this app or Mac. The bundled engine remains available.",
            ),
            EngineError::InvalidArchive => l(
                "L’archive du moteur est invalide. Aucun moteur n’a été activé.",
                "Invalid engine archive. No engine was activated.",
            ),
            EngineError::Integrity => l(
                "Les fichiers du moteur ne correspondent pas aux empreintes attendues.",
                "Engine files do not match their expected checksums.",
            ),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FileRecord {
    pub size: i64,
    pub sha256: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Manifest {
    pub schema: i64,
    pub backend: Option<String>,
    pub version: String,
    pub release_tag: Option<String>,
    pub bridge_protocol: i64,
    pub architecture: String,
    pub minimum_macos: String,
    pub minimum_app_version: String,
    pub files: BTreeMap<String, FileRecord>,
}

fn digits_and_dots(v: &str) -> bool {
    v.bytes().all(|b| b.is_ascii_digit() || b == b'.')
}

impl Manifest {
    pub fn runtime_files(&self) -> BTreeSet<String> {
        if self.schema == 2 {
            ["mlxl3".to_string()].into()
        } else {
            RUNTIME_FILES.iter().map(|s| s.to_string()).collect()
        }
    }

    /// `validateRuntimeInfo`: what `mlxl3 runtime-info` says must match the manifest (MLX only).
    pub fn validate_runtime_info(&self, payload: Option<&Value>) -> Result<(), EngineError> {
        let get = |k: &str| payload.and_then(|p| p.get(k));
        let ok = get("backend").and_then(Value::as_str) == Some("mlx")
            && get("bridge_protocol").and_then(Value::as_i64) == Some(PROTOCOL_VERSION)
            && get("bridge_protocol").is_some_and(|v| v.is_i64() || v.is_u64())
            && get("version").and_then(Value::as_str) == Some(self.version.as_str())
            && get("mlx_enabled").and_then(Value::as_bool) == Some(self.schema == 1)
            && (self.schema == 1
                || (get("backend").and_then(Value::as_str) == Some("metal")
                    && get("chat_enabled").and_then(Value::as_bool) == Some(true)
                    && get("architecture").and_then(Value::as_str) == Some("aarch64")));
        if ok {
            Ok(())
        } else {
            Err(EngineError::Incompatible)
        }
    }

    pub fn validate(
        &self,
        app_version: &str,
        expected: Option<&str>,
        os_version: &str,
    ) -> Result<(), EngineError> {
        let incoming = Version::parse(&self.version);
        let minimum_app = Version::parse(&self.minimum_app_version);
        let ok = self.schema == 1
            && self.backend.is_none()
            && self.bridge_protocol == PROTOCOL_VERSION
            && self.architecture == "arm64"
            && incoming.is_some()
            && self.version.split('.').filter(|p| !p.is_empty()).count() == 3
            && digits_and_dots(&self.version)
            && minimum_app
                .as_ref()
                .is_some_and(|m| Version::parse(app_version).is_some_and(|a| a >= *m))
            && Version::parse(&self.minimum_macos)
                .is_some_and(|m| Version::parse(os_version).is_some_and(|o| o >= m))
            && expected.is_none_or(|e| self.version == e)
            && self.release_tag.as_deref().is_none_or(|t| {
                EngineIdentity::parse(t)
                    .is_some_and(|i| Some(&i.version) == incoming.as_ref() && !i.legacy)
            })
            && self.files.keys().cloned().collect::<BTreeSet<_>>() == self.runtime_files()
            && self.files.values().all(|f| {
                f.size > 0
                    && (f.size as u64) <= MAXIMUM_FILE_BYTES
                    && valid_digest(&format!("sha256:{}", f.sha256))
            })
            && incoming.is_some_and(|v| v >= Version::parse("1.2.0").unwrap());
        if ok {
            Ok(())
        } else {
            Err(EngineError::Incompatible)
        }
    }
}

/// `current.json` / `previous.json`, as `JSONEncoder` writes them.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Pointer {
    pub version: String,
    #[serde(
        rename = "releaseTag",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub release_tag: Option<String>,
    #[serde(
        rename = "archiveSHA256",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub archive_sha256: Option<String>,
    #[serde(
        rename = "manifestSHA256",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub manifest_sha256: Option<String>,
}

impl Pointer {
    pub fn directory_name(&self) -> String {
        match (&self.release_tag, &self.archive_sha256) {
            (Some(t), Some(a)) => format!("{t}-{a}"),
            _ => format!("v{}", self.version),
        }
    }
    pub fn display_version(&self) -> String {
        self.release_tag
            .as_deref()
            .and_then(EngineIdentity::parse)
            .map(|i| i.raw)
            .unwrap_or_else(|| format!("{}-legacy", self.version))
    }
}

pub fn os_version() -> String {
    crate::macos::os_version_string()
}

pub fn root() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("Library/Application Support/io.mlxl3.desktop/Engines")
}

fn require_regular_file(path: &Path, maximum: u64) -> Result<u64, EngineError> {
    let m = std::fs::symlink_metadata(path).map_err(|_| EngineError::InvalidArchive)?;
    if !m.file_type().is_file() || m.len() > maximum {
        return Err(EngineError::InvalidArchive);
    }
    Ok(m.len())
}

pub fn read_manifest(directory: &Path) -> Result<Manifest, EngineError> {
    let url = directory.join("engine.json");
    require_regular_file(&url, 64 * 1_024)?;
    let data = std::fs::read(&url).map_err(|_| EngineError::InvalidArchive)?;
    serde_json::from_slice(&data).map_err(|_| EngineError::InvalidArchive)
}

pub fn read_pointer(url: &Path) -> Result<Pointer, EngineError> {
    require_regular_file(url, 1_024)?;
    let pointer: Pointer =
        serde_json::from_slice(&std::fs::read(url).map_err(|_| EngineError::InvalidArchive)?)
            .map_err(|_| EngineError::InvalidArchive)?;
    if pointer.version.split('.').count() != 3
        || Version::parse(&pointer.version).is_none()
        || !digits_and_dots(&pointer.version)
    {
        return Err(EngineError::Incompatible);
    }
    if pointer.release_tag.is_some()
        || pointer.archive_sha256.is_some()
        || pointer.manifest_sha256.is_some()
    {
        let ok = (|| {
            let tag = pointer.release_tag.as_deref()?;
            let identity = EngineIdentity::parse(tag)?;
            let (archive, manifest) = (
                pointer.archive_sha256.as_deref()?,
                pointer.manifest_sha256.as_deref()?,
            );
            Some(
                !identity.legacy
                    && tag == format!("engine-v{}", identity.raw)
                    && Some(&identity.version) == Version::parse(&pointer.version).as_ref()
                    && [archive, manifest]
                        .iter()
                        .all(|d| valid_digest(&format!("sha256:{d}")) && *d == d.to_lowercase()),
            )
        })();
        if ok != Some(true) {
            return Err(EngineError::Incompatible);
        }
    }
    Ok(pointer)
}

fn verify_pointer(
    pointer: &Pointer,
    directory: &Path,
    app_version: &str,
) -> Result<(), EngineError> {
    verify(directory, app_version, &pointer.version)?;
    if let Some(expected) = &pointer.manifest_sha256
        && sha256_file(&directory.join("engine.json")).map_err(|_| EngineError::Integrity)?
            != *expected
    {
        return Err(EngineError::Integrity);
    }
    if let (Some(tag), Some(expected)) =
        (read_manifest(directory)?.release_tag, &pointer.release_tag)
        && tag != *expected
    {
        return Err(EngineError::Integrity);
    }
    Ok(())
}

pub fn verify(directory: &Path, app_version: &str, expected: &str) -> Result<(), EngineError> {
    let m = std::fs::symlink_metadata(directory).map_err(|_| EngineError::InvalidArchive)?;
    if !m.file_type().is_dir() {
        return Err(EngineError::InvalidArchive);
    }
    let manifest = read_manifest(directory)?;
    manifest.validate(app_version, Some(expected), &os_version())?;
    for (name, record) in &manifest.files {
        let file = directory.join(name);
        let size = require_regular_file(&file, MAXIMUM_FILE_BYTES)?;
        if size as i64 != record.size
            || sha256_file(&file).map_err(|_| EngineError::Integrity)?
                != record.sha256.to_lowercase()
        {
            return Err(EngineError::Integrity);
        }
    }
    Ok(())
}

fn is_executable(p: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(p)
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

/// `resolve(appVersion:root:bundledVersion:)`: the managed engine when it is newer than the bundled
/// one and passes every check, its own `runtime-info` included.
pub fn resolve(app_version: &str, root: &Path, bundled_version: &str) -> Option<PathBuf> {
    let pointer = read_pointer(&root.join("current.json")).ok()?;
    let incoming = EngineIdentity::parse(&pointer.display_version())?;
    let bundled = EngineIdentity::parse(bundled_version)?;
    if incoming <= bundled {
        return None;
    }
    // Never mask an equally based bundle with unidentifiable historical bytes.
    if pointer.release_tag.is_none() && incoming.version <= bundled.version {
        return None;
    }
    let directory = root.join(pointer.directory_name());
    if directory.join("disabled").exists() {
        return None;
    }
    verify_pointer(&pointer, &directory, app_version).ok()?;
    let executable = directory.join("mlxl3");
    if !is_executable(&executable) {
        return None;
    }
    let data = run_process(
        &executable.to_string_lossy(),
        &["runtime-info"],
        64 * 1_024,
        3.0,
    )
    .ok()?;
    read_manifest(&directory)
        .ok()?
        .validate_runtime_info(serde_json::from_slice::<Value>(&data).ok().as_ref())
        .ok()?;
    Some(executable)
}

/// `isExecutableLaunchFailure`: the file cannot be executed (not a resource shortage).
pub fn is_executable_launch_failure(e: &std::io::Error) -> bool {
    e.raw_os_error()
        .is_some_and(|c| [libc::ENOEXEC, libc::ENOENT, libc::EACCES].contains(&c))
}

/// `reject`: an engine that could not start is disabled; the bundled one is used again.
pub fn reject(executable: &Path, root: &Path) -> bool {
    let Some(active) = resolve("999.0.0", root, "0.0.0") else {
        return false;
    };
    if active != executable {
        return false;
    }
    std::fs::write(active.with_file_name("disabled"), b"").is_ok()
}

/// `bundledVersion`: the release tag or version of the app's own runtime.
pub fn bundled_version(resources: Option<&Path>, app_version: Option<&str>) -> String {
    if let Some(m) = resources.and_then(|r| read_manifest(&r.join("runtime")).ok()) {
        return m
            .release_tag
            .as_deref()
            .and_then(EngineIdentity::parse)
            .map(|i| i.raw)
            .unwrap_or(m.version);
    }
    app_version.unwrap_or("1.2.0").to_string()
}

/// `installedVersion`: the managed engine's identity when it is the one in use.
pub fn installed_version(app_version: &str, root: &Path, bundled: &str) -> String {
    let (Some(executable), Ok(pointer)) = (
        resolve(app_version, root, bundled),
        read_pointer(&root.join("current.json")),
    ) else {
        return bundled.to_string();
    };
    if executable
        .parent()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_string())
        != Some(pointer.directory_name())
    {
        return bundled.to_string();
    }
    pointer.display_version()
}

/// `stage`: the manifest's exact members are read out of the archive one by one and written to paths
/// built here; links, duplicates, extra files and traversal names are refused before anything is written.
pub fn stage(
    archive: &Path,
    directory: &Path,
    release_version: &str,
    app_version: &str,
) -> Result<(), String> {
    let a = archive.to_string_lossy().to_string();
    let invalid = || EngineError::InvalidArchive.message().to_string();
    let listing = run_process("/usr/bin/tar", &["-tzf", &a], 64 * 1_024, 60.0)?;
    let text = String::from_utf8(listing).map_err(|_| invalid())?;
    let members: Vec<&str> = text.split('\n').filter(|l| !l.is_empty()).collect();
    let allowed_all: BTreeSet<&str> = RUNTIME_FILES
        .iter()
        .copied()
        .chain(["engine.json"])
        .collect();
    if members.len() < 2
        || members.len() > 5
        || members.iter().filter(|m| **m == "engine.json").count() != 1
        || !members.iter().all(|m| allowed_all.contains(m))
    {
        return Err(invalid());
    }
    let verbose = String::from_utf8(run_process(
        "/usr/bin/tar",
        &["-tvzf", &a],
        64 * 1_024,
        60.0,
    )?)
    .map_err(|_| invalid())?;
    let types: Vec<&str> = verbose.split('\n').filter(|l| !l.is_empty()).collect();
    if types.len() != members.len() || !types.iter().all(|t| t.starts_with('-')) {
        return Err(invalid());
    }
    let manifest_data = run_process(
        "/usr/bin/tar",
        &["-xOzf", &a, "engine.json"],
        64 * 1_024,
        60.0,
    )?;
    let manifest: Manifest = serde_json::from_slice(&manifest_data).map_err(|_| invalid())?;
    manifest
        .validate(app_version, Some(release_version), &os_version())
        .map_err(|e| e.message().to_string())?;
    let allowed: BTreeSet<String> = manifest
        .runtime_files()
        .into_iter()
        .chain(["engine.json".to_string()])
        .collect();
    if members.len() != allowed.len()
        || members
            .iter()
            .map(|m| m.to_string())
            .collect::<BTreeSet<_>>()
            != allowed
    {
        return Err(invalid());
    }
    std::fs::create_dir(directory).map_err(|e| e.to_string())?;
    std::fs::write(directory.join("engine.json"), &manifest_data).map_err(|e| e.to_string())?;
    for name in manifest.runtime_files() {
        let record = &manifest.files[&name];
        let data = run_process(
            "/usr/bin/tar",
            &["-xOzf", &a, &name],
            record.size as usize,
            60.0,
        )?;
        if data.len() as i64 != record.size {
            return Err(EngineError::Integrity.message().into());
        }
        let file = directory.join(&name);
        std::fs::write(&file, data).map_err(|e| e.to_string())?;
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(
            &file,
            std::fs::Permissions::from_mode(if name == "mlx.metallib" { 0o600 } else { 0o700 }),
        )
        .map_err(|e| e.to_string())?;
    }
    verify(directory, app_version, release_version).map_err(|e| e.message().to_string())
}

fn release_identity(release: &Release) -> Result<EngineIdentity, String> {
    let incompatible = || EngineError::Incompatible.message().to_string();
    let identity = EngineIdentity::parse(&release.tag).ok_or_else(incompatible)?;
    if identity.legacy
        || release.tag != format!("engine-v{}", identity.raw)
        || Some(&identity.version) != Version::parse(&release.version).as_ref()
    {
        return Err(incompatible());
    }
    Ok(identity)
}

/// `install(archive:release:appVersion:root:)`.
pub fn install(
    archive: &Path,
    release: &Release,
    app_version: &str,
    root: &Path,
) -> Result<(), String> {
    release_identity(release)?;
    let size = require_regular_file(archive, 1_500_000_000).map_err(|e| e.message().to_string())?;
    let integrity = || EngineError::Integrity.message().to_string();
    let digest = release
        .asset
        .digest
        .clone()
        .filter(|d| valid_digest(d))
        .ok_or_else(integrity)?;
    if size as i64 != release.asset.size || sha256_file(archive)? != digest[7..].to_lowercase() {
        return Err(integrity());
    }
    std::fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let stage_url = root.join(format!(".stage-{}", crate::macos::uuid()));
    let result = (|| {
        stage(archive, &stage_url, &release.version, app_version)?;
        let manifest = read_manifest(&stage_url).map_err(|e| e.message().to_string())?;
        if manifest
            .release_tag
            .as_ref()
            .is_some_and(|t| *t != release.tag)
        {
            return Err(EngineError::Incompatible.message().to_string());
        }
        for name in manifest.runtime_files() {
            if name == "mlx.metallib" {
                continue;
            }
            let file = stage_url.join(&name).to_string_lossy().to_string();
            run_process(
                "/usr/bin/lipo",
                &[&file, "-verify_arch", "arm64"],
                256 * 1_024 * 1_024,
                60.0,
            )?;
            run_process(
                "/usr/bin/codesign",
                &["--verify", "--strict", &file],
                256 * 1_024 * 1_024,
                60.0,
            )?;
        }
        let executable = stage_url.join("mlxl3").to_string_lossy().to_string();
        let info = run_process(&executable, &["runtime-info"], 256 * 1_024 * 1_024, 60.0)?;
        manifest
            .validate_runtime_info(serde_json::from_slice::<Value>(&info).ok().as_ref())
            .map_err(|e| e.message().to_string())?;
        run_process(&executable, &["list", "--json"], 256 * 1_024 * 1_024, 60.0)?;
        publish_validated_stage(&stage_url, release, app_version, root)
    })();
    let _ = std::fs::remove_dir_all(&stage_url);
    result
}

/// `publishValidatedStage`: committed only after the archive, signatures and runtime-info passed.
pub fn publish_validated_stage(
    stage_url: &Path,
    release: &Release,
    app_version: &str,
    root: &Path,
) -> Result<(), String> {
    let identity = release_identity(release)?;
    let incompatible = || EngineError::Incompatible.message().to_string();
    let digest = release
        .asset
        .digest
        .clone()
        .filter(|d| valid_digest(d))
        .ok_or_else(incompatible)?;
    let pointer = Pointer {
        version: release.version.clone(),
        release_tag: Some(release.tag.clone()),
        archive_sha256: Some(digest[7..].to_lowercase()),
        manifest_sha256: Some(sha256_file(&stage_url.join("engine.json"))?),
    };
    verify_pointer(&pointer, stage_url, app_version).map_err(|e| e.message().to_string())?;
    if let Ok(active) = read_pointer(&root.join("current.json"))
        && let Some(previous) = EngineIdentity::parse(&active.display_version())
        && identity < previous
    {
        return Err(incompatible());
    }
    let destination = root.join(pointer.directory_name());
    if destination.exists() {
        verify_pointer(&pointer, &destination, app_version).map_err(|e| e.message().to_string())?;
        if destination.join("disabled").exists() {
            return Err(incompatible());
        }
    } else {
        std::fs::rename(stage_url, &destination).map_err(|e| e.to_string())?;
    }
    write_pointer(&pointer, root)?;
    prune_unused(root, std::time::SystemTime::now());
    Ok(())
}

fn write_pointer(value: &Pointer, root: &Path) -> Result<(), String> {
    let pointer = root.join("current.json");
    if let Ok(old) = std::fs::read(&pointer) {
        atomic_write(&root.join("previous.json"), &old)?
    }
    // `JSONEncoder`: compact, keys in declaration order, slashes escaped.
    let text = serde_json::to_string(value)
        .map_err(|e| e.to_string())?
        .replace('/', "\\/");
    atomic_write(&pointer, text.as_bytes())
}

fn atomic_write(path: &Path, data: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension(format!("tmp-{}", crate::macos::uuid()));
    std::fs::write(&tmp, data)
        .and_then(|_| std::fs::rename(&tmp, path))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            e.to_string()
        })
}

/// `pruneUnused`: engines other than the current and previous ones, and staging folders older than a day.
pub fn prune_unused(root: &Path, now: std::time::SystemTime) -> Vec<String> {
    let Ok(current) = read_pointer(&root.join("current.json")) else {
        return vec![];
    };
    let mut keep: BTreeSet<String> = [current.directory_name()].into();
    if let Ok(previous) = read_pointer(&root.join("previous.json")) {
        keep.insert(previous.directory_name());
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return vec![];
    };
    let mut removed = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let Ok(m) = std::fs::symlink_metadata(entry.path()) else {
            continue;
        };
        if keep.contains(&name) || !m.file_type().is_dir() {
            continue;
        }
        let stale = if let Some(id) = name.strip_prefix(".stage-") {
            crate::agent_store::is_uuid(id)
                && m.modified()
                    .ok()
                    .and_then(|t| now.duration_since(t).ok())
                    .is_some_and(|d| d.as_secs_f64() > 86_400.0)
        } else {
            is_engine_directory_name(&name)
        };
        if stale && std::fs::remove_dir_all(entry.path()).is_ok() {
            removed.push(name)
        }
    }
    removed.sort();
    removed
}

/// `engine-v<identity>-<archive sha256>` or `v<x.y.z>`.
pub fn is_engine_directory_name(name: &str) -> bool {
    if let Some(version) = name.strip_prefix('v') {
        return version.split('.').count() == 3
            && Version::parse(version).is_some()
            && digits_and_dots(version);
    }
    let Some(dash) = name.rfind('-').filter(|_| name.starts_with("engine-v")) else {
        return false;
    };
    let digest = &name[dash + 1..];
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && EngineIdentity::parse(&name[..dash]).is_some()
}
