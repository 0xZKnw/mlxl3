//! App and engine updates (`UpdateManager.swift`): GitHub releases of 0xZKnw/trellis, the Desktop DMG
//! and the engine archive downloaded into `~/Library/Caches/io.mlxl3.desktop/Updates`, checked against
//! GitHub's SHA-256, then installed: the engine through `engine_store`, the app by the same detached
//! zsh script as SwiftUI (it waits for this process to exit, swaps the bundle and reopens it).

use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use serde::{Deserialize, Deserializer};

use crate::State;
use crate::engine::{Event, Inbox};
use crate::i18n::{l, ls};

pub const REPOSITORY: &str = "0xZKnw/trellis";
pub const RELEASES_URL: &str = "https://api.github.com/repos/0xZKnw/trellis/releases?per_page=100";
const LATEST_URL: &str = "https://api.github.com/repos/0xZKnw/trellis/releases/latest";

// MARK: versions

/// `SemanticVersion`: one to three numbers, trailing zeros dropped ("1.0" == "1").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Version(pub Vec<i64>);

impl Version {
    pub fn parse(raw: &str) -> Option<Version> {
        let mut v = raw.trim_matches(|c: char| c.is_whitespace());
        if let Some(rest) = v.strip_prefix('v').or_else(|| v.strip_prefix('V')) {
            v = rest
        }
        let pieces: Vec<&str> = v.split('.').collect();
        if !(1..=3).contains(&pieces.len()) {
            return None;
        }
        let mut parsed = Vec::new();
        for piece in pieces {
            if piece.is_empty()
                || !piece.bytes().all(|b| b.is_ascii_digit())
                || (piece.len() > 1 && piece.starts_with('0'))
            {
                return None;
            }
            parsed.push(piece.parse::<i64>().ok()?);
        }
        while parsed.len() > 1 && parsed.last() == Some(&0) {
            parsed.pop();
        }
        Some(Version(parsed))
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        for i in 0..self.0.len().max(other.0.len()) {
            let (a, b) = (
                self.0.get(i).copied().unwrap_or(0),
                other.0.get(i).copied().unwrap_or(0),
            );
            if a != b {
                return a.cmp(&b);
            }
        }
        Ordering::Equal
    }
}
impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// `EngineReleaseIdentity`: `x.y.z`, `x.y.z-beta.N` or `x.y.z-legacy`, with or without `engine-v`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineIdentity {
    pub version: Version,
    pub raw: String,
    pub beta: Option<i64>,
    pub legacy: bool,
}

fn digits_and_dots(v: &str) -> bool {
    v.bytes().all(|b| b.is_ascii_digit() || b == b'.')
}

impl EngineIdentity {
    pub fn parse(value: &str) -> Option<EngineIdentity> {
        let raw = value.strip_prefix("engine-v").unwrap_or(value);
        let legacy = raw.ends_with("-legacy");
        let base = if legacy { &raw[..raw.len() - 7] } else { raw };
        let parts: Vec<&str> = base.split("-beta.").collect();
        if !(1..=2).contains(&parts.len())
            || parts[0].split('.').count() != 3
            || !digits_and_dots(parts[0])
        {
            return None;
        }
        let version = Version::parse(parts[0])?;
        let mut beta = None;
        if parts.len() == 2 {
            if legacy || parts[1].starts_with('0') || !parts[1].bytes().all(|b| b.is_ascii_digit())
            {
                return None;
            }
            let n = parts[1].parse::<i64>().ok().filter(|n| *n > 0)?;
            beta = Some(n);
        }
        Some(EngineIdentity {
            version,
            raw: raw.to_string(),
            beta,
            legacy,
        })
    }

    fn less(&self, other: &Self) -> bool {
        if self.version != other.version {
            return self.version < other.version;
        }
        if self.legacy != other.legacy {
            return if self.legacy {
                other.beta.is_none()
            } else {
                self.beta.is_some()
            };
        }
        match (self.beta, other.beta) {
            (Some(a), Some(b)) => a < b,
            (Some(_), None) => true,
            _ => false,
        }
    }
}

impl PartialOrd for EngineIdentity {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(if self.less(other) {
            Ordering::Less
        } else if other.less(self) {
            Ordering::Greater
        } else {
            Ordering::Equal
        })
    }
}

// MARK: releases

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Asset {
    pub name: String,
    pub download_url: String,
    pub size: i64,
    pub digest: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Release {
    pub version: String,
    pub tag: String,
    pub title: String,
    pub notes: String,
    pub page_url: String,
    pub asset: Asset,
}

impl Release {
    pub fn beta_number(&self) -> Option<i64> {
        let parts: Vec<&str> = self.tag.split("-beta.").collect();
        if parts.len() == 2 {
            parse_int(parts[1])
        } else {
            None
        }
    }
    /// The `-b<N>-` build number of a Desktop DMG; 0 for an engine archive.
    pub fn build(&self) -> i64 {
        static BUILD: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        let re = BUILD.get_or_init(|| regex::Regex::new("-b[0-9]+-").unwrap());
        re.find(&self.asset.name)
            .and_then(|m| parse_int(&m.as_str()[2..m.as_str().len() - 1]))
            .unwrap_or(0)
    }
}

/// Swift's `Int(String)`: an optional sign, then ASCII digits.
fn parse_int(text: &str) -> Option<i64> {
    let digits = text
        .strip_prefix('+')
        .or_else(|| text.strip_prefix('-'))
        .unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.strip_prefix('+').unwrap_or(text).parse().ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    App,
    Engine,
}

impl Channel {
    pub fn asset_pattern(self, version: &str) -> String {
        // `String.range(of:options: .regularExpression)` anchors `$` at the very end (checked against Foundation).
        let end = r"\z";
        match self {
            Channel::App => format!(r"\AMLXL3-Desktop-v{version}-b[0-9]+-Apple-Silicon\.dmg{end}"),
            Channel::Engine => format!(r"\AMLXL3-Engine-v{version}-arm64\.tar\.gz{end}"),
        }
    }
}

/// `JSONDecoder`'s Int64: an integer, or a number that is exactly one.
fn int64<'de, D: Deserializer<'de>>(d: D) -> Result<i64, D::Error> {
    let n = serde_json::Number::deserialize(d)?;
    if let Some(v) = n.as_i64() {
        return Ok(v);
    }
    match n.as_f64() {
        Some(f)
            if f.fract() == 0.0 && (-9.223372036854776e18..9.223372036854776e18).contains(&f) =>
        {
            Ok(f as i64)
        }
        _ => Err(serde::de::Error::custom("not an Int64")),
    }
}

#[derive(Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
    #[serde(deserialize_with = "int64")]
    size: i64,
    #[serde(default)]
    digest: Option<String>,
}

#[derive(Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    body: Option<String>,
    html_url: String,
    draft: bool,
    prerelease: bool,
    assets: Vec<GitHubAsset>,
}

pub fn valid_digest(digest: &str) -> bool {
    digest.len() == 71
        && digest.starts_with("sha256:")
        && digest[7..].bytes().all(|b| b.is_ascii_hexdigit())
}

/// `trustedURL`: an https link to exactly this path on github.com, nothing else.
pub fn trusted_url(url: &str, path: &str) -> bool {
    let Some((parts, _)) = crate::deep_link::split(url) else {
        return false;
    };
    let decoded = crate::deep_link::decode(&parts.path).unwrap_or_default();
    // `URL.path` drops every trailing slash, decoded ones too, but keeps a lone root.
    let decoded = match decoded.trim_end_matches('/') {
        "" if !decoded.is_empty() => "/".to_string(),
        d => d.to_string(),
    };
    parts.scheme == "https"
        && parts.host.as_deref() == Some("github.com")
        && !parts.port
        && !parts.user
        && parts.query.is_none()
        && parts.fragment.is_none()
        && decoded == path
}

fn natural_less(a: &str, b: &str) -> bool {
    crate::macos::localized_standard_compare(a, b) == Ordering::Less
}

/// `selectRelease`: the newest usable release of a channel; betas only on the beta channel.
pub fn select_release(data: &[u8], channel: Channel, beta: bool) -> Result<Option<Release>, Error> {
    let payloads: Vec<GitHubRelease> = match serde_json::from_slice::<Vec<GitHubRelease>>(data) {
        Ok(list) => list,
        Err(_) => vec![serde_json::from_slice::<GitHubRelease>(data).map_err(|_| Error::Decoding)?],
    };
    let prefix = if channel == Channel::App {
        "v"
    } else {
        "engine-v"
    };
    let mut releases = Vec::new();
    for payload in payloads {
        if payload.draft || !payload.tag_name.starts_with(prefix) {
            continue;
        }
        let raw = &payload.tag_name[prefix.len()..];
        let parts: Vec<&str> = raw.split("-beta.").collect();
        match parts.len() {
            1 => {
                if payload.prerelease {
                    continue;
                }
            }
            2 => {
                let suffix = parts[1];
                if !beta
                    || !payload.prerelease
                    || suffix.is_empty()
                    || !suffix.bytes().all(|b| b.is_ascii_digit())
                    || suffix.starts_with('0')
                    || !suffix.parse::<i64>().is_ok_and(|n| n > 0)
                {
                    continue;
                }
            }
            _ => continue,
        }
        let version = parts[0];
        if version.split('.').count() != 3
            || !digits_and_dots(version)
            || Version::parse(version).is_none()
            || !trusted_url(
                &payload.html_url,
                &format!("/{REPOSITORY}/releases/tag/{}", payload.tag_name),
            )
        {
            continue;
        }
        let Ok(pattern) = regex::Regex::new(&channel.asset_pattern(&regex::escape(raw))) else {
            continue;
        };
        let mut best: Option<Asset> = None;
        for asset in payload.assets {
            let Some(digest) = asset.digest.clone() else {
                continue;
            };
            if !pattern.is_match(&asset.name)
                || asset.size <= 0
                || asset.size > 1_500_000_000
                || !valid_digest(&digest)
                || !trusted_url(
                    &asset.browser_download_url,
                    &format!(
                        "/{REPOSITORY}/releases/download/{}/{}",
                        payload.tag_name, asset.name
                    ),
                )
            {
                continue;
            }
            let candidate = Asset {
                name: asset.name,
                download_url: asset.browser_download_url,
                size: asset.size,
                digest: Some(digest),
            };
            if best
                .as_ref()
                .is_none_or(|b| natural_less(&b.name, &candidate.name))
            {
                best = Some(candidate)
            }
        }
        let Some(asset) = best else { continue };
        releases.push(Release {
            version: version.to_string(),
            title: payload.name.unwrap_or_else(|| payload.tag_name.clone()),
            tag: payload.tag_name,
            notes: payload.body.unwrap_or_default(),
            page_url: payload.html_url,
            asset,
        });
    }
    let less = |a: &Release, b: &Release| {
        let (l, r) = (
            Version::parse(&a.version).unwrap(),
            Version::parse(&b.version).unwrap(),
        );
        if l != r {
            return l < r;
        }
        if a.build() != b.build() {
            return a.build() < b.build();
        }
        match (a.beta_number(), b.beta_number()) {
            (Some(x), Some(y)) => x < y,
            (Some(_), None) => true,
            _ => false,
        }
    };
    let mut best: Option<Release> = None;
    for r in releases {
        if best.as_ref().is_none_or(|b| less(b, &r)) {
            best = Some(r)
        }
    }
    Ok(best)
}

// MARK: errors and the installer's failure record

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    ReleaseLookupFailed,
    InvalidRelease,
    MissingDigest,
    IntegrityCheckFailed,
    NotRunningFromApp,
    ApplicationNotWritable,
    InvalidDiskImage,
    InvalidApplication,
    CommandFailed(String),
    Decoding,
    Other(String),
}

impl Error {
    pub fn message(&self) -> String {
        match self {
            Error::ReleaseLookupFailed => l("GitHub ne répond pas correctement. Réessaie dans quelques instants.", "GitHub is not responding correctly. Try again shortly.").into(),
            Error::InvalidRelease => l("La dernière release GitHub n’est pas valide.", "The latest GitHub release is invalid.").into(),
            Error::MissingDigest => l("GitHub n’a pas fourni l’empreinte SHA-256 de la release.", "GitHub did not provide a SHA-256 checksum for the release.").into(),
            Error::IntegrityCheckFailed => l("L’empreinte SHA-256 du DMG ne correspond pas à la release GitHub.", "The DMG checksum does not match the GitHub release.").into(),
            Error::NotRunningFromApp => l("L’installation automatique fonctionne depuis Trellis Desktop.app.", "Automatic installation requires Trellis Desktop.app.").into(),
            Error::ApplicationNotWritable => l("Trellis Desktop doit être placé dans un dossier modifiable, par exemple Applications.", "Trellis Desktop must be in a writable folder, such as Applications.").into(),
            Error::InvalidDiskImage => l("Le DMG téléchargé ne contient pas une application Trellis valide.", "The downloaded DMG does not contain a valid Trellis app.").into(),
            Error::InvalidApplication => l("La nouvelle application a une identité ou une version invalide.", "The new app has an invalid identity or version.").into(),
            Error::CommandFailed(m) => ls(format!("La préparation de la mise à jour a échoué : {m}"), format!("Update preparation failed: {m}")),
            // `DecodingError.localizedDescription`.
            Error::Decoding => l("Les données n’ont pas pu être lues car elles n’ont pas le bon format.", "The data couldn’t be read because it isn’t in the correct format.").into(),
            Error::Other(m) => m.clone(),
        }
    }
}

/// `UpdateInstallFailure`: `<version> <build> <exit code>`, as the installer script writes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallFailure {
    pub version: String,
    pub build: i64,
    pub code: i64,
}

impl InstallFailure {
    pub fn from_record(record: &str) -> Option<InstallFailure> {
        let fields: Vec<&str> = record.split(' ').collect();
        let digits = |f: &&str| {
            !f.is_empty() && f.chars().count() <= 9 && f.bytes().all(|b| b.is_ascii_digit())
        };
        if record.len() > 64
            || fields.len() != 3
            || Version::parse(fields[0]).is_none()
            || !digits_and_dots(fields[0])
            || !fields[1..].iter().all(digits)
        {
            return None;
        }
        let (build, code) = (fields[1].parse().ok()?, fields[2].parse().ok()?);
        (1..=255).contains(&code).then(|| InstallFailure {
            version: fields[0].to_string(),
            build,
            code,
        })
    }

    pub fn reason(&self) -> &'static str {
        match self.code {
            20 => l(
                "l’app installée n’a pas pu être déplacée (droits sur son dossier, ou macOS a bloqué la modification de l’app)",
                "the installed app could not be moved (permissions on its folder, or macOS blocked changing the app)",
            ),
            21 => l(
                "la nouvelle app n’a pas pu être copiée (espace disque ou droits sur le dossier)",
                "the new app could not be copied (disk space or permissions on the folder)",
            ),
            22 => l(
                "Trellis ne s’est pas fermé à temps",
                "Trellis did not quit in time",
            ),
            23 => l(
                "l’installation a été interrompue",
                "the installation was interrupted",
            ),
            24 => l(
                "la nouvelle app n’a pas passé les vérifications (signature, version ou moteur)",
                "the new app did not pass verification (signature, version or engine)",
            ),
            26 => l(
                "la version précédente s’est rouverte",
                "the previous version reopened",
            ),
            25 => l(
                "la nouvelle app n’a pas pu être lancée",
                "the new app could not be opened",
            ),
            _ => l("erreur inattendue", "unexpected error"),
        }
    }

    pub fn message(&self) -> String {
        ls(
            format!(
                "La version {} n’a pas pu être installée : {} (code {}). L’app précédente a été conservée. Tu peux réessayer, ou installer le DMG à la main depuis la page de la release.",
                self.version,
                self.reason(),
                self.code
            ),
            format!(
                "Version {} could not be installed: {} (code {}). The previous app was kept. You can retry, or install the DMG by hand from the release page.",
                self.version,
                self.reason(),
                self.code
            ),
        )
    }
}

/// `takeInstallFailure`: reads and removes the record (never through a link); a record for a
/// release this app already is, or is newer than, is stale.
pub fn take_install_failure(
    path: &Path,
    current_version: &str,
    current_build: i64,
) -> Option<InstallFailure> {
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
        .ok()?;
    if !file.metadata().ok()?.file_type().is_file() {
        return None;
    }
    let _ = std::fs::remove_file(path);
    let mut bytes = Vec::new();
    (&mut file).take(65).read_to_end(&mut bytes).ok()?;
    if bytes.len() > 64 {
        return None;
    }
    let text = String::from_utf8(bytes).ok()?;
    let failure = InstallFailure::from_record(text.strip_suffix('\n').unwrap_or(&text))?;
    let (failed, current) = (
        Version::parse(&failure.version)?,
        Version::parse(current_version)?,
    );
    (failed > current || (failed == current && failure.build > current_build)).then_some(failure)
}

// MARK: files and processes

pub fn sha256_file(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut hasher = crate::macos::Sha256::new();
    let mut buffer = vec![0u8; 4 * 1_024 * 1_024];
    loop {
        let n = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hasher.hex())
}

/// `runProcess`: arguments passed as they are, output bounded on disk by `ulimit -f`, a timeout,
/// stderr as the error.
pub fn run_process(
    executable: &str,
    arguments: &[&str],
    output_limit: usize,
    timeout: f64,
) -> Result<Vec<u8>, String> {
    use std::process::{Command, Stdio};
    let root = std::env::temp_dir().join(format!("mlxl3-updater-{}", crate::macos::uuid()));
    std::fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let result = (|| {
        let (out_path, err_path) = (root.join("stdout"), root.join("stderr"));
        let out = std::fs::File::create(&out_path).map_err(|e| e.to_string())?;
        let err = std::fs::File::create(&err_path).map_err(|e| e.to_string())?;
        let blocks = (output_limit.saturating_add(511) / 512).max(1).to_string();
        let mut child = Command::new("/bin/sh")
            .args([
                "-c",
                "ulimit -f \"$1\" || exit 77; shift; exec \"$@\"",
                "mlxl3-helper",
                &blocks,
                executable,
            ])
            .args(arguments)
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err)
            .spawn()
            .map_err(|e| e.to_string())?;
        let started = std::time::Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                break status;
            }
            if started.elapsed().as_secs_f64() > timeout {
                // SAFETY: a signal to the child this function started.
                unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
                let grace = std::time::Instant::now();
                while child.try_wait().ok().flatten().is_none()
                    && grace.elapsed().as_secs_f64() < 2.0
                {
                    std::thread::sleep(std::time::Duration::from_millis(20))
                }
                let _ = child.kill();
                let _ = child.wait();
                return Err("Update helper timed out".to_string());
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len() as usize).unwrap_or(0);
        if size(&out_path) > output_limit || size(&err_path) > output_limit {
            return Err("Update helper output limit exceeded".to_string());
        }
        let data = std::fs::read(&out_path).map_err(|e| e.to_string())?;
        if !status.success() {
            let message = String::from_utf8(std::fs::read(&err_path).unwrap_or_default())
                .map(|m| m.trim().to_string())
                .unwrap_or_else(|_| executable.to_string());
            return Err(message);
        }
        Ok(data)
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}

/// How the app reaches GitHub; tests serve local files instead.
pub trait Transport: Send + Sync {
    /// The releases JSON (the list, plus `/releases/latest` for the real list URL).
    fn releases(&self, url: &str, current_version: &str) -> Result<Vec<u8>, Error>;
    /// Downloads `url` to `target`, at most `size` bytes, reporting the bytes written.
    fn download(
        &self,
        url: &str,
        target: &Path,
        size: i64,
        cancel: &AtomicBool,
        report: &dyn Fn(i64),
    ) -> Result<(), Error>;
}

pub struct Curl;

fn curl_get(url: &str, current_version: &str) -> Result<Vec<u8>, Error> {
    let agent = format!("User-Agent: MLXL3-Desktop/{current_version}");
    let out = std::process::Command::new("/usr/bin/curl")
        .args([
            "-q",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--max-time",
            "20",
            "--max-filesize",
            "16777216",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "X-GitHub-Api-Version: 2022-11-28",
            "-H",
            &agent,
            "--write-out",
            "\n%{http_code}",
            url,
        ])
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|_| Error::ReleaseLookupFailed)?;
    if !out.status.success() {
        return Err(Error::ReleaseLookupFailed);
    }
    let mut body = out.stdout;
    let split = body
        .iter()
        .rposition(|b| *b == b'\n')
        .ok_or(Error::ReleaseLookupFailed)?;
    let code = String::from_utf8_lossy(&body[split + 1..]).to_string();
    body.truncate(split);
    if code.trim() != "200" {
        return Err(Error::ReleaseLookupFailed);
    }
    Ok(body)
}

impl Transport for Curl {
    fn releases(&self, url: &str, current_version: &str) -> Result<Vec<u8>, Error> {
        let data = curl_get(url, current_version)?;
        if data.len() > 16 * 1_024 * 1_024 {
            return Err(Error::InvalidRelease);
        }
        // Frequent engine releases must never push the latest app out of the first page.
        if url != RELEASES_URL {
            return Ok(data);
        }
        let latest = curl_get(LATEST_URL, current_version)?;
        let (Ok(serde_json::Value::Array(mut list)), Ok(latest @ serde_json::Value::Object(_))) = (
            serde_json::from_slice::<serde_json::Value>(&data),
            serde_json::from_slice::<serde_json::Value>(&latest),
        ) else {
            return Err(Error::ReleaseLookupFailed);
        };
        list.push(latest);
        serde_json::to_vec(&list).map_err(|_| Error::ReleaseLookupFailed)
    }

    fn download(
        &self,
        url: &str,
        target: &Path,
        size: i64,
        cancel: &AtomicBool,
        report: &dyn Fn(i64),
    ) -> Result<(), Error> {
        let file = crate::image_store::File {
            name: String::new(),
            url: url.to_string(),
            size,
            sha256: String::new(),
        };
        let curl = crate::image_store::Curl {
            cancel: Arc::new(AtomicBool::new(false)),
            ca: None,
        };
        let watch = curl.cancel.clone();
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(AtomicOrdering::Relaxed) {
                    if cancel.load(AtomicOrdering::Relaxed) {
                        watch.store(true, AtomicOrdering::Relaxed)
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            });
            let result = curl.fetch(&file, target, report);
            done.store(true, AtomicOrdering::Relaxed);
            result.map_err(|e| match e {
                crate::image_store::Stop::Cancelled => Error::Other(
                    l(
                        "Le téléchargement a été annulé.",
                        "The download was cancelled.",
                    )
                    .into(),
                ),
                crate::image_store::Stop::Failed(m) => Error::Other(m),
            })
        })
    }
}

fn cache_root() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("Library/Caches/io.mlxl3.desktop/Updates")
}

pub fn log_directory() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("Library/Logs/MLXL3")
}
pub fn installer_log() -> PathBuf {
    log_directory().join("updater.log")
}
pub fn default_failure_record() -> PathBuf {
    log_directory().join("update-failure")
}

/// `verifyAsset`: a regular file of the release's size and SHA-256.
pub fn verify_asset(path: &Path, asset: &Asset) -> Result<bool, Error> {
    let Ok(m) = std::fs::symlink_metadata(path) else {
        return Err(Error::Other(
            l(
                "Le fichier téléchargé est introuvable.",
                "The downloaded file is missing.",
            )
            .into(),
        ));
    };
    if !m.file_type().is_file() {
        return Ok(false);
    }
    if asset.size > 0 && m.len() as i64 != asset.size {
        return Ok(false);
    }
    let digest = asset
        .digest
        .clone()
        .filter(|d| valid_digest(d))
        .ok_or(Error::MissingDigest)?;
    Ok(sha256_file(path).map_err(Error::Other)? == digest[7..].to_lowercase())
}

/// `pruneCache`: older downloads of the same family (DMG or engine archive) go once a newer one is verified.
pub fn prune_cache(root: &Path, kept: &Path) {
    let name = kept
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let version = r"[0-9]+\.[0-9]+\.[0-9]+(?:-beta\.[1-9][0-9]*)?";
    let families: Vec<regex::Regex> = [Channel::App, Channel::Engine]
        .iter()
        .filter_map(|c| regex::Regex::new(&c.asset_pattern(version)).ok())
        .collect();
    let Some(pattern) = families.iter().find(|p| p.is_match(&name)) else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let n = entry.file_name().to_string_lossy().to_string();
        if n == name || n.starts_with('.') || !pattern.is_match(&n) {
            continue;
        }
        // A directory replacing the checked file is never removed recursively.
        if std::fs::symlink_metadata(entry.path()).is_ok_and(|m| m.file_type().is_file()) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// `downloadAndVerify`: a verified copy in the cache is reused; otherwise a fresh download is
/// checked before it replaces anything.
pub fn download_and_verify(
    release: &Release,
    transport: &dyn Transport,
    cache: &Path,
    cancel: &AtomicBool,
    progress: &dyn Fn(Progress),
) -> Result<PathBuf, Error> {
    std::fs::create_dir_all(cache).map_err(|e| Error::Other(e.to_string()))?;
    let destination = cache.join(&release.asset.name);
    let total = release.asset.size;
    if destination.exists() {
        progress(Progress {
            completed: 0,
            total,
            verifying: true,
            rate: None,
        });
        if verify_asset(&destination, &release.asset)? {
            prune_cache(cache, &destination);
            return Ok(destination);
        }
    }
    progress(Progress {
        completed: 0,
        total,
        verifying: false,
        rate: None,
    });
    let staged = cache.join(format!("{}.download", crate::macos::uuid()));
    let result = (|| {
        let mut tracker = crate::models::Progress::new(total as f64);
        let started = std::time::Instant::now();
        let last = std::cell::Cell::new(f64::NEG_INFINITY);
        let tracker_cell = std::cell::RefCell::new(&mut tracker);
        transport.download(
            &release.asset.download_url,
            &staged,
            total,
            cancel,
            &|bytes| {
                let now = started.elapsed().as_secs_f64();
                let mut t = tracker_cell.borrow_mut();
                t.update(bytes as f64, total as f64, now, None);
                if now - last.get() >= 0.2 || bytes == total {
                    last.set(now);
                    progress(Progress {
                        completed: bytes,
                        total,
                        verifying: false,
                        rate: t.bytes_per_second,
                    });
                }
            },
        )?;
        if cancel.load(AtomicOrdering::Relaxed) {
            return Err(Error::Other(
                l(
                    "Le téléchargement a été annulé.",
                    "The download was cancelled.",
                )
                .into(),
            ));
        }
        progress(Progress {
            completed: total,
            total,
            verifying: true,
            rate: None,
        });
        if !verify_asset(&staged, &release.asset)? {
            return Err(Error::IntegrityCheckFailed);
        }
        if destination.exists() {
            std::fs::remove_file(&destination).map_err(|e| Error::Other(e.to_string()))?
        }
        std::fs::rename(&staged, &destination).map_err(|e| Error::Other(e.to_string()))?;
        prune_cache(cache, &destination);
        Ok(destination.clone())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&staged);
    }
    result
}

// MARK: installing the app

pub const INSTALLER_SCRIPT: &str = include_str!("updater_install.zsh");

fn plist_value(plist: &Path, key: &str) -> Option<String> {
    let out = run_process(
        "/usr/bin/plutil",
        &["-extract", key, "raw", "-o", "-", &plist.to_string_lossy()],
        64 * 1_024,
        10.0,
    )
    .ok()?;
    Some(
        String::from_utf8(out)
            .ok()?
            .trim_end_matches('\n')
            .to_string(),
    )
}

fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// `mountDiskImage`: the first mount point `hdiutil attach -plist` reports.
fn mount_disk_image(image: &Path) -> Result<PathBuf, Error> {
    let data = run_process(
        "/usr/bin/hdiutil",
        &[
            "attach",
            "-nobrowse",
            "-readonly",
            "-plist",
            &image.to_string_lossy(),
        ],
        256 * 1_024 * 1_024,
        60.0,
    )
    .map_err(Error::CommandFailed)?;
    let text = String::from_utf8(data).map_err(|_| Error::InvalidDiskImage)?;
    let re = regex::Regex::new(r"<key>mount-point</key>\s*<string>([^<]*)</string>").unwrap();
    re.captures(&text)
        .map(|c| PathBuf::from(xml_unescape(&c[1])))
        .ok_or(Error::InvalidDiskImage)
}

fn detach(mount: &Path) {
    let _ = run_process(
        "/usr/bin/hdiutil",
        &["detach", &mount.to_string_lossy(), "-quiet"],
        1_024 * 1_024,
        60.0,
    );
}

/// `validateApplication`: signature, identity, version and build, macOS, architecture, runtime.
fn validate_application(
    app: &Path,
    current_version: &str,
    current_build: i64,
    release: &Release,
) -> Result<(), Error> {
    let a = app.to_string_lossy().to_string();
    run_process(
        "/usr/bin/codesign",
        &["--verify", "--deep", "--strict", &a],
        256 * 1_024 * 1_024,
        60.0,
    )
    .map_err(Error::CommandFailed)?;
    let info = app.join("Contents/Info.plist");
    let get = |k: &str| plist_value(&info, k);
    let version = get("CFBundleShortVersionString").ok_or(Error::InvalidApplication)?;
    let build = get("CFBundleVersion").and_then(|b| parse_int(&b));
    let os = crate::engine_store::os_version();
    let ok = get("CFBundleIdentifier").as_deref() == Some("io.mlxl3.desktop")
        && Version::parse(current_version)
            .zip(Version::parse(&version))
            .is_some_and(|(current, incoming)| {
                incoming > current || (incoming == current && build.unwrap_or(0) > current_build)
            })
        && version == release.version
        && build == Some(release.build())
        && get("LSMinimumSystemVersion")
            .and_then(|m| Version::parse(&m))
            .zip(Version::parse(&os))
            .is_some_and(|(required, installed)| installed >= required);
    if !ok {
        return Err(Error::InvalidApplication);
    }
    run_process(
        "/usr/bin/lipo",
        &[
            &app.join("Contents/MacOS/MLXL3Studio").to_string_lossy(),
            "-verify_arch",
            "arm64",
        ],
        1_024 * 1_024,
        60.0,
    )
    .map_err(Error::CommandFailed)?;
    let runtime = app.join("Contents/Resources/runtime");
    let engine = crate::engine_store::read_manifest(&runtime)
        .map_err(|e| Error::Other(e.message().into()))?
        .version;
    crate::engine_store::verify(&runtime, &version, &engine)
        .map_err(|e| Error::Other(e.message().into()))
}

fn spawn_detached(arguments: &[String]) -> Result<(), Error> {
    use std::ffi::CString;
    let args: Vec<CString> = arguments
        .iter()
        .map(|a| CString::new(a.as_str()).map_err(|_| Error::CommandFailed("NUL".into())))
        .collect::<Result<_, _>>()?;
    let mut argv: Vec<*mut libc::c_char> = args
        .iter()
        .map(|a| a.as_ptr() as *mut libc::c_char)
        .collect();
    argv.push(std::ptr::null_mut());
    unsafe extern "C" {
        static environ: *const *mut libc::c_char;
    }
    let mut pid: libc::pid_t = 0;
    // Darwin sys/spawn.h (POSIX_SPAWN_SETSID is missing from libc).
    const SETSID: libc::c_int = 0x0400;
    let check = |code| {
        if code == 0 {
            Ok(())
        } else {
            Err(Error::CommandFailed(
                std::io::Error::from_raw_os_error(code).to_string(),
            ))
        }
    };
    // SAFETY: Darwin's handles are opaque pointers. Destroy only initialized
    // handles. The strings, argv and actions live until posix_spawn returns.
    unsafe {
        let mut attrs = std::ptr::null_mut();
        check(libc::posix_spawnattr_init(&mut attrs))?;
        let result = (|| {
            let flags = (SETSID | libc::POSIX_SPAWN_CLOEXEC_DEFAULT) as libc::c_short;
            check(libc::posix_spawnattr_setflags(&mut attrs, flags))?;
            let mut actions = std::ptr::null_mut();
            check(libc::posix_spawn_file_actions_init(&mut actions))?;
            let launched = (|| {
                for fd in 0..=2 {
                    check(libc::posix_spawn_file_actions_addopen(
                        &mut actions,
                        fd,
                        c"/dev/null".as_ptr(),
                        libc::O_RDWR,
                        0,
                    ))?;
                }
                check(libc::posix_spawn(
                    &mut pid,
                    c"/bin/zsh".as_ptr(),
                    &actions,
                    &attrs,
                    argv.as_ptr(),
                    environ,
                ))
            })();
            libc::posix_spawn_file_actions_destroy(&mut actions);
            launched
        })();
        libc::posix_spawnattr_destroy(&mut attrs);
        result
    }
}

fn volume_read_only(path: &Path) -> bool {
    let Ok(c) = std::ffi::CString::new(path.to_string_lossy().as_bytes()) else {
        return true;
    };
    // SAFETY: statfs into a zeroed struct.
    unsafe {
        let mut st: libc::statfs = std::mem::zeroed();
        libc::statfs(c.as_ptr(), &mut st) == 0 && st.f_flags & libc::MNT_RDONLY as u32 != 0
    }
}

fn writable(path: &Path) -> bool {
    std::ffi::CString::new(path.to_string_lossy().as_bytes())
        .is_ok_and(|c| unsafe { libc::access(c.as_ptr(), libc::W_OK) } == 0)
}

/// `stageInstaller`: everything is checked before the working app is stopped; the script then
/// waits for this process to exit.
pub fn stage_installer(
    image: &Path,
    current_app: &Path,
    current_version: &str,
    current_build: i64,
    release: &Release,
) -> Result<(), Error> {
    if current_app.extension().is_none_or(|e| e != "app") {
        return Err(Error::NotRunningFromApp);
    }
    let parent = current_app.parent().ok_or(Error::NotRunningFromApp)?;
    if !writable(parent) || volume_read_only(current_app) {
        return Err(Error::ApplicationNotWritable);
    }
    if !verify_asset(image, &release.asset).unwrap_or(false) {
        return Err(Error::IntegrityCheckFailed);
    }
    let mount = mount_disk_image(image)?;
    let result = (|| {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&mount)
            .map_err(|e| Error::Other(e.to_string()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                !p.file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with('.'))
            })
            .collect();
        entries.sort();
        let source = entries
            .iter()
            .find(|p| p.file_name().is_some_and(|n| n == "Trellis Desktop.app"))
            .or_else(|| {
                entries
                    .iter()
                    .find(|p| p.extension().is_some_and(|e| e == "app"))
            })
            .cloned()
            .ok_or(Error::InvalidDiskImage)?;
        validate_application(&source, current_version, current_build, release)?;
        run_process(
            &source
                .join("Contents/Resources/runtime/mlxl3")
                .to_string_lossy(),
            &["list", "--json"],
            256 * 1_024 * 1_024,
            60.0,
        )
        .map_err(Error::CommandFailed)?;
        let helpers = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_default()
            .join("Library/Caches/io.mlxl3.desktop/Installers");
        std::fs::create_dir_all(&helpers).map_err(|e| Error::Other(e.to_string()))?;
        std::fs::create_dir_all(log_directory()).map_err(|e| Error::Other(e.to_string()))?;
        let helper = helpers.join(format!("install-{}.zsh", crate::macos::uuid()));
        std::fs::write(&helper, INSTALLER_SCRIPT).map_err(|e| Error::Other(e.to_string()))?;
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| Error::Other(e.to_string()))?;
        run_process(
            "/bin/zsh",
            &["-n", &helper.to_string_lossy()],
            1_024 * 1_024,
            60.0,
        )
        .map_err(Error::CommandFailed)?;
        let s = |p: &Path| p.to_string_lossy().to_string();
        spawn_detached(&[
            "/bin/zsh".into(),
            s(&helper),
            std::process::id().to_string(),
            s(&source),
            s(current_app),
            s(&mount),
            s(&installer_log()),
            release.version.clone(),
            release.build().to_string(),
            s(&default_failure_record()),
        ])
    })();
    if result.is_err() {
        detach(&mount)
    }
    result
}

// MARK: state

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Progress {
    pub completed: i64,
    pub total: i64,
    pub verifying: bool,
    pub rate: Option<f64>,
}

impl Progress {
    pub fn fraction(&self) -> f64 {
        if self.total > 0 {
            (self.completed as f64 / self.total as f64).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// `AppUpdateState`.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum Phase {
    #[default]
    Idle,
    Checking,
    UpToDate {
        checked_at: String,
    },
    Downloading(Release),
    Ready(Release, PathBuf),
    Installing(Release),
    Failed(String),
}

impl Phase {
    pub fn busy(&self) -> bool {
        matches!(
            self,
            Phase::Checking | Phase::Downloading(_) | Phase::Installing(_)
        )
    }
    pub fn ready(&self) -> Option<&Release> {
        if let Phase::Ready(r, _) = self {
            Some(r)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Installation {
    RestartApp,
    ReloadEngine,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Msg {
    App {
        op: u64,
        phase: Phase,
        latest: Option<Option<Release>>,
    },
    Engine {
        op: u64,
        phase: Phase,
        release: Option<Option<Release>>,
        identity: Option<String>,
    },
    Progress {
        op: u64,
        engine: bool,
        progress: Progress,
    },
    Installed {
        op: u64,
        app: Phase,
        engine: Phase,
        identity: Option<String>,
        outcome: Option<Installation>,
    },
}

/// Where the updater reads and writes; tests point every path at a temporary folder.
#[derive(Clone)]
pub struct Paths {
    pub cache: PathBuf,
    pub engines: PathBuf,
    pub failure_record: Option<PathBuf>,
    pub releases_url: String,
    pub resources: Option<PathBuf>,
}

impl Paths {
    pub fn system() -> Paths {
        let resources = crate::macos::bundle_path().map(|b| b.join("Contents/Resources"));
        Paths {
            cache: cache_root(),
            engines: crate::engine_store::root(),
            failure_record: Some(default_failure_record()),
            releases_url: RELEASES_URL.into(),
            resources,
        }
    }
}

pub struct Updater {
    pub state: Phase,
    pub latest: Option<Release>,
    pub engine_state: Phase,
    pub engine_release: Option<Release>,
    pub progress: Option<Progress>,
    pub engine_progress: Option<Progress>,
    pub engine_version: String,
    pub failure: Option<InstallFailure>,
    pub current_version: String,
    pub current_build: i64,
    pub op: u64,
    pub auto_ran: bool,
    pub cancel: Arc<AtomicBool>,
    pub transport: Arc<dyn Transport>,
    pub paths: Paths,
    /// The running bundle (`Bundle.main.bundleURL`); None outside an app.
    pub app_path: Option<PathBuf>,
    /// Tests stop here instead of quitting the process.
    pub restart_requested: bool,
}

impl Default for Updater {
    fn default() -> Self {
        let paths = Paths::system();
        let app_path = crate::macos::bundle_path();
        let current_version = crate::macos::bundle_info("CFBundleShortVersionString")
            .unwrap_or_else(|| "0.0.0".into());
        let current_build = crate::macos::bundle_info("CFBundleVersion")
            .and_then(|b| parse_int(&b))
            .unwrap_or(0);
        let engine_version = crate::engine_store::bundled_version(
            paths.resources.as_deref(),
            Some(&current_version),
        );
        Updater {
            state: Phase::Idle,
            latest: None,
            engine_state: Phase::Idle,
            engine_release: None,
            progress: None,
            engine_progress: None,
            engine_version,
            failure: None,
            current_version,
            current_build,
            op: 0,
            auto_ran: false,
            cancel: Arc::new(AtomicBool::new(false)),
            transport: Arc::new(Curl),
            paths,
            app_path,
            restart_requested: false,
        }
    }
}

impl Updater {
    pub fn bundled_version(&self) -> String {
        crate::engine_store::bundled_version(
            self.paths.resources.as_deref(),
            Some(&self.current_version),
        )
    }

    pub fn has_app_update(&self) -> bool {
        match &self.state {
            Phase::Downloading(_) | Phase::Ready(..) | Phase::Installing(_) => true,
            _ => self
                .latest
                .as_ref()
                .is_some_and(|r| newer_app(r, &self.current_version, self.current_build)),
        }
    }
    pub fn has_engine_update(&self) -> bool {
        match &self.engine_state {
            Phase::Downloading(_) | Phase::Ready(..) | Phase::Installing(_) => true,
            _ => self
                .engine_release
                .as_ref()
                .is_some_and(|r| newer_engine(r, &self.engine_version)),
        }
    }
    pub fn has_available_update(&self) -> bool {
        self.has_app_update() || self.has_engine_update()
    }
    pub fn has_ready_update(&self) -> bool {
        self.state.ready().is_some() || self.engine_state.ready().is_some()
    }
    pub fn busy(&self) -> bool {
        self.state.busy() || self.engine_state.busy()
    }
    pub fn installing(&self) -> bool {
        matches!(self.state, Phase::Installing(_))
            || matches!(self.engine_state, Phase::Installing(_))
    }

    fn new_operation(&mut self) -> u64 {
        self.cancel.store(true, AtomicOrdering::Relaxed);
        self.cancel = Arc::new(AtomicBool::new(false));
        self.op += 1;
        self.op
    }
}

fn newer_app(r: &Release, current: &str, build: i64) -> bool {
    match (Version::parse(current), Version::parse(&r.version)) {
        (Some(c), Some(l)) => l > c || (l == c && r.build() > build),
        _ => false,
    }
}

fn newer_engine(r: &Release, current: &str) -> bool {
    match (
        EngineIdentity::parse(current),
        EngineIdentity::parse(&r.tag),
    ) {
        (Some(c), Some(l)) => l > c,
        _ => false,
    }
}

fn now_short() -> String {
    if cfg!(test) {
        "12:00".into()
    } else {
        crate::macos::short_time()
    }
}

/// `refreshEngineIdentity`: old engines go once the current one is known.
fn engine_identity(paths: &Paths, app_version: &str, bundled: &str) -> String {
    crate::engine_store::prune_unused(&paths.engines, std::time::SystemTime::now());
    crate::engine_store::installed_version(app_version, &paths.engines, bundled)
}

/// The check, both downloads and the engine identity, off the main thread (`checkForUpdates`'s task).
#[allow(clippy::too_many_arguments)]
fn check(
    op: u64,
    beta: bool,
    version: String,
    build: i64,
    bundled: String,
    paths: Paths,
    transport: Arc<dyn Transport>,
    cancel: Arc<AtomicBool>,
    inbox: Inbox,
) {
    let push = |m: Msg| inbox.push(Event::Update(m));
    let failed = |e: &Error, app_checking: bool| {
        if app_checking {
            push(Msg::App {
                op,
                phase: Phase::Failed(e.message()),
                latest: None,
            })
        }
        push(Msg::Engine {
            op,
            phase: Phase::Failed(e.message()),
            release: None,
            identity: None,
        });
    };
    let data = match transport.releases(&paths.releases_url, &version) {
        Ok(d) => d,
        Err(e) => return failed(&e, true),
    };
    if cancel.load(AtomicOrdering::Relaxed) {
        return;
    }
    let app = match select_release(&data, Channel::App, beta) {
        Ok(r) => r,
        Err(e) => return failed(&e, true),
    };
    match app.clone().filter(|r| newer_app(r, &version, build)) {
        Some(release) => {
            push(Msg::App {
                op,
                phase: Phase::Downloading(release.clone()),
                latest: Some(app.clone()),
            });
            let report = |p: Progress| {
                push(Msg::Progress {
                    op,
                    engine: false,
                    progress: p,
                })
            };
            let phase = match download_and_verify(
                &release,
                transport.as_ref(),
                &paths.cache,
                &cancel,
                &report,
            ) {
                Ok(image) => Phase::Ready(release, image),
                Err(e) => Phase::Failed(e.message()),
            };
            if cancel.load(AtomicOrdering::Relaxed) {
                return;
            }
            push(Msg::App {
                op,
                phase,
                latest: None,
            });
        }
        None => push(Msg::App {
            op,
            phase: Phase::UpToDate {
                checked_at: now_short(),
            },
            latest: Some(app),
        }),
    }
    let engine = match select_release(&data, Channel::Engine, beta) {
        Ok(r) => r,
        Err(e) => return failed(&e, false),
    };
    let identity = engine_identity(&paths, &version, &bundled);
    if cancel.load(AtomicOrdering::Relaxed) {
        return;
    }
    match engine.clone().filter(|r| newer_engine(r, &identity)) {
        Some(release) => {
            push(Msg::Engine {
                op,
                phase: Phase::Downloading(release.clone()),
                release: Some(engine.clone()),
                identity: Some(identity),
            });
            let report = |p: Progress| {
                push(Msg::Progress {
                    op,
                    engine: true,
                    progress: p,
                })
            };
            let phase = match download_and_verify(
                &release,
                transport.as_ref(),
                &paths.cache,
                &cancel,
                &report,
            ) {
                Ok(archive) => Phase::Ready(release, archive),
                Err(e) => Phase::Failed(e.message()),
            };
            if cancel.load(AtomicOrdering::Relaxed) {
                return;
            }
            push(Msg::Engine {
                op,
                phase,
                release: None,
                identity: None,
            });
        }
        None => push(Msg::Engine {
            op,
            phase: Phase::UpToDate {
                checked_at: now_short(),
            },
            release: Some(engine),
            identity: Some(identity),
        }),
    }
}

impl State {
    /// `startAutomaticCheck`: once per launch, from an installed app only (a development run would
    /// download every DMG newer than 0.0.0).
    pub fn updates_launch(&mut self) {
        // A development run outside a bundle neither reads the installed app's record nor checks.
        if self.accel.dry_run || self.updates.app_path.is_none() {
            return;
        }
        if let Some(record) = self.updates.paths.failure_record.clone() {
            let u = &mut self.updates;
            u.failure = take_install_failure(&record, &u.current_version, u.current_build);
            if u.failure.is_some() {
                self.open_update_settings()
            }
        }
        if self.updates.auto_ran || self.updates.app_path.is_none() {
            return;
        }
        self.updates.auto_ran = true;
        self.check_for_updates();
    }

    pub fn open_update_settings(&mut self) {
        self.page = crate::Page::Settings;
        self.settings.tab = crate::settings::Tab::Updates;
    }

    /// `checkForUpdates`.
    pub fn check_for_updates(&mut self) {
        if self.updates.busy() {
            return;
        }
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let beta = self.prefs.channel == crate::prefs::Channel::Beta;
        let bundled = self.updates.bundled_version();
        let u = &mut self.updates;
        let op = u.new_operation();
        u.latest = None;
        u.engine_release = None;
        u.progress = None;
        u.engine_progress = None;
        u.state = Phase::Checking;
        u.engine_state = Phase::Checking;
        let (version, build, paths, transport, cancel) = (
            u.current_version.clone(),
            u.current_build,
            u.paths.clone(),
            u.transport.clone(),
            u.cancel.clone(),
        );
        std::thread::spawn(move || {
            check(
                op, beta, version, build, bundled, paths, transport, cancel, inbox,
            )
        });
    }

    /// `setUpdateChannel`: forgets what the other channel found.
    pub fn set_update_channel(&mut self, channel: crate::prefs::Channel) {
        if channel == self.prefs.channel || self.updates.installing() {
            return;
        }
        self.prefs.channel = channel;
        let u = &mut self.updates;
        u.new_operation();
        u.latest = None;
        u.engine_release = None;
        u.state = Phase::Idle;
        u.engine_state = Phase::Idle;
        u.progress = None;
        u.engine_progress = None;
    }

    pub fn can_install_update(&self) -> bool {
        !self.generating()
            && !self.importing_files()
            && self.recovery.is_none()
            && !self.studio.as_ref().is_some_and(|st| st.dirty() || st.busy)
    }

    /// `installUpdateAndRestart`: the engine first (it reloads the model when it is all there is),
    /// then the app (the process quits; the script reopens the new one).
    pub fn install_update(&mut self) {
        if self.accel.dry_run || self.generating() {
            return;
        }
        let u = &self.updates;
        if u.busy() || !u.has_ready_update() {
            return;
        }
        if !self.can_install_update() || !self.try_save_history() {
            return;
        }
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let u = &mut self.updates;
        u.failure = None;
        let op = u.op;
        let engine = if let Phase::Ready(r, a) = &u.engine_state {
            Some((r.clone(), a.clone()))
        } else {
            None
        };
        let app = if let Phase::Ready(r, i) = &u.state {
            Some((r.clone(), i.clone()))
        } else {
            None
        };
        if let Some((r, _)) = &engine {
            u.engine_state = Phase::Installing(r.clone())
        }
        let (version, build, paths, app_path) = (
            u.current_version.clone(),
            u.current_build,
            u.paths.clone(),
            u.app_path.clone(),
        );
        if let Some((r, _)) = &app {
            u.state = Phase::Installing(r.clone())
        }
        let bundled = self.updates.bundled_version();
        let (app_state, engine_state) = (
            self.updates.state.clone(),
            self.updates.engine_state.clone(),
        );
        std::thread::spawn(move || {
            let (mut app_phase, mut engine_phase, mut identity, mut engine_installed) =
                (app_state, engine_state, None, false);
            if let Some((release, archive)) = engine {
                let app_version = app
                    .as_ref()
                    .map(|(r, _)| r.version.clone())
                    .unwrap_or_else(|| version.clone());
                match crate::engine_store::install(&archive, &release, &app_version, &paths.engines)
                {
                    Ok(()) => {
                        identity = Some(engine_identity(&paths, &version, &bundled));
                        engine_phase = Phase::UpToDate {
                            checked_at: now_short(),
                        };
                        engine_installed = true
                    }
                    Err(e) => engine_phase = Phase::Failed(e),
                }
            }
            let mut outcome = engine_installed.then_some(Installation::ReloadEngine);
            if let Some((release, image)) = app {
                inbox.push(Event::Update(Msg::Installed {
                    op,
                    app: Phase::Installing(release.clone()),
                    engine: engine_phase.clone(),
                    identity: identity.clone(),
                    outcome: None,
                }));
                match app_path
                    .ok_or(Error::NotRunningFromApp)
                    .and_then(|a| stage_installer(&image, &a, &version, build, &release))
                {
                    Ok(()) => {
                        app_phase = Phase::Installing(release);
                        outcome = Some(Installation::RestartApp)
                    }
                    Err(e) => app_phase = Phase::Failed(e.message()),
                }
            }
            inbox.push(Event::Update(Msg::Installed {
                op,
                app: app_phase,
                engine: engine_phase,
                identity,
                outcome,
            }));
        });
    }

    pub fn update_receive(&mut self, msg: Msg) {
        let u = &mut self.updates;
        match msg {
            Msg::App { op, phase, latest } if op == u.op => {
                if let Some(l) = latest {
                    u.latest = l
                }
                u.state = phase;
            }
            Msg::Engine {
                op,
                phase,
                release,
                identity,
            } if op == u.op => {
                if let Some(r) = release {
                    u.engine_release = r
                }
                if let Some(i) = identity {
                    u.engine_version = i
                }
                u.engine_state = phase;
            }
            Msg::Progress {
                op,
                engine,
                progress,
            } if op == u.op => {
                let (phase, slot) = if engine {
                    (&u.engine_state, &mut u.engine_progress)
                } else {
                    (&u.state, &mut u.progress)
                };
                if !matches!(phase, Phase::Downloading(_)) {
                    return;
                }
                // A verified copy from the cache is not replaced by the fresh download's zero.
                if slot.as_ref().is_some_and(|p| p.verifying)
                    && !progress.verifying
                    && progress.completed > 0
                {
                    return;
                }
                *slot = Some(progress);
            }
            Msg::Installed {
                op,
                app,
                engine,
                identity,
                outcome,
            } if op == u.op => {
                u.state = app;
                u.engine_state = engine;
                if let Some(i) = identity {
                    u.engine_version = i
                }
                match outcome {
                    Some(Installation::ReloadEngine) => {
                        self.load_model();
                    }
                    Some(Installation::RestartApp) => self.restart_for_update(),
                    None => {}
                }
            }
            _ => {}
        }
    }

    /// The installer waits for this process: the bridge stops, the history is saved, the app quits
    /// (and exits two seconds later whatever holds it, as SwiftUI does).
    fn restart_for_update(&mut self) {
        if !self.can_install_update() || !self.try_save_history() {
            self.updates.state = Phase::Failed(
                l(
                    "Redémarrage annulé. Enregistrez votre travail.",
                    "Restart cancelled. Save your work.",
                )
                .into(),
            );
            return;
        }
        self.updates.restart_requested = true;
        if cfg!(test) {
            return;
        }
        if let Some(b) = self.bridge.take() {
            b.stop();
        }
        std::thread::spawn(|| {
            std::thread::sleep(std::time::Duration::from_secs(2));
            std::process::exit(0)
        });
        self.quit_requested = true;
    }

    pub fn dismiss_install_failure(&mut self) {
        self.updates.failure = None
    }
}

#[cfg(test)]
#[path = "updater_tests.rs"]
mod tests;
