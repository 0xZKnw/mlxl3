//! An Agent task's files and their history, as `AgentProjectStore` keeps them: a bare git
//! repository beside the task's own copy (or in the app's data for a user's folder), the
//! task's `project.json`, writes anchored to directory descriptors, review and apply.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::i18n::{l, ls};

pub type R<T> = Result<T, String>;

pub const MAX_FILES: usize = 4_000;
pub const MAX_BYTES: usize = 64 * 1024 * 1024;
/// `HTMLPreview.maximumBytes`: the largest file read, versioned or written.
pub const FILE_MAX: usize = 2 * 1024 * 1024;
pub const SCRATCH: &str = ".mlxl3-scratch";
pub const EXCLUDED: [&str; 12] = [
    ".git",
    ".venv",
    "venv",
    "node_modules",
    ".build",
    "target",
    "dist",
    "build",
    ".DS_Store",
    ".ssh",
    ".aws",
    SCRATCH,
];

// Foundation's wording for the errors the Swift store throws.
pub fn invalid_name() -> String {
    l(
        "Impossible d’enregistrer l’élément car le nom de fichier n’est pas valide.",
        "The item couldn’t be saved because the file name is invalid.",
    )
    .into()
}
pub fn corrupt() -> String {
    l(
        "Impossible d’ouvrir le fichier car son format n’est pas correct.",
        "The file couldn’t be opened because it isn’t in the correct format.",
    )
    .into()
}
pub fn read_denied() -> String {
    l("Impossible d’ouvrir le fichier car vous ne disposez pas de l’autorisation nécessaire pour l’afficher.", "The file couldn’t be opened because you don’t have permission to view it.").into()
}
pub fn write_denied() -> String {
    l(
        "Impossible d’enregistrer le fichier car vous ne disposez pas d’autorisation.",
        "The file couldn’t be saved because you don’t have permission.",
    )
    .into()
}
pub fn exists() -> String {
    l(
        "Le fichier n’a pu être enregistré car un autre porte déjà ce nom.",
        "The file couldn’t be saved because a file with the same name already exists.",
    )
    .into()
}
pub fn too_large() -> String {
    l(
        "Impossible d’ouvrir l’élément car il est trop volumineux.",
        "The item couldn’t be opened because it is too large.",
    )
    .into()
}
pub fn unreadable() -> String {
    l(
        "Impossible d’ouvrir le fichier.",
        "The file couldn’t be opened.",
    )
    .into()
}
fn posix(text: &str) -> String {
    ls(
        format!("L’opération n’a pas pu s’achever. {text}"),
        format!("The operation couldn’t be completed. {text}"),
    )
}
fn enoent() -> String {
    posix("No such file or directory")
}
fn eacces() -> String {
    posix("Permission denied")
}
/// Swift's `String` equality is canonical equivalence: in a `Set` or as a `Dictionary` key,
/// a name the disk keeps decomposed is the same as git's precomposed one.
fn canonical_name(s: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    s.nfc().collect()
}
fn names(list: impl IntoIterator<Item = String>) -> BTreeSet<String> {
    list.into_iter().map(|s| canonical_name(&s)).collect()
}
fn hash_of<'a>(m: &'a BTreeMap<String, String>, key: &str) -> Option<&'a String> {
    m.get(key).or_else(|| {
        let c = canonical_name(key);
        m.iter()
            .find(|(k, _)| canonical_name(k) == c)
            .map(|(_, v)| v)
    })
}
/// A `Dictionary` update keeps the key it already holds.
fn set_hash(m: &mut BTreeMap<String, String>, key: &str, value: String) {
    let c = canonical_name(key);
    let held = m
        .keys()
        .find(|k| canonical_name(k) == c)
        .cloned()
        .unwrap_or_else(|| key.to_string());
    m.insert(held, value);
}
fn remove_hash(m: &mut BTreeMap<String, String>, key: &str) {
    let c = canonical_name(key);
    m.retain(|k, _| canonical_name(k) != c)
}

/// NSFileNoSuchFileError's text.
fn missing(name: &str) -> String {
    ls(
        format!("Le fichier « {name} » n’existe pas."),
        format!("The file “{name}” doesn’t exist."),
    )
}
fn no_file(name: &str) -> String {
    ls(
        format!("Impossible d’ouvrir le fichier « {name} » car il n’existe pas."),
        format!("The file “{name}” couldn’t be opened because there is no such file."),
    )
}
fn data_format() -> String {
    l(
        "Impossible de lire les données car le format n’est pas correct.",
        "The data couldn’t be read because it isn’t in the correct format.",
    )
    .into()
}
fn data_missing() -> String {
    l(
        "Les données n’ont pas pu être lues car elles sont introuvables.",
        "The data couldn’t be read because it is missing.",
    )
    .into()
}

pub fn changed_workspace() -> String {
    l(
        "Les fichiers ont changé. Actualisez et examinez la nouvelle version avant de continuer.",
        "Files changed. Refresh and review the new version before continuing.",
    )
    .into()
}
fn unversioned_conflict(path: &str) -> String {
    ls(
        format!(
            "« {path} » est trop volumineux pour l’historique de la tâche : il n’est ni restauré ni appliqué. Déplacez-le ou réduisez-le, puis réessayez."
        ),
        format!(
            "“{path}” is too large for the task history: it is neither restored nor applied. Move or shrink it, then try again."
        ),
    )
}
pub fn unversioned_notice(count: i64) -> String {
    ls(
        format!(
            "{count} fichier(s) trop volumineux pour l’historique de la tâche (plus de 2 Mio par fichier, ou au-delà de 64 Mio / 4 000 fichiers au total) ne sont pas versionnés. Ils restent dans le dossier, mais ne peuvent être ni comparés, ni restaurés, ni appliqués au dossier d’origine."
        ),
        format!(
            "{count} file(s) too large for the task history (over 2 MiB each, or past 64 MiB / 4,000 files in total) are not versioned. They stay in the folder, but cannot be compared, restored or applied to the original folder."
        ),
    )
}

// ---------------------------------------------------------------------------------------
// project.json

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Harness {
    Tools,
    Javascript,
    #[default]
    Native,
}

/// `AgentPermissions`: fields missing from older files (or `null`) keep their defaults.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Permissions {
    pub read: bool,
    pub write: bool,
    pub run: bool,
    pub command_seconds: i64,
    #[serde(rename = "toolHarness")]
    pub harness: Harness,
    pub internet: bool,
    pub internet_hosts: Vec<String>,
    pub confirm_destructive: bool,
}

impl Default for Permissions {
    fn default() -> Self {
        Permissions {
            read: true,
            write: true,
            run: true,
            command_seconds: 5,
            harness: Harness::Native,
            internet: true,
            internet_hosts: vec!["*".into()],
            confirm_destructive: true,
        }
    }
}

impl<'de> Deserialize<'de> for Permissions {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Saved {
            read: Option<bool>,
            write: Option<bool>,
            run: Option<bool>,
            command_seconds: Option<i64>,
            #[serde(rename = "toolHarness")]
            harness: Option<Harness>,
            internet: Option<bool>,
            internet_hosts: Option<Vec<String>>,
            confirm_destructive: Option<bool>,
        }
        let s = Saved::deserialize(d)?;
        let p = Permissions::default();
        Ok(Permissions {
            read: s.read.unwrap_or(p.read),
            write: s.write.unwrap_or(p.write),
            run: s.run.unwrap_or(p.run),
            command_seconds: s.command_seconds.unwrap_or(p.command_seconds),
            harness: s.harness.unwrap_or(p.harness),
            internet: s.internet.unwrap_or(p.internet),
            internet_hosts: s.internet_hosts.unwrap_or(p.internet_hosts),
            confirm_destructive: s.confirm_destructive.unwrap_or(p.confirm_destructive),
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CommandSummary {
    pub commands: BTreeMap<String, i64>,
    pub tests: BTreeMap<String, i64>,
}
impl CommandSummary {
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty() && self.tests.is_empty()
    }
}

/// `AgentProjectState`. The non-optional fields are required, as Swift's synthesized
/// decoder requires them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[derive(Default)]
pub struct ProjectState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<String>,
    pub original_hashes: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_checkpoints: Option<BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages_before_attachment: Option<BTreeSet<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "uuid_field"
    )]
    pub active_command_turn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_receipts: Option<BTreeMap<String, CommandSummary>>,
    pub permissions: Permissions,
    pub skipped_files: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unversioned_files: Option<i64>,
}

/// `UUID(uuidString:)`: 8-4-4-4-12 hexadecimal digits, either case.
pub fn is_uuid(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 36
        && b.iter().enumerate().all(|(i, c)| {
            if [8, 13, 18, 23].contains(&i) {
                *c == b'-'
            } else {
                c.is_ascii_hexdigit()
            }
        })
}

fn uuid_field<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    let v = Option::<String>::deserialize(d)?;
    match v {
        Some(s) if !is_uuid(&s) => Err(serde::de::Error::custom("invalid UUID")),
        v => Ok(v),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    pub id: String,
    pub date: f64,
    pub title: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnFile {
    pub path: String,
    pub added: bool,
    pub deleted: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TurnResult {
    pub before: String,
    pub after: String,
    pub files: Vec<TurnFile>,
    pub commands: CommandSummary,
    pub new_document: Option<String>,
}
impl TurnResult {
    pub fn deliverable_files(&self) -> impl Iterator<Item = &TurnFile> {
        self.files.iter().filter(|f| !f.deleted)
    }
}

// ---------------------------------------------------------------------------------------
// The process-wide recursive lock (`NSRecursiveLock`).

struct Reentrant {
    owner: Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: Condvar,
}
static MUTATION: Reentrant = Reentrant {
    owner: Mutex::new((None, 0)),
    free: Condvar::new(),
};
struct Held;
fn lock() -> Held {
    let me = std::thread::current().id();
    let mut g = MUTATION.owner.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        match g.0 {
            None => {
                *g = (Some(me), 1);
                break;
            }
            Some(o) if o == me => {
                g.1 += 1;
                break;
            }
            Some(_) => g = MUTATION.free.wait(g).unwrap_or_else(|e| e.into_inner()),
        }
    }
    Held
}
impl Drop for Held {
    fn drop(&mut self) {
        let mut g = MUTATION.owner.lock().unwrap_or_else(|e| e.into_inner());
        g.1 -= 1;
        if g.1 == 0 {
            g.0 = None;
            MUTATION.free.notify_one()
        }
    }
}

// ---------------------------------------------------------------------------------------
// Paths

/// `URL.standardizedFileURL.path`: `.` and `..` resolved lexically, no trailing slash.
pub fn standardize(p: &Path) -> PathBuf {
    let mut out: Vec<&std::ffi::OsStr> = vec![];
    for c in p.components() {
        match c {
            std::path::Component::RootDir | std::path::Component::Prefix(_) => out.clear(),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::Normal(n) => out.push(n),
        }
    }
    let mut r = PathBuf::from("/");
    for n in out {
        r.push(n)
    }
    r
}

/// `realpath`; any failure reads as ENOENT, as `AgentSandbox.canonicalRoot` throws.
pub fn canonical(p: &Path) -> R<PathBuf> {
    let c = CString::new(p.as_os_str().as_bytes()).map_err(|_| enoent())?;
    let r = unsafe { libc::realpath(c.as_ptr(), std::ptr::null_mut()) };
    if r.is_null() {
        return Err(enoent());
    }
    let out = unsafe { std::ffi::CStr::from_ptr(r) }.to_bytes().to_vec();
    unsafe { libc::free(r as *mut libc::c_void) };
    Ok(PathBuf::from(std::ffi::OsStr::from_bytes(&out)))
}

/// `AgentSandbox.canonicalLocation`: the existing part resolved, the missing part kept.
pub fn canonical_location(p: &Path) -> PathBuf {
    let mut existing = standardize(p);
    let mut missing = vec![];
    while !existing.exists() && existing != Path::new("/") {
        missing.push(
            existing
                .file_name()
                .map(|n| n.to_owned())
                .unwrap_or_default(),
        );
        existing.pop();
    }
    let mut base = canonical(&existing).unwrap_or(existing);
    for m in missing.into_iter().rev() {
        base.push(m)
    }
    base
}

pub fn valid_root_path(path: &str) -> bool {
    path != "/" && path.len() < 3000 && !path.chars().any(|c| (c as u32) < 32)
}

/// `AgentProjectStore.validPath`: a relative path the history may hold.
pub fn valid_path(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= 1024
        && !path.starts_with('/')
        && !path.chars().any(|c| (c as u32) < 32 || c as u32 == 127)
        && path
            .split('/')
            .all(|p| !p.is_empty() && p != "." && p != ".." && p != ".git")
}

/// Swift's `String` order: Unicode scalars of the canonical (NFC) forms.
pub fn swift_order(a: &str, b: &str) -> std::cmp::Ordering {
    a.nfc().cmp(b.nfc())
}

pub fn digest(data: &[u8]) -> String {
    crate::macos::sha256_hex(data)
}

/// `String(decoding:as: UTF8.self)`.
fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// `AgentProjectStore.editorText`: text without NUL that is valid UTF-8 (a leading BOM
/// dropped, as `String(data:encoding: .utf8)` drops it).
pub fn editor_text(bytes: &[u8]) -> Option<String> {
    if bytes.contains(&0) {
        return None;
    }
    let s = std::str::from_utf8(bytes).ok()?;
    Some(s.strip_prefix('\u{FEFF}').unwrap_or(s).to_string())
}

fn uuid() -> String {
    crate::macos::uuid().to_uppercase()
}

fn home() -> String {
    std::env::var("HOME").unwrap_or_default()
}

fn cstr(s: &str) -> R<CString> {
    CString::new(s).map_err(|_| invalid_name())
}

fn make_dirs(p: &Path) -> R<()> {
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(p)
        .map_err(|e| e.to_string())
}

/// `HTMLPreview.data(at:in:)`: a regular file inside `workspace`, opened through descriptors
/// that never follow a link, with one link to it, at most 2 MiB.
pub fn read_inside(file: &Path, workspace: &Path) -> R<Vec<u8>> {
    let root = canonical(workspace)?;
    let real = canonical(file)?;
    let meta = std::fs::symlink_metadata(file).map_err(|_| {
        no_file(
            &file
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )
    })?;
    let inside = real
        .as_os_str()
        .as_bytes()
        .starts_with(&[root.as_os_str().as_bytes(), b"/"].concat());
    if !inside || !meta.file_type().is_file() || meta.len() as usize > FILE_MAX {
        return Err(read_denied());
    }
    let root_c = CString::new(root.as_os_str().as_bytes()).map_err(|_| read_denied())?;
    let mut dir = unsafe {
        libc::open(
            root_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if dir < 0 {
        return Err(read_denied());
    }
    let rel = &real.as_os_str().as_bytes()[root.as_os_str().as_bytes().len() + 1..];
    let parts: Vec<&[u8]> = rel
        .split(|b| *b == b'/')
        .filter(|p| !p.is_empty())
        .collect();
    let close = |fd: i32| unsafe {
        libc::close(fd);
    };
    for part in &parts[..parts.len().saturating_sub(1)] {
        let c = CString::new(*part).map_err(|_| {
            close(dir);
            read_denied()
        })?;
        let next = unsafe {
            libc::openat(
                dir,
                c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        close(dir);
        if next < 0 {
            return Err(read_denied());
        }
        dir = next;
    }
    let Some(name) = parts.last() else {
        close(dir);
        return Err(read_denied());
    };
    let c = CString::new(*name).map_err(|_| {
        close(dir);
        read_denied()
    })?;
    let fd = unsafe {
        libc::openat(
            dir,
            c.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
        )
    };
    close(dir);
    if fd < 0 {
        return Err(read_denied());
    }
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::fstat(fd, &mut st) } == 0
        && (st.st_mode & libc::S_IFMT) == libc::S_IFREG
        && st.st_nlink == 1
        && st.st_size >= 0
        && st.st_size as usize <= FILE_MAX;
    if !ok {
        close(fd);
        return Err(read_denied());
    }
    let mut f = unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(fd) };
    let mut data = vec![];
    (&mut f)
        .take(FILE_MAX as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    if data.len() > FILE_MAX {
        return Err(self::too_large());
    }
    Ok(data)
}

struct FileSnapshot {
    data: Vec<u8>,
    mode: u32,
}

fn disk_file(path: &str, root: &Path) -> R<FileSnapshot> {
    let url = root.join(path);
    let data = read_inside(&url, root)?;
    let mode = std::fs::symlink_metadata(&url)
        .map_err(|e| e.to_string())?
        .permissions()
        .mode()
        & 0o777;
    Ok(FileSnapshot { data, mode })
}

/// `AgentProjectStore.write`: every directory anchored to a descriptor, so a link the Agent
/// made cannot redirect the write; the file replaced atomically, or created only when absent.
pub fn write(
    data: &[u8],
    path: &str,
    root: &Path,
    mode: Option<u32>,
    replacing: bool,
    mut on_dir: impl FnMut(String),
) -> R<()> {
    let _g = lock();
    if !valid_path(path) || data.len() > FILE_MAX {
        return Err(invalid_name());
    }
    let root = canonical(root)?;
    let root_c = CString::new(root.as_os_str().as_bytes()).map_err(|_| write_denied())?;
    let mut dir = unsafe {
        libc::open(
            root_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if dir < 0 {
        return Err(write_denied());
    }
    struct Fd(i32);
    impl Drop for Fd {
        fn drop(&mut self) {
            unsafe {
                libc::close(self.0);
            }
        }
    }
    let mut _held = Fd(dir);
    let parts: Vec<&str> = path.split('/').collect();
    for (i, part) in parts[..parts.len() - 1].iter().enumerate() {
        let c = cstr(part)?;
        if unsafe { libc::mkdirat(dir, c.as_ptr(), 0o755) } == 0 {
            on_dir(parts[..=i].join("/"))
        } else if std::io::Error::last_os_error().raw_os_error() != Some(libc::EEXIST) {
            return Err(eacces());
        }
        let next = unsafe {
            libc::openat(
                dir,
                c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if next < 0 {
            return Err(write_denied());
        }
        _held = Fd(next);
        dir = next;
    }
    let last = cstr(parts[parts.len() - 1])?;
    let temporary = cstr(&format!(".mlxl3-{}.tmp", uuid()))?;
    let file = unsafe {
        libc::openat(
            dir,
            temporary.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o644,
        )
    };
    if file < 0 {
        return Err(write_denied());
    }
    struct Temp(i32, i32, CString);
    impl Drop for Temp {
        fn drop(&mut self) {
            unsafe {
                libc::close(self.1);
                libc::unlinkat(self.0, self.2.as_ptr(), 0);
            }
        }
    }
    let _temp = Temp(dir, file, temporary.clone());
    if let Some(mode) = mode {
        if unsafe { libc::fchmod(file, (mode & 0o777) as libc::mode_t) } != 0 {
            return Err(eacces());
        }
    } else {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstatat(dir, last.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW) } == 0
            && (st.st_mode & libc::S_IFMT) == libc::S_IFREG
            && unsafe { libc::fchmod(file, st.st_mode & 0o777) } != 0
        {
            return Err(eacces());
        }
    }
    let mut written = 0;
    while written < data.len() {
        let n = unsafe {
            libc::write(
                file,
                data[written..].as_ptr() as *const libc::c_void,
                data.len() - written,
            )
        };
        if n <= 0 {
            return Err(eacces());
        }
        written += n as usize;
    }
    if unsafe { libc::fsync(file) } != 0 {
        return Err(eacces());
    }
    if replacing {
        if unsafe { libc::renameat(dir, temporary.as_ptr(), dir, last.as_ptr()) } != 0 {
            return Err(eacces());
        }
    } else if unsafe { libc::linkat(dir, temporary.as_ptr(), dir, last.as_ptr(), 0) } != 0 {
        if std::io::Error::last_os_error().raw_os_error() == Some(libc::EEXIST) {
            return Err(format!(
                "{}{path}",
                l(
                    "Un fichier de la tâche existe déjà à cet emplacement : ",
                    "A task file already exists at this path: "
                )
            ));
        }
        return Err(eacces());
    }
    Ok(())
}

fn remove(path: &str, root: &Path, empty_directory: bool) -> R<()> {
    if !valid_path(path) {
        return Err(write_denied());
    }
    let root = canonical(root)?;
    let root_c = CString::new(root.as_os_str().as_bytes()).map_err(|_| write_denied())?;
    let mut dir = unsafe {
        libc::open(
            root_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if dir < 0 {
        return Err(write_denied());
    }
    let parts: Vec<&str> = path.split('/').collect();
    for part in &parts[..parts.len() - 1] {
        let c = cstr(part)?;
        let next = unsafe {
            libc::openat(
                dir,
                c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        unsafe { libc::close(dir) };
        if next < 0 {
            return Err(write_denied());
        }
        dir = next;
    }
    let last = cstr(parts[parts.len() - 1])?;
    let r = unsafe {
        libc::unlinkat(
            dir,
            last.as_ptr(),
            if empty_directory {
                libc::AT_REMOVEDIR
            } else {
                0
            },
        )
    };
    let errno = std::io::Error::last_os_error().raw_os_error();
    unsafe { libc::close(dir) };
    if r != 0 {
        if empty_directory && (errno == Some(libc::ENOTEMPTY) || errno == Some(libc::ENOENT)) {
            return Ok(());
        }
        return Err(eacces());
    }
    Ok(())
}

fn require_revision(revision: &str) -> R<()> {
    if revision.len() == 40
        && revision
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        Ok(())
    } else {
        Err(corrupt())
    }
}

pub struct Inventory {
    pub paths: Vec<String>,
    pub skipped: i64,
    pub too_large: i64,
}

// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Store {
    pub workspace: PathBuf,
    /// History, `project.json` and command receipts: beside the task's own copy, or the
    /// folder given for a task that works in a user's folder (`direct`).
    pub metadata: PathBuf,
    pub direct: bool,
}

impl Store {
    pub fn new(workspace: &Path, metadata: Option<&Path>) -> Store {
        let workspace = standardize(workspace);
        let meta = metadata
            .map(standardize)
            .unwrap_or_else(|| workspace.parent().unwrap_or(Path::new("/")).join("studio"));
        Store {
            workspace,
            metadata: meta,
            direct: metadata.is_some(),
        }
    }

    fn repository(&self) -> PathBuf {
        self.metadata.join("history.git")
    }

    /// A user's folder a task may work in directly, as its canonical path: not `/`, not the
    /// home folder, and neither holding nor inside the app's own data (`reserved`).
    pub fn working_folder(url: &Path, reserved: &[PathBuf]) -> R<PathBuf> {
        let missing = || {
            l(
                "Ce dossier n’existe pas ou n’est pas lisible.",
                "This folder does not exist or cannot be read.",
            )
            .to_string()
        };
        if !url.is_dir() {
            return Err(missing());
        }
        let root = canonical(url).map_err(|_| missing())?;
        let home = canonical(Path::new(&home())).ok();
        let r = root.to_string_lossy().into_owned();
        if r == "/" || Some(&root) == home.as_ref() || !valid_root_path(&r) {
            return Err(l(
                "Choisissez un dossier de projet, pas le disque ni votre dossier personnel.",
                "Choose a project folder, not the disk or your home folder.",
            )
            .into());
        }
        for folder in reserved {
            let p = canonical_location(folder).to_string_lossy().into_owned();
            if r == p || r.starts_with(&format!("{p}/")) || p.starts_with(&format!("{r}/")) {
                return Err(l(
                    "Ce dossier contient les données de Trellis : choisissez-en un autre.",
                    "This folder holds Trellis’s own data: choose another one.",
                )
                .into());
            }
        }
        Ok(root)
    }

    pub fn state(&self) -> R<ProjectState> {
        let url = self.metadata.join("project.json");
        if !url.exists() {
            return Ok(ProjectState::default());
        }
        let bytes = std::fs::read(&url).map_err(|_| unreadable())?;
        serde_json::from_slice(&bytes).map_err(|e| {
            if e.to_string().starts_with("missing field") {
                data_missing()
            } else {
                data_format()
            }
        })
    }

    pub fn save(&self, state: &ProjectState) -> R<()> {
        let _g = lock();
        if !(1..=30).contains(&state.permissions.command_seconds) {
            return Err(invalid_name());
        }
        make_dirs(&self.metadata)?;
        let json = serde_json::to_vec(state).map_err(|e| e.to_string())?;
        let url = self.metadata.join("project.json");
        let temp = self.metadata.join(format!(".project.json.{}", uuid()));
        std::fs::write(&temp, json).map_err(|e| e.to_string())?;
        std::fs::rename(&temp, &url).map_err(|e| {
            let _ = std::fs::remove_file(&temp);
            e.to_string()
        })
    }

    pub fn ensure_state(&self) -> R<()> {
        let _g = lock();
        if !self.metadata.join("project.json").exists() {
            self.save(&ProjectState::default())?
        }
        Ok(())
    }

    pub fn set_permissions(&self, permissions: Permissions) -> R<()> {
        let _g = lock();
        let mut state = self.state()?;
        state.permissions = permissions;
        self.save(&state)
    }

    fn receipts_folder(&self, turn: &str) -> PathBuf {
        self.metadata.join("command-receipts").join(turn)
    }

    /// The boundary of one message. Returns the number of unversioned files when it grew in
    /// a task's copy, so the app says once that they stay out of the history.
    pub fn checkpoint_message(&self, message_id: &str, starting_turn: bool) -> R<Option<i64>> {
        let _g = lock();
        if !is_uuid(message_id) {
            return Err(invalid_name());
        }
        let before = self.state()?.unversioned_files.unwrap_or(0);
        let revision = self.checkpoint_with("Conversation boundary", false, None)?;
        let mut state = self.state()?;
        state
            .message_checkpoints
            .get_or_insert_with(BTreeMap::new)
            .insert(message_id.to_string(), revision);
        let previous = state.active_command_turn.clone();
        if starting_turn {
            make_dirs(&self.receipts_folder(message_id))?;
            state.active_command_turn = Some(message_id.to_string());
        } else if let Some(previous) = &previous {
            if let Some(receipts) =
                read_receipts(&self.receipts_folder(previous)).filter(|r| !r.is_empty())
            {
                state
                    .command_receipts
                    .get_or_insert_with(BTreeMap::new)
                    .insert(message_id.to_string(), receipts);
            }
            state.active_command_turn = None;
        }
        self.save(&state)?;
        if let Some(previous) = previous
            && Some(&previous) != state.active_command_turn.as_ref()
        {
            let _ = std::fs::remove_dir_all(self.receipts_folder(&previous));
        }
        let unversioned = state.unversioned_files.unwrap_or(0);
        Ok((!self.direct && unversioned > before).then_some(unversioned))
    }

    /// The two boundaries of exactly one exchange; older histories can lack either.
    pub fn turn_result(&self, user: &str, assistant: &str) -> R<Option<TurnResult>> {
        let state = self.state()?;
        let (Some(before), Some(after)) = (
            state
                .message_checkpoints
                .as_ref()
                .and_then(|m| m.get(user))
                .cloned(),
            state
                .message_checkpoints
                .as_ref()
                .and_then(|m| m.get(assistant))
                .cloned(),
        ) else {
            return Ok(None);
        };
        require_revision(&before)?;
        require_revision(&after)?;
        let mut files = vec![];
        if before != after {
            let raw = text(&self.git(&[
                "diff",
                "--name-status",
                "--no-renames",
                "-z",
                &before,
                &after,
                "--",
            ])?);
            let fields: Vec<&str> = raw.split('\0').filter(|f| !f.is_empty()).collect();
            if !fields.len().is_multiple_of(2) || fields.len() > 4 * MAX_FILES {
                return Err(corrupt());
            }
            for pair in fields.chunks(2) {
                if !valid_path(pair[1]) {
                    return Err(corrupt());
                }
                files.push(TurnFile {
                    path: pair[1].into(),
                    added: pair[0] == "A",
                    deleted: pair[0] == "D",
                });
            }
        }
        let mut new_document = None;
        if let [file] = files.as_slice()
            && file.added
            && editor_text(&self.contents(&file.path, &after)?).is_some()
        {
            new_document = Some(file.path.clone());
        }
        let commands = state
            .command_receipts
            .as_ref()
            .and_then(|r| r.get(assistant))
            .cloned()
            .unwrap_or_default();
        Ok(Some(TurnResult {
            before,
            after,
            files,
            commands,
            new_document,
        }))
    }

    /// The exact bytes a response left, even after a later turn edits the file.
    pub fn deliverable_contents(&self, path: &str, result: &TurnResult) -> R<Vec<u8>> {
        if !result.deliverable_files().any(|f| f.path == path) {
            return Err(read_denied());
        }
        Ok(self.tree_file(path, &result.after)?.data)
    }

    /// A branch of the task at `message_id`, with its own copy and history.
    pub fn fork(&self, destination: &Path, message_id: &str, retaining: &[String]) -> R<()> {
        let _g = lock();
        let mut state = self.state()?;
        let Some(revision) = state
            .message_checkpoints
            .as_ref()
            .and_then(|m| m.get(message_id))
            .cloned()
        else {
            return Err(
                "No workspace checkpoint exists for this message. Start a new task instead.".into(),
            );
        };
        require_revision(&revision)?;
        if self.direct {
            return Err(write_denied());
        }
        let branch = Store::new(destination, None);
        let parent = standardize(destination)
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        if parent.exists() {
            return Err(exists());
        }
        let result = (|| -> R<()> {
            make_dirs(destination)?;
            make_dirs(&branch.metadata)?;
            copy_tree(&self.repository(), &branch.repository())?;
            branch.git(&["reset", "--hard", &revision])?;
            let retained: BTreeSet<&String> = retaining.iter().collect();
            if let Some(m) = &mut state.message_checkpoints {
                m.retain(|k, _| retained.contains(k))
            }
            if state
                .messages_before_attachment
                .as_ref()
                .is_some_and(|s| s.contains(message_id))
            {
                state.source = None;
                state.baseline = None;
                state.original_hashes.clear();
                state.skipped_files = 0;
                state.messages_before_attachment = None;
            } else if let Some(s) = &mut state.messages_before_attachment {
                s.retain(|k| retained.contains(k));
            }
            if let Some(r) = &mut state.command_receipts {
                r.retain(|k, _| retained.contains(k))
            }
            state.active_command_turn = None;
            branch.save(&state)
        })();
        if result.is_err() {
            let _ = std::fs::remove_dir_all(&parent);
        }
        result
    }

    fn tree_file(&self, path: &str, revision: &str) -> R<FileSnapshot> {
        require_revision(revision)?;
        if !valid_path(path) {
            return Err(read_denied());
        }
        let entry = text(&self.git(&[
            "ls-tree",
            "-z",
            revision,
            "--",
            &format!(":(literal){path}"),
        ])?);
        if !entry.starts_with("100644 blob ") && !entry.starts_with("100755 blob ") {
            return Err(corrupt());
        }
        Ok(FileSnapshot {
            data: self.contents(path, revision)?,
            mode: if entry.starts_with("100755") {
                0o755
            } else {
                0o644
            },
        })
    }

    /// The task's files (or, with `folder`, a folder being imported), as the history takes
    /// them: excluded names, links and oversized files counted, never failing a task's own turn.
    pub fn files(&self, folder: Option<&Path>, importing: bool) -> R<Inventory> {
        let root = canonical(folder.unwrap_or(&self.workspace))?;
        let lenient = self.direct && folder.is_none();
        let own_files = folder.is_none();
        let importing = importing || lenient;
        let (mut paths, mut skipped, mut too_large, mut bytes, mut visited) =
            (vec![], 0i64, 0i64, 0usize, 0usize);
        // FileManager's enumerator: depth first, each folder in the order it lists.
        let mut stack: Vec<std::fs::ReadDir> =
            vec![std::fs::read_dir(&root).map_err(|_| unreadable())?];
        let root_len = root.as_os_str().as_bytes().len() + 1;
        'walk: while let Some(top) = stack.last_mut() {
            let Some(entry) = top.next() else {
                stack.pop();
                continue;
            };
            let Ok(entry) = entry else { continue };
            let url = entry.path();
            visited += 1;
            if visited > 20_000 {
                if own_files {
                    skipped += 1;
                    too_large += 1;
                    break 'walk;
                }
                return Err(self::too_large());
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if EXCLUDED.contains(&name.as_str())
                || name == ".env"
                || (name.starts_with(".env.") && name != ".env.example")
            {
                skipped += 1;
                continue;
            }
            let meta = std::fs::symlink_metadata(&url).map_err(|e| e.to_string())?;
            if meta.file_type().is_symlink() {
                if importing {
                    skipped += 1;
                    continue;
                }
                return Err(read_denied());
            }
            if meta.is_dir() {
                if let Ok(rd) = std::fs::read_dir(&url) {
                    stack.push(rd)
                }
                continue;
            }
            let path =
                String::from_utf8_lossy(&url.as_os_str().as_bytes()[root_len..]).into_owned();
            if !valid_path(&path) || !meta.file_type().is_file() {
                if importing {
                    skipped += 1;
                    continue;
                }
                return Err(self::too_large());
            }
            let size = meta.len() as usize;
            if size > FILE_MAX {
                if own_files {
                    too_large += 1
                } else if !importing {
                    return Err(self::too_large());
                }
                skipped += 1;
                continue;
            }
            if paths.len() >= MAX_FILES || bytes + size > MAX_BYTES {
                if own_files {
                    skipped += 1;
                    too_large += 1;
                    continue;
                }
                return Err(self::too_large());
            }
            if let Err(e) = read_inside(&url, &root) {
                if !lenient {
                    return Err(e);
                }
                skipped += 1;
                continue;
            }
            bytes += size;
            paths.push(path);
        }
        paths.sort_by(|a, b| swift_order(a, b));
        Ok(Inventory {
            paths,
            skipped,
            too_large,
        })
    }

    /// Copies a user's project into the task's own copy, its baseline the imported files.
    pub fn import_project(&self, source: &Path) -> R<()> {
        let _g = lock();
        if self.direct {
            return Err(write_denied());
        }
        let root = canonical(source)?;
        let mut ancestor = self
            .workspace
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        let mut missing = vec![];
        while !ancestor.exists() {
            missing.push(
                ancestor
                    .file_name()
                    .map(|n| n.to_owned())
                    .unwrap_or_default(),
            );
            ancestor.pop();
        }
        let mut task = canonical(&ancestor)?;
        for m in missing.into_iter().rev() {
            task.push(m)
        }
        let home = canonical(Path::new(&home()))?;
        let (r, t) = (
            root.to_string_lossy().into_owned(),
            task.to_string_lossy().into_owned(),
        );
        if r == "/"
            || root == home
            || r == t
            || t.starts_with(&format!("{r}/"))
            || r.starts_with(&format!("{t}/"))
        {
            return Err(read_denied());
        }
        let mut state = self.state()?;
        if state.source.is_some() {
            return Err(l(
                "Un dossier est déjà rattaché à cette tâche.",
                "A folder is already attached to this task.",
            )
            .into());
        }
        let inventory = self.files(Some(&root), true)?;
        if inventory.paths.is_empty() {
            std::fs::read_dir(&root).map_err(|_| unreadable())?;
        }
        make_dirs(&self.workspace)?;
        if canonical(&self.workspace)? != task.join(self.workspace.file_name().unwrap_or_default())
        {
            return Err(write_denied());
        }
        let existing = self.files(None, false)?.paths;
        let previous = self.versions()?.first().map(|v| v.id.clone());
        state.messages_before_attachment = Some(
            state
                .message_checkpoints
                .as_ref()
                .map(|m| m.keys().cloned().collect())
                .unwrap_or_default(),
        );
        state.source = Some(r);
        state.skipped_files = inventory.skipped;
        let (mut installed, mut created, mut started) = (vec![], vec![], false);
        let result = (|| -> R<()> {
            for path in &inventory.paths {
                let file = disk_file(path, &root)?;
                write(
                    &file.data,
                    path,
                    &self.workspace,
                    Some(file.mode),
                    false,
                    |d| created.push(d),
                )?;
                installed.push(path.clone());
                set_hash(&mut state.original_hashes, path, digest(&file.data));
            }
            started = true;
            state.baseline = Some(self.checkpoint_with(
                "Project imported",
                true,
                Some(inventory.paths.clone()),
            )?);
            if !existing.is_empty() {
                self.checkpoint("Attached project and existing task files", true)?;
            }
            state.unversioned_files = self.state()?.unversioned_files;
            self.save(&state)
        })();
        if let Err(e) = result {
            for path in installed.iter().rev() {
                if let Ok(live) = disk_file(path, &self.workspace)
                    && Some(&digest(&live.data)) == hash_of(&state.original_hashes, path)
                {
                    remove(path, &self.workspace, false)?;
                }
            }
            for path in created.iter().rev() {
                remove(path, &self.workspace, true)?
            }
            if started && self.repository().exists() {
                match &previous {
                    Some(p) => {
                        self.git(&["update-ref", "HEAD", p])?;
                    }
                    None => {
                        std::fs::remove_dir_all(self.repository()).map_err(|e| e.to_string())?
                    }
                }
            }
            return Err(e);
        }
        Ok(())
    }

    /// `/usr/bin/git` on the task's history, with no user configuration, hooks or filters;
    /// stopped after 20 s, its output capped at 64 MiB. A failure is its stderr.
    pub fn git(&self, arguments: &[&str]) -> R<Vec<u8>> {
        let errors = self.metadata.join(format!("git-error-{}.log", uuid()));
        let error_file = std::fs::File::create(&errors)
            .map_err(|_| missing(&errors.file_name().unwrap().to_string_lossy()))?;
        struct Gone(PathBuf);
        impl Drop for Gone {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _gone = Gone(errors.clone());
        let mut args: Vec<String> = [
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.attributesFile=/dev/null",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.autocrlf=false",
            "-c",
            "user.name=MLXL3",
            "-c",
            "user.email=local@mlxl3.invalid",
        ]
        .map(String::from)
        .to_vec();
        if arguments.first() != Some(&"init") {
            args.push(format!("--git-dir={}", self.repository().display()));
            args.push(format!("--work-tree={}", self.workspace.display()));
        }
        args.extend(arguments.iter().map(|a| a.to_string()));
        let mut child = Command::new("/usr/bin/git")
            .args(&args)
            .current_dir(&self.workspace)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", &self.metadata)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_TERMINAL_PROMPT", "0")
            .stdout(Stdio::piped())
            .stderr(error_file)
            .stdin(Stdio::null())
            .spawn()
            // `Process.run()` in a folder that is gone: NSFileNoSuchFileError.
            .map_err(|_| {
                missing(
                    &self
                        .workspace
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                )
            })?;
        let pid = child.id() as i32;
        let (done, wait) = std::sync::mpsc::channel::<()>();
        let watchdog = std::thread::spawn(move || {
            if wait.recv_timeout(Duration::from_secs(20))
                == Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            {
                unsafe { libc::kill(pid, libc::SIGTERM) };
            }
        });
        let mut out = child.stdout.take().unwrap();
        let mut data = vec![];
        let mut buf = vec![0u8; 1 << 16];
        loop {
            match out.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    data.extend_from_slice(&buf[..n]);
                    if data.len() > MAX_BYTES {
                        unsafe { libc::kill(pid, libc::SIGTERM) };
                        break;
                    }
                }
            }
        }
        drop(out);
        let status = child.wait().map_err(|e| e.to_string())?;
        let _ = done.send(());
        let _ = watchdog.join();
        if !status.success() || data.len() > MAX_BYTES {
            return Err(text(&std::fs::read(&errors).unwrap_or_default()));
        }
        Ok(data)
    }

    pub fn checkpoint(&self, title: &str, force: bool) -> R<String> {
        self.checkpoint_with(title, force, None)
    }

    fn checkpoint_with(
        &self,
        title: &str,
        force: bool,
        included: Option<Vec<String>>,
    ) -> R<String> {
        let _g = lock();
        make_dirs(&self.workspace)?;
        make_dirs(&self.metadata)?;
        let mut inventory = self.files(None, false)?;
        if let Some(included) = included {
            inventory.paths = included;
        } else {
            let mut state = self.state()?;
            if state.unversioned_files.unwrap_or(0) != inventory.too_large {
                state.unversioned_files = Some(inventory.too_large);
                self.save(&state)?;
            }
        }
        let repository = self.repository();
        if !repository.exists() {
            self.git(&["init", "--bare", &repository.to_string_lossy()])?;
        }
        // Checkpoints and ZIPs keep bytes; project attributes cannot filter or hide files.
        let info = repository.join("info");
        std::fs::create_dir_all(&info).map_err(|e| e.to_string())?;
        let attributes = info.join("attributes");
        let temp = info.join(format!(".attributes.{}", uuid()));
        std::fs::write(&temp, "* -text -eol -ident -filter -working-tree-encoding -export-ignore -export-subst !diff\n").map_err(|e| e.to_string())?;
        std::fs::rename(&temp, &attributes).map_err(|e| e.to_string())?;
        self.git(&["read-tree", "--empty"])?;
        for chunk in inventory.paths.chunks(100) {
            let mut args = vec!["add".to_string(), "-f".into(), "--".into()];
            args.extend(chunk.iter().map(|p| format!(":(literal){p}")));
            self.git(&args.iter().map(String::as_str).collect::<Vec<_>>())?;
        }
        let indexed = text(&self.git(&["ls-files", "--stage", "-z"])?);
        if !indexed
            .split('\0')
            .filter(|e| !e.is_empty())
            .all(|e| e.starts_with("100644 ") || e.starts_with("100755 "))
        {
            return Err(read_denied());
        }
        if !force
            && let Ok(previous) = self.git(&["rev-parse", "HEAD^{tree}"])
            && previous == self.git(&["write-tree"])?
        {
            return Ok(text(&self.git(&["rev-parse", "HEAD"])?).trim().to_string());
        }
        let title: String = title.graphemes(true).take(100).collect();
        self.git(&["commit", "--allow-empty", "-m", &title])?;
        Ok(text(&self.git(&["rev-parse", "HEAD"])?).trim().to_string())
    }

    /// The latest hundred versions, newest first.
    pub fn versions(&self) -> R<Vec<Checkpoint>> {
        if !self.repository().exists() {
            return Ok(vec![]);
        }
        Ok(
            text(&self.git(&["log", "-100", "--format=%H%x09%ct%x09%s"])?)
                .split('\n')
                .filter(|l| !l.is_empty())
                .filter_map(|line| {
                    let parts: Vec<&str> = line.splitn(3, '\t').collect();
                    let [id, time, title] = parts.as_slice() else {
                        return None;
                    };
                    let date = time.parse::<f64>().ok()?;
                    Some(Checkpoint {
                        id: id.to_string(),
                        date,
                        title: title.to_string(),
                    })
                })
                .collect(),
        )
    }

    pub fn contents(&self, path: &str, revision: &str) -> R<Vec<u8>> {
        require_revision(revision)?;
        if !valid_path(path) {
            return Err(read_denied());
        }
        let data = self.git(&["show", &format!("{revision}:{path}")])?;
        if data.len() > FILE_MAX {
            return Err(self::too_large());
        }
        Ok(data)
    }

    pub fn paths(&self, revision: &str) -> R<Vec<String>> {
        require_revision(revision)?;
        let raw = text(&self.git(&["ls-tree", "-r", "--name-only", "-z", revision])?);
        let paths: Vec<String> = raw
            .split('\0')
            .filter(|p| !p.is_empty())
            .map(String::from)
            .collect();
        if paths.len() > MAX_FILES || !paths.iter().all(|p| valid_path(p)) {
            return Err(corrupt());
        }
        Ok(paths)
    }

    /// Saves an edit made on the latest version, if the file is still what it shows.
    pub fn save_file(&self, path: &str, text: &str, revision: &str) -> R<()> {
        let _g = lock();
        let latest = self.versions()?.first().map(|v| v.id.clone());
        if latest.as_deref() != Some(revision)
            || read_inside(&self.workspace.join(path), &self.workspace)?
                != self.contents(path, revision)?
        {
            return Err(changed_workspace());
        }
        write(text.as_bytes(), path, &self.workspace, None, true, |_| {})?;
        self.checkpoint(&format!("Edited {path}"), true)?;
        Ok(())
    }

    pub fn diff(&self, before: &str, after: &str, path: Option<&str>) -> R<String> {
        require_revision(before)?;
        require_revision(after)?;
        if let Some(p) = path
            && !valid_path(p)
        {
            return Err(read_denied());
        }
        let literal = path.map(|p| format!(":(literal){p}"));
        let mut args = vec![
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--unified=3",
            before,
            after,
            "--",
        ];
        if let Some(l) = &literal {
            args.push(l)
        }
        Ok(text(&self.git(&args)?))
    }

    /// Writes the reviewed version's changes into the original folder, all or nothing.
    pub fn apply(&self, reviewed_revision: &str) -> R<()> {
        let _g = lock();
        let mut state = self.state()?;
        let (false, Some(source), Some(baseline)) =
            (self.direct, state.source.clone(), state.baseline.clone())
        else {
            return Err(write_denied());
        };
        let Some(latest) = self.versions()?.first().map(|v| v.id.clone()) else {
            return Err(write_denied());
        };
        let root = PathBuf::from(&source);
        if latest != reviewed_revision {
            return Err(changed_workspace());
        }
        let live = names(self.files(None, false)?.paths);
        if live != names(self.paths(&latest)?)
            || !self
                .git(&[
                    "diff",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--name-only",
                    &latest,
                    "--",
                ])?
                .is_empty()
        {
            return Err(changed_workspace());
        }
        let at_latest = names(self.paths(&latest)?);
        let raw = text(&self.git(&[
            "diff",
            "--find-renames",
            "--name-status",
            "-z",
            &baseline,
            &latest,
            "--",
        ])?);
        let mut fields = raw.split('\0').filter(|f| !f.is_empty());
        let mut changes: Vec<String> = vec![];
        let mut renamed_from: BTreeMap<String, String> = BTreeMap::new();
        while let Some(status) = fields.next() {
            let Some(path) = fields.next() else {
                return Err(corrupt());
            };
            changes.push(path.into());
            if status.starts_with('R') {
                let Some(destination) = fields.next() else {
                    return Err(corrupt());
                };
                changes.push(destination.into());
                renamed_from.insert(destination.into(), path.into());
            }
        }
        // The whole change set is checked before any original file is written.
        let mut replacements: BTreeMap<String, FileSnapshot> = BTreeMap::new();
        let mut originals: BTreeMap<String, FileSnapshot> = BTreeMap::new();
        let baseline_paths = names(self.paths(&baseline)?);
        for path in &changes {
            if !valid_path(path) {
                return Err(invalid_name());
            }
            let old = if root.join(path).exists() {
                Some(disk_file(path, &root)?)
            } else {
                None
            };
            let current = old.as_ref().map(|o| digest(&o.data));
            let base = if baseline_paths.contains(&canonical_name(path)) {
                Some(self.tree_file(path, &baseline)?)
            } else {
                None
            };
            if current.as_ref() != hash_of(&state.original_hashes, path)
                || old.as_ref().map(|o| o.mode & 0o100) != base.map(|b| b.mode & 0o100)
            {
                return Err(format!(
                    "Conflict: {path}. The original changed after import."
                ));
            }
            if let Some(o) = old {
                originals.insert(path.clone(), o);
            }
        }
        for path in changes
            .iter()
            .filter(|p| at_latest.contains(&canonical_name(p)))
        {
            let reviewed = self.tree_file(path, &latest)?;
            let live = disk_file(path, &self.workspace)?;
            if reviewed.data != live.data || reviewed.mode & 0o100 != live.mode & 0o100 {
                return Err(changed_workspace());
            }
            let mut mode = reviewed.mode & live.mode;
            if let Some(original) = originals.get(renamed_from.get(path).unwrap_or(path)) {
                // Git keeps only the owner's execute bit: the source's own permissions stay.
                mode = original.mode;
                if reviewed.mode & 0o100 != mode & 0o100 {
                    if reviewed.mode & 0o100 == 0 {
                        mode &= !0o111
                    } else {
                        mode |= live.mode & (0o100 | ((mode & 0o444) >> 2))
                    }
                }
            }
            replacements.insert(
                path.clone(),
                FileSnapshot {
                    data: reviewed.data,
                    mode,
                },
            );
        }
        // A file left out of the history for its size reads as deleted: the original stays.
        for path in changes.iter().filter(|p| !replacements.contains_key(*p)) {
            if self.workspace.join(path).exists() {
                return Err(unversioned_conflict(path));
            }
        }
        let mut applied: Vec<&String> = vec![];
        let result = (|| -> R<()> {
            for path in &changes {
                if let Some(file) = replacements.get(path) {
                    write(&file.data, path, &root, Some(file.mode), true, |_| {})?;
                    set_hash(&mut state.original_hashes, path, digest(&file.data));
                } else {
                    remove(path, &root, false)?;
                    remove_hash(&mut state.original_hashes, path);
                }
                applied.push(path);
            }
            state.baseline = Some(latest.clone());
            self.save(&state)
        })();
        if let Err(e) = result {
            for path in applied.iter().rev() {
                match originals.get(*path) {
                    Some(o) => write(&o.data, path, &root, Some(o.mode), true, |_| {})?,
                    None => remove(path, &root, false)?,
                }
            }
            return Err(e);
        }
        Ok(())
    }

    /// Restore one tracked file only. Never replace an excluded (oversized,
    /// symlinked or ignored) entry, and keep a way back before touching it.
    pub fn restore_file(&self, revision: &str, path: &str) -> R<()> {
        let _g = lock();
        let wanted = self.tree_file(path, revision)?;
        let before = self.checkpoint("Before file restore", true)?;
        let tracked = self.paths(&before)?.iter().any(|name| name == path);
        if tracked && disk_file(path, &self.workspace)?.data != self.contents(path, &before)? {
            return Err(changed_workspace());
        }
        write(
            &wanted.data,
            path,
            &self.workspace,
            Some(wanted.mode),
            tracked,
            |_| {},
        )?;
        self.checkpoint(&format!("Restored {path}"), true)?;
        Ok(())
    }

    /// Puts every file back as `revision` had it, after a checkpoint of the current state.
    pub fn restore(&self, revision: &str) -> R<()> {
        let _g = lock();
        require_revision(revision)?;
        let versioned = names(self.files(None, false)?.paths);
        for path in self.paths(revision)? {
            if !versioned.contains(&canonical_name(&path)) && self.workspace.join(&path).exists() {
                return Err(unversioned_conflict(&path));
            }
        }
        self.checkpoint("Before restore", true)?;
        self.git(&["restore", "--source", revision, "--worktree", "--", "."])?;
        self.checkpoint(&format!("Restored {}", &revision[..8]), true)?;
        Ok(())
    }

    pub fn export_zip(&self, destination: &Path, revision: &str) -> R<()> {
        require_revision(revision)?;
        self.git(&[
            "archive",
            "--format=zip",
            "--output",
            &destination.to_string_lossy(),
            revision,
        ])?;
        Ok(())
    }

    /// The files of `revision` in a folder of their own, for a preview to read.
    pub fn materialize(&self, revision: &str) -> R<PathBuf> {
        require_revision(revision)?;
        let destination = self.metadata.join("previews").join(revision);
        let marker = destination.join(".mlxl3-preview-complete");
        if std::fs::read_to_string(&marker).ok().as_deref() == Some(revision) {
            return Ok(destination);
        }
        let staging = self.metadata.join("previews").join(format!(".{}", uuid()));
        make_dirs(&staging)?;
        struct Gone(PathBuf);
        impl Drop for Gone {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _gone = Gone(staging.clone());
        let raw = text(&self.git(&["ls-tree", "-r", "--name-only", "-z", revision])?);
        let paths: Vec<&str> = raw.split('\0').filter(|p| !p.is_empty()).collect();
        if paths.len() > MAX_FILES {
            return Err(self::too_large());
        }
        for path in paths {
            write(
                &self.contents(path, revision)?,
                path,
                &staging,
                None,
                true,
                |_| {},
            )?
        }
        std::fs::write(staging.join(".mlxl3-preview-complete"), revision)
            .map_err(|e| e.to_string())?;
        if (destination.exists() || std::fs::rename(&staging, &destination).is_err())
            && std::fs::read_to_string(&marker).ok().as_deref() != Some(revision)
        {
            return Err(exists());
        }
        Ok(destination)
    }
}

/// `FileManager.copyItem` of the history: files, folders and links as they are.
fn copy_tree(from: &Path, to: &Path) -> R<()> {
    let meta = std::fs::symlink_metadata(from).map_err(|e| e.to_string())?;
    if meta.file_type().is_symlink() {
        std::os::unix::fs::symlink(std::fs::read_link(from).map_err(|e| e.to_string())?, to)
            .map_err(|e| e.to_string())
    } else if meta.is_dir() {
        std::fs::create_dir(to).map_err(|e| e.to_string())?;
        for entry in std::fs::read_dir(from).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            copy_tree(&entry.path(), &to.join(entry.file_name()))?;
        }
        std::fs::set_permissions(to, meta.permissions()).map_err(|e| e.to_string())
    } else {
        std::fs::copy(from, to)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

/// `AgentCommandSummary(folder:)`: the published receipts (UUID names) of one turn; `None`
/// when the folder or a receipt cannot be read.
fn read_receipts(folder: &Path) -> Option<CommandSummary> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Receipt {
        test_command: bool,
        outcome: String,
    }
    let mut summary = CommandSummary::default();
    for entry in std::fs::read_dir(folder).ok()? {
        let entry = entry.ok()?;
        if !is_uuid(&entry.file_name().to_string_lossy()) {
            continue;
        }
        let r: Receipt = serde_json::from_slice(&std::fs::read(entry.path()).ok()?).ok()?;
        if !["unconfirmed", "success", "failure", "interrupted"].contains(&r.outcome.as_str()) {
            return None;
        }
        *if r.test_command {
            &mut summary.tests
        } else {
            &mut summary.commands
        }
        .entry(r.outcome)
        .or_insert(0) += 1;
    }
    Some(summary)
}

#[cfg(test)]
#[path = "agent_store_tests.rs"]
mod tests;
