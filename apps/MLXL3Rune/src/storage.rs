//! Model storage, as `ModelStorageInventory.swift`, `ModelStorageView.swift` and the removal
//! parts of `StudioModel.swift`/`ModelLibrary.swift`: what each model folder, interrupted
//! download and shared cache takes on disk (blocks, hard links and APFS clones counted once),
//! what a removal would free, and the removal itself (Trash, then `mlxl3 remove`, or
//! `hub discard`), each checked again against a fresh scan.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::engine::{self, Event, LocalModel};
use crate::i18n::{l, ls};
use crate::models::{Focus, Install, PendingDownload, Tab, invalid_response};
use crate::{Page, State};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    ManagedModel,
    ExternalModel,
    PartialDownload,
    SharedCache,
}

impl Kind {
    pub const ORDER: [Kind; 4] = [
        Kind::ManagedModel,
        Kind::ExternalModel,
        Kind::PartialDownload,
        Kind::SharedCache,
    ];
}

/// `StorageFileID`: a device and inode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileId {
    device: i64,
    inode: u64,
}

impl FileId {
    fn of(data: &libc::stat) -> FileId {
        FileId {
            device: data.st_dev as i64,
            inode: data.st_ino,
        }
    }
}

/// `ModelStorageItem`. Equality covers the folder's identity and installation, so a folder
/// replaced at the same path no longer matches what the user reviewed.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub id: String,
    pub name: String,
    pub path: String,
    pub kind: Kind,
    pub registry_name: Option<String>,
    pub download_id: Option<String>,
    pub allocated_bytes: i64,
    pub reclaimable_bytes: i64,
    pub shared_bytes: i64,
    pub other_owners: Vec<String>,
    pub can_remove_files: bool,
    pub complete: bool,
    identity: Option<FileId>,
    installation_id: Option<String>,
}

impl Item {
    fn new(
        id: String,
        name: String,
        path: String,
        kind: Kind,
        (registry_name, download_id): (Option<String>, Option<String>),
        (can_remove_files, complete): (bool, bool),
        installation_id: Option<String>,
    ) -> Item {
        Item {
            id,
            name,
            path,
            kind,
            registry_name,
            download_id,
            allocated_bytes: 0,
            reclaimable_bytes: 0,
            shared_bytes: 0,
            other_owners: Vec::new(),
            can_remove_files,
            complete,
            identity: None,
            installation_id,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inventory {
    pub items: Vec<Item>,
    /// Review only. These paths never participate in the removal authorization.
    pub unregistered: Vec<PathBuf>,
    pub total_bytes: i64,
    pub shared_bytes: i64,
}

/// Demo scenes: an item as a scan would report it.
pub fn demo_item(
    name: &str,
    path: &str,
    kind: Kind,
    registry: Option<&str>,
    download: Option<&str>,
    (allocated, shared): (i64, i64),
    owners: &[&str],
) -> Item {
    let removable = !matches!(kind, Kind::ExternalModel | Kind::SharedCache);
    let mut item = Item::new(
        format!("{kind:?}:{path}"),
        name.into(),
        path.into(),
        kind,
        (registry.map(Into::into), download.map(Into::into)),
        (removable, true),
        None,
    );
    item.allocated_bytes = allocated;
    item.shared_bytes = shared;
    item.reclaimable_bytes = allocated - shared;
    item.other_owners = owners.iter().map(|o| o.to_string()).collect();
    item
}

struct StorageFile {
    bytes: i64,
    private_bytes: i64,
    clone_group: Option<FileId>,
    links: usize,
    owners: BTreeSet<String>,
    direct_paths: HashSet<String>,
}

fn env_path(key: &str) -> Option<PathBuf> {
    let value = std::env::var(key).ok().filter(|v| !v.is_empty())?;
    Some(PathBuf::from(expand_tilde(&value)))
}

fn home() -> String {
    std::env::var("HOME").unwrap_or_default()
}

fn expand_tilde(path: &str) -> String {
    if path == "~" {
        return home();
    }
    match path.strip_prefix("~/") {
        Some(rest) => format!("{}/{rest}", home()),
        None => path.to_string(),
    }
}

/// `ModelStorageInventory.defaultManagedRoot`.
pub fn default_managed_root() -> PathBuf {
    env_path("MLXL3_MODELS_DIR").unwrap_or_else(|| {
        PathBuf::from(home()).join("Library/Application Support/io.mlxl3.desktop/Models")
    })
}

/// `ModelStorageInventory.defaultHubCache`: Hugging Face's own order of variables.
pub fn default_hub_cache() -> PathBuf {
    if let Some(root) = env_path("HF_HUB_CACHE").or_else(|| env_path("HUGGINGFACE_HUB_CACHE")) {
        return root;
    }
    if let Some(root) = env_path("HF_HOME") {
        return root.join("hub");
    }
    env_path("XDG_CACHE_HOME")
        .unwrap_or_else(|| PathBuf::from(home()).join(".cache"))
        .join("huggingface/hub")
}

/// Use the actual target volume, including a custom models folder.
pub fn free_disk() -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let root = default_managed_root();
    let parent = root.ancestors().find(|p| p.is_dir())?;
    let path = std::ffi::CString::new(parent.as_os_str().as_bytes()).ok()?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: NUL-terminated path, valid output pointer, read only on success.
    let data = unsafe {
        if libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) != 0 {
            return None;
        }
        stat.assume_init()
    };
    (data.f_bavail as u128)
        .checked_mul(data.f_frsize as u128)?
        .try_into()
        .ok()
}

fn lstat(path: &str) -> Option<libc::stat> {
    let c = std::ffi::CString::new(path).ok()?;
    let mut data: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: a NUL-terminated path and a zeroed stat buffer.
    (unsafe { libc::lstat(c.as_ptr(), &mut data) } == 0).then_some(data)
}

/// `metadata(path) == nil, errno == ENOENT`: nothing at all there, not merely unreadable.
fn absent(path: &str) -> bool {
    let Ok(c) = std::ffi::CString::new(path) else {
        return false;
    };
    let mut data: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: as in `lstat`; errno is read right after the failing call.
    unsafe { libc::lstat(c.as_ptr(), &mut data) != 0 && *libc::__error() == libc::ENOENT }
}

fn mode(data: &libc::stat) -> u16 {
    data.st_mode & libc::S_IFMT
}

fn contains(root: &str, path: &str) -> bool {
    root == path
        || path.starts_with(&if root == "/" {
            "/".to_string()
        } else {
            format!("{root}/")
        })
}

/// `URL.standardizedFileURL.path`: `.` and `..` components removed, no trailing slash.
pub fn standardize(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    if path.starts_with('/') {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    }
}

/// `URL.resolvingSymlinksInPath().standardizedFileURL.path`: an existing path with its links
/// resolved and Foundation's `/private` alias dropped when the shorter path exists too; a path
/// that does not exist is only standardized, its ancestors' links kept as written (measured
/// against Foundation on macOS 27, docs/rune-desktop-port.md).
pub fn resolve(path: &str) -> String {
    let resolved =
        std::fs::canonicalize(path).map_or_else(|_| path.to_string(), |p| p.display().to_string());
    let resolved = standardize(&resolved);
    if let Some(short) = resolved.strip_prefix("/private")
        && short.starts_with('/')
        && lstat(short).is_some()
    {
        return short.to_string();
    }
    resolved
}

fn safe_to_scan(root: &str) -> bool {
    let home = resolve(&home());
    if contains(root, &home) {
        return false;
    }
    let reserved = [
        "/Applications",
        "/Library",
        "/System",
        "/Volumes",
        "/usr",
        "/bin",
        "/etc",
        "/private",
    ];
    let personal = ["Documents", "Desktop", "Downloads", "Library"].map(|d| format!("{home}/{d}"));
    !reserved.contains(&root)
        && !personal.iter().any(|p| p == root)
        && root.split('/').filter(|c| !c.is_empty()).count() + 1 >= 3
}

/// `isCheckpoint`: its config with the EXL3 descriptor, or the shard index for releases that
/// keep the descriptor inside config.json.
pub fn is_checkpoint(folder: &str, is_file: impl Fn(&str) -> bool) -> bool {
    is_file(&format!("{folder}/config.json"))
        && ["quantization_config.json", "model.safetensors.index.json"]
            .iter()
            .any(|f| is_file(&format!("{folder}/{f}")))
}

fn regular_file(path: &str) -> bool {
    lstat(path).is_some_and(|d| mode(&d) == libc::S_IFREG)
}

#[derive(Deserialize)]
struct Receipt {
    attempt: String,
    request: ReceiptRequest,
}
#[derive(Deserialize)]
struct ReceiptRequest {
    name: String,
    destination: String,
}

fn owned_installation(model: &LocalModel, path: &str, root: &str) -> bool {
    let parent = Path::new(path)
        .parent()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let last = Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if !model.path.starts_with('/') || parent != root || last.starts_with('.') {
        return false;
    }
    if !lstat(&model.path).is_some_and(|d| mode(&d) == libc::S_IFDIR) {
        return false;
    }
    if !absent(&format!("{path}/.git")) || !is_checkpoint(path, regular_file) {
        return false;
    }
    let receipt = format!("{path}/.mlxl3-install.json");
    let Some(id) = &model.installation_id else {
        // Older hub installations used the repository name and eight hex characters from the download ID.
        if !absent(&receipt) || model.name != last {
            return false;
        }
        let Some(suffix) = model.name.split('-').rfind(|s| !s.is_empty()) else {
            return false;
        };
        if suffix.len() != 8
            || !model.name.ends_with(&format!("-{suffix}"))
            || !suffix
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return false;
        }
        #[derive(Deserialize)]
        struct Config {
            model_type: String,
        }
        let config = format!("{path}/config.json");
        let Some(attr) = lstat(&config) else {
            return false;
        };
        if attr.st_size > 1_000_000 {
            return false;
        }
        let Ok(bytes) = std::fs::read(&config) else {
            return false;
        };
        let Ok(decoded) = serde_json::from_slice::<Config>(&bytes) else {
            return false;
        };
        if decoded.model_type != model.model_type {
            return false;
        }
        let Ok(entries) = std::fs::read_dir(path) else {
            return false;
        };
        return entries.flatten().any(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.ends_with(".safetensors")
                && lstat(&format!("{path}/{name}"))
                    .is_some_and(|d| mode(&d) == libc::S_IFREG && d.st_size > 8)
        });
    };
    if id.is_empty() {
        return false;
    }
    let Some(attr) = lstat(&receipt) else {
        return false;
    };
    if mode(&attr) != libc::S_IFREG || attr.st_size > 1_000_000 {
        return false;
    }
    let Ok(bytes) = std::fs::read(&receipt) else {
        return false;
    };
    let Ok(record) = serde_json::from_slice::<Receipt>(&bytes) else {
        return false;
    };
    record.attempt == *id
        && record.request.name == model.name
        && record.request.destination == model.path
}

#[repr(C)]
struct AttrList {
    bitmapcount: u16,
    reserved: u16,
    commonattr: u32,
    volattr: u32,
    dirattr: u32,
    fileattr: u32,
    forkattr: u32,
}

const ATTR_BIT_MAP_COUNT: u16 = 5;
const ATTR_CMN_RETURNED_ATTRS: u32 = 0x8000_0000;
const ATTR_CMNEXT_PRIVATESIZE: u32 = 0x0000_0008;
const ATTR_CMNEXT_CLONEID: u32 = 0x0000_0100;
const FSOPT_NOFOLLOW: u32 = 0x0000_0001;
const FSOPT_ATTR_CMN_EXTENDED: u32 = 0x0000_0020;

unsafe extern "C" {
    fn getattrlist(
        path: *const libc::c_char,
        list: *mut AttrList,
        buf: *mut libc::c_void,
        size: libc::size_t,
        options: u32,
    ) -> libc::c_int;
}

/// Allocated blocks, and for an APFS clone the part only this file holds (`allocation`).
fn allocation(path: &str, data: &libc::stat) -> StorageFile {
    let bytes = data.st_blocks * 512;
    let mut file = StorageFile {
        bytes,
        private_bytes: bytes,
        clone_group: None,
        links: data.st_nlink as usize,
        owners: BTreeSet::new(),
        direct_paths: HashSet::new(),
    };
    if bytes <= 0 {
        return file;
    }
    let Ok(c) = std::ffi::CString::new(path) else {
        return file;
    };
    let mut request = AttrList {
        bitmapcount: ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: ATTR_CMN_RETURNED_ATTRS,
        volattr: 0,
        dirattr: 0,
        fileattr: 0,
        forkattr: ATTR_CMNEXT_PRIVATESIZE | ATTR_CMNEXT_CLONEID,
    };
    // Darwin packs results to 4-byte boundaries: length, attribute_set_t, then the two 64-bit fields.
    let mut buffer = [0u32; 10];
    // SAFETY: a valid path, request and a 40-byte buffer whose size is passed.
    let ok = unsafe {
        getattrlist(
            c.as_ptr(),
            &mut request,
            buffer.as_mut_ptr().cast(),
            40,
            FSOPT_ATTR_CMN_EXTENDED | FSOPT_NOFOLLOW,
        )
    } == 0;
    let raw: Vec<u8> = buffer.iter().flat_map(|w| w.to_ne_bytes()).collect();
    let u32_at = |o: usize| u32::from_ne_bytes(raw[o..o + 4].try_into().unwrap());
    if !ok || u32_at(0) != 40 || u32_at(20) != request.forkattr {
        return file;
    }
    let exclusive = i64::from_ne_bytes(raw[24..32].try_into().unwrap());
    let clone = u64::from_ne_bytes(raw[32..40].try_into().unwrap());
    if !(0..=bytes).contains(&exclusive) || exclusive >= bytes || clone == 0 {
        return file;
    }
    file.private_bytes = exclusive;
    file.clone_group = Some(FileId {
        device: data.st_dev as i64,
        inode: clone,
    });
    file
}

/// `FileManager.enumerator(at:)`: every entry below `root`, directories entered but not
/// directory links; `complete` turns false on an unreadable folder.
fn walk(root: &str, out: &mut Vec<String>, complete: &mut bool) {
    let Ok(entries) = std::fs::read_dir(root) else {
        *complete = false;
        return;
    };
    for entry in entries {
        let Ok(entry) = entry else {
            *complete = false;
            continue;
        };
        let path = format!("{root}/{}", entry.file_name().to_string_lossy());
        out.push(path.clone());
        if lstat(&path).is_some_and(|d| mode(&d) == libc::S_IFDIR) {
            walk(&path, out, complete)
        }
    }
}

/// Review only. Don't follow links or infer that unregistered files are safe to delete.
fn unregistered_folders(root: &Path, rows: &[Item]) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return vec![];
    };
    let mut found = Vec::new();
    for dir in entries.flatten() {
        if dir.file_name().as_encoded_bytes().starts_with(b".")
            || !dir.file_type().is_ok_and(|t| t.is_dir())
        {
            continue;
        }
        let path = dir.path();
        if !regular_file(&path.join("config.json").to_string_lossy()) {
            continue;
        }
        let resolved = resolve(&path.to_string_lossy());
        if !rows
            .iter()
            .any(|r| contains(&resolved, &r.path) || contains(&r.path, &resolved))
        {
            found.push(path);
        }
    }
    found.sort();
    found
}

impl Inventory {
    pub fn possible_duplicates(&self, models: &[LocalModel]) -> Vec<String> {
        let mut paths = HashMap::new();
        let mut names = HashMap::new();
        let mut found = BTreeSet::new();
        for row in &self.items {
            let Some(name) = row.registry_name.as_ref() else {
                continue;
            };
            let Some(m) = models.iter().find(|m| &m.name == name) else {
                continue;
            };
            let alias = paths.insert(&row.path, name);
            let similar = (m.size_bytes > 0)
                .then(|| names.insert((m.label(), m.size_bytes, &m.model_type, &m.format), name))
                .flatten();
            if let Some(first) = alias.or(similar) {
                found.insert(format!("{first} / {name}"));
            }
        }
        found.into_iter().collect()
    }

    /// `validateRemoval`: the reviewed row is still exactly what is on disk.
    pub fn validate_removal(&self, preview: &Item) -> Result<(), String> {
        let changed = || {
            l(
                "Le stockage a changé. Actualise la liste avant de continuer.",
                "Storage changed. Refresh the list before continuing.",
            )
            .to_string()
        };
        if !preview.can_remove_files {
            return Err(changed());
        }
        let Some(item) = self.items.iter().find(|i| i.id == preview.id) else {
            return Err(changed());
        };
        if item != preview {
            return Err(changed());
        }
        let Some(current) = lstat(&item.path) else {
            return Err(changed());
        };
        if item.identity != Some(FileId::of(&current)) || mode(&current) != libc::S_IFDIR {
            return Err(changed());
        }
        Ok(())
    }

    /// `ModelStorageInventory.scan`.
    pub fn scan(
        models: &[LocalModel],
        pending: &[PendingDownload],
        image_model_path: Option<&str>,
        managed_root: &Path,
        hub_cache: &Path,
    ) -> Result<Inventory, String> {
        let managed = resolve(&managed_root.display().to_string());
        let valid_root =
            lstat(&managed_root.display().to_string()).is_some_and(|d| mode(&d) == libc::S_IFDIR);
        let hub = resolve(&hub_cache.display().to_string());
        let downloads = format!("{managed}/.downloads");
        let mut rows: Vec<Item> = Vec::new();
        let mut cache_repos = BTreeSet::new();
        let image_aux = "models--mlx-community--Qwen-Image-2.1-mflux-q4";
        if lstat(&format!("{hub}/{image_aux}")).is_some() {
            cache_repos.insert(image_aux.to_string());
        }

        for model in models {
            let path = resolve(&model.path);
            let owned = valid_root && owned_installation(model, &path, &managed);
            rows.push(Item::new(
                format!("model:{}", model.name),
                model.name.clone(),
                path,
                if owned {
                    Kind::ManagedModel
                } else {
                    Kind::ExternalModel
                },
                (Some(model.name.clone()), None),
                (owned, true),
                model.installation_id.clone(),
            ));
        }
        if let Some(image) = image_model_path.filter(|p| p.starts_with('/')) {
            let path = resolve(image);
            if Path::new(&path).exists() {
                rows.push(Item::new(
                    format!("image:{path}"),
                    "Qwen-Image-2.1".into(),
                    path,
                    Kind::ExternalModel,
                    (None, None),
                    (false, true),
                    None,
                ));
            }
        }
        for row in &rows {
            if let Some(rest) = row.path.strip_prefix(&format!("{hub}/"))
                && let Some(component) = rest.split('/').find(|c| !c.is_empty())
                && component.starts_with("models--")
            {
                cache_repos.insert(component.to_string());
            }
        }
        for repo in &cache_repos {
            let root = format!("{hub}/{repo}");
            if !lstat(&root).is_some_and(|d| mode(&d) == libc::S_IFDIR) {
                continue;
            }
            rows.push(Item::new(
                format!("cache:{repo}"),
                repo["models--".len()..].replace("--", "/"),
                root,
                Kind::SharedCache,
                (None, None),
                (false, true),
                None,
            ));
        }
        for job in pending {
            if job.id.len() != 12 || !job.id.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            let stage = format!("{downloads}/{}", job.id);
            let regular = valid_root
                && lstat(&downloads).is_some_and(|d| mode(&d) == libc::S_IFDIR)
                && lstat(&stage).is_some_and(|d| mode(&d) == libc::S_IFDIR);
            rows.push(Item::new(
                format!("download:{}", job.id),
                job.repo.clone(),
                stage,
                Kind::PartialDownload,
                (None, Some(job.id.clone())),
                (regular, regular),
                None,
            ));
        }

        let mut files: HashMap<FileId, StorageFile> = HashMap::new();
        // A symlink into another model must survive removing its owner's folder.
        let mut references: HashMap<String, HashSet<String>> = HashMap::new();
        for row in &mut rows {
            let root_data = lstat(&row.path);
            if !row.complete
                || !safe_to_scan(&row.path)
                || !root_data.is_some_and(|d| mode(&d) == libc::S_IFDIR)
            {
                row.complete = false;
                row.can_remove_files = false;
                continue;
            }
            row.identity = root_data.map(|d| FileId::of(&d));
            let mut complete = true;
            let mut entries = Vec::new();
            walk(&row.path, &mut entries, &mut complete);
            for entry in entries {
                let Some(mut data) = lstat(&entry) else {
                    complete = false;
                    continue;
                };
                let direct = mode(&data) != libc::S_IFLNK;
                let mut allocation_path = entry.clone();
                if !direct {
                    let target = resolve(&entry);
                    references
                        .entry(row.id.clone())
                        .or_default()
                        .insert(target.clone());
                    let Some(target_data) = lstat(&target) else {
                        complete = false;
                        continue;
                    };
                    data = target_data;
                    allocation_path = target;
                    // Do not walk directory links or cycles.
                    if mode(&data) == libc::S_IFDIR {
                        complete = false;
                        continue;
                    }
                }
                if mode(&data) != libc::S_IFREG {
                    continue;
                }
                let id = FileId::of(&data);
                let file = files
                    .entry(id)
                    .or_insert_with(|| allocation(&allocation_path, &data));
                file.owners.insert(row.id.clone());
                if direct {
                    file.direct_paths.insert(standardize(&entry));
                }
            }
            row.complete = complete;
            if !complete {
                row.can_remove_files = false
            }
        }
        // Both directions of nesting, same-directory aliases and symlinks from another registration.
        let roots = rows.clone();
        let mut peers: HashMap<String, BTreeSet<String>> = HashMap::new();
        for row in rows.iter_mut() {
            for other in &roots {
                if row.id == other.id {
                    continue;
                }
                let overlaps = (row.identity.is_some() && row.identity == other.identity)
                    || contains(&row.path, &other.path)
                    || contains(&other.path, &row.path);
                let referenced = references
                    .get(&other.id)
                    .is_some_and(|t| t.iter().any(|t| contains(&row.path, t)));
                if overlaps || referenced {
                    row.can_remove_files = false;
                    peers
                        .entry(row.id.clone())
                        .or_default()
                        .insert(other.name.clone());
                }
            }
        }
        if rows.iter().map(|r| &r.id).collect::<HashSet<_>>().len() != rows.len() {
            return Err(l(
                "Le fichier n’a pas pu être ouvert, car il n’est pas au bon format.",
                "The file couldn’t be opened because it isn’t in the correct format.",
            )
            .into());
        }
        let positions: HashMap<String, usize> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| (r.id.clone(), i))
            .collect();
        let (mut total, mut shared) = (0i64, 0i64);
        // Partially diverged clones may share different extents: each group's largest shared
        // portion counts once, as an estimate; only known private blocks are recoverable.
        let mut clone_shares: HashMap<FileId, HashMap<String, i64>> = HashMap::new();
        for file in files.values() {
            total += file.private_bytes;
            if let Some(group) = file.clone_group {
                let attributed = file.bytes - file.private_bytes;
                let shares = clone_shares.entry(group).or_default();
                for owner in &file.owners {
                    let e = shares.entry(owner.clone()).or_insert(0);
                    *e = (*e).max(attributed);
                }
            }
            let is_shared = file.owners.len() > 1 || file.links > file.direct_paths.len();
            if is_shared {
                shared += file.private_bytes
            }
            for owner in &file.owners {
                let Some(&i) = positions.get(owner) else {
                    continue;
                };
                rows[i].allocated_bytes += file.private_bytes;
                if is_shared {
                    rows[i].shared_bytes += file.private_bytes;
                    for peer in file.owners.iter().filter(|p| *p != owner) {
                        if let Some(&j) = positions.get(peer) {
                            peers
                                .entry(owner.clone())
                                .or_default()
                                .insert(roots[j].name.clone());
                        }
                    }
                }
                if rows[i].can_remove_files
                    && file.direct_paths.len() == file.links
                    && file.direct_paths.iter().all(|p| contains(&rows[i].path, p))
                {
                    rows[i].reclaimable_bytes += file.private_bytes;
                }
            }
        }
        for owners in clone_shares.values() {
            let estimate = owners.values().copied().max().unwrap_or(0);
            total += estimate;
            shared += estimate;
            for (owner, bytes) in owners {
                let Some(&i) = positions.get(owner) else {
                    continue;
                };
                rows[i].allocated_bytes += bytes;
                rows[i].shared_bytes += bytes;
                for peer in owners.keys().filter(|p| *p != owner) {
                    if let Some(&j) = positions.get(peer) {
                        peers
                            .entry(owner.clone())
                            .or_default()
                            .insert(roots[j].name.clone());
                    }
                }
            }
        }
        for row in rows.iter_mut() {
            row.other_owners = peers
                .remove(&row.id)
                .map(|s| s.into_iter().collect())
                .unwrap_or_default()
        }
        let unregistered = if valid_root {
            unregistered_folders(managed_root, &rows)
        } else {
            Vec::new()
        };
        Ok(Inventory {
            unregistered,
            items: rows,
            total_bytes: total,
            shared_bytes: shared,
        })
    }
}

// MARK: removal (`StorageRemoval`)

#[derive(Clone, Debug, PartialEq)]
pub struct Removal {
    pub item: Item,
    pub files: bool,
}

impl Removal {
    pub fn title(&self) -> &'static str {
        if !self.files {
            return l("Retirer de la bibliothèque", "Remove from library");
        }
        if self.item.kind == Kind::PartialDownload {
            l("Supprimer les fichiers partiels", "Delete partial files")
        } else {
            l("Placer dans la Corbeille", "Move to Trash")
        }
    }

    pub fn message(&self) -> String {
        let name = &self.item.name;
        if !self.files {
            return ls(
                format!("Le dossier de {name} restera sur le disque."),
                format!("The folder for {name} will stay on disk."),
            );
        }
        let space = crate::models::byte_count(self.item.reclaimable_bytes);
        if self.item.kind == Kind::PartialDownload {
            ls(
                format!(
                    "Supprimer les fichiers partiels de {name} ? Environ {space} pourront être récupérés. Le téléchargement devra recommencer."
                ),
                format!(
                    "Delete the partial files for {name}? About {space} can be recovered. The download will need to restart."
                ),
            )
        } else {
            ls(
                format!(
                    "Le dossier de {name} sera placé dans la Corbeille et le modèle retiré de la bibliothèque. Environ {space} pourront être récupérés une fois la Corbeille vidée."
                ),
                format!(
                    "The folder for {name} will move to Trash and the model will be removed from the library. About {space} can be recovered after emptying Trash."
                ),
            )
        }
    }
}

/// The storage page's own state (`ModelStorageView`'s `@State`).
#[derive(Default)]
pub struct Storage {
    pub inventory: Option<Inventory>,
    pub selected: Option<String>,
    pub requested: Option<Removal>,
    pub loading: bool,
    pub error: Option<String>,
    applied_focus: bool,
    pub scan_id: u64,
    /// Set when the reviewed row should come into view after a scan.
    pub reveal: Option<String>,
    /// A model removal checked off the main thread, waiting for its last steps here.
    removing: Option<(LocalModel, bool, Item)>,
    /// The `mlxl3 remove` running for it: whether its folder went to the Trash.
    unregistering: Option<bool>,
    trashed: Option<(String, String)>,
    discard: Option<String>,
}

/// What a worker reports back (`Event::Storage`).
#[derive(Clone, Debug, PartialEq)]
pub enum Report {
    Scanned(u64, Result<Inventory, String>),
    RemovalChecked(Result<(), String>),
    DiscardChecked(String, Result<(), String>),
}

fn image_model_path(s: &State) -> Option<String> {
    s.defaults
        .as_ref()
        .and_then(|d| d.string("image21ModelDirectory"))
}

/// `CLICommand().output` on the calling worker thread.
fn output(args: &[&str]) -> Result<Vec<u8>, String> {
    let exe = engine::executable().ok_or_else(|| {
        l(
            "Runtime Trellis introuvable. Réinstalle Trellis Desktop depuis le DMG.",
            "Trellis runtime not found. Reinstall Trellis Desktop from the DMG.",
        )
        .to_string()
    })?;
    let out = std::process::Command::new(exe)
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        let tail = if out.stderr.is_empty() {
            &out.stdout
        } else {
            &out.stderr
        };
        return Err(String::from_utf8_lossy(&tail[tail.len().saturating_sub(8000)..]).into_owned());
    }
    Ok(out.stdout)
}

fn fresh_models() -> Result<Vec<LocalModel>, String> {
    serde_json::from_slice(&output(&["list", "--json"])?).map_err(|_| invalid_response())
}
fn fresh_pending() -> Result<Vec<PendingDownload>, String> {
    serde_json::from_slice(&output(&["hub", "pending", ""])?).map_err(|_| invalid_response())
}

fn in_use() -> String {
    l(
        "Une opération utilise les modèles. Réessaie après sa fin.",
        "Models are in use. Try again when the operation finishes.",
    )
    .into()
}

impl State {
    /// The page opened: scan, and open the row the library asked about.
    pub fn storage_open(&mut self) {
        self.storage.applied_focus = false;
        self.storage.selected = None;
        self.storage.requested = None;
        self.storage.error = None;
        self.storage_refresh();
    }

    /// Something the scan reads changed (models, interrupted downloads, a download, a removal).
    pub fn storage_changed(&mut self) {
        if self.page == Page::Models && self.lib.tab == Tab::Storage {
            self.storage_refresh()
        }
    }

    /// `refresh`: a new scan off the main thread; an older one's answer is dropped.
    pub fn storage_refresh(&mut self) {
        self.storage.scan_id += 1;
        self.storage.loading = true;
        if self.accel.dry_run {
            return;
        }
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let (id, models, pending, image) = (
            self.storage.scan_id,
            self.models.clone(),
            self.lib.pending.clone(),
            image_model_path(self),
        );
        std::thread::spawn(move || {
            let result = Inventory::scan(
                &models,
                &pending,
                image.as_deref(),
                &default_managed_root(),
                &default_hub_cache(),
            );
            inbox.push(Event::Storage(Report::Scanned(id, result)));
        });
    }

    pub fn storage_report(&mut self, report: Report) {
        match report {
            Report::Scanned(id, result) => {
                if id != self.storage.scan_id {
                    return;
                }
                match result {
                    Ok(inv) => {
                        let focus = self.lib.focus.clone();
                        let matched = focus.and_then(|f| {
                            inv.items
                                .iter()
                                .find(|i| match &f {
                                    Focus::Model(n) => i.registry_name.as_ref() == Some(n),
                                    Focus::Download(d) => i.download_id.as_ref() == Some(d),
                                })
                                .map(|i| i.id.clone())
                        });
                        if !self.storage.applied_focus
                            && let Some(id) = matched
                        {
                            self.storage.selected = Some(id.clone());
                            self.storage.applied_focus = true;
                            self.storage.reveal = Some(id);
                        } else if !inv
                            .items
                            .iter()
                            .any(|i| Some(&i.id) == self.storage.selected.as_ref())
                        {
                            self.storage.selected = None;
                        }
                        self.storage.inventory = Some(inv);
                    }
                    Err(e) => {
                        self.storage.error = Some(e);
                        self.storage.inventory = None
                    }
                }
                self.storage.loading = false;
            }
            Report::RemovalChecked(result) => self.removal_checked(result),
            Report::DiscardChecked(id, result) => self.discard_checked(&id, result),
        }
    }

    pub fn storage_busy(&self) -> bool {
        self.storage.loading || self.removal_blocked()
    }

    /// `remove(_:)`: the confirmed removal of the row as it was reviewed.
    pub fn storage_remove(&mut self, removal: Removal) {
        if self.storage_busy()
            || !self
                .storage
                .inventory
                .as_ref()
                .is_some_and(|i| i.items.contains(&removal.item))
        {
            return;
        }
        let item = removal.item.clone();
        if removal.files && !item.can_remove_files {
            return;
        }
        self.storage.error = None;
        let model = item
            .registry_name
            .as_ref()
            .and_then(|name| {
                self.models
                    .iter()
                    .find(|m| &m.name == name && resolve(&m.path) == item.path)
            })
            .cloned();
        if let Some(model) = model {
            self.remove_local_model(model, removal.files, item);
        } else if removal.files
            && let Some(id) = item.download_id.clone()
            && self.lib.pending.iter().any(|j| j.id == id)
        {
            self.discard_download(&id, item);
        }
    }

    /// `removeLocalModel`: checked against a fresh list and scan off the main thread, then the
    /// engine unloads it if needed, the folder goes to the Trash and the registry forgets it.
    pub fn remove_local_model(&mut self, model: LocalModel, trash: bool, preview: Item) {
        if self.storage_has_active_work()
            || self.lib.install.working()
            || self.lib.discarding.is_some()
        {
            return;
        }
        self.lib.install = Install::Working(l("Suppression…", "Removing…").into());
        self.storage.removing = Some((model.clone(), trash, preview.clone()));
        if self.accel.dry_run {
            return;
        }
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let image = image_model_path(self);
        std::thread::spawn(move || {
            let result = (|| -> Result<(), String> {
                let fresh = fresh_models()?;
                if !fresh
                    .iter()
                    .any(|m| m.name == model.name && m.path == model.path)
                {
                    return Err(l(
                        "Le modèle a changé. Actualise la bibliothèque.",
                        "The model changed. Refresh the library.",
                    )
                    .into());
                }
                if !trash {
                    return Ok(());
                }
                if preview.registry_name.as_ref() != Some(&model.name) {
                    return Err(invalid_response());
                }
                let pending = fresh_pending()?;
                Inventory::scan(
                    &fresh,
                    &pending,
                    image.as_deref(),
                    &default_managed_root(),
                    &default_hub_cache(),
                )?
                .validate_removal(&preview)?;
                let source = resolve(&model.path);
                if !trash_allowed(&source, &model.name, &fresh) {
                    return Err(l("Ce dossier ne peut pas être supprimé depuis l’app. Retire seulement l’entrée de la bibliothèque.",
                        "This folder cannot be deleted from the app. Remove only its library entry.").into());
                }
                Ok(())
            })();
            inbox.push(Event::Storage(Report::RemovalChecked(result)));
        });
    }

    fn removal_checked(&mut self, result: Result<(), String>) {
        let Some((model, trash, _)) = self.storage.removing.take() else {
            return;
        };
        let result = result.and_then(|_| {
            if self.storage_has_active_work() {
                Err(in_use())
            } else {
                Ok(())
            }
        });
        if let Err(e) = result {
            return self.removal_failed(e);
        }
        if self.ws.model.as_ref() == Some(&model.name) {
            self.eject()
        }
        let source = resolve(&model.path);
        if trash {
            #[cfg(target_os = "macos")]
            match crate::macos::trash(&source) {
                Ok(to) => self.storage.trashed = Some((source.clone(), to)),
                Err(e) => return self.removal_failed(e),
            }
        }
        self.storage.unregistering = Some(trash);
        if let Some(inbox) = self.inbox.clone() {
            engine::run_command(
                "hub:remove".into(),
                vec![
                    "remove".into(),
                    model.name.clone(),
                    "--expected-path".into(),
                    model.path.clone(),
                ],
                false,
                &inbox,
            );
        }
    }

    fn removal_failed(&mut self, error: String) {
        if let Some((source, trashed)) = self.storage.trashed.take()
            && !Path::new(&source).exists()
            && std::fs::rename(&trashed, &source).is_err()
        {
            self.lib.install = Install::Failed(format!(
                "{}{trashed}",
                l(
                    "Échec du retrait. Le dossier reste récupérable dans la Corbeille : ",
                    "Removal failed. The folder can still be recovered from Trash: "
                )
            ));
            self.storage.error = match &self.lib.install {
                Install::Failed(m) => Some(m.clone()),
                _ => None,
            };
            return;
        }
        self.storage.error = Some(error.clone());
        self.lib.install = Install::Failed(error);
    }

    /// `ModelLibrary.discard`: the partial files of an interrupted download, after the same checks.
    pub fn discard_download(&mut self, id: &str, preview: Item) {
        if self.storage_has_active_work()
            || self.lib.install.working()
            || self.lib.discarding.is_some()
        {
            return;
        }
        self.lib.discarding = Some(id.to_string());
        self.lib.error = None;
        self.storage.discard = Some(id.to_string());
        if self.accel.dry_run {
            return;
        }
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let (id, image) = (id.to_string(), image_model_path(self));
        std::thread::spawn(move || {
            let result = (|| -> Result<(), String> {
                if preview.download_id.as_ref() != Some(&id) {
                    return Err(invalid_response());
                }
                let models = fresh_models()?;
                let pending = fresh_pending()?;
                Inventory::scan(
                    &models,
                    &pending,
                    image.as_deref(),
                    &default_managed_root(),
                    &default_hub_cache(),
                )?
                .validate_removal(&preview)
            })();
            inbox.push(Event::Storage(Report::DiscardChecked(id, result)));
        });
    }

    fn discard_checked(&mut self, id: &str, result: Result<(), String>) {
        if self.storage.discard.as_deref() != Some(id) {
            return;
        }
        let result = result.and_then(|_| {
            if self.storage_has_active_work() {
                Err(in_use())
            } else {
                Ok(())
            }
        });
        match result {
            Ok(()) => {
                if let Some(inbox) = self.inbox.clone() {
                    engine::run_command(
                        format!("hub:discard:{id}"),
                        vec!["hub".into(), "discard".into(), id.to_string()],
                        false,
                        &inbox,
                    );
                }
            }
            Err(e) => self.discard_finished(Some(e)),
        }
    }

    fn discard_finished(&mut self, error: Option<String>) {
        self.storage.discard = None;
        self.lib.discarding = None;
        if let Some(e) = error {
            self.lib.error = Some(e)
        }
        self.storage.error = self.lib.error.clone();
        self.storage_changed();
    }

    /// `hub:remove:` and `hub:discard:` answers.
    pub fn storage_command_done(&mut self, op: &str, result: Result<Vec<u8>, String>) {
        if op == "hub:remove" {
            let Some(trash) = self.storage.unregistering.take() else {
                return;
            };
            match result {
                Ok(_) => {
                    self.storage.trashed = None;
                    self.lib.install = Install::Succeeded(
                        if trash {
                            l(
                                "Dossier placé dans la Corbeille. Récupérable depuis Finder.",
                                "Folder moved to Trash. Recoverable in Finder.",
                            )
                        } else {
                            l(
                                "Entrée retirée ; fichiers conservés.",
                                "Entry removed; files kept.",
                            )
                        }
                        .into(),
                    );
                    self.refresh_models_with(false);
                    self.storage_changed();
                }
                Err(e) => self.removal_failed(e),
            }
        } else if op.starts_with("hub:discard:") {
            // The list is read again before the operation ends, as the app awaits it.
            match result {
                Ok(_) => {
                    if let Some(inbox) = self.inbox.clone() {
                        engine::run_command(
                            "hub:discarded".into(),
                            vec!["hub".into(), "pending".into(), String::new()],
                            false,
                            &inbox,
                        );
                    }
                }
                Err(e) => self.discard_finished(Some(e)),
            }
        } else if op == "hub:discarded" {
            match result.and_then(|b| {
                serde_json::from_slice::<Vec<PendingDownload>>(&b).map_err(|_| invalid_response())
            }) {
                Ok(pending) => {
                    self.lib.pending = pending;
                    self.discard_finished(None)
                }
                Err(e) => self.discard_finished(Some(e)),
            }
        }
    }
}

/// The folders the app never sends to the Trash: the home folder and the system's, a
/// folder another registered model lives in, a git checkout, anything not a checkpoint.
pub fn trash_allowed(source: &str, name: &str, models: &[LocalModel]) -> bool {
    let home = home();
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let mut protected = vec![
        home.clone(),
        "/".into(),
        "/Applications".into(),
        "/Users".into(),
        cwd,
    ];
    protected.extend(
        [
            "Documents",
            "Desktop",
            "Downloads",
            "Library",
            "Applications",
        ]
        .map(|d| format!("{home}/{d}")),
    );
    let shared = models
        .iter()
        .any(|m| m.name != name && (m.path == source || m.path.starts_with(&format!("{source}/"))));
    !protected.iter().any(|p| p == source)
        && !home.starts_with(&format!("{source}/"))
        && !shared
        && !Path::new(&format!("{source}/.git")).exists()
        && is_checkpoint(source, |p| Path::new(p).exists())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Swift oracle's report for one scan (`ModelStorageInventory.scan` compiled from the app's
    /// source, docs/rune-desktop-port.md): run with `MLXL3_STORAGE_SPECS=a.json:b.json`.
    #[test]
    fn paths_resolve_as_foundation_resolves_them() {
        let base = std::env::temp_dir().join(format!("mlxl3-rune-resolve-{}", std::process::id()));
        let real = base.join("real");
        std::fs::create_dir_all(real.join("sub")).unwrap();
        std::fs::write(real.join("sub/f"), "x").unwrap();
        std::os::unix::fs::symlink(&real, base.join("link")).unwrap();
        // Spelled through /tmp when the temporary folder lives under /private/tmp.
        let b = base.canonicalize().unwrap().display().to_string();
        let short = b
            .strip_prefix("/private")
            .filter(|s| Path::new(s).exists())
            .unwrap_or(&b)
            .to_string();
        for (input, expected) in [
            (format!("{short}/real/sub/f"), format!("{short}/real/sub/f")),
            (format!("{short}/link/sub/f"), format!("{short}/real/sub/f")),
            (format!("{short}/link"), format!("{short}/real")),
            (
                format!("{short}/link/../real/sub"),
                format!("{short}/real/sub"),
            ),
            (
                format!("{short}/real/./sub/../sub/f"),
                format!("{short}/real/sub/f"),
            ),
            // Missing: kept as written, links and all.
            (
                format!("{short}/link/missing"),
                format!("{short}/link/missing"),
            ),
            (
                format!("{short}/link/sub/missing/x"),
                format!("{short}/link/sub/missing/x"),
            ),
            (format!("{short}/nope/../x"), format!("{short}/x")),
        ] {
            assert_eq!(resolve(&input), expected, "{input}");
        }
        if short != b {
            assert_eq!(
                resolve(&format!("{b}/real/missing")),
                format!("{b}/real/missing"),
                "/private stays on a missing path"
            )
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    fn state() -> State {
        let mut s = State::default();
        s.accel.dry_run = true;
        s.page = Page::Models;
        s.lib.tab = Tab::Storage;
        s
    }
    fn model(name: &str, path: &str) -> LocalModel {
        LocalModel {
            name: name.into(),
            path: path.into(),
            model_type: String::new(),
            format: String::new(),
            bits: None,
            size_bytes: 0,
            size: String::new(),
            modules: 0,
            installation_id: None,
        }
    }
    fn scratch(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mlxl3-rune-storage-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn unmanaged_review_ignores_links_hidden_and_incomplete_directories() {
        let dir = scratch("review");
        for name in ["review", ".pending", "empty"] {
            std::fs::create_dir(dir.join(name)).unwrap();
            if name != "empty" {
                std::fs::write(dir.join(name).join("config.json"), "{}").unwrap();
            }
        }
        std::os::unix::fs::symlink(dir.join("review"), dir.join("alias")).unwrap();
        assert_eq!(unregistered_folders(&dir, &[]), vec![dir.join("review")]);
        assert!(dir.join("review/config.json").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_removal_waits_for_running_work_and_says_so() {
        let mut s = state();
        let m = model("m", "/nowhere/m");
        s.models = vec![m.clone()];
        s.storage.removing = Some((
            m,
            false,
            demo_item(
                "m",
                "/nowhere/m",
                Kind::ExternalModel,
                Some("m"),
                None,
                (0, 0),
                &[],
            ),
        ));
        s.lib.downloading = Some("a/b".into());
        s.apply(Event::Storage(Report::RemovalChecked(Ok(()))));
        assert!(s.storage.unregistering.is_none(), "nothing was removed");
        assert_eq!(s.storage.error.as_deref(), Some(in_use().as_str()));
        assert!(matches!(&s.lib.install, Install::Failed(e) if *e == in_use()));
        // A failed check is the check's message.
        s.lib.downloading = None;
        s.storage.removing = Some((
            model("m", "/nowhere/m"),
            true,
            demo_item(
                "m",
                "/nowhere/m",
                Kind::ManagedModel,
                Some("m"),
                None,
                (0, 0),
                &[],
            ),
        ));
        s.apply(Event::Storage(Report::RemovalChecked(
            Err("changed".into()),
        )));
        assert_eq!(s.storage.error.as_deref(), Some("changed"));
        assert!(s.storage.trashed.is_none());
    }

    #[test]
    fn removing_only_the_entry_unloads_it_and_keeps_the_files() {
        let dir = scratch("entry");
        let path = dir.join("m").display().to_string();
        std::fs::create_dir_all(&path).unwrap();
        let mut s = state();
        let m = model("m", &path);
        s.models = vec![m.clone()];
        s.ws.model = Some("m".into());
        s.engine = crate::EngineState::Loading("m".into());
        s.storage.removing = Some((
            m,
            false,
            demo_item(
                "m",
                &path,
                Kind::ExternalModel,
                Some("m"),
                None,
                (0, 0),
                &[],
            ),
        ));
        s.apply(Event::Storage(Report::RemovalChecked(Ok(()))));
        assert_eq!(s.storage.unregistering, Some(false));
        assert!(
            matches!(s.engine, crate::EngineState::Idle),
            "the selected model was unloaded"
        );
        assert!(Path::new(&path).exists() && s.storage.trashed.is_none());
        s.apply(Event::InstallDone {
            op: "hub:remove".into(),
            result: Ok(b"{}".to_vec()),
        });
        assert!(
            matches!(&s.lib.install, Install::Succeeded(m) if m == "Entrée retirée ; fichiers conservés.")
        );
        assert!(s.storage.unregistering.is_none());
        // A late second answer changes nothing.
        s.apply(Event::InstallDone {
            op: "hub:remove".into(),
            result: Err("late".into()),
        });
        assert!(matches!(s.lib.install, Install::Succeeded(_)));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_failed_unregistration_brings_the_folder_back_from_the_trash() {
        let dir = scratch("restore");
        let (source, trashed) = (
            dir.join("m").display().to_string(),
            dir.join("Trash-m").display().to_string(),
        );
        std::fs::create_dir_all(&trashed).unwrap();
        std::fs::write(format!("{trashed}/w.safetensors"), "weights").unwrap();
        let mut s = state();
        s.storage.trashed = Some((source.clone(), trashed.clone()));
        s.storage.unregistering = Some(true);
        s.apply(Event::InstallDone {
            op: "hub:remove".into(),
            result: Err("registry locked".into()),
        });
        assert_eq!(
            std::fs::read_to_string(format!("{source}/w.safetensors")).unwrap(),
            "weights"
        );
        assert!(!Path::new(&trashed).exists());
        assert_eq!(s.storage.error.as_deref(), Some("registry locked"));
        // When it cannot come back, the message says where it is.
        s.storage.trashed = Some((
            dir.join("gone").display().to_string(),
            dir.join("never").display().to_string(),
        ));
        s.storage.unregistering = Some(true);
        s.apply(Event::InstallDone {
            op: "hub:remove".into(),
            result: Err("again".into()),
        });
        let shown = s.storage.error.clone().unwrap();
        assert!(
            shown
                .starts_with("Échec du retrait. Le dossier reste récupérable dans la Corbeille : ")
                && shown.ends_with("never"),
            "{shown}"
        );
        // A folder back in place is never overwritten.
        std::fs::create_dir_all(dir.join("t2")).unwrap();
        s.storage.trashed = Some((source.clone(), dir.join("t2").display().to_string()));
        s.storage.unregistering = Some(true);
        s.apply(Event::InstallDone {
            op: "hub:remove".into(),
            result: Err("third".into()),
        });
        assert!(dir.join("t2").exists() && Path::new(&source).exists());
        assert_eq!(s.storage.error.as_deref(), Some("third"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn discarding_partial_files_follows_its_own_answers() {
        let mut s = state();
        s.lib.pending = vec![PendingDownload {
            id: "0123456789ab".into(),
            repo: "a/b".into(),
            size_bytes: 1,
            retained_bytes: 1,
        }];
        let item = demo_item(
            "a/b",
            "/nowhere/.downloads/0123456789ab",
            Kind::PartialDownload,
            None,
            Some("0123456789ab"),
            (10, 0),
            &[],
        );
        s.storage.inventory = Some(Inventory {
            unregistered: Vec::new(),
            items: vec![item.clone()],
            total_bytes: 10,
            shared_bytes: 0,
        });
        s.storage_remove(Removal {
            item: item.clone(),
            files: true,
        });
        assert_eq!(s.lib.discarding.as_deref(), Some("0123456789ab"));
        // Another download's answer is ignored; a failed check ends the operation.
        s.apply(Event::Storage(Report::DiscardChecked(
            "ffffffffffff".into(),
            Err("other".into()),
        )));
        assert!(
            s.lib.discarding.is_some() && s.lib.error.is_none(),
            "another download's check"
        );
        s.apply(Event::Storage(Report::DiscardChecked(
            "0123456789ab".into(),
            Err("changed".into()),
        )));
        assert!(s.lib.discarding.is_none() && s.storage.discard.is_none());
        assert_eq!(
            (s.lib.error.as_deref(), s.storage.error.as_deref()),
            (Some("changed"), Some("changed"))
        );
        // The engine's discard, then the list read again, then done.
        s.storage_remove(Removal {
            item: item.clone(),
            files: true,
        });
        s.apply(Event::InstallDone {
            op: "hub:discarded".into(),
            result: Ok(b"[]".to_vec()),
        });
        assert!(s.lib.pending.is_empty() && s.lib.discarding.is_none());
        assert!(s.storage.loading, "the page scans again");
        // While it runs, nothing else starts.
        s.storage.loading = false;
        s.lib.pending = vec![PendingDownload {
            id: "0123456789ab".into(),
            repo: "a/b".into(),
            size_bytes: 1,
            retained_bytes: 1,
        }];
        s.storage_remove(Removal {
            item: item.clone(),
            files: true,
        });
        assert!(s.lib.discarding.is_some());
        s.hub_resume("0123456789ab");
        assert_eq!(s.lib.downloading, None, "no download during a discard");
    }

    #[test]
    fn only_a_reviewed_and_removable_row_is_removed() {
        let mut s = state();
        let m = model("m", "/nowhere/m");
        s.models = vec![m];
        let item = demo_item(
            "m",
            "/nowhere/m",
            Kind::ExternalModel,
            Some("m"),
            None,
            (10, 0),
            &[],
        );
        s.storage.inventory = Some(Inventory {
            unregistered: Vec::new(),
            items: vec![item.clone()],
            total_bytes: 10,
            shared_bytes: 0,
        });
        s.storage_remove(Removal {
            item: item.clone(),
            files: true,
        });
        assert!(
            s.storage.removing.is_none(),
            "an external folder's files stay"
        );
        let mut stale = item.clone();
        stale.allocated_bytes = 11;
        s.storage_remove(Removal {
            item: stale,
            files: false,
        });
        assert!(
            s.storage.removing.is_none(),
            "the row changed since it was shown"
        );
        s.storage.loading = true;
        s.storage_remove(Removal {
            item: item.clone(),
            files: false,
        });
        assert!(s.storage.removing.is_none(), "not while scanning");
        s.storage.loading = false;
        s.storage_remove(Removal { item, files: false });
        assert!(matches!(&s.storage.removing, Some((m, false, _)) if m.name == "m"));
        assert!(matches!(&s.lib.install, Install::Working(_)));
    }

    #[test]
    #[ignore]
    fn scan_fixtures_for_the_swift_oracle() {
        #[derive(Deserialize)]
        struct Spec {
            models: Vec<LocalModel>,
            pending: Vec<PendingDownload>,
            image: Option<String>,
            managed: String,
            hub: String,
        }
        let specs = std::env::var("MLXL3_STORAGE_SPECS").expect("MLXL3_STORAGE_SPECS");
        for file in specs.split(':').filter(|f| !f.is_empty()) {
            let spec: Spec = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
            let out = match Inventory::scan(
                &spec.models,
                &spec.pending,
                spec.image.as_deref(),
                Path::new(&spec.managed),
                Path::new(&spec.hub),
            ) {
                Ok(inv) => serde_json::json!({
                    "items": inv.items.iter().map(|i| serde_json::json!({
                        "id": i.id, "name": i.name, "path": i.path, "kind": format!("{:?}", i.kind), "registry": i.registry_name,
                        "download": i.download_id, "allocated": i.allocated_bytes, "reclaimable": i.reclaimable_bytes, "shared": i.shared_bytes,
                        "owners": i.other_owners, "can_remove": i.can_remove_files, "complete": i.complete, "valid": inv.validate_removal(i).is_ok(),
                    })).collect::<Vec<_>>(),
                    "total": inv.total_bytes, "shared": inv.shared_bytes,
                }),
                Err(e) => serde_json::json!({ "error": e }),
            };
            std::fs::write(
                format!("{file}.rust.json"),
                serde_json::to_vec(&out).unwrap(),
            )
            .unwrap();
        }
    }
}
