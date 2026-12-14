//! SPEED-2026-12-06-QWEN4-PREFIX-STORE: prompt prefixes kept on disk, one file per entry.
//!
//! An entry is the whole state a model needs to go on after a token prefix, as named raw
//! tensors. This module only knows the file: who may read it (the fingerprint of the engine,
//! the checkpoint and the settings), which entry serves a prompt, and how much the folder may
//! hold. It never touches a model, so that it is tested without a GPU.
//!
//! File: `MAGIC`, header length (u64 LE), JSON header, tokens (u32 LE), tensor bytes in header
//! order, SHA-256 of everything before it. A file is written under a temporary name and
//! renamed; a reader refuses anything that is not exactly what a writer produced.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"MLXL3PFX";
const VERSION: u32 = 1;
const EXTENSION: &str = "q4p";
const DIGEST: usize = 32;
/// A header holds a few hundred tensor records: anything larger is not one of ours.
const MAX_HEADER: u64 = 1 << 20;
const MAX_TENSORS: usize = 4096;
const MAX_TOKENS: usize = 1 << 22;

/// One named array of an entry: dtype code, shape and raw little-endian bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dtype: u8,
    pub shape: Vec<i32>,
    pub data: Vec<u8>,
}

#[derive(Serialize, Deserialize)]
struct TensorRecord {
    name: String,
    dtype: u8,
    shape: Vec<i32>,
    bytes: u64,
}

#[derive(Serialize, Deserialize)]
struct Header {
    version: u32,
    fingerprint: String,
    tokens: u64,
    head: bool,
    tensors: Vec<TensorRecord>,
}

/// What a lookup needs of an entry, read without its tensors (not checked against the digest;
/// [`read`] checks the whole file before anything is restored from it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    pub path: PathBuf,
    pub tokens: Vec<u32>,
    /// Whether the entry carries the state of the MTP head too.
    pub head: bool,
}

/// A whole entry, its digest verified.
#[derive(Debug, PartialEq, Eq)]
pub struct Entry {
    pub tokens: Vec<u32>,
    pub head: bool,
    pub tensors: Vec<Tensor>,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Identity of what must be the same for an entry to be read back: every part is hashed with
/// its name and its length, so that no two different lists of parts give the same bytes.
pub fn fingerprint(parts: &[(&str, &[u8])]) -> String {
    let mut hash = Sha256::new();
    hash.update((parts.len() as u64).to_le_bytes());
    for (name, value) in parts {
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update((value.len() as u64).to_le_bytes());
        hash.update(value);
    }
    hex(&hash.finalize())
}

fn token_bytes(tokens: &[u32]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect()
}

/// The file an entry of `tokens` has under `fingerprint`.
pub fn entry_path(dir: &Path, fingerprint: &str, tokens: &[u32]) -> PathBuf {
    let name = self::fingerprint(&[
        ("fingerprint", fingerprint.as_bytes()),
        ("tokens", &token_bytes(tokens)),
    ]);
    dir.join(format!("{}.{EXTENSION}", &name[..32]))
}

/// Writes the entry, unless the folder already has it. Returns its path and the bytes written
/// (0 when it was there).
pub fn write(
    dir: &Path,
    fingerprint: &str,
    tokens: &[u32],
    head: bool,
    tensors: &[Tensor],
) -> Result<(PathBuf, u64)> {
    ensure!(!tokens.is_empty(), "a prefix entry needs tokens");
    ensure!(tokens.len() <= MAX_TOKENS, "too many prefix tokens");
    ensure!(
        !tensors.is_empty() && tensors.len() <= MAX_TENSORS,
        "invalid prefix tensor count"
    );
    for (index, tensor) in tensors.iter().enumerate() {
        ensure!(
            tensors[..index]
                .iter()
                .all(|other| other.name != tensor.name),
            "duplicate prefix tensor {}",
            tensor.name
        );
    }
    fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let path = entry_path(dir, fingerprint, tokens);
    if path.is_file() {
        return Ok((path, 0));
    }
    let header = serde_json::to_vec(&Header {
        version: VERSION,
        fingerprint: fingerprint.to_owned(),
        tokens: tokens.len() as u64,
        head,
        tensors: tensors
            .iter()
            .map(|tensor| TensorRecord {
                name: tensor.name.clone(),
                dtype: tensor.dtype,
                shape: tensor.shape.clone(),
                bytes: tensor.data.len() as u64,
            })
            .collect(),
    })?;
    ensure!(header.len() as u64 <= MAX_HEADER, "prefix header too large");
    let mut temporary = tempfile::Builder::new()
        .prefix(".writing-")
        .tempfile_in(dir)
        .context("cannot create a prefix entry")?;
    let mut hash = Sha256::new();
    let mut written = 0u64;
    {
        let file = temporary.as_file_mut();
        let mut put = |bytes: &[u8]| -> Result<()> {
            file.write_all(bytes)?;
            hash.update(bytes);
            written += bytes.len() as u64;
            Ok(())
        };
        put(MAGIC)?;
        put(&(header.len() as u64).to_le_bytes())?;
        put(&header)?;
        put(&token_bytes(tokens))?;
        for tensor in tensors {
            put(&tensor.data)?;
        }
    }
    let digest = hash.finalize();
    temporary.as_file_mut().write_all(&digest)?;
    temporary.as_file_mut().sync_all()?;
    temporary
        .persist(&path)
        .map_err(|error| error.error)
        .with_context(|| format!("cannot write {}", path.display()))?;
    Ok((path, written + DIGEST as u64))
}

/// Reads the magic, the header and the tokens; leaves the file at the first tensor byte.
fn read_front(file: &mut File, length: u64) -> Result<(Header, Vec<u32>, Vec<u8>)> {
    let mut start = [0u8; 16];
    file.read_exact(&mut start)?;
    ensure!(&start[..8] == MAGIC, "not a prefix entry");
    let header_len = u64::from_le_bytes(start[8..].try_into()?);
    ensure!(
        header_len > 0 && header_len <= MAX_HEADER && 16 + header_len <= length,
        "invalid prefix header length"
    );
    let mut raw = vec![0u8; header_len as usize];
    file.read_exact(&mut raw)?;
    let header: Header = serde_json::from_slice(&raw).context("invalid prefix header")?;
    ensure!(header.version == VERSION, "unknown prefix entry version");
    ensure!(
        header.tokens > 0 && header.tokens <= MAX_TOKENS as u64,
        "invalid prefix token count"
    );
    ensure!(
        !header.tensors.is_empty() && header.tensors.len() <= MAX_TENSORS,
        "invalid prefix tensor count"
    );
    let payload = header
        .tensors
        .iter()
        .try_fold(header.tokens * 4, |total, tensor| {
            total.checked_add(tensor.bytes)
        })
        .context("prefix entry size overflow")?;
    ensure!(
        (16 + header_len)
            .checked_add(payload)
            .and_then(|size| size.checked_add(DIGEST as u64))
            == Some(length),
        "prefix entry size differs from its header"
    );
    let mut tokens = vec![0u8; header.tokens as usize * 4];
    file.read_exact(&mut tokens)?;
    let mut front = start.to_vec();
    front.extend_from_slice(&raw);
    front.extend_from_slice(&tokens);
    let tokens = tokens
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| u32::from_le_bytes(*bytes))
        .collect();
    Ok((header, tokens, front))
}

fn open(path: &Path) -> Result<(File, u64)> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let length = file.metadata()?.len();
    Ok((file, length))
}

/// The entries of `dir` written under `fingerprint`. Files that are not readable entries of it
/// are skipped: another engine build or another model may share the folder.
pub fn list(dir: &Path, fingerprint: &str) -> Vec<Summary> {
    let Ok(files) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries = files
        .flatten()
        .map(|file| file.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == EXTENSION)
        })
        .filter_map(|path| {
            let (mut file, length) = open(&path).ok()?;
            let (header, tokens, _) = read_front(&mut file, length).ok()?;
            (header.fingerprint == fingerprint).then_some(Summary {
                path,
                tokens,
                head: header.head,
            })
        })
        .collect::<Vec<_>>();
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    entries
}

/// Reads a whole entry of `fingerprint` and checks its digest.
pub fn read(path: &Path, fingerprint: &str) -> Result<Entry> {
    let (mut file, length) = open(path)?;
    let (header, tokens, front) = read_front(&mut file, length)?;
    ensure!(
        header.fingerprint == fingerprint,
        "prefix entry of another engine, model or configuration"
    );
    let mut hash = Sha256::new();
    hash.update(&front);
    let mut tensors = Vec::with_capacity(header.tensors.len());
    for record in header.tensors {
        let mut data = vec![0u8; usize::try_from(record.bytes)?];
        file.read_exact(&mut data)?;
        hash.update(&data);
        ensure!(
            tensors
                .iter()
                .all(|other: &Tensor| other.name != record.name),
            "duplicate prefix tensor {}",
            record.name
        );
        tensors.push(Tensor {
            name: record.name,
            dtype: record.dtype,
            shape: record.shape,
            data,
        });
    }
    let mut digest = [0u8; DIGEST];
    file.read_exact(&mut digest)?;
    if hash.finalize().as_slice() != digest {
        bail!("prefix entry digest mismatch");
    }
    ensure!(
        entry_path(path.parent().unwrap_or(Path::new("")), fingerprint, &tokens) == path,
        "prefix entry name differs from its tokens"
    );
    Ok(Entry {
        tokens,
        head: header.head,
        tensors,
    })
}

/// The entry to restore for `prompt`: the longest one whose tokens are all a prefix of the
/// prompt, on a `chunk` boundary (the boundaries a cold prefill ends a pass on), with the MTP
/// head's state when `need_head`.
pub fn select<'a>(
    entries: &'a [Summary],
    prompt: &[u32],
    chunk: usize,
    need_head: bool,
) -> Option<&'a Summary> {
    entries
        .iter()
        .filter(|entry| {
            (entry.head || !need_head)
                && crate::contracts::reusable_prefix_len(&entry.tokens, prompt, chunk) > 0
        })
        .max_by_key(|entry| entry.tokens.len())
}

/// The `chunk` boundary of `prompt` worth an entry of its own: the longest one some stored
/// entry shares with the prompt without being a prefix of it (a system prompt two
/// conversations start with). `None` when it would not go past `restored` tokens or would be
/// the prompt's own last boundary, which is saved anyway.
pub fn shared_boundary(
    entries: &[Summary],
    prompt: &[u32],
    chunk: usize,
    restored: usize,
) -> Option<usize> {
    if chunk == 0 {
        return None;
    }
    let last = prompt.len() / chunk * chunk;
    entries
        .iter()
        .map(|entry| {
            let common = entry
                .tokens
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count();
            common / chunk * chunk
        })
        .filter(|&boundary| boundary > restored && boundary >= chunk && boundary < last)
        .max()
}

/// A new Agent task can branch before the last prompt checkpoint even if the
/// tool declarations and instructions are identical. Keep one naturally computed
/// early span on the first cold request, without splitting any prefill group.
pub fn agent_boundary(len: usize, chunk: usize, restored: usize, first: usize) -> Option<usize> {
    (restored == 0
        && chunk != 0
        && first != 0
        && first <= 2048
        && first.is_multiple_of(chunk)
        && first < len / chunk * chunk)
        .then_some(first)
}

#[cfg(kani)]
#[kani::proof]
fn agent_boundary_is_interior() {
    let len: usize = kani::any();
    let first: usize = kani::any();
    let restored: usize = kani::any();
    let result = agent_boundary(len, 512, restored, first);
    kani::cover!(result == Some(2048));
    kani::cover!(result.is_none() && restored > 0);
    if let Some(end) = result {
        assert_eq!(restored, 0);
        assert!(end == first && end > 0 && end <= 2048);
        assert_eq!(end % 512, 0);
        assert!(end + 512 <= len);
    }
}

/// Marks an entry as just used, for [`evict`].
pub fn touch(path: &Path) {
    if let Ok(file) = File::options().write(true).open(path) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
}

/// Removes the least recently used entries (of any fingerprint) until the folder holds at most
/// `budget` bytes, and the temporary files a killed writer left. `keep` is never removed.
/// Returns the bytes freed.
pub fn evict(dir: &Path, budget: u64, keep: Option<&Path>) -> u64 {
    let Ok(files) = fs::read_dir(dir) else {
        return 0;
    };
    let mut entries = Vec::new();
    let mut freed = 0;
    for file in files.flatten() {
        let path = file.path();
        let Ok(metadata) = file.metadata() else {
            continue;
        };
        if !metadata.is_file() {
            continue;
        }
        let stale = metadata
            .modified()
            .ok()
            .and_then(|at| at.elapsed().ok())
            .is_some_and(|age| age.as_secs() > 3600);
        let name = file.file_name();
        if name.to_string_lossy().starts_with(".writing-") {
            if stale && fs::remove_file(&path).is_ok() {
                freed += metadata.len();
            }
        } else if path
            .extension()
            .is_some_and(|extension| extension == EXTENSION)
        {
            entries.push((metadata.modified().ok(), path, metadata.len()));
        }
    }
    let mut total: u64 = entries.iter().map(|entry| entry.2).sum();
    entries.sort();
    for (_, path, size) in entries {
        if total <= budget {
            break;
        }
        if keep == Some(path.as_path()) {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            total -= size;
            freed += size;
        }
    }
    freed
}

/// Strict `MLXL3_QWEN4_PREFIX_STORE_MIB` parser: the folder's budget in MiB, 64 to 65536.
pub fn budget_setting(value: &str) -> Option<u64> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    match value.parse::<u64>().ok()? {
        mib @ 64..=65536 => Some(mib << 20),
        _ => None,
    }
}

/// `MLXL3_QWEN4_PREFIX_STORE`: the store is on unless the value is `0` (on by default, user
/// decision of 2026-12-06 after the bit-identity checks).
pub fn enabled_setting(value: Option<&str>) -> bool {
    value != Some("0")
}

/// Folder budget when nothing is set.
pub const DEFAULT_BUDGET: u64 = 4096 << 20;

#[cfg(test)]
mod tests {
    use super::*;

    fn tensors() -> Vec<Tensor> {
        vec![
            Tensor {
                name: "a".into(),
                dtype: 9,
                shape: vec![1, 2, 3],
                data: (0..12).collect(),
            },
            Tensor {
                name: "b".into(),
                dtype: 3,
                shape: vec![2],
                data: vec![7; 8],
            },
        ]
    }

    fn tokens(count: u32) -> Vec<u32> {
        (0..count)
            .map(|i| i.wrapping_mul(2654435761) % 250000)
            .collect()
    }

    #[test]
    fn round_trip_keeps_every_byte() {
        let dir = tempfile::tempdir().unwrap();
        let prompt = tokens(1024);
        let (path, written) = write(dir.path(), "fp", &prompt, true, &tensors()).unwrap();
        assert_eq!(written, fs::metadata(&path).unwrap().len());
        let entry = read(&path, "fp").unwrap();
        assert_eq!(entry.tokens, prompt);
        assert!(entry.head);
        assert_eq!(entry.tensors, tensors());
        // the same entry is not written twice
        assert_eq!(
            write(dir.path(), "fp", &prompt, true, &tensors()).unwrap(),
            (path.clone(), 0)
        );
        let listed = list(dir.path(), "fp");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].tokens, prompt);
        assert_eq!(listed[0].path, path);
        assert!(list(dir.path(), "other").is_empty());
    }

    #[test]
    fn damaged_or_foreign_files_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let prompt = tokens(512);
        let (path, _) = write(dir.path(), "fp", &prompt, false, &tensors()).unwrap();
        let good = fs::read(&path).unwrap();
        assert!(read(&path, "other").is_err(), "foreign fingerprint");
        // every single flipped byte is seen: by the header checks or by the digest
        for at in (0..good.len()).step_by(7).chain([good.len() - 1]) {
            let mut bad = good.clone();
            bad[at] ^= 0x40;
            fs::write(&path, &bad).unwrap();
            assert!(read(&path, "fp").is_err(), "flipped byte {at}");
        }
        for length in [0, 8, 16, 40, good.len() - 33, good.len() - 1] {
            fs::write(&path, &good[..length]).unwrap();
            assert!(read(&path, "fp").is_err(), "truncated at {length}");
            assert!(list(dir.path(), "fp").is_empty(), "listed at {length}");
        }
        let mut longer = good.clone();
        longer.push(0);
        fs::write(&path, &longer).unwrap();
        assert!(read(&path, "fp").is_err(), "trailing byte");
        // a valid file under another name is not the entry of its tokens
        fs::write(&path, &good).unwrap();
        assert!(read(&path, "fp").is_ok());
        let moved = dir.path().join(format!("{}.{EXTENSION}", "0".repeat(32)));
        fs::rename(&path, &moved).unwrap();
        assert!(read(&moved, "fp").is_err(), "renamed entry");
    }

    #[test]
    fn unknown_version_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let (path, _) = write(dir.path(), "fp", &tokens(512), false, &tensors()).unwrap();
        let good = fs::read(&path).unwrap();
        let text = b"\"version\":1";
        let at = good.windows(text.len()).position(|w| w == text).unwrap();
        let mut bad = good[..good.len() - DIGEST].to_vec();
        bad[at + text.len() - 1] = b'2';
        let digest = Sha256::digest(&bad);
        bad.extend_from_slice(&digest);
        fs::write(&path, &bad).unwrap();
        let error = read(&path, "fp").unwrap_err().to_string();
        assert!(error.contains("version"), "{error}");
    }

    #[test]
    fn invalid_entries_are_not_written() {
        let dir = tempfile::tempdir().unwrap();
        assert!(write(dir.path(), "fp", &[], false, &tensors()).is_err());
        assert!(write(dir.path(), "fp", &tokens(8), false, &[]).is_err());
        let mut twice = tensors();
        twice[1].name = "a".into();
        assert!(write(dir.path(), "fp", &tokens(8), false, &twice).is_err());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    fn summary(tokens: &[u32], head: bool) -> Summary {
        Summary {
            path: PathBuf::from(format!("{}-{head}", tokens.len())),
            tokens: tokens.to_vec(),
            head,
        }
    }

    #[test]
    fn agent_snapshot_requires_a_cold_intermediate_span() {
        for (len, chunk, restored, end, expected) in [
            (2990, 512, 0, 2048, Some(2048)),
            (2560, 512, 0, 2048, Some(2048)),
            (2559, 512, 0, 2048, None),
            (3000, 512, 512, 2048, None),
            (3000, 512, 0, 2047, None),
            (3000, 0, 0, 2048, None),
            (3000, 512, 0, 0, None),
            (usize::MAX, 512, 0, 4096, None),
        ] {
            assert_eq!(agent_boundary(len, chunk, restored, end), expected);
        }
    }

    #[test]
    fn select_takes_the_longest_whole_prefix() {
        let prompt = tokens(2100);
        let mut other = prompt[..1024].to_vec();
        other[1000] ^= 1;
        let entries = [
            summary(&prompt[..512], true),
            summary(&prompt[..1536], false),
            summary(&prompt[..1024], true),
            summary(&prompt[..1000], true), // not a chunk boundary
            summary(&other, true),          // diverges
            summary(&tokens(4096), true),   // longer than the prompt
        ];
        assert_eq!(
            select(&entries, &prompt, 512, false).unwrap().tokens.len(),
            1536
        );
        assert_eq!(
            select(&entries, &prompt, 512, true).unwrap().tokens.len(),
            1024
        );
        assert_eq!(
            select(&entries, &prompt[..1024], 512, true)
                .unwrap()
                .tokens
                .len(),
            1024
        );
        assert!(select(&entries, &prompt[..511], 512, false).is_none());
        assert!(select(&entries[4..], &prompt, 512, false).is_none());
        assert!(select(&entries, &prompt, 0, false).is_none());
        assert!(select(&[], &prompt, 512, false).is_none());
    }

    #[test]
    fn shared_boundary_is_a_chunk_both_prompts_start_with() {
        let prompt = tokens(3000);
        let mut sibling = prompt.clone();
        sibling[1300] ^= 1; // shares 1300 tokens: boundary 1024
        let mut early = prompt.clone();
        early[100] ^= 1; // shares less than a chunk
        let entries = [summary(&sibling, false), summary(&early, false)];
        assert_eq!(shared_boundary(&entries, &prompt, 512, 0), Some(1024));
        assert_eq!(shared_boundary(&entries, &prompt, 512, 512), Some(1024));
        assert_eq!(shared_boundary(&entries, &prompt, 512, 1024), None);
        assert_eq!(shared_boundary(&entries[1..], &prompt, 512, 0), None);
        // the prompt's own last boundary is saved by the prompt cache itself
        assert_eq!(shared_boundary(&entries, &prompt[..1100], 512, 0), None);
        assert_eq!(shared_boundary(&entries, &prompt, 0, 0), None);
        // a whole prefix is a shared boundary too when it ends before the last one
        let entries = [summary(&prompt[..1536], false)];
        assert_eq!(shared_boundary(&entries, &prompt, 512, 0), Some(1536));
    }

    #[test]
    fn evict_removes_the_oldest_first() {
        let dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        for (index, count) in [512u32, 1024, 1536].into_iter().enumerate() {
            let (path, _) = write(dir.path(), "fp", &tokens(count), false, &tensors()).unwrap();
            let at = std::time::SystemTime::UNIX_EPOCH
                + std::time::Duration::from_secs(1_000_000 + index as u64);
            File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(at)
                .unwrap();
            paths.push(path);
        }
        let sizes = paths
            .iter()
            .map(|p| fs::metadata(p).unwrap().len())
            .collect::<Vec<_>>();
        let total: u64 = sizes.iter().sum();
        assert_eq!(evict(dir.path(), total, None), 0);
        assert_eq!(evict(dir.path(), total - 1, None), sizes[0]);
        assert!(!paths[0].exists() && paths[1].exists() && paths[2].exists());
        // a used entry becomes the newest; the protected one stays whatever its age
        touch(&paths[1]);
        assert_eq!(evict(dir.path(), sizes[1], None), sizes[2]);
        assert!(paths[1].exists() && !paths[2].exists());
        assert_eq!(evict(dir.path(), 0, Some(&paths[1])), 0);
        assert_eq!(evict(dir.path(), 0, None), sizes[1]);
        // a stale temporary file goes, a fresh one (a writer at work) stays
        let fresh = dir.path().join(".writing-fresh");
        let old = dir.path().join(".writing-old");
        fs::write(&fresh, [0; 10]).unwrap();
        fs::write(&old, [0; 10]).unwrap();
        File::options()
            .write(true)
            .open(&old)
            .unwrap()
            .set_modified(std::time::SystemTime::UNIX_EPOCH)
            .unwrap();
        assert_eq!(evict(dir.path(), u64::MAX, None), 10);
        assert!(fresh.exists() && !old.exists());
        assert_eq!(evict(&dir.path().join("missing"), 0, None), 0);
    }

    #[test]
    fn one_eviction_removes_as_many_old_entries_as_the_budget_needs() {
        let dir = tempfile::tempdir().unwrap();
        let mut sizes = Vec::new();
        for (index, count) in [512u32, 1024, 1536].into_iter().enumerate() {
            let (path, _) = write(dir.path(), "fp", &tokens(count), false, &tensors()).unwrap();
            File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(
                    std::time::SystemTime::UNIX_EPOCH
                        + std::time::Duration::from_secs(1_000_000 + index as u64),
                )
                .unwrap();
            sizes.push(fs::metadata(&path).unwrap().len());
        }
        // only the newest fits: the two oldest go in the same call
        assert_eq!(evict(dir.path(), sizes[2], None), sizes[0] + sizes[1]);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn fingerprint_separates_its_parts() {
        let a = fingerprint(&[("a", b"bc"), ("d", b"")]);
        assert_eq!(a.len(), 64);
        assert_eq!(a, fingerprint(&[("a", b"bc"), ("d", b"")]));
        assert_ne!(a, fingerprint(&[("ab", b"c"), ("d", b"")]));
        assert_ne!(a, fingerprint(&[("a", b"bc")]));
        assert_ne!(a, fingerprint(&[("a", b"bcd"), ("", b"")]));
        let dir = Path::new("/x");
        assert_ne!(entry_path(dir, "f", &[1, 2]), entry_path(dir, "f", &[1, 3]));
        assert_ne!(entry_path(dir, "f", &[1, 2]), entry_path(dir, "g", &[1, 2]));
    }

    #[test]
    fn the_store_is_on_unless_zero() {
        assert!(enabled_setting(None));
        assert!(enabled_setting(Some("1")));
        assert!(enabled_setting(Some("")));
        assert!(!enabled_setting(Some("0")));
    }

    #[test]
    fn budget_setting_is_strict() {
        assert_eq!(budget_setting("64"), Some(64 << 20));
        assert_eq!(budget_setting("65536"), Some(65536 << 20));
        assert_eq!(
            DEFAULT_BUDGET,
            4 << 30,
            "the default folder budget is 4 GiB"
        );
        for bad in ["", "63", "65537", "+64", "64 ", "1e3", "-1"] {
            assert_eq!(budget_setting(bad), None, "{bad}");
        }
    }
}
