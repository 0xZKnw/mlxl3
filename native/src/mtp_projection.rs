//! Native, draft-only Q4 projection. Target logits always use the original head.
//!
//! ENGINE-2026-12-04-QWEN4-MTP-BOOSTS (Q4M-HEAD): the same compact projection is built for the
//! Qwen4-MoE MTP head from its trunk's EXL3 `lm_head` (any K from 1 to 8, MCG or mul1 codebook).
//! The Qwen3.6 family keeps its exact source shape, cache key and cache directory.
use crate::checkpoint::{Checkpoint, read_header};
use anyhow::{Context, Result, ensure};
use fs2::FileExt;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::FileExt as _,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

const HIDDEN: usize = 2048;
const VOCAB: usize = 248_320;
const CHUNK: usize = 4096;
const VOCABULARY: &str = include_str!("../data/qwen36_mtp_vocab.txt");

const BALANCED_PAIRS: &str = include_str!("../data/qwen4_mtp_balanced.txt");

/// Profiles change only the draft projection. The SHA-256 values cover the actual
/// sorted IDs (including the legacy padding), little-endian u32, so reading a tune
/// key never needs to materialize the vocabulary. See scripts/qwen4_mtp_vocab.py.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Vocabulary {
    Legacy,
    Balanced,
}

impl Vocabulary {
    fn select(family: Family, value: Option<&std::ffi::OsStr>) -> Result<Self> {
        match (family, value) {
            (Family::Qwen36, _) | (_, None) => Ok(Self::Legacy),
            (Family::Qwen4, Some(value)) => match value.to_str() {
                Some("legacy") => Ok(Self::Legacy),
                Some("balanced") => Ok(Self::Balanced),
                _ => anyhow::bail!("MLXL3_QWEN4_MTP_VOCAB must be legacy or balanced"),
            },
        }
    }

    fn digest(self) -> &'static str {
        match self {
            Self::Legacy => "a3f4f224f806e16e1a14b3b732114868ee2757bcd67a3300ca0016315a03a7ac",
            Self::Balanced => "478140ef33568b8443112c52333e7086234e112a0f2c59ffeb88d412d53970f5",
        }
    }

    fn ids(self) -> Result<Vec<u32>> {
        let mut ids = vocabulary()?;
        if self == Self::Balanced {
            apply_pairs(&mut ids, BALANCED_PAIRS)?;
        }
        Ok(ids)
    }
}

#[cfg(feature = "mlx")]
fn configured_vocabulary(family: Family) -> Result<Vocabulary> {
    Vocabulary::select(family, std::env::var_os("MLXL3_QWEN4_MTP_VOCAB").as_deref())
}

#[cfg(feature = "mlx")]
pub(crate) fn qwen4_vocabulary_key() -> Result<&'static str> {
    Ok(configured_vocabulary(Family::Qwen4)?.digest())
}

/// Never swap raw byte tokens, added/control tokens, or the model's padding rows.
/// Strictly increasing columns prohibit duplicate removals and insertions.
fn valid_pair(old: u32, new: u32, previous: Option<(u32, u32)>) -> bool {
    (256..248_044).contains(&old)
        && (256..248_044).contains(&new)
        && old != new
        && previous.is_none_or(|(a, b)| a < old && b < new)
}

/// Check every replacement against the same immutable legacy set before applying it.
fn apply_pairs(ids: &mut [u32], pairs: &str) -> Result<()> {
    let mut previous = None;
    let mut replacements = Vec::new();
    for line in pairs.lines() {
        let (old, new) = line
            .split_once(' ')
            .context("invalid MTP vocabulary pair")?;
        let (old, new) = (old.parse::<u32>()?, new.parse::<u32>()?);
        ensure!(
            valid_pair(old, new, previous) && ids.binary_search(&new).is_err(),
            "invalid Qwen4 MTP vocabulary replacement"
        );
        let index = ids
            .binary_search(&old)
            .ok()
            .context("missing legacy MTP vocabulary row")?;
        replacements.push((index, new));
        previous = Some((old, new));
    }
    ensure!(!replacements.is_empty(), "empty MTP vocabulary delta");
    for (index, new) in replacements {
        ids[index] = new;
    }
    ids.sort_unstable();
    Ok(())
}

/// The model family a compact projection is built for: its accepted `lm_head` trellis, its
/// cache key and its cache directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Qwen36,
    Qwen4,
}

impl Family {
    fn key_tag(self) -> &'static [u8] {
        match self {
            Self::Qwen36 => b"mlxl3-qwen36-mtp-q4-f16-v1",
            Self::Qwen4 => b"mlxl3-qwen4-mtp-q4-f16-v1",
        }
    }

    fn directory(self) -> &'static str {
        match self {
            Self::Qwen36 => "qwen36-mtp-q4-v1",
            Self::Qwen4 => "qwen4-mtp-q4-v1",
        }
    }

    /// Whether this family's projection is built from a trellis of `k` bits per weight with
    /// the MCG (`true`) or mul1 (`false`) codebook. Qwen3.6 keeps its only measured head.
    fn accepts(self, k: usize, mcg: bool) -> bool {
        match self {
            Self::Qwen36 => k == 6 && mcg,
            Self::Qwen4 => (1..=8).contains(&k),
        }
    }
}

/// `(K, MCG)` of an EXL3 `lm_head` whose trellis is `[HIDDEN / 16, VOCAB / 16, 16 K]` (I16)
/// and which carries exactly one codebook marker, or `None`.
fn trellis_layout(mcg: bool, mul1: bool, shape: &[usize]) -> Option<(usize, bool)> {
    let &[rows, cols, words] = shape else {
        return None;
    };
    if mcg == mul1 || rows != HIDDEN / 16 || cols != VOCAB / 16 || !words.is_multiple_of(16) {
        return None;
    }
    let k = words / 16;
    (1..=8).contains(&k).then_some((k, mcg))
}

fn check_cancelled(cancelled: &AtomicBool) -> Result<()> {
    ensure!(!cancelled.load(Ordering::Relaxed), "generation cancelled");
    Ok(())
}

fn chunk_end(start: usize, total: usize, chunk: usize) -> Option<usize> {
    if start >= total
        || !start.is_multiple_of(128)
        || !total.is_multiple_of(128)
        || chunk == 0
        || !chunk.is_multiple_of(128)
    {
        return None;
    }
    Some(start + (total - start).min(chunk))
}

fn projection_offsets(rows: usize, hidden: usize) -> Option<[u64; 4]> {
    if rows == 0 || hidden == 0 || !hidden.is_multiple_of(64) {
        return None;
    }
    let values = u64::try_from(rows)
        .ok()?
        .checked_mul(u64::try_from(hidden).ok()?)?;
    let weight = values / 2;
    let scales = weight.checked_add(values / 32)?;
    Some([0, weight, scales, scales.checked_add(values / 32)?])
}

fn vocabulary() -> Result<Vec<u32>> {
    let mut ids = VOCABULARY
        .lines()
        .map(str::parse::<u32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        ids.len() == 79_591
            && ids.iter().all(|&id| id < VOCAB as u32)
            && ids.windows(2).all(|pair| pair[0] < pair[1]),
        "invalid bundled MTP vocabulary"
    );
    let mut next = 0;
    while !ids.len().is_multiple_of(64) {
        match ids.binary_search(&next) {
            Ok(_) => (),
            Err(index) => ids.insert(index, next),
        }
        next += 1;
    }
    Ok(ids)
}

fn rotate128(values: &mut [f32]) {
    for block in values.as_chunks_mut::<128>().0 {
        for width in [1, 2, 4, 8, 16, 32, 64] {
            for pair in block.chunks_exact_mut(width * 2) {
                for i in 0..width {
                    let (a, b) = (pair[i], pair[i + width]);
                    pair[i] = a + b;
                    pair[i + width] = a - b;
                }
            }
        }
        for value in block {
            *value /= 128_f32.sqrt();
        }
    }
}

fn digest_reader(mut reader: impl Read, cancelled: &AtomicBool) -> Result<String> {
    let mut hash = Sha256::new();
    let mut bytes = [0; 64 * 1024];
    loop {
        check_cancelled(cancelled)?;
        let n = reader.read(&mut bytes)?;
        if n == 0 {
            break;
        }
        hash.update(&bytes[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn source_key(
    source: &Checkpoint,
    family: Family,
    profile: Vocabulary,
    cancelled: &AtomicBool,
) -> Result<String> {
    let mut hash = Sha256::new();
    hash.update(family.key_tag());
    hash.update(VOCABULARY.as_bytes());
    // Preserve both legacy cache keys byte-for-byte, including Qwen3.6.
    if profile == Vocabulary::Balanced {
        hash.update(profile.digest().as_bytes());
    }
    let mut bytes = [0; 64 * 1024];
    for (name, tensor) in &source.tensors {
        hash.update(name.as_bytes());
        hash.update(serde_json::to_vec(tensor)?);
        let (file, start) = tensor.source()?;
        let length = tensor.data_offsets[1] - tensor.data_offsets[0];
        let mut offset = 0;
        while offset < length {
            check_cancelled(cancelled)?;
            let n = bytes.len().min((length - offset) as usize);
            file.read_exact_at(&mut bytes[..n], start + offset)?;
            hash.update(&bytes[..n]);
            offset += n as u64;
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn valid_cache(path: &Path, metadata: &[u8], cancelled: &AtomicBool) -> Result<()> {
    ensure!(
        fs::read(path.join("draft_head_q4.json"))? == metadata,
        "stale MTP projection metadata"
    );
    let file = path.join("draft_head_q4.safetensors");
    let expected = fs::read_to_string(path.join("projection.sha256"))?;
    ensure!(
        expected.len() == 64 && digest_reader(File::open(&file)?, cancelled)? == expected,
        "damaged MTP projection cache"
    );
    ensure!(
        read_header(&file)?.len() == 3,
        "invalid MTP projection tensors"
    );
    Ok(())
}

fn cached_projection(
    root: &Path,
    key: &str,
    metadata: &[u8],
    cancelled: &AtomicBool,
    build: impl FnOnce(&Path) -> Result<()>,
) -> Result<PathBuf> {
    fs::create_dir_all(root)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join(format!("{key}.lock")))?;
    let started = Instant::now();
    loop {
        check_cancelled(cancelled)?;
        match lock.try_lock_exclusive() {
            Ok(()) => break,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                ensure!(
                    started.elapsed() < Duration::from_secs(60),
                    "MTP projection cache is busy"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(e.into()),
        }
    }
    let destination = root.join(key);
    if valid_cache(&destination, metadata, cancelled).is_ok() {
        return Ok(destination);
    }
    check_cancelled(cancelled)?;
    let stage = tempfile::tempdir_in(root)?;
    let projection = stage.path().join("draft_head_q4.safetensors");
    build(&projection)?;
    check_cancelled(cancelled)?;
    fs::write(
        stage.path().join("projection.sha256"),
        digest_reader(File::open(&projection)?, cancelled)?,
    )?;
    fs::write(stage.path().join("draft_head_q4.json"), metadata)?;
    valid_cache(stage.path(), metadata, cancelled)?;
    check_cancelled(cancelled)?;
    // Keep an invalid old entry until its complete replacement is ready.
    let retired = tempfile::tempdir_in(root)?;
    if destination.symlink_metadata().is_ok() {
        fs::rename(&destination, retired.path().join("invalid"))?;
    }
    fs::rename(stage.path(), &destination)?;
    Ok(destination)
}

/// The `lm_head` trellis layout `(K, MCG)` of `checkpoint` when `family` builds its compact
/// projection from it.
fn source_layout(checkpoint: &Checkpoint, family: Family) -> Option<(usize, bool)> {
    head_layout(checkpoint).filter(|&(k, mcg)| family.accepts(k, mcg))
}

/// `(K, MCG)` of a complete bias-free EXL3 `lm_head` (trellis, `suh`, `svh`, one marker).
fn head_layout(checkpoint: &Checkpoint) -> Option<(usize, bool)> {
    let tensors = &checkpoint.tensors;
    let trellis = tensors.get("lm_head.trellis")?;
    let (k, mcg) = trellis_layout(
        tensors.contains_key("lm_head.mcg"),
        tensors.contains_key("lm_head.mul1"),
        &trellis.shape,
    )?;
    let complete = trellis.dtype == "I16"
        && !tensors.contains_key("lm_head.bias")
        && [("suh", vec![HIDDEN]), ("svh", vec![VOCAB])]
            .iter()
            .all(|(part, shape)| {
                tensors
                    .get(&format!("lm_head.{part}"))
                    .is_some_and(|t| t.dtype == "F16" && t.shape == *shape)
            });
    complete.then_some((k, mcg))
}

/// The Qwen3.6 source: an MCG K6 `lm_head`, as before Q4M-HEAD.
#[cfg(feature = "mlx")]
pub(crate) fn source(checkpoint: &Checkpoint) -> Option<Checkpoint> {
    source_for(checkpoint, Family::Qwen36)
}

/// The `lm_head.*` tensors of `checkpoint` when `family` builds its compact projection from
/// them.
#[cfg(feature = "mlx")]
pub(crate) fn source_for(checkpoint: &Checkpoint, family: Family) -> Option<Checkpoint> {
    source_layout(checkpoint, family)?;
    Some(Checkpoint {
        path: checkpoint.path.clone(),
        model_type: checkpoint.model_type.clone(),
        bits: checkpoint.bits,
        size_bytes: 0,
        modules: Vec::new(),
        tensors: checkpoint
            .tensors
            .iter()
            .filter(|(name, _)| name.starts_with("lm_head."))
            .map(|(name, tensor)| (name.clone(), tensor.clone()))
            .collect(),
    })
}

#[cfg(feature = "mlx")]
fn write_projection(
    source: &Checkpoint,
    ids: &[u32],
    path: &Path,
    cancelled: &AtomicBool,
) -> Result<()> {
    use crate::{
        array::Array,
        codec::{self, Codebook},
    };
    use half::f16;
    let offsets = projection_offsets(ids.len(), HIDDEN).context("invalid projection size")?;
    let (k, mcg) = head_layout(source).context("unsupported EXL3 head")?;
    let (words, codebook) = (16 * k, if mcg { Codebook::Mcg } else { Codebook::Mul1 });
    let mut header = serde_json::Map::new();
    for (i, (part, dtype, width)) in [
        ("weight", "U32", HIDDEN / 8),
        ("scales", "F16", HIDDEN / 64),
        ("biases", "F16", HIDDEN / 64),
    ]
    .into_iter()
    .enumerate()
    {
        header.insert(
            format!("lm_head.{part}"),
            serde_json::json!({
            "dtype":dtype, "shape":[ids.len(),width], "data_offsets":[offsets[i],offsets[i+1]]}),
        );
    }
    let mut header = serde_json::to_vec(&header)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = File::create(path)?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    let payload = 8 + header.len() as u64;
    file.set_len(payload + offsets[3])?;
    let scales = |name: &str| -> Result<Vec<f32>> {
        let bytes = source.tensors[name].read_bytes()?;
        let values = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16::from_bits(u16::from_le_bytes(*b)).to_f32())
            .collect::<Vec<_>>();
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "non-finite EXL3 head scales"
        );
        Ok(values)
    };
    let (su, sv) = (scales("lm_head.suh")?, scales("lm_head.svh")?);
    let (trellis, base) = source.tensors["lm_head.trellis"].source()?;
    let mut written = 0;
    for start in (0..VOCAB).step_by(CHUNK) {
        check_cancelled(cancelled)?;
        let end = chunk_end(start, VOCAB, CHUNK).context("invalid reconstruction chunk")?;
        let selected_end = ids.partition_point(|&id| id < end as u32);
        let selected = &ids[written..selected_end];
        if selected.is_empty() {
            continue;
        }
        let cols = end - start;
        let tile_bytes = cols / 16 * words * 2;
        let mut bytes = vec![0; HIDDEN / 16 * tile_bytes];
        for (row, target) in bytes.chunks_exact_mut(tile_bytes).enumerate() {
            let offset = (row * (VOCAB / 16) * words + start / 16 * words) * 2;
            trellis.read_exact_at(target, base + offset as u64)?;
        }
        let packed = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect::<Vec<_>>();
        let mut inner = codec::reconstruct_inner(&packed, k, codebook, HIDDEN, cols)?
            .into_iter()
            .map(f16::to_f32)
            .collect::<Vec<_>>();
        rotate128(&mut inner);
        let mut weights = Vec::with_capacity(selected.len() * HIDDEN);
        for &id in selected {
            let col = id as usize - start;
            let mut row = (0..HIDDEN)
                .map(|input| inner[input * cols + col])
                .collect::<Vec<_>>();
            rotate128(&mut row);
            for (value, &scale) in row.iter().zip(&su) {
                let value = f16::from_f32(value * scale * sv[id as usize]);
                ensure!(value.is_finite(), "non-finite reconstructed MTP weight");
                weights.push(value.to_bits());
            }
        }
        let x = Array::from_f16_bits(&weights, &[selected.len() as i32, HIDDEN as i32])?;
        let (w, s, b) = x.quantize4()?;
        for (i, (array, row_bytes)) in [(&w, HIDDEN / 2), (&s, HIDDEN / 32), (&b, HIDDEN / 32)]
            .into_iter()
            .enumerate()
        {
            let bytes = array.to_bytes()?;
            ensure!(
                bytes.len() == selected.len() * row_bytes,
                "incomplete quantized projection"
            );
            file.write_all_at(&bytes, payload + offsets[i] + (written * row_bytes) as u64)?;
        }
        written = selected_end;
    }
    ensure!(written == ids.len(), "incomplete compact projection");
    file.sync_all()?;
    Ok(())
}

#[cfg(feature = "mlx")]
pub(crate) fn prepare(source: &Checkpoint, cancelled: &AtomicBool) -> Result<PathBuf> {
    prepare_for(source, Family::Qwen36, cancelled)
}

/// The cached compact projection of `source` (from [`source_for`] with the same `family`),
/// built on first use.
#[cfg(feature = "mlx")]
pub(crate) fn prepare_for(
    source: &Checkpoint,
    family: Family,
    cancelled: &AtomicBool,
) -> Result<PathBuf> {
    ensure!(
        source_layout(source, family).is_some(),
        "the EXL3 head is not a compact projection source of this family"
    );
    let profile = configured_vocabulary(family)?;
    let ids = profile.ids()?;
    let metadata = serde_json::to_vec(&serde_json::json!({"input":HIDDEN,"output":ids.len(),
        "bits":4,"group_size":64,"mode":"affine","token_ids":ids}))?;
    let key = source_key(source, family, profile, cancelled)?;
    cached_projection(
        &crate::hub::managed_drafts_path()?.join(family.directory()),
        &key,
        &metadata,
        cancelled,
        |file| {
            eprintln!("Preparing compact MTP projection (first use)...");
            write_projection(source, &ids, file, cancelled)
        },
    )
}

/// Whether prepared projection metadata describes the compact Q4 rows of a `hidden ->
/// vocab` head: affine 4-bit groups of 64 over `hidden`, one row per listed token ID, IDs
/// strictly increasing inside the vocabulary and fewer than it.
fn valid_compact_metadata(metadata: &CompactMetadata, hidden: usize, vocab: usize) -> bool {
    metadata.input == hidden
        && hidden.is_multiple_of(64)
        && metadata.bits == 4
        && metadata.group_size == 64
        && metadata.mode == "affine"
        && metadata.output > 0
        && metadata.output < vocab
        && metadata.token_ids.len() == metadata.output
        && metadata
            .token_ids
            .iter()
            .all(|&id| usize::try_from(id).is_ok_and(|id| id < vocab))
        && metadata.token_ids.windows(2).all(|pair| pair[0] < pair[1])
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactMetadata {
    input: usize,
    output: usize,
    bits: u32,
    group_size: u32,
    mode: String,
    token_ids: Vec<u32>,
}

/// A prepared compact projection ([`prepare_for`]): its Q4 rows and, for row `r`, the
/// vocabulary ID `ids[r]` (`[rows]` UInt32 on the device).
#[cfg(feature = "mlx")]
pub(crate) struct Compact {
    pub head: crate::affine::AffineLinear,
    pub ids: crate::array::Array,
}

/// Loads a prepared compact projection of a `hidden -> vocab` head, checking its metadata
/// and the shapes and dtypes of its three tensors.
#[cfg(feature = "mlx")]
pub(crate) fn load(path: &Path, hidden: usize, vocab: usize) -> Result<Compact> {
    let metadata: CompactMetadata =
        serde_json::from_reader(File::open(path.join("draft_head_q4.json"))?)?;
    ensure!(
        valid_compact_metadata(&metadata, hidden, vocab),
        "compact MTP projection does not match the target head"
    );
    let file = path.join("draft_head_q4.safetensors");
    let tensors = read_header(&file)?;
    let rows = metadata.output;
    ensure!(
        tensors.len() == 3
            && [
                ("lm_head.weight", "U32", vec![rows, hidden / 8]),
                ("lm_head.scales", "F16", vec![rows, hidden / 64]),
                ("lm_head.biases", "F16", vec![rows, hidden / 64]),
            ]
            .iter()
            .all(|(name, dtype, shape)| {
                tensors
                    .get(*name)
                    .is_some_and(|tensor| tensor.dtype == *dtype && tensor.shape == *shape)
            }),
        "invalid compact MTP projection tensors"
    );
    let checkpoint = Checkpoint {
        path: path.to_owned(),
        model_type: "draft_head_q4".into(),
        bits: Some(4.),
        size_bytes: file.metadata()?.len(),
        modules: Vec::new(),
        tensors,
    };
    let output = i32::try_from(rows)?;
    Ok(Compact {
        head: crate::affine::AffineLinear::load(
            &checkpoint,
            "lm_head",
            i32::try_from(hidden)?,
            output,
            None,
        )?,
        ids: crate::array::Array::from_u32(&metadata.token_ids, &[output])?,
    })
}

#[cfg(kani)]
#[kani::proof]
fn qwen4_balanced_pairs_preserve_reserved_rows() {
    let (old, new, a, b): (u32, u32, u32, u32) =
        (kani::any(), kani::any(), kani::any(), kani::any());
    let first: bool = kani::any();
    let allowed = valid_pair(old, new, (!first).then_some((a, b)));
    let reserved = old < 256 || new < 256 || old >= 248_044 || new >= 248_044;
    assert_eq!(
        allowed,
        !reserved && old != new && (first || old > a && new > b)
    );
    kani::cover!(allowed && first);
    kani::cover!(allowed && !first);
    kani::cover!(!allowed && reserved);
    kani::cover!(!allowed && !reserved && !first && old == a);
}

#[cfg(kani)]
#[kani::proof]
fn compact_projection_chunks_and_offsets_are_bounded() {
    let (start, total, chunk): (usize, usize, usize) = (kani::any(), kani::any(), kani::any());
    if let Some(end) = chunk_end(start, total, chunk) {
        assert!(start < end && end <= total && end - start <= chunk);
        assert!(end % 128 == 0 && (end - start) % 128 == 0);
    }
    let (rows, hidden): (usize, usize) = (kani::any(), kani::any());
    if let Some([zero, weight, scales, end]) = projection_offsets(rows, hidden) {
        assert!(zero == 0 && rows > 0 && hidden > 0 && hidden % 64 == 0);
        assert!(weight > 0 && weight < scales && scales < end);
        assert!(end - scales == scales - weight);
    }
    kani::cover!(chunk_end(0, VOCAB, CHUNK) == Some(CHUNK));
    kani::cover!(chunk_end(VOCAB - 128, VOCAB, CHUNK) == Some(VOCAB));
    kani::cover!(chunk_end(start, total, chunk).is_none());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_vocabulary_matches_measured_projection() -> Result<()> {
        assert_eq!(
            format!("{:x}", Sha256::digest(VOCABULARY.as_bytes())),
            "88d5b483a849ae9245b78b69f41f11cdfc8b5c024f0786c1c8196263857cc93e"
        );
        let ids = vocabulary()?;
        assert_eq!(ids.len(), 79_616);
        assert!(ids.windows(2).all(|p| p[0] < p[1]) && ids[ids.len() - 1] < VOCAB as u32);
        assert_eq!(
            projection_offsets(ids.len(), HIDDEN),
            Some([0, 81_526_784, 86_622_208, 91_717_632])
        );
        assert_eq!(chunk_end(VOCAB - 128, VOCAB, CHUNK), Some(VOCAB));
        for invalid in [
            (0, 0, 128),
            (1, 256, 128),
            (0, 255, 128),
            (0, 256, 0),
            (0, 256, 127),
        ] {
            assert!(chunk_end(invalid.0, invalid.1, invalid.2).is_none());
        }
        assert!(projection_offsets(usize::MAX, HIDDEN).is_none());
        Ok(())
    }

    #[test]
    fn qwen4_vocabulary_selection_is_strict_and_does_not_change_qwen36() -> Result<()> {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
        let select = |value| Vocabulary::select(Family::Qwen4, value);
        assert_eq!(select(None)?, Vocabulary::Legacy);
        assert_eq!(select(Some(OsStr::new("legacy")))?, Vocabulary::Legacy);
        assert_eq!(select(Some(OsStr::new("balanced")))?, Vocabulary::Balanced);
        let invalid = OsStr::from_bytes(&[0xff]);
        for value in [
            OsStr::new(""),
            OsStr::new("Balanced"),
            OsStr::new("legacy "),
            invalid,
        ] {
            assert!(select(Some(value)).is_err());
        }
        for value in [None, Some(invalid), Some(OsStr::new("balanced"))] {
            assert_eq!(
                Vocabulary::select(Family::Qwen36, value)?,
                Vocabulary::Legacy
            );
        }
        Ok(())
    }

    #[test]
    fn qwen4_profiles_match_tune_digests_and_keep_all_controls() -> Result<()> {
        use std::collections::BTreeSet;
        let mut sets = Vec::new();
        for profile in [Vocabulary::Legacy, Vocabulary::Balanced] {
            let ids = profile.ids()?;
            assert_eq!(ids.len(), 79_616);
            assert!(ids.windows(2).all(|p| p[0] < p[1]));
            assert_eq!(&ids[..256], &(0..256).collect::<Vec<_>>());
            assert_eq!(
                &ids[ids.len() - 33..],
                &(248_044..=248_076).collect::<Vec<_>>()
            );
            let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            assert_eq!(format!("{:x}", Sha256::digest(bytes)), profile.digest());
            sets.push(ids.into_iter().collect::<BTreeSet<_>>());
        }
        assert_eq!(sets[0].difference(&sets[1]).count(), 905);
        assert_eq!(sets[1].difference(&sets[0]).count(), 905);
        Ok(())
    }

    #[test]
    fn qwen4_malformed_deltas_never_partially_replace_legacy() {
        for delta in [
            "",
            "257",
            "-1 301",
            "255 301",
            "257 0",
            "257 248044",
            "248044 301",
            "257 248320",
            "257 258",
            "259 301",
            "257 300\n258 300",
            "257 300\n257 301",
            "257 300\n258 257",
            "257 300\n258 299",
            "258 300\n257 301",
        ] {
            let mut ids = [255, 257, 258, 248_044];
            let before = ids;
            assert!(apply_pairs(&mut ids, delta).is_err(), "{delta}");
            assert_eq!(ids, before);
        }
        let mut ids = [255, 257, 258, 248_044];
        apply_pairs(&mut ids, "257 256\n258 247999").unwrap();
        assert_eq!(ids, [255, 256, 247_999, 248_044]);
    }

    #[test]
    fn trellis_layout_accepts_one_marker_and_whole_k() {
        let shape = |words| [HIDDEN / 16, VOCAB / 16, words];
        // the measured 3.6 head (K6 MCG) and the 2.65 bpw Qwen4 head (K4 mul1)
        assert_eq!(trellis_layout(true, false, &shape(96)), Some((6, true)));
        assert_eq!(trellis_layout(false, true, &shape(64)), Some((4, false)));
        for k in 1..=8 {
            assert_eq!(
                trellis_layout(false, true, &shape(16 * k)),
                Some((k, false))
            );
            assert_eq!(trellis_layout(true, false, &shape(16 * k)), Some((k, true)));
        }
        for words in [0, 8, 72, 144, 160] {
            assert_eq!(trellis_layout(true, false, &shape(words)), None, "{words}");
        }
        // no marker, both markers, another geometry
        assert_eq!(trellis_layout(false, false, &shape(64)), None);
        assert_eq!(trellis_layout(true, true, &shape(64)), None);
        assert_eq!(
            trellis_layout(false, true, &[HIDDEN / 16, VOCAB / 16 - 1, 64]),
            None
        );
        assert_eq!(
            trellis_layout(false, true, &[HIDDEN / 8, VOCAB / 16, 64]),
            None
        );
        assert_eq!(
            trellis_layout(false, true, &[HIDDEN / 16, VOCAB / 16]),
            None
        );
    }

    #[test]
    fn families_keep_their_sources_keys_and_directories() {
        for k in 1..=8 {
            for mcg in [false, true] {
                assert_eq!(Family::Qwen36.accepts(k, mcg), k == 6 && mcg, "{k} {mcg}");
                assert!(Family::Qwen4.accepts(k, mcg));
            }
        }
        assert!(!Family::Qwen4.accepts(0, false) && !Family::Qwen4.accepts(9, true));
        // the Qwen3.6 cache entries written before Q4M-HEAD stay valid
        assert_eq!(Family::Qwen36.key_tag(), b"mlxl3-qwen36-mtp-q4-f16-v1");
        assert_eq!(Family::Qwen36.directory(), "qwen36-mtp-q4-v1");
        assert_ne!(Family::Qwen4.key_tag(), Family::Qwen36.key_tag());
        assert_ne!(Family::Qwen4.directory(), Family::Qwen36.directory());
    }

    fn head(tensors: &[(&str, &str, Vec<usize>)]) -> Checkpoint {
        Checkpoint {
            path: PathBuf::new(),
            model_type: "test".into(),
            bits: None,
            size_bytes: 0,
            modules: Vec::new(),
            tensors: tensors
                .iter()
                .map(|(name, dtype, shape)| {
                    (
                        (*name).to_owned(),
                        serde_json::from_value(serde_json::json!({
                            "dtype": dtype, "shape": shape, "data_offsets": [0, 0]
                        }))
                        .unwrap(),
                    )
                })
                .collect(),
        }
    }

    #[test]
    fn source_layout_needs_a_complete_head_of_the_family() {
        let qwen4 = vec![
            ("lm_head.trellis", "I16", vec![HIDDEN / 16, VOCAB / 16, 64]),
            ("lm_head.suh", "F16", vec![HIDDEN]),
            ("lm_head.svh", "F16", vec![VOCAB]),
            ("lm_head.mul1", "I32", vec![]),
        ];
        assert_eq!(
            source_layout(&head(&qwen4), Family::Qwen4),
            Some((4, false))
        );
        assert_eq!(source_layout(&head(&qwen4), Family::Qwen36), None);
        let mut qwen36 = qwen4.clone();
        qwen36[0].2[2] = 96;
        qwen36[3] = ("lm_head.mcg", "I32", vec![]);
        assert_eq!(
            source_layout(&head(&qwen36), Family::Qwen36),
            Some((6, true))
        );
        assert_eq!(
            source_layout(&head(&qwen36), Family::Qwen4),
            Some((6, true))
        );
        for index in 0..3 {
            let mut missing = qwen4.clone();
            missing.remove(index);
            assert_eq!(
                source_layout(&head(&missing), Family::Qwen4),
                None,
                "{index}"
            );
        }
        let mut biased = qwen4.clone();
        biased.push(("lm_head.bias", "F16", vec![VOCAB]));
        assert_eq!(source_layout(&head(&biased), Family::Qwen4), None);
        let mut wide = qwen4.clone();
        wide[0].1 = "I32";
        assert_eq!(source_layout(&head(&wide), Family::Qwen4), None);
        let mut scaled = qwen4;
        scaled[2].1 = "BF16";
        assert_eq!(source_layout(&head(&scaled), Family::Qwen4), None);
    }

    #[test]
    fn compact_metadata_matches_only_its_head() {
        let ids = vocabulary().unwrap();
        let good = || CompactMetadata {
            input: HIDDEN,
            output: ids.len(),
            bits: 4,
            group_size: 64,
            mode: "affine".into(),
            token_ids: ids.clone(),
        };
        assert!(valid_compact_metadata(&good(), HIDDEN, VOCAB));
        type Change = fn(&mut CompactMetadata);
        let cases: [(&str, Change); 9] = [
            ("input", |m| m.input = 4096),
            ("bits", |m| m.bits = 8),
            ("group", |m| m.group_size = 32),
            ("mode", |m| m.mode = "mxfp4".into()),
            ("output", |m| m.output -= 1),
            ("empty", |m| {
                m.output = 0;
                m.token_ids.clear();
            }),
            ("order", |m| m.token_ids.swap(0, 1)),
            ("duplicate", |m| m.token_ids[1] = m.token_ids[0]),
            ("range", |m| *m.token_ids.last_mut().unwrap() = VOCAB as u32),
        ];
        for (name, change) in cases {
            let mut metadata = good();
            change(&mut metadata);
            assert!(!valid_compact_metadata(&metadata, HIDDEN, VOCAB), "{name}");
        }
        // a full-vocabulary table is not compact, and another hidden size is refused
        let full = CompactMetadata {
            output: VOCAB,
            token_ids: (0..VOCAB as u32).collect(),
            ..good()
        };
        assert!(!valid_compact_metadata(&full, HIDDEN, VOCAB));
        assert!(!valid_compact_metadata(&good(), 2112, VOCAB));
        assert!(
            serde_json::from_str::<CompactMetadata>(
                r#"{"input":2048,"output":1,"bits":4,"group_size":64,"mode":"affine","token_ids":[1],"extra":0}"#
            )
            .is_err()
        );
    }

    #[test]
    fn rotation_matches_independent_sylvester_matrix() {
        let input = (0..256)
            .map(|i| ((i * 37 % 103) as f32 - 51.) / 13.)
            .collect::<Vec<_>>();
        let mut actual = input.clone();
        rotate128(&mut actual);
        for (block, values) in input
            .as_chunks::<128>()
            .0
            .iter()
            .zip(actual.as_chunks::<128>().0)
        {
            for (i, &value) in values.iter().enumerate() {
                let expected = block
                    .iter()
                    .enumerate()
                    .map(|(j, &x)| {
                        if (i & j).count_ones() % 2 == 0 {
                            f64::from(x)
                        } else {
                            -f64::from(x)
                        }
                    })
                    .sum::<f64>()
                    / 128_f64.sqrt();
                assert!((f64::from(value) - expected).abs() < 1e-5);
            }
        }
    }

    fn fixture(path: &Path) -> Result<()> {
        let header = br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[1,2]},"c":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}}"#;
        let mut file = File::create(path)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(header)?;
        file.write_all(&[1, 2, 3])?;
        Ok(())
    }

    #[test]
    fn cache_reuses_only_complete_verified_entries_and_recovers() -> Result<()> {
        let root = tempfile::tempdir()?;
        let cancelled = AtomicBool::new(false);
        let path = cached_projection(root.path(), "test", b"metadata", &cancelled, fixture)?;
        let reused = cached_projection(root.path(), "test", b"metadata", &cancelled, |_| {
            panic!("cache rebuilt")
        })?;
        assert_eq!(path, reused);
        fs::write(path.join("projection.sha256"), "invalid")?;
        assert!(
            cached_projection(
                root.path(),
                "test",
                b"metadata",
                &cancelled,
                |_| anyhow::bail!("interrupted")
            )
            .is_err()
        );
        cached_projection(root.path(), "test", b"metadata", &cancelled, fixture)?;
        let file = OpenOptions::new()
            .write(true)
            .open(path.join("draft_head_q4.safetensors"))?;
        file.write_all_at(&[9], file.metadata()?.len() - 1)?;
        assert!(valid_cache(&path, b"metadata", &cancelled).is_err());
        cached_projection(root.path(), "test", b"metadata", &cancelled, fixture)?;
        assert!(
            cached_projection(root.path(), "test", b"changed", &cancelled, |_| {
                cancelled.store(true, Ordering::Relaxed);
                Ok(())
            })
            .is_err()
        );
        cancelled.store(false, Ordering::Relaxed);
        valid_cache(&path, b"metadata", &cancelled)?;
        assert_eq!(
            fs::read_dir(root.path())?.count(),
            2,
            "temporary files leaked"
        );
        Ok(())
    }

    #[test]
    fn source_identity_changes_with_head_bytes_and_cancellation_is_observed() -> Result<()> {
        let root = tempfile::tempdir()?;
        let file = root.path().join("source.safetensors");
        fixture(&file)?;
        let source = Checkpoint {
            path: root.path().to_owned(),
            model_type: "test".into(),
            bits: None,
            size_bytes: 0,
            modules: Vec::new(),
            tensors: read_header(&file)?,
        };
        let cancelled = AtomicBool::new(false);
        let old = source_key(&source, Family::Qwen36, Vocabulary::Legacy, &cancelled)?;
        // the family is part of the key: a Qwen4 entry never answers for a Qwen3.6 head
        let legacy = source_key(&source, Family::Qwen4, Vocabulary::Legacy, &cancelled)?;
        let balanced = source_key(&source, Family::Qwen4, Vocabulary::Balanced, &cancelled)?;
        assert_ne!(legacy, old);
        assert_ne!(balanced, old);
        assert_ne!(balanced, legacy);
        let f = OpenOptions::new().write(true).open(&file)?;
        f.write_all_at(&[8], f.metadata()?.len() - 1)?;
        assert_ne!(
            source_key(&source, Family::Qwen36, Vocabulary::Legacy, &cancelled)?,
            old
        );
        cancelled.store(true, Ordering::Relaxed);
        assert!(source_key(&source, Family::Qwen36, Vocabulary::Legacy, &cancelled).is_err());
        assert!(
            cached_projection(
                root.path(),
                "cancelled",
                b"metadata",
                &cancelled,
                |_| panic!("built after cancellation")
            )
            .is_err()
        );
        assert!(!root.path().join("cancelled").exists());
        Ok(())
    }

    #[cfg(feature = "mlx")]
    #[test]
    #[ignore = "requires local Qwen/Q4 reference and physical Apple GPU; run alone"]
    fn native_projection_reproduces_measured_q4_rows() -> Result<()> {
        let checkpoint =
            crate::checkpoint::inspect(Path::new(&std::env::var("MLXL3_MTP_TEST_MODEL")?))?;
        let source = source(&checkpoint).context("unsupported fixture head")?;
        let root = tempfile::tempdir()?;
        let output = root.path().join("generated.safetensors");
        let started = Instant::now();
        write_projection(&source, &vocabulary()?, &output, &AtomicBool::new(false))?;
        eprintln!(
            "Native compact preparation: {:.3}s",
            started.elapsed().as_secs_f64()
        );
        let actual = read_header(&output)?;
        let reference = read_header(
            &Path::new(&std::env::var("MLXL3_MTP_TEST_COMPACT_HEAD")?)
                .join("draft_head_q4.safetensors"),
        )?;
        assert_eq!(actual.len(), 3);
        for (name, expected) in reference {
            assert_eq!(actual[&name].shape, expected.shape);
            assert_eq!(actual[&name].dtype, expected.dtype);
            assert_eq!(
                actual[&name].read_bytes()?,
                expected.read_bytes()?,
                "{name}"
            );
            eprintln!(
                "{name}: all {} bytes match measured projection",
                expected.data_offsets[1] - expected.data_offsets[0]
            );
        }
        Ok(())
    }
}
