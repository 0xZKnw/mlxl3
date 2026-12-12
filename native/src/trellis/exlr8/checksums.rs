//! EXLR8 uses classic XXH64 (seed zero, little endian).
#[cfg(feature = "mlx")]
use crate::{
    array::{Array, Dtype},
    checkpoint::{Checkpoint, TensorInfo},
};
#[cfg(feature = "mlx")]
use anyhow::Context;
#[cfg(any(feature = "mlx", test))]
use anyhow::{Result, ensure};

#[cfg(any(feature = "mlx", test))]
pub(super) fn xxh64(bytes: &[u8]) -> u64 {
    const P1: u64 = 11400714785074694791;
    const P2: u64 = 14029467366897019727;
    const P3: u64 = 1609587929392839161;
    const P4: u64 = 9650029242287828579;
    const P5: u64 = 2870177450012600261;
    fn round(a: u64, b: u64) -> u64 {
        a.wrapping_add(b.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1)
    }
    let (stripes, tail) = bytes.as_chunks::<32>();
    let mut hash = P5;
    if !stripes.is_empty() {
        let mut acc = [P1.wrapping_add(P2), P2, 0, 0u64.wrapping_sub(P1)];
        for stripe in stripes {
            for (a, word) in acc.iter_mut().zip(stripe.as_slice().as_chunks::<8>().0) {
                *a = round(*a, u64::from_le_bytes(*word));
            }
        }
        hash = acc[0]
            .rotate_left(1)
            .wrapping_add(acc[1].rotate_left(7))
            .wrapping_add(acc[2].rotate_left(12))
            .wrapping_add(acc[3].rotate_left(18));
        for a in acc {
            hash = (hash ^ round(0, a)).wrapping_mul(P1).wrapping_add(P4);
        }
    }
    hash = hash.wrapping_add(bytes.len() as u64);
    let (words, tail) = tail.as_chunks::<8>();
    for word in words {
        hash = (hash ^ round(0, u64::from_le_bytes(*word)))
            .rotate_left(27)
            .wrapping_mul(P1)
            .wrapping_add(P4);
    }
    let (words, tail) = tail.as_chunks::<4>();
    for word in words {
        hash ^= u64::from(u32::from_le_bytes(*word)).wrapping_mul(P1);
        hash = hash.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
    }
    for &byte in tail {
        hash = (hash ^ u64::from(byte).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(P2);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(P3);
    hash ^ (hash >> 32)
}

#[cfg(any(feature = "mlx", test))]
fn verify_blocks(
    stem: &str,
    first_block: usize,
    rows: usize,
    cols: usize,
    codes: &[u8],
    scales: &[u8],
    checksum: &[u8],
) -> Result<()> {
    ensure!(
        rows > 0
            && cols > 0
            && cols.is_multiple_of(32)
            && rows.checked_mul(cols) == Some(codes.len())
            && codes.len() / 16 == scales.len(),
        "invalid Q8 payload {stem}"
    );
    ensure!(
        checksum.len() == rows.div_ceil(128) * 8,
        "invalid Q8 checksum count"
    );
    let mut block = Vec::new();
    for (i, word) in checksum.as_chunks::<8>().0.iter().enumerate() {
        let start = i * 128 * cols;
        let end = (i * 128 + 128).min(rows) * cols;
        block.clear();
        block.extend_from_slice(&codes[start..end]);
        block.extend_from_slice(&scales[start / 16..end / 16]);
        ensure!(
            xxh64(&block) == u64::from_le_bytes(*word),
            "invalid Q8 checksum {stem}, block {}",
            first_block + i
        );
    }
    Ok(())
}

#[cfg(feature = "mlx")]
fn q8_checksums(c: &Checkpoint, stem: &str, rows: usize) -> Result<Vec<u8>> {
    let info = c
        .tensors
        .get(&format!("{stem}.checksum"))
        .context("missing Q8 checksums")?;
    let size = u64::try_from(rows.div_ceil(128))?
        .checked_mul(8)
        .context("Q8 checksum size overflow")?;
    ensure!(
        info.data_offsets[1].checked_sub(info.data_offsets[0]) == Some(size),
        "invalid Q8 checksum count"
    );
    info.read_bytes()
}

#[cfg(feature = "mlx")]
pub(crate) fn verify_q8(c: &Checkpoint, stem: &str, codes: &[u8], scales: &[u8]) -> Result<()> {
    let info = c
        .tensors
        .get(&format!("{stem}.q8"))
        .context("missing EXLR8 Q8 codes")?;
    let &[rows, cols] = info.shape.as_slice() else {
        anyhow::bail!("invalid Q8 shape")
    };
    verify_blocks(
        stem,
        0,
        rows,
        cols,
        codes,
        scales,
        &q8_checksums(c, stem, rows)?,
    )
}

#[cfg(any(feature = "mlx", test))]
pub(crate) fn valid_q8_values(codes: &[u8], scales: &[u8]) -> bool {
    let (pairs, trailing) = scales.as_chunks::<2>();
    trailing.is_empty()
        && !codes.contains(&0x80)
        && pairs.iter().all(|pair| {
            let value = half::f16::from_le_bytes(*pair);
            value.is_finite() && value >= half::f16::ZERO
        })
}

/// Keep codes and scales together below 8 MiB, on checksum boundaries.
/// A single checksum block wider than the budget uses the existing loader.
#[cfg(any(feature = "mlx", test, kani))]
fn q8_chunk_rows(cols: i32) -> Option<i32> {
    if cols <= 0 || cols % 32 != 0 {
        return None;
    }
    let bytes_per_row = i64::from(cols) + i64::from(cols / 16);
    let blocks = (8 * 1024 * 1024 / 128) / bytes_per_row;
    (blocks > 0).then_some((blocks * 128) as i32)
}

#[cfg(any(feature = "mlx", test, kani))]
fn q8_chunk_end(start: i32, rows: i32, chunk_rows: i32) -> (i32, std::ops::Range<usize>) {
    let end = start + (rows - start).min(chunk_rows);
    let first = start as usize / 128;
    let last = (end as usize).div_ceil(128);
    (end, first * 8..last * 8)
}

#[cfg(feature = "mlx")]
pub(crate) fn load_q8_head(
    c: &Checkpoint,
    codes: &TensorInfo,
    scales: &TensorInfo,
    cols: i32,
    rows: i32,
) -> Result<Option<(Array, Array)>> {
    let Some(chunk_rows) = q8_chunk_rows(cols) else {
        return Ok(None);
    };
    let size = u64::try_from(rows)? * u64::try_from(cols)?;
    for (info, length) in [(codes, size), (scales, size / 16)] {
        ensure!(
            info.data_offsets[1].checked_sub(info.data_offsets[0]) == Some(length),
            "invalid Q8 payload lm_head"
        );
    }
    let checksums = q8_checksums(c, "lm_head", rows as usize)?;
    let (file, offset) = codes.source()?;
    let weights = Array::from_file(file, offset, &[rows, cols], Dtype::Int8)?;
    let (file, offset) = scales.source()?;
    let scales = Array::from_file(file, offset, &[rows, cols / 32], Dtype::Float16)?;
    let mut start = 0i32;
    while start < rows {
        let (end, hashes) = q8_chunk_end(start, rows, chunk_rows);
        let codes = weights.slice(0, start, end)?.to_bytes()?;
        let scale_bytes = scales.slice(0, start, end)?.to_bytes()?;
        verify_blocks(
            "lm_head",
            hashes.start / 8,
            (end - start) as usize,
            cols as usize,
            &codes,
            &scale_bytes,
            &checksums[hashes],
        )?;
        ensure!(
            valid_q8_values(&codes, &scale_bytes),
            "invalid EXLR8 Q8 values for lm_head"
        );
        start = end;
    }
    Ok(Some((weights, scales)))
}

#[cfg(kani)]
#[kani::proof]
fn q8_head_chunks_partition_checksum_words() {
    let rows: i32 = kani::any();
    let start: i32 = kani::any();
    kani::assume(start >= 0 && start < rows && start % 128 == 0);
    let chunk_rows = q8_chunk_rows(2048).unwrap();
    let (end, hashes) = q8_chunk_end(start, rows, chunk_rows);
    assert!(end > start && end <= rows);
    assert!(end == rows || end % 128 == 0);
    assert!(i64::from(end - start) * (2048 + 128) <= 8 * 1024 * 1024);
    assert_eq!(hashes.start, start as usize / 128 * 8);
    assert_eq!(hashes.len(), ((end - start) as usize).div_ceil(128) * 8);
    assert!(hashes.end <= (rows as usize).div_ceil(128) * 8);
    if end < rows {
        assert_eq!(q8_chunk_end(end, rows, chunk_rows).1.start, hashes.end);
    } else {
        assert_eq!(hashes.end, (rows as usize).div_ceil(128) * 8);
    }
    kani::cover!(start > 0 && end < rows);
    kani::cover!(end == rows && rows % 128 == 1 && start > 0);
    kani::cover!(rows == i32::MAX && end == rows);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_xxh64_vectors() {
        assert_eq!(xxh64(b""), 0xef46db3751d8e999);
        assert_eq!(xxh64(b"a"), 0xd24ec4f1a98c6e5b);
        assert_eq!(xxh64(b"abc"), 0x44bc2cf5ad770999);
        assert_eq!(
            xxh64(b"The quick brown fox jumps over the lazy dog"),
            0x0b242d361fda71bc
        );
    }

    #[test]
    fn q8_head_chunk_budget_and_last_partial_block() {
        for cols in [0, -32, 63, 65536, i32::MAX] {
            assert_eq!(q8_chunk_rows(cols), None);
        }
        let chunk = q8_chunk_rows(2048).unwrap();
        assert_eq!(chunk, 3840);
        assert_eq!(q8_chunk_end(0, 3841, chunk), (3840, 0..240));
        assert_eq!(q8_chunk_end(3840, 3841, chunk), (3841, 240..248));
    }

    #[test]
    fn q8_head_rejects_bad_hashes_sizes_and_values() -> Result<()> {
        let codes = (0..129 * 32).map(|i| (i % 127) as u8).collect::<Vec<_>>();
        let scales = (0..129u16).flat_map(u16::to_le_bytes).collect::<Vec<_>>();
        let digest = |codes: &[u8], scales: &[u8]| xxh64(&[codes, scales].concat()).to_le_bytes();
        let word0 = digest(&codes[..4096], &scales[..256]);
        let word1 = digest(&codes[4096..], &scales[256..]);
        let words = [word0, word1].concat();
        verify_blocks("lm_head", 0, 129, 32, &codes, &scales, &words)?;
        verify_blocks("lm_head", 1, 1, 32, &codes[4096..], &scales[256..], &word1)?;
        for index in [0, 4095, 4096, codes.len() - 1] {
            let mut corrupted = codes.clone();
            corrupted[index] ^= 1;
            assert!(verify_blocks("lm_head", 0, 129, 32, &corrupted, &scales, &words).is_err());
        }
        let mut bad_scales = scales.clone();
        *bad_scales.last_mut().unwrap() ^= 1;
        assert!(verify_blocks("lm_head", 0, 129, 32, &codes, &bad_scales, &words).is_err());
        assert!(verify_blocks("lm_head", 0, 129, 32, &codes[1..], &scales, &words).is_err());
        assert!(verify_blocks("lm_head", 0, 129, 32, &codes, &scales[1..], &words).is_err());
        assert!(verify_blocks("lm_head", 0, 129, 32, &codes, &scales, &words[8..]).is_err());
        assert!(valid_q8_values(&[0x81, 0x7f], &[0, 0x80, 0xff, 0x7b]));
        assert!(!valid_q8_values(&[0x80], &scales));
        for invalid in [0x7c00u16, 0xfc00, 0x7e01, 0x8001] {
            assert!(!valid_q8_values(&codes, &invalid.to_le_bytes()));
        }
        assert!(!valid_q8_values(&codes, &[0]));
        Ok(())
    }

    #[cfg(feature = "mlx")]
    #[test]
    #[ignore = "requires MLX on Apple Silicon"]
    fn q8_head_direct_verifies_final_chunk_and_returns_owned_weights() -> Result<()> {
        use std::{fs::OpenOptions, os::unix::fs::FileExt};

        const COLS: usize = 32768; // One 128-row checksum block per read for this width.
        const ROWS: usize = 129;
        let mut codes = (0..ROWS * COLS)
            .map(|i| (i % 127) as u8)
            .collect::<Vec<_>>();
        let scales = (0..ROWS * COLS / 32)
            .flat_map(|i| ((i % 0x7c00) as u16).to_le_bytes())
            .collect::<Vec<_>>();
        let hash = |codes: &[u8], scales: &[u8]| xxh64(&[codes, scales].concat()).to_le_bytes();
        let split = 128 * COLS;
        let words = [
            hash(&codes[..split], &scales[..split / 16]),
            hash(&codes[split..], &scales[split / 16..]),
        ]
        .concat();
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("vocab.safetensors");
        crate::trellis::tests::shard(
            &path,
            serde_json::json!({}),
            vec![
                ("lm_head.q8", "I8", vec![ROWS, COLS], codes.clone()),
                ("lm_head.s8", "F16", vec![ROWS, COLS / 32], scales.clone()),
                ("lm_head.checksum", "U64", vec![2], words),
            ],
        );
        let c = Checkpoint {
            path: dir.path().into(),
            model_type: "qwen4_moe".into(),
            bits: None,
            size_bytes: path.metadata()?.len(),
            modules: vec![],
            tensors: crate::checkpoint::read_header(&path)?,
        };
        let w = &c.tensors["lm_head.q8"];
        let s = &c.tensors["lm_head.s8"];
        let load = || load_q8_head(&c, w, s, COLS as i32, ROWS as i32);
        let (weights, loaded_scales) = load()?.unwrap();
        let file = OpenOptions::new().write(true).open(&path)?;
        let last = codes.len() - 1;
        file.write_all_at(&[0x80], w.source()?.1 + last as u64)?;
        assert_eq!(weights.to_bytes()?, codes);
        assert_eq!(loaded_scales.to_bytes()?, scales);
        assert!(
            load()
                .err()
                .unwrap()
                .to_string()
                .contains("checksum lm_head, block 1")
        );
        codes[last] = 0x80;
        file.write_all_at(
            &hash(&codes[split..], &scales[split / 16..]),
            c.tensors["lm_head.checksum"].source()?.1 + 8,
        )?;
        assert!(
            load()
                .err()
                .unwrap()
                .to_string()
                .contains("invalid EXLR8 Q8 values")
        );
        let mut short = w.clone();
        short.data_offsets[1] -= 1;
        assert!(load_q8_head(&c, &short, s, COLS as i32, ROWS as i32).is_err());
        Ok(())
    }
}
