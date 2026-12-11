//! EXLR8 uses classic XXH64 (seed zero, little endian).
#[cfg(feature = "mlx")]
use crate::checkpoint::Checkpoint;
#[cfg(feature = "mlx")]
use anyhow::{Context, Result, ensure};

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

#[cfg(feature = "mlx")]
pub(crate) fn verify_q8(c: &Checkpoint, stem: &str, codes: &[u8], scales: &[u8]) -> Result<()> {
    let info = c
        .tensors
        .get(&format!("{stem}.q8"))
        .context("missing EXLR8 Q8 codes")?;
    let &[rows, cols] = info.shape.as_slice() else {
        anyhow::bail!("invalid Q8 shape")
    };
    ensure!(
        rows > 0
            && cols > 0
            && cols.is_multiple_of(32)
            && rows.checked_mul(cols) == Some(codes.len())
            && codes.len() / 16 == scales.len(),
        "invalid Q8 payload {stem}"
    );
    let checksum = c
        .tensors
        .get(&format!("{stem}.checksum"))
        .context("missing Q8 checksums")?
        .read_bytes()?;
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
            "invalid Q8 checksum {stem}, block {i}"
        );
    }
    Ok(())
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
}
