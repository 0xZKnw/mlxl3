//! Lossless HC weight blocks in the layout consumed by the Metal GEMV.

const BLOCK: usize = 128;
const PACKED: usize = 96;
const MAX_OFFSET: usize = 0xff_ffff;

fn descriptor(offset: usize, base: u16, raw: bool) -> Option<u32> {
    (offset <= MAX_OFFSET && base <= 31)
        .then_some(offset as u32 | (u32::from(base) << 24) | (u32::from(raw) << 31))
}

/// Caller has checked every mantissa and the exponent span of the whole block.
fn pack_four(words: [u16; 4], base: u16) -> [u16; 3] {
    let [a, b, c, d] = words.map(|w| {
        let exponent = (w >> 10) & 31;
        ((w & 0x8000) >> 4) | ((exponent - base) << 7) | ((w & 1023) >> 3)
    });
    [a | (b << 12), (b >> 4) | (c << 8), (c >> 8) | (d << 4)]
}

/// Takes little-endian FP16 bytes; metadata offsets count payload words.
/// Returns None when the shape, offsets or net storage savings disallow packing.
pub(crate) fn pack(bytes: &[u8]) -> Option<(Vec<u16>, Vec<u32>)> {
    let (blocks, tail) = bytes.as_chunks::<{ 2 * BLOCK }>();
    if !tail.is_empty() || blocks.is_empty() || blocks.len() - 1 > MAX_OFFSET / PACKED {
        return None;
    }
    let mut payload = Vec::new();
    let mut meta = Vec::new();
    payload.try_reserve_exact(bytes.len() / 2).ok()?;
    meta.try_reserve_exact(blocks.len()).ok()?;
    for block in blocks {
        let words = block.as_chunks::<2>().0;
        let mut min_exp = 31;
        let mut max_exp = 0;
        let mut combined = 0;
        for &pair in words {
            let w = u16::from_le_bytes(pair);
            let exp = (w >> 10) & 31;
            min_exp = min_exp.min(exp);
            max_exp = max_exp.max(exp);
            combined |= w;
        }
        let raw = combined & 7 != 0 || max_exp - min_exp >= 16;
        let start = payload.len();
        meta.push(descriptor(start, min_exp, raw)?);
        if raw {
            payload.extend(words.iter().copied().map(u16::from_le_bytes));
        } else {
            let mut planes = [0; PACKED];
            for (i, q) in words.as_chunks::<4>().0.iter().enumerate() {
                let [a, b, c] = pack_four(q.map(u16::from_le_bytes), min_exp);
                planes[i] = a;
                planes[i + 32] = b;
                planes[i + 64] = c;
            }
            payload.extend_from_slice(&planes);
        }
    }
    (payload.len() + 2 * meta.len() < bytes.len() / 2).then_some((payload, meta))
}

/// Independent little-endian 48-bit extraction, also used by the bounded proof.
#[cfg(any(test, kani))]
fn unpack_four(planes: [u16; 3], base: u16) -> [u16; 4] {
    let bits = u64::from(planes[0]) | (u64::from(planes[1]) << 16) | (u64::from(planes[2]) << 32);
    std::array::from_fn(|i| {
        let code = ((bits >> (12 * i)) & 4095) as u16;
        ((code >> 11) << 15) | ((base + ((code >> 7) & 15)) << 10) | ((code & 127) << 3)
    })
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(12)]
fn hc12_quartet_and_descriptor_round_trip() {
    let base: u16 = kani::any();
    let words: [u16; 4] = kani::any();
    kani::assume(base <= 31);
    for word in words {
        let exponent = (word >> 10) & 31;
        kani::assume(word & 7 == 0 && exponent >= base && exponent - base < 16);
    }
    assert_eq!(unpack_four(pack_four(words, base), base), words);
    let offset: usize = kani::any();
    let raw: bool = kani::any();
    let desc = descriptor(offset, base, raw);
    assert_eq!(desc.is_some(), offset < (1 << 24));
    if let Some(value) = desc {
        assert_eq!((value & 0xff_ffff) as usize, offset);
        assert_eq!((value >> 24) & 31, u32::from(base));
        assert_eq!((value >> 31) != 0, raw);
        kani::cover!(offset == MAX_OFFSET && raw);
        kani::cover!(!raw && base == 31 && words[0] == 0xfff8);
        kani::cover!(!raw && base == 0 && words[0] == 0x8000);
    }
    kani::cover!(desc.is_none());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn hc12_mixed_blocks_recover_signed_zero_nans_and_raw_words() {
        let mut words = Vec::new();
        // Every FP16 bit pattern whose three low bits are zero, with varying signs.
        for exponent in 0..32_u16 {
            for sign in [0, 0x8000] {
                for mantissa in 0..128 {
                    words.push(sign | exponent << 10 | mantissa << 3);
                }
            }
        }
        let mut wide = [0; BLOCK];
        wide[127] = 16 << 10;
        let mut raw = [0x8000; BLOCK];
        raw[63] = 0x7fff;
        let mut split = [15 << 10; BLOCK];
        split[0] = 0;
        words.extend(wide);
        words.extend(raw);
        words.extend(split);
        let (payload, metadata) = pack(&bytes(&words)).unwrap();
        let mut offset = 0;
        for (index, (&d, block)) in metadata
            .iter()
            .zip(words.as_chunks::<BLOCK>().0.iter())
            .enumerate()
        {
            assert_eq!(d as usize & MAX_OFFSET, offset);
            assert_eq!(d >> 31 != 0, matches!(index, 64 | 65));
            if d >> 31 != 0 {
                assert_eq!(&payload[offset..offset + BLOCK], block);
                offset += BLOCK;
            } else {
                for (i, q) in block.as_chunks::<4>().0.iter().enumerate() {
                    let planes = [0, 32, 64].map(|p| payload[offset + p + i]);
                    assert_eq!(&unpack_four(planes, ((d >> 24) & 31) as u16), q);
                }
                offset += PACKED;
            }
        }
        assert_eq!(metadata.len(), 67);
        assert_eq!(offset, payload.len());
    }

    #[test]
    fn hc12_rejects_malformed_and_non_saving_blocks() {
        for n in [0, 1, 255, 257] {
            assert!(pack(&vec![0; n]).is_none());
        }
        let mut words = vec![1; 16 * BLOCK];
        words[..BLOCK].fill(0);
        assert!(pack(&bytes(&words)).is_none()); // exact break-even including descriptors
        words[BLOCK..2 * BLOCK].fill(0);
        assert!(pack(&bytes(&words)).is_some());
        assert!(descriptor(MAX_OFFSET + 1, 0, false).is_none());
        assert!(descriptor(MAX_OFFSET, 32, true).is_none());
    }
}
