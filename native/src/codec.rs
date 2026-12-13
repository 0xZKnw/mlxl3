//! EXL3 on-disk format. See THIRD_PARTY_NOTICES.md for upstream attribution.
use anyhow::{Result, ensure};
use half::f16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Codebook {
    Default = 0,
    Mcg = 1,
    Mul1 = 2,
}

impl TryFrom<u32> for Codebook {
    type Error = anyhow::Error;
    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Default),
            1 => Ok(Self::Mcg),
            2 => Ok(Self::Mul1),
            _ => anyhow::bail!("invalid EXL3 codebook {value}"),
        }
    }
}

/// Infer the MLX affine layout from this matrix, including per-layer overrides.
/// All dimensions are counts of elements, not byte offsets.
pub(crate) fn affine_layout(input: i32, words: i32, groups: i32) -> Option<(i32, i32)> {
    if input <= 0 || words <= 0 || groups <= 0 || input % groups != 0 {
        return None;
    }
    let group = input / groups;
    let packed = i64::from(words) * 32;
    if !matches!(group, 32 | 64 | 128) || packed % i64::from(input) != 0 {
        return None;
    }
    match packed / i64::from(input) {
        b @ (2 | 3 | 4 | 5 | 6 | 8) => Some((group, b as i32)),
        _ => None,
    }
}

/// EXL3 tile width in u16 words. Fractional rates use the mul1 ring only.
pub(crate) fn tile_rate(words: usize, mode: Codebook) -> Option<(usize, bool)> {
    if words.is_multiple_of(16) && valid_k(words / 16) {
        Some((words / 16, false))
    } else if mode == Codebook::Mul1 {
        half_k(words).map(|ka| (ka, true))
    } else {
        None
    }
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn packed_end(
    base: u32,
    rows: u32,
    cols: u32,
    words: usize,
    mode: Codebook,
) -> Option<u32> {
    tile_rate(words, mode)?;
    let len = rows.checked_mul(cols)?.checked_mul((words / 2) as u32)?;
    let end = base.checked_add(len)?;
    (len > 0 && end <= i32::MAX as u32).then_some(end)
}

pub fn check_k(k: usize) -> Result<()> {
    ensure!(valid_k(k), "K must be in 1..=8, got {k}");
    Ok(())
}

fn valid_k(k: usize) -> bool {
    (1..=8).contains(&k)
}

fn pack_source(k: usize, logical: usize, bit: usize) -> (usize, usize) {
    let span = logical / k;
    let stream_bit = (logical % k) * 16 + bit;
    (span * 16 + stream_bit / k, k - 1 - stream_bit % k)
}

fn unpack_window(k: usize, state: usize) -> (usize, usize, usize) {
    let b0 = state * k + k + 256 * k - 16;
    let b1 = b0 + 16;
    let i0 = b0 / 32;
    let i1 = (b1 - 1) / 32;
    (i0, i1, (i1 + 1) * 32 - b1)
}

fn packed_pair(k: usize, word: usize) -> usize {
    2 * (word % (8 * k))
}

pub fn decode_codeword(word: u16, mode: Codebook) -> f16 {
    let x = u32::from(word);
    let bits = match mode {
        Codebook::Default => x.wrapping_mul(89_226_354).wrapping_add(64_248_484),
        Codebook::Mcg => x.wrapping_mul(0xcbac1fed),
        Codebook::Mul1 => {
            let bits = x.wrapping_mul(0x83dcd12d);
            let sum = 0x6400 + (0..4).map(|i| (bits >> (8 * i)) & 255).sum::<u32>();
            // One final FP16 rounding, like the reference CUDA __hfma.
            let h = f16::from_bits(sum as u16).to_f64();
            let inv = f16::from_bits(0x1eee).to_f64();
            let bias = f16::from_bits(0xc931).to_f64();
            return f16::from_f64(h * inv + bias);
        }
    };
    let bits = 0x3b603b60 ^ (bits & 0x8fff8fff);
    f16::from_f32(
        f16::from_bits(bits as u16).to_f32() + f16::from_bits((bits >> 16) as u16).to_f32(),
    )
}

pub fn pack(encoded: &[u16], k: usize) -> Result<Vec<u16>> {
    check_k(k)?;
    ensure!(
        encoded.len().is_multiple_of(256),
        "encoded length must be a multiple of 256"
    );
    Ok(pack_valid(encoded, k))
}

fn pack_valid(encoded: &[u16], k: usize) -> Vec<u16> {
    let mut result = vec![0u16; encoded.len() / 256 * 16 * k];
    for (tile, output) in encoded
        .as_chunks::<256>()
        .0
        .iter()
        .zip(result.chunks_exact_mut(16 * k))
    {
        for logical in 0..16 * k {
            let mut word = 0u16;
            for bit in 0..16 {
                let (index, shift) = pack_source(k, logical, bit);
                word = (word << 1) | ((tile[index] >> shift) & 1);
            }
            output[logical ^ 1] = word;
        }
    }
    result
}

pub fn unpack(packed: &[u16], k: usize) -> Result<Vec<u16>> {
    check_k(k)?;
    ensure!(
        packed.len().is_multiple_of(16 * k),
        "packed length is not a whole tile"
    );
    Ok(unpack_valid(packed, k))
}

fn unpack_valid(packed: &[u16], k: usize) -> Vec<u16> {
    let mut result = Vec::with_capacity(packed.len() / (16 * k) * 256);
    for tile in packed.chunks_exact(16 * k) {
        for t in 0..256 {
            let (i0, i1, shift) = unpack_window(k, t);
            let read = |i: usize| {
                let p = packed_pair(k, i);
                u32::from(tile[p]) | (u32::from(tile[p + 1]) << 16)
            };
            result.push((((u64::from(read(i0)) << 32) | u64::from(read(i1))) >> shift) as u16);
        }
    }
    result
}

pub fn permutation() -> [usize; 256] {
    let mut out = [0; 256];
    for lane in 0..32 {
        let r = (lane % 4) * 2;
        let c = lane / 4;
        for (cg, col) in [c, c + 8].into_iter().enumerate() {
            for (ri, row) in [r, r + 1, r + 8, r + 9].into_iter().enumerate() {
                out[lane * 8 + cg * 4 + ri] = row * 16 + col;
            }
        }
    }
    out
}

// The emitted bytes are fixed by EXL3's reference accumulation order.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn reference_reduction_header(enabled: bool) -> &'static str {
    if enabled {
        include_str!("../shaders/flash_reference_reduction.h")
    } else {
        ""
    }
}

pub fn permutation_inverse() -> [usize; 256] {
    let mut out = [0; 256];
    for (index, value) in permutation().into_iter().enumerate() {
        out[value] = index;
    }
    out
}

/// Reference inner matrix in row-major [input, output] order (no rotations).
pub fn reconstruct_inner(
    packed: &[u16],
    k: usize,
    mode: Codebook,
    rows: usize,
    cols: usize,
) -> Result<Vec<f16>> {
    check_k(k)?;
    ensure!(
        rows > 0 && cols > 0 && rows.is_multiple_of(16) && cols.is_multiple_of(16),
        "dimensions must be positive multiples of 16"
    );
    let count = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("shape overflow"))?;
    ensure!(
        packed.len() == count / 256 * 16 * k,
        "trellis size does not match shape"
    );
    let states = unpack(packed, k)?;
    let perm = permutation();
    let mut out = vec![f16::ZERO; count];
    for (tile, values) in states.as_chunks::<256>().0.iter().enumerate() {
        let row = tile / (cols / 16) * 16;
        let col = tile % (cols / 16) * 16;
        for (index, state) in values.iter().enumerate() {
            let p = perm[index];
            out[(row + p / 16) * cols + col + p % 16] = decode_codeword(*state, mode);
        }
    }
    Ok(out)
}

/// ENGINE-2026-12-04-QWEN4-FRAC-TRELLIS: integer part `KA` of a half-integer bitrate `KA + 0.5` (ExLlamaV3
/// fractional trellis, `frac_k`: MASK 0xAAAA, mul1 codebook only) from a tile width in u16 words
/// (`16 * KA + 8`, KA in 1..=3, as `LinearEXL3` derives it); `None` for any other width.
pub fn half_k(width: usize) -> Option<usize> {
    (width % 16 == 8 && (1..=3).contains(&(width / 16))).then_some(width / 16)
}

/// End (exclusive, in ring bits plus one ring) of the 16-bit window of `position` in a half-integer tile:
/// even positions carry KA bits, odd positions KA + 1 (ExLlamaV3 `frac_s` with MASK 0xAAAA), so a pair takes
/// `2 * KA + 1` bits and a tile `128 * (2 * KA + 1)`.
fn half_window_end(ka: usize, position: usize) -> usize {
    let pair = 2 * ka + 1;
    let end = if position % 2 == 1 {
        position.div_ceil(2) * pair
    } else {
        position / 2 * pair + ka
    };
    end + 128 * pair
}

/// States (16-bit windows) of every position of half-integer tiles at `KA + 0.5` bits.
pub fn unpack_half(packed: &[u16], ka: usize) -> Result<Vec<u16>> {
    ensure!(
        (1..=3).contains(&ka),
        "half-integer K must be 1.5, 2.5 or 3.5"
    );
    let tile_words = 8 * (2 * ka + 1);
    ensure!(
        packed.len().is_multiple_of(tile_words),
        "packed length is not a whole tile"
    );
    let words32 = tile_words / 2;
    let mut result = Vec::with_capacity(packed.len() / tile_words * 256);
    for tile in packed.chunks_exact(tile_words) {
        let read = |i: usize| {
            let p = 2 * (i % words32);
            u32::from(tile[p]) | (u32::from(tile[p + 1]) << 16)
        };
        for position in 0..256 {
            let end = half_window_end(ka, position);
            let (i0, i1) = ((end - 16) / 32, (end - 1) / 32);
            let shift = (i1 + 1) * 32 - end;
            result.push((((u64::from(read(i0)) << 32) | u64::from(read(i1))) >> shift) as u16);
        }
    }
    Ok(result)
}

/// [`reconstruct_inner`] for a half-integer bitrate `KA + 0.5`.
pub fn reconstruct_inner_half(
    packed: &[u16],
    ka: usize,
    mode: Codebook,
    rows: usize,
    cols: usize,
) -> Result<Vec<f16>> {
    ensure!(
        rows > 0 && cols > 0 && rows.is_multiple_of(16) && cols.is_multiple_of(16),
        "dimensions must be positive multiples of 16"
    );
    let count = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("shape overflow"))?;
    ensure!(
        (1..=3).contains(&ka) && packed.len() == count / 256 * 8 * (2 * ka + 1),
        "trellis size does not match shape"
    );
    let states = unpack_half(packed, ka)?;
    let perm = permutation();
    let mut out = vec![f16::ZERO; count];
    for (tile, values) in states.as_chunks::<256>().0.iter().enumerate() {
        let row = tile / (cols / 16) * 16;
        let col = tile % (cols / 16) * 16;
        for (index, state) in values.iter().enumerate() {
            let p = perm[index];
            out[(row + p / 16) * cols + col + p % 16] = decode_codeword(*state, mode);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn half_tile_words(seed: u64, count: usize) -> Vec<u16> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u16
            })
            .collect()
    }

    /// Independent transcription of ExLlamaV3 `quant/frac.cu` (`frac_d`, `frac_s`, `frac_window`, generic
    /// MASK), with `frac_k`'s MASK 0xAAAA, against `unpack_half`.
    fn frac_cu_states(packed: &[u16], ka: usize, mask: u32) -> Vec<u16> {
        let extra = mask.count_ones() as usize;
        let bpb = 16 * ka + extra;
        let nw = bpb / 2;
        let d = |i: usize| ka + ((mask >> (i & 15)) & 1) as usize;
        let s = |i: usize| (i >> 4) * bpb + (0..=(i & 15)).map(d).sum::<usize>();
        let mut out = Vec::new();
        for tile in packed.chunks_exact(bpb) {
            let words: Vec<u32> = (0..nw)
                .map(|w| u32::from(tile[2 * w]) | (u32::from(tile[2 * w + 1]) << 16))
                .collect();
            let ring = (nw * 32) as i64;
            for i in 0..256 {
                let start = (s(i) as i64 - 16).rem_euclid(ring) as usize;
                let (wi, o) = (start >> 5, start & 31);
                let v = (u64::from(words[wi]) << 32) | u64::from(words[(wi + 1) % nw]);
                out.push(((v >> (48 - o)) & 0xffff) as u16);
            }
        }
        out
    }

    #[test]
    fn half_integer_states_match_exllamav3_frac_cu() {
        for ka in 1..=3usize {
            let words = 8 * (2 * ka + 1);
            assert_eq!(half_k(words), Some(ka));
            for seed in [1u64, 0x2_5bad, 0x00de_c0de, 0x2026_1204] {
                let packed = half_tile_words(seed.wrapping_mul(ka as u64 + 7), 3 * words);
                let ours = unpack_half(&packed, ka).unwrap();
                assert_eq!(ours.len(), 768);
                assert_eq!(
                    ours,
                    frac_cu_states(&packed, ka, 0xAAAA),
                    "KA {ka} seed {seed}"
                );
                // the opposite parity is a different trellis: the oracle must tell them apart
                assert_ne!(
                    ours,
                    frac_cu_states(&packed, ka, 0x5555),
                    "KA {ka} seed {seed}"
                );
            }
            assert!(unpack_half(&vec![0u16; words - 1], ka).is_err());
        }
        for width in [0, 8, 16, 32, 48, 72, 136] {
            assert_eq!(half_k(width), None, "width {width}");
        }
        assert!(unpack_half(&[0u16; 24], 4).is_err());
        assert!(unpack_half(&[0u16; 24], 0).is_err());
    }

    /// Independent transcription of ExLlamaV3 `dq8_half` (exl3_dq.cuh, "Fractional trellis" 07b8a2e): eight
    /// positions from two funnel shifts and right shifts, against `unpack_half`.
    #[test]
    fn half_integer_states_match_the_dq8_half_group_decoder() {
        for ka in 1..=3usize {
            let bits2 = 2 * ka + 1;
            let words = 4 * bits2;
            let gspan = 18 + 3 * ka;
            for seed in [3u64, 0xfeed, 0x1234_5678] {
                let packed = half_tile_words(seed, 2 * words);
                let tile32: Vec<u32> = packed
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| u32::from(p[0]) | (u32::from(p[1]) << 16))
                    .collect();
                let ours = unpack_half(&packed, ka).unwrap();
                let fshift =
                    |b: u32, a: u32, s: usize| (((u64::from(a) << 32) | u64::from(b)) >> s) as u32;
                for t in (0..256).step_by(8) {
                    let e7 = ((t >> 1) + 4) * bits2 + 128 * bits2;
                    let e3 = e7 - 2 * bits2;
                    let group = |e: usize| {
                        let (hi, lo) = ((e - 1) / 32, (e - gspan) / 32);
                        let s = (hi + 1) * 32 - e;
                        let w7 = fshift(tile32[hi % words], tile32[lo % words], s);
                        let w6 = w7 >> (ka + 1);
                        let w5 = w6 >> ka;
                        let w4 = w5 >> (ka + 1);
                        [w4, w5, w6, w7]
                    };
                    let [w0, w1, w2, w3] = group(e3);
                    let [w4, w5, w6, w7] = group(e7);
                    let expected = [w0, w1, w2, w3, w4, w5, w6, w7].map(|w| (w & 0xffff) as u16);
                    assert_eq!(
                        &ours[t..t + 8],
                        &expected,
                        "KA {ka} seed {seed} positions {t}.."
                    );
                }
            }
        }
    }

    #[test]
    fn half_integer_reconstruction_places_decoded_states() {
        let (ka, rows, cols) = (2usize, 32usize, 48usize);
        let packed = half_tile_words(77, rows * cols / 256 * 8 * (2 * ka + 1));
        let dense = reconstruct_inner_half(&packed, ka, Codebook::Mul1, rows, cols).unwrap();
        let states = unpack_half(&packed, ka).unwrap();
        let perm = permutation();
        for (tile, values) in states.as_chunks::<256>().0.iter().enumerate() {
            for (index, &state) in values.iter().enumerate() {
                let (r, c) = (
                    tile / 3 * 16 + perm[index] / 16,
                    tile % 3 * 16 + perm[index] % 16,
                );
                assert_eq!(
                    dense[r * cols + c].to_bits(),
                    decode_codeword(state, Codebook::Mul1).to_bits()
                );
            }
        }
        assert!(reconstruct_inner_half(&packed[1..], ka, Codebook::Mul1, rows, cols).is_err());
        assert!(reconstruct_inner_half(&packed, 4, Codebook::Mul1, rows, cols).is_err());
        assert!(reconstruct_inner_half(&packed, ka, Codebook::Mul1, rows, 40).is_err());
    }

    #[test]
    fn packed_limits_and_affine_geometry() {
        let end = |base, r, c, w| packed_end(base, r, c, w, Codebook::Mul1);
        assert_eq!(end(1, 2, 3, 40), Some(121));
        assert_eq!(end(i32::MAX as u32 - 8, 1, 1, 16), Some(i32::MAX as u32));
        assert_eq!(end(i32::MAX as u32 - 7, 1, 1, 16), None);
        assert_eq!(end(u32::MAX, 1, 1, 24), None);
        assert_eq!(end(0, u32::MAX, 2, 16), None);
        assert_eq!(end(0, 0, 1, 16), None);
        for words in 0..=64 {
            for groups in 0..=8 {
                let expected = [32, 64, 128]
                    .into_iter()
                    .find(|g| g * groups == 128)
                    .and_then(|group| {
                        [2, 3, 4, 5, 6, 8]
                            .into_iter()
                            .find(|b| b * 4 == words)
                            .map(|bits| (group, bits))
                    });
                assert_eq!(affine_layout(128, words, groups), expected);
            }
        }
        assert_eq!(affine_layout(i32::MIN, i32::MAX, -1), None);
    }

    #[test]
    fn pack_tail_biting_all_bitrates() {
        let input: Vec<_> = (0..768).map(|i| (i * 391 + 1729) as u16).collect();
        for k in 1..=8 {
            let packed = pack(&input, k).unwrap();
            let decoded = unpack(&packed, k).unwrap();
            let mask = (1 << k) - 1;
            for (actual, source) in decoded.iter().zip(&input) {
                assert_eq!(actual & mask, source & mask);
            }
            assert_eq!(pack(&decoded, k).unwrap(), packed);
        }
        assert!(pack(&input, 0).is_err());
        assert!(pack(&input[..255], 4).is_err());
        assert!(unpack(&[0; 15], 1).is_err());
        assert!(Codebook::try_from(3).is_err());
    }
    #[test]
    fn permutation_is_bijective() {
        let direct = permutation();
        for (i, p) in permutation_inverse().iter().enumerate() {
            assert_eq!(direct[*p], i);
        }
    }
    #[test]
    fn static_reference_header_preserves_legacy_bytes_and_every_position() {
        let positions = permutation().map(|p| p.to_string()).join(",");
        let legacy = format!(
            "\n#define MLXL3_REFERENCE_ACCUMULATION 1\nconstant ushort mlxl3_reference_positions[256] = {{{positions}}};\n"
        );
        let header = reference_reduction_header(true);
        assert_eq!(header, legacy);
        assert!(reference_reduction_header(false).is_empty());
        let values = header
            .split_once('{')
            .unwrap()
            .1
            .strip_suffix("};\n")
            .unwrap()
            .split(',')
            .map(|n| n.parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(values.len(), 256);
        for row in 0..16 {
            for col in 0..16 {
                let lane = (row % 8) / 2 + (col % 8) * 4;
                let index = lane * 8 + (col / 8) * 4 + (row / 8) * 2 + row % 2;
                assert_eq!(values[index], row * 16 + col);
            }
        }
        for _ in 0..256 {
            assert!(std::ptr::eq(header, reference_reduction_header(true)));
        }
    }

    #[test]
    #[ignore = "CPU microbenchmark only; run release separately from GPU measurements"]
    fn reference_header_cpu_microbench() {
        use std::{hint::black_box, time::Instant};
        let iterations = 50_000;
        let start = Instant::now();
        for _ in 0..iterations {
            let positions = permutation().map(|p| p.to_string()).join(",");
            black_box(format!(
                "\n#define MLXL3_REFERENCE_ACCUMULATION 1\nconstant ushort mlxl3_reference_positions[256] = {{{positions}}};\n"
            ));
        }
        let legacy = start.elapsed();
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(reference_reduction_header(black_box(true)));
        }
        println!(
            "{{\"iterations\":{iterations},\"legacy_seconds\":{},\"static_seconds\":{}}}",
            legacy.as_secs_f64(),
            start.elapsed().as_secs_f64()
        );
    }

    #[test]
    fn codebooks_are_finite_exhaustively() {
        for mode in [Codebook::Default, Codebook::Mcg, Codebook::Mul1] {
            for word in 0..=u16::MAX {
                assert!(decode_codeword(word, mode).is_finite());
            }
        }
    }
}

#[cfg(kani)]
mod verification {
    use super::*;

    #[kani::proof]
    fn reference_header_is_static_and_exactly_gated() {
        let enabled: bool = kani::any();
        let header = reference_reduction_header(enabled);
        assert_eq!(header.is_empty(), !enabled);
        if enabled {
            let bytes = header.as_bytes();
            assert_eq!(bytes.len(), 1006);
            assert_eq!(bytes[0], b'\n');
            assert_eq!(bytes[1], b'#');
            assert_eq!(bytes[bytes.len() - 1], b'\n');
        }
        kani::cover!(enabled);
        kani::cover!(!enabled);
    }

    #[kani::proof]
    fn bitrate_validation_accepts_exactly_one_through_eight() {
        let k: usize = kani::any();
        assert_eq!(valid_k(k), (1..=8).contains(&k));
        kani::cover!(valid_k(k));
        kani::cover!(!valid_k(k));
        let mul: bool = kani::any();
        let rate = tile_rate(
            k,
            if mul {
                Codebook::Mul1
            } else {
                Codebook::Default
            },
        );
        assert_eq!(
            rate.is_some(),
            matches!(k, 16 | 32 | 48 | 64 | 80 | 96 | 112 | 128)
                || mul && matches!(k, 24 | 40 | 56)
        );
        kani::cover!(rate.is_some_and(|(_, half)| half));
        let input: i32 = kani::any();
        let words: i32 = kani::any();
        let groups: i32 = kani::any();
        let layout = affine_layout(input, words, groups);
        if let Some((group, bits)) = layout {
            assert!(
                input > 0
                    && matches!(group, 32 | 64 | 128)
                    && matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
            );
            assert_eq!(i64::from(input), i64::from(groups) * i64::from(group));
            assert_eq!(i64::from(words) * 32, i64::from(input) * i64::from(bits));
        }
        kani::cover!(layout == Some((32, 3)));
        kani::cover!(layout.is_none());
        let base: u32 = kani::any();
        let rows: u32 = kani::any();
        let cols: u32 = kani::any();
        let end = packed_end(base, rows, cols, k, Codebook::Mul1);
        if let Some(limit) = end {
            assert!(limit > base && limit <= i32::MAX as u32 && rows > 0 && cols > 0);
            assert!(k >= 16 && k <= 128 && k % 8 == 0);
            assert_eq!(
                u64::from(limit - base),
                u64::from(rows) * u64::from(cols) * (k as u64 / 2)
            );
        }
        kani::cover!(end == Some(i32::MAX as u32) && k == 112);
        kani::cover!(end.is_none() && base == u32::MAX && k == 40 && rows > 0 && cols > 0);
    }

    #[kani::proof]
    fn symbolic_pack_indices_stay_inside_one_tile() {
        let k: usize = kani::any();
        let logical: usize = kani::any();
        let bit: usize = kani::any();
        kani::assume((1..=8).contains(&k));
        kani::assume(logical < 16 * k && bit < 16);
        let (index, shift) = pack_source(k, logical, bit);
        assert!(index < 256);
        assert!(shift < k);
        kani::cover!(k == 1);
        kani::cover!(k == 8);
    }

    #[kani::proof]
    fn symbolic_unpack_indices_stay_inside_one_packed_tile() {
        let k: usize = kani::any();
        let state: u8 = kani::any();
        kani::assume((1..=8).contains(&k));
        let (i0, i1, shift) = unpack_window(k, usize::from(state));
        let p0 = packed_pair(k, i0);
        let p1 = packed_pair(k, i1);
        assert!(p0 + 1 < 16 * k);
        assert!(p1 + 1 < 16 * k);
        assert!(shift < 64);
        kani::cover!(k == 1);
        kani::cover!(k == 8);
    }

    #[kani::proof]
    #[kani::unwind(260)]
    fn exl3_permutation_and_inverse_are_bijections() {
        let direct = permutation();
        let inverse = permutation_inverse();
        for index in 0..256 {
            assert!(direct[index] < 256);
            assert!(inverse[index] < 256);
            assert_eq!(direct[inverse[index]], index);
            assert_eq!(inverse[direct[index]], index);
        }
    }
}
