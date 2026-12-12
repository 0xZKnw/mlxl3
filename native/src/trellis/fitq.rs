//! FITQ 1.0 and the GPTQModel safetensors representation of the same tile streams.
use crate::checkpoint::TensorInfo;
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

pub(crate) mod container;
#[cfg(feature = "mlx")]
mod experts;
#[cfg(feature = "mlx")]
pub(crate) mod gpu;
#[cfg(feature = "mlx")]
pub(crate) use experts::Experts;

pub(crate) const CODES: [&str; 7] = ["t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"];
pub(crate) const RATES: [usize; 7] = [4, 5, 6, 7, 8, 10, 12]; // twice the encoded bits/weight
pub(crate) const CENTRES: [u32; 7] = [32347, 32347, 32347, 5376, 7296, 29312, 28800];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Kind {
    Packed,
    Plain8,
    Int8Row,
    PackedRow,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Spec {
    pub kind: Kind,
    pub code: usize,
    pub input: usize,
    pub output: usize,
    pub rot_in: usize,
    pub rot_out: usize,
    pub unit: f32,
    pub a8: bool,
}

impl Spec {
    pub fn words(self) -> usize {
        4 * RATES[self.code]
    }
    pub fn row_words(self) -> Option<usize> {
        self.input
            .checked_mul(RATES[self.code])
            .map(|v| v.div_ceil(64))
    }
    /// Word offset within a packed row and the mask of unused low coarse bits in its last ring.
    fn padding_word(self) -> Option<(usize, u32)> {
        let tail = self.input % 256;
        let stride = match self.code {
            0..=2 => 2 * RATES[self.code],
            3 => 6,
            _ => 8,
        };
        let bits = (tail / 4) * stride;
        let padding = (32 - bits % 32) % 32;
        if self.kind != Kind::PackedRow || padding == 0 {
            return None;
        }
        let word = self.input / 256 * self.words() + bits.div_ceil(32) - 1;
        Some((word, (1 << padding) - 1))
    }
    pub fn valid(self) -> bool {
        self.input > 0
            && self.output > 0
            && self.input <= i32::MAX as usize
            && self.output <= i32::MAX as usize
            && self.code < CODES.len()
            && self.unit.is_finite()
            && self.unit > 0.
            && self.rot_in.is_power_of_two()
            && self.rot_out.is_power_of_two()
            && (!self.a8 || (matches!(self.kind, Kind::Packed | Kind::Plain8) && self.rot_in > 1))
            && self.input.is_multiple_of(self.rot_in)
            && self.output.is_multiple_of(self.rot_out)
            && match self.kind {
                Kind::Packed | Kind::Plain8 => {
                    self.input.is_multiple_of(16) && self.output.is_multiple_of(16)
                }
                Kind::PackedRow => {
                    self.input.is_multiple_of(32) && self.rot_in == 1 && self.rot_out == 1
                }
                Kind::Int8Row => self.rot_in == 1 && self.rot_out == 1,
            }
    }
}

pub(crate) fn data_sidecar(name: &str) -> bool {
    name == "LICENSE"
        || [".json", ".jinja", ".txt", ".model"]
            .iter()
            .any(|ext| name.ends_with(ext))
}

pub(crate) fn supports_architecture(model_type: &str) -> bool {
    matches!(model_type, "llama" | "qwen3" | "qwen3_5" | "lfm2" | "lfm3")
}

pub(crate) fn safetensors(
    tensors: &mut BTreeMap<String, TensorInfo>,
) -> Result<(Vec<String>, Option<f64>)> {
    let modules: Vec<_> = tensors
        .keys()
        .filter_map(|k| k.strip_suffix(".fitq_streams").map(str::to_owned))
        .collect();
    ensure!(!modules.is_empty(), "FITQ checkpoint has no tile streams");
    let mut bits = 0f64;
    let mut weights = 0f64;
    for p in &modules {
        let tensor = |key: &str| {
            tensors
                .get(&format!("{p}.fitq_{key}"))
                .with_context(|| format!("missing {p}.fitq_{key}"))
        };
        let meta = tensor("meta")?;
        ensure!(
            meta.dtype == "I32" && meta.shape == [4],
            "invalid {p}.fitq_meta"
        );
        let bytes = meta.read_bytes()?;
        let fields: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let scale = tensor("s_row")?;
        ensure!(
            matches!(scale.dtype.as_str(), "I16" | "F16") && scale.shape.len() == 1,
            "invalid {p}.fitq_s_row"
        );
        let output = scale.shape[0];
        let streams = tensor("streams")?;
        ensure!(
            output > 0
                && output.is_multiple_of(16)
                && streams.dtype == "I32"
                && streams.shape.len() == 2,
            "invalid {p}.fitq_streams"
        );
        let input = streams.shape[0]
            .checked_mul(256)
            .filter(|n| n.is_multiple_of(output))
            .context("FITQ tile shape overflow")?
            / output;
        let spec = Spec {
            kind: Kind::Packed,
            code: fields[0] as usize,
            input,
            output,
            rot_in: fields[1] as usize,
            rot_out: fields[2] as usize,
            unit: f32::from_bits(fields[3]),
            a8: false,
        };
        ensure!(
            spec.valid() && streams.shape[1] == spec.words(),
            "invalid FITQ dimensions, rotation, unit or code for {p}"
        );
        for (name, n) in [("sign_in", input), ("sign_out", output)] {
            let t = tensor(name)?;
            ensure!(
                t.dtype == "I32" && t.shape == [n.div_ceil(32)],
                "invalid {p}.fitq_{name}"
            );
        }
        ensure!(
            scale.read_bytes()?.as_chunks::<2>().0.iter().all(|p| {
                let v = half::f16::from_le_bytes([p[0], p[1]]);
                v.is_finite() && v.to_f32() >= 0.
            }),
            "invalid {p}.fitq_s_row value"
        );
        tensors.get_mut(&format!("{p}.fitq_streams")).unwrap().fitq = Some(spec.into());
        let count = input as f64 * output as f64;
        weights += count;
        bits += count * RATES[spec.code] as f64 / 2.;
    }
    Ok((modules, Some(bits / weights)))
}

/// A subgroup covers up to four adjacent positions in the expert-sorted permutation.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn qwen4_route_grid(rows: i32, allow_sorting: bool) -> Option<(i32, i32, i32)> {
    if rows <= 0 {
        return None;
    }
    let slots = rows.checked_mul(8)?;
    let group = if allow_sorting && rows >= 32 { 4 } else { 1 };
    Some((slots, group, (slots - 1) / group + 1))
}

/// Append one U32 expert stream. The byte span must match the declared shape;
/// its end must fit both the host byte index and MLX's signed word extent.
#[cfg(any(feature = "mlx", test, kani))]
fn stream_bank_end(start: usize, words: usize, source: [u64; 2]) -> Option<usize> {
    let bytes = words.checked_mul(4)?;
    if words == 0
        || !start.is_multiple_of(4)
        || source[1].checked_sub(source[0])? != u64::try_from(bytes).ok()?
    {
        return None;
    }
    let end = start.checked_add(bytes)?;
    i32::try_from(end / 4).ok()?;
    Some(end)
}

#[cfg(test)]
mod route_tests {
    use super::*;

    #[test]
    fn fitq_stream_bank_rejects_bad_extents() {
        assert_eq!(stream_bank_end(0, 3, [5, 17]), Some(12));
        assert_eq!(stream_bank_end(12, 1, [0, 4]), Some(16));
        for (start, words, source) in [
            (0, 0, [0, 0]),
            (1, 1, [0, 4]),
            (0, 1, [8, 7]),
            (0, 2, [1, 8]),
            (0, usize::MAX, [0, 4]),
            (usize::MAX - 3, 1, [0, 4]),
        ] {
            assert_eq!(stream_bank_end(start, words, source), None);
        }
        #[cfg(target_pointer_width = "64")]
        {
            let limit = i32::MAX as usize * 4;
            assert_eq!(stream_bank_end(limit - 4, 1, [3, 7]), Some(limit));
            assert_eq!(stream_bank_end(limit, 1, [3, 7]), None);
        }
    }

    #[test]
    fn fitq_qwen4_grid_boundaries() {
        assert_eq!(qwen4_route_grid(0, true), None);
        assert_eq!(qwen4_route_grid(-1, false), None);
        assert_eq!(qwen4_route_grid(31, true), Some((248, 1, 248)));
        assert_eq!(qwen4_route_grid(32, true), Some((256, 4, 64)));
        assert_eq!(qwen4_route_grid(32, false), Some((256, 1, 256)));
        assert!(qwen4_route_grid(i32::MAX / 8, true).is_some());
        assert_eq!(qwen4_route_grid(i32::MAX / 8 + 1, true), None);
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn fitq_stream_bank_appends_exactly_the_source_span() {
        let start = kani::any::<usize>();
        let words = kani::any::<usize>();
        let source = kani::any::<[u64; 2]>();
        let bytes = words as u128 * 4;
        let end = start as u128 + bytes;
        let valid = words != 0
            && start.is_multiple_of(4)
            && source[0] as u128 + bytes == source[1] as u128
            && end <= usize::MAX as u128
            && end / 4 <= i32::MAX as u128;
        let result = stream_bank_end(start, words, source);
        assert_eq!(result.is_some(), valid);
        if let Some(next) = result {
            assert!(next > start);
            assert_eq!(next as u128, end);
            assert_eq!((next - start) as u64, source[1] - source[0]);
            kani::cover!(start == 0, "first expert stream");
            kani::cover!(start > 0, "later stream with a nonzero word offset");
            kani::cover!(next / 4 == i32::MAX as usize, "largest MLX word extent");
        }
        kani::cover!(source[1] < source[0], "reversed source range rejected");
    }

    #[kani::proof]
    fn fitq_qwen4_route_grid_covers_every_slot_once() {
        let rows: i32 = kani::any();
        let allow_sorting = kani::any();
        let result = qwen4_route_grid(rows, allow_sorting);
        assert_eq!(result.is_some(), rows > 0 && rows <= i32::MAX / 8);
        if let Some((slots, group, tiles)) = result {
            assert_eq!(slots, rows * 8);
            assert_eq!(group == 4, allow_sorting && rows >= 32);
            assert!(group == 1 || group == 4);
            assert_eq!(tiles * group, slots);
            let slot: i32 = kani::any();
            if (0..slots).contains(&slot) {
                let tile = slot / group;
                assert!(tile < tiles);
                assert_eq!(tile * group + slot % group, slot);
            }
            kani::cover!(rows == 1, "single decode token");
            kani::cover!(rows == 31, "last unsorted batch");
            kani::cover!(rows == 32 && group == 4, "first sorted batch");
            kani::cover!(rows >= 32 && group == 1, "reference dispatch");
            kani::cover!(rows == i32::MAX / 8, "largest batch with addressable slots");
        }
    }

    #[kani::proof]
    fn fitq_packed_row_tail_stays_in_stride() {
        let input = usize::from(kani::any::<u16>()) * 32;
        let code = usize::from(kani::any::<u8>());
        let spec = Spec {
            kind: Kind::PackedRow,
            input,
            output: 1,
            code,
            rot_in: 1,
            rot_out: 1,
            unit: 1.,
            a8: false,
        };
        assert_eq!(spec.valid(), input > 0 && code < CODES.len());
        if !spec.valid() {
            return;
        }
        let stride = spec.row_words().unwrap();
        assert_eq!(stride, (input * RATES[code]).div_ceil(64));
        if let Some((word, mask)) = spec.padding_word() {
            assert!(word >= input / 256 * spec.words() && word < stride);
            assert_eq!(mask, 0xffff);
            assert!(matches!(code, 1 | 3));
            kani::cover!(code == 1, "monolithic partial word");
            kani::cover!(code == 3, "coarse partial word before the fine stream");
        } else {
            kani::cover!(input % 256 == 0, "complete rings");
            kani::cover!(input % 256 != 0, "aligned partial ring");
        }
    }
}
