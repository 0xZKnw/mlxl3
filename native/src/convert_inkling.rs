//! Reader for the stacked routed experts of the published Inkling-2-Mini checkpoint.
//! Keep the inspected shard descriptors and decode only one expert projection at a time.
use crate::checkpoint::TensorInfo;
use anyhow::{Context, Result, bail, ensure};
use std::{collections::BTreeMap, os::unix::fs::FileExt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertProjection {
    Gate,
    Up,
    Down,
}

impl ExpertProjection {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }

    fn rows(self) -> (usize, usize) {
        match self {
            Self::Gate => (0, 2),
            Self::Up => (1, 2),
            Self::Down => (0, 1),
        }
    }
}

#[derive(Clone)]
struct Stack {
    weight: TensorInfo,
    scale: TensorInfo,
    // NVFP4 alone stores these FP32 scale factors, one per expert.
    outer: Option<Vec<f32>>,
    columns: usize,
}

#[derive(Clone)]
pub struct ExpertBank {
    w13: Stack,
    w2: Stack,
}

impl ExpertBank {
    pub fn from_tensors(
        tensors: &BTreeMap<String, TensorInfo>,
        layer: usize,
        experts: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Self> {
        ensure!(
            experts > 0 && hidden > 0 && intermediate > 0,
            "empty expert bank"
        );
        let prefix = format!("model.llm.layers.{layer}.mlp.experts");
        let w13 = Stack::load(
            tensors,
            &format!("{prefix}.w13_weight"),
            experts,
            intermediate
                .checked_mul(2)
                .context("gate/up shape overflows")?,
            hidden,
        )?;
        let w2 = Stack::load(
            tensors,
            &format!("{prefix}.w2_weight"),
            experts,
            hidden,
            intermediate,
        )?;
        ensure!(
            w13.outer.is_some() == w2.outer.is_some(),
            "mixed source formats in {prefix}"
        );
        Ok(Self { w13, w2 })
    }

    /// Dense FP32, shape [intermediate, hidden] for gate/up or [hidden, intermediate] for down.
    pub fn read(&self, expert: usize, projection: ExpertProjection) -> Result<Vec<f32>> {
        let stack = if projection == ExpertProjection::Down {
            &self.w2
        } else {
            &self.w13
        };
        stack.read(expert, projection)
    }
}

fn e4m3(code: u8) -> f32 {
    let magnitude = code & 0x7f;
    if magnitude == 0x7f {
        return f32::NAN;
    }
    let exponent = magnitude >> 3;
    let mantissa = f32::from(magnitude & 7);
    let value = if exponent == 0 {
        mantissa / 512.0
    } else {
        (1.0 + mantissa / 8.0) * 2.0f32.powi(i32::from(exponent) - 7)
    };
    if code & 128 == 0 { value } else { -value }
}

const E2M1: [f32; 16] = [
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
];

/// The byte interval for an expert is relative to its own tensor's payload, never the shard.
fn expert_range(
    index: usize,
    experts: usize,
    stride: usize,
    total_bytes: usize,
) -> Option<(usize, usize)> {
    if index >= experts || stride == 0 {
        return None;
    }
    let offset = index.checked_mul(stride)?;
    (offset.checked_add(stride)? <= total_bytes).then_some((offset, stride))
}

fn expert_bytes(tensor: &TensorInfo, expert: usize) -> Result<Vec<u8>> {
    // Stack::load checked rank, dimensions and one-byte element dtype against the header.
    let stride = tensor.shape[1]
        .checked_mul(tensor.shape[2])
        .context("expert stride overflow")?;
    let size = usize::try_from(tensor.data_offsets[1] - tensor.data_offsets[0])?;
    let (offset, length) = expert_range(expert, tensor.shape[0], stride, size)
        .context("expert index outside tensor")?;
    let (file, start) = tensor.source()?;
    let mut bytes = vec![0; length];
    file.read_exact_at(
        &mut bytes,
        start
            .checked_add(u64::try_from(offset)?)
            .context("expert offset overflows")?,
    )?;
    Ok(bytes)
}

impl Stack {
    fn load(
        tensors: &BTreeMap<String, TensorInfo>,
        name: &str,
        experts: usize,
        rows: usize,
        columns: usize,
    ) -> Result<Self> {
        let get = |key: &str| {
            tensors
                .get(key)
                .with_context(|| format!("missing Inkling tensor {key}"))
        };
        let weight = get(name)?;
        let scale = get(&format!("{name}_scale"))?;
        let amax = tensors.get(&format!("{name}_amax"));
        let denominator = tensors.get(&format!("{name}_outer_scale_denominator"));
        let (packed, block, scale_dtype, outer) = match weight.dtype.as_str() {
            "U8" => {
                let amax = amax.with_context(|| format!("missing {name}_amax"))?;
                let denominator = denominator
                    .with_context(|| format!("missing {name}_outer_scale_denominator"))?;
                ensure!(
                    amax.dtype == "F32"
                        && amax.shape == [experts]
                        && denominator.dtype == "F32"
                        && (denominator.shape == [1] || denominator.shape.is_empty()),
                    "invalid FP32 outer scale shapes for {name}"
                );
                let bytes = denominator.read_bytes()?;
                let divisor = f32::from_le_bytes(
                    bytes
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("bad divisor length"))?,
                );
                ensure!(
                    divisor.is_finite() && divisor > 0.,
                    "invalid outer scale denominator for {name}"
                );
                let factors: Vec<f32> = amax
                    .read_bytes()?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b) / divisor)
                    .collect();
                ensure!(
                    factors.iter().all(|&x| x.is_finite() && x >= 0.),
                    "invalid expert amax for {name}"
                );
                (2, 16, "F8_E4M3", Some(factors))
            }
            "F8_E4M3" => {
                ensure!(
                    amax.is_none() && denominator.is_none(),
                    "unexpected NVFP4 metadata for {name}"
                );
                (1, 32, "U8", None)
            }
            other => bail!("unsupported Inkling expert dtype {other} on {name}"),
        };
        ensure!(
            columns.is_multiple_of(block)
                && weight.shape == [experts, rows, columns / packed]
                && scale.dtype == scale_dtype
                && scale.shape == [experts, rows, columns / block],
            "invalid Inkling weight or scale geometry for {name}"
        );
        Ok(Self {
            weight: weight.clone(),
            scale: scale.clone(),
            outer,
            columns,
        })
    }

    fn read(&self, expert: usize, projection: ExpertProjection) -> Result<Vec<f32>> {
        let codes = expert_bytes(&self.weight, expert)?;
        let scales = expert_bytes(&self.scale, expert)?;
        let (first, stride) = projection.rows();
        let scale_stride = self.scale.shape[2];
        let code_stride = self.weight.shape[2];
        let rows = self.weight.shape[1];
        let mut result = Vec::with_capacity(
            (rows / stride)
                .checked_mul(self.columns)
                .context("expert shape overflows")?,
        );
        let e4m3_table: [f32; 256] = std::array::from_fn(|b| e4m3(b as u8));
        for row in (first..rows).step_by(stride) {
            let codes = &codes[row * code_stride..(row + 1) * code_stride];
            let scales = &scales[row * scale_stride..(row + 1) * scale_stride];
            if let Some(outer) = &self.outer {
                for (&scale, block) in scales.iter().zip(codes.as_chunks::<8>().0) {
                    let scale = e4m3_table[usize::from(scale)];
                    ensure!(
                        scale.is_finite() && scale >= 0.,
                        "invalid NVFP4 block scale"
                    );
                    for &byte in block {
                        for nibble in [byte & 15, byte >> 4] {
                            result.push(E2M1[usize::from(nibble)] * scale * outer[expert]);
                        }
                    }
                }
            } else {
                for (&exponent, block) in scales.iter().zip(codes.as_chunks::<32>().0) {
                    ensure!(exponent != 255, "invalid MXFP8 block exponent");
                    let scale = 2.0f32.powi(i32::from(exponent) - 127);
                    for &byte in block {
                        result.push(e4m3_table[usize::from(byte)] * scale);
                    }
                }
            }
        }
        ensure!(
            result.iter().all(|x| x.is_finite()),
            "non-finite source expert projection"
        );
        Ok(result)
    }
}

#[cfg(kani)]
#[kani::proof]
fn inkling_expert_byte_range_cannot_cross_the_tensor() {
    let (index, experts, stride, bytes) = (kani::any(), kani::any(), kani::any(), kani::any());
    if let Some((start, len)) = expert_range(index, experts, stride, bytes) {
        assert!(index < experts && len == stride && len > 0);
        assert_eq!(index.checked_mul(stride), Some(start));
        assert!(start <= bytes && len <= bytes - start);
        kani::cover!(index > 0 && start + len == bytes && len > 0);
    } else {
        kani::cover!(experts == 0);
        kani::cover!(index >= experts && experts > 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::read_header;
    use serde_json::{Map, json};
    use std::io::Write;

    fn fixture(nvfp4: bool) -> (tempfile::TempDir, BTreeMap<String, TensorInfo>) {
        let root = tempfile::tempdir().unwrap();
        let file_path = root.path().join("model.safetensors");
        let mut header = Map::new();
        let mut data = Vec::new();
        let mut tensor = |key: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let start = data.len();
            data.extend_from_slice(bytes);
            let name = format!("model.llm.layers.0.mlp.experts.{key}");
            header.insert(
                name,
                json!({"dtype":dtype,"shape":shape,"data_offsets":[start,data.len()]}),
            );
        };
        for (stack, rows) in [("w13", 64), ("w2", 32)] {
            let key = format!("{stack}_weight");
            let mut weights = Vec::new();
            let mut scales = Vec::new();
            for expert in 0..2 {
                for row in 0..rows {
                    if nvfp4 {
                        // Low/high nibbles encode (1, -3) and (4, -0.5).
                        weights.extend(vec![if row % 2 == 0 { 0xD2 } else { 0x96 }; 16]);
                        scales.extend([0x38, 0x40]); // block multipliers 1 and 2
                    } else {
                        // E4M3 normal 1.5 or minimum subnormal, opposite signs between experts.
                        let code = if row % 2 == 0 { 0x3c } else { 1 };
                        weights.extend(vec![code | (expert << 7); 32]);
                        scales.push(if stack == "w2" { 128 } else { 126 });
                    }
                }
            }
            if nvfp4 {
                tensor(&key, "U8", &[2, rows, 16], &weights);
                tensor(&format!("{key}_scale"), "F8_E4M3", &[2, rows, 2], &scales);
                let amax: Vec<u8> = [2.0f32, 6.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                tensor(&format!("{key}_amax"), "F32", &[2], &amax);
                tensor(
                    &format!("{key}_outer_scale_denominator"),
                    "F32",
                    &[1],
                    &2.0f32.to_le_bytes(),
                );
            } else {
                tensor(&key, "F8_E4M3", &[2, rows, 32], &weights);
                tensor(&format!("{key}_scale"), "U8", &[2, rows, 1], &scales);
            }
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = std::fs::File::create(&file_path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&data).unwrap();
        (root, read_header(&file_path).unwrap())
    }

    #[test]
    fn original_stacks_decode_both_experts_and_gate_up_interleaving() {
        for nvfp4 in [true, false] {
            let (_dir, tensors) = fixture(nvfp4);
            let bank = ExpertBank::from_tensors(&tensors, 0, 2, 32, 32).unwrap();
            for expert in 0..2 {
                for projection in [
                    ExpertProjection::Gate,
                    ExpertProjection::Up,
                    ExpertProjection::Down,
                ] {
                    let matrix = bank.read(expert, projection).unwrap();
                    assert_eq!(matrix.len(), 32 * 32);
                    for row in 0..32 {
                        let odd = projection == ExpertProjection::Up
                            || (projection == ExpertProjection::Down && row % 2 == 1);
                        for col in 0..32 {
                            let expected = if nvfp4 {
                                let pair = if odd { [4., -0.5] } else { [1., -3.] };
                                pair[col % 2] * [1., 2.][col / 16] * [1., 3.][expert]
                            } else {
                                let scale = if projection == ExpertProjection::Down {
                                    2.
                                } else {
                                    0.5
                                };
                                (if odd { 1. / 512. } else { 1.5 }) * scale * [1., -1.][expert]
                            };
                            assert_eq!(matrix[row * 32 + col], expected);
                        }
                    }
                }
            }
            assert!(bank.read(2, ExpertProjection::Gate).is_err());
        }
    }

    #[test]
    fn invalid_scale_geometry_and_nonfinite_payload_are_rejected() {
        let (_dir, mut tensors) = fixture(true);
        let key = "model.llm.layers.0.mlp.experts.w13_weight_scale";
        let scale = tensors.get(key).unwrap();
        // Negative scale in the second block of the first packed row.
        let (file, offset) = scale.source().unwrap();
        assert!(file.metadata().unwrap().len() > offset + 1);
        let writer = std::fs::OpenOptions::new()
            .write(true)
            .open(&scale.file)
            .unwrap();
        writer.write_all_at(&[0xbf], offset + 1).unwrap();
        assert!(
            ExpertBank::from_tensors(&tensors, 0, 2, 32, 32)
                .unwrap()
                .read(0, ExpertProjection::Gate)
                .is_err()
        );
        let removed = tensors.remove(key).unwrap();
        assert!(ExpertBank::from_tensors(&tensors, 0, 2, 32, 32).is_err());
        let mut misplaced = removed;
        misplaced.shape.swap(0, 1);
        tensors.insert(key.to_owned(), misplaced);
        assert!(ExpertBank::from_tensors(&tensors, 0, 2, 32, 32).is_err());
    }

    #[test]
    fn fp8_extremes_and_expert_intervals() {
        assert_eq!(e4m3(0x7e), 448.);
        assert_eq!(e4m3(0xfe), -448.);
        assert_eq!(e4m3(0x80).to_bits(), (-0.0f32).to_bits());
        assert!(e4m3(0x7f).is_nan() && e4m3(0xff).is_nan());
        assert_eq!(expert_range(0, 0, 1, 0), None);
        assert_eq!(expert_range(1, 2, 3, 5), None);
        assert_eq!(
            expert_range(usize::MAX - 1, usize::MAX, 1, usize::MAX),
            Some((usize::MAX - 1, 1))
        );
    }
}
