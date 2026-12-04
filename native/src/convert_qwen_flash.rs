//! On-disk BF16 expert matrices of Qwen3.8-Flash-Next. A gate/up stack
//! contains the complete gate matrix followed by the complete up matrix per
//! expert. Only the requested projection is read from the inspected handle.
#[path = "flash_plain_ngrams.rs"]
mod ngrams;
pub use ngrams::PlainNgrams;
#[cfg(feature = "mlx")]
pub(crate) use ngrams::{EMBEDDING_GROUP, TrellisEmbedding};

use crate::checkpoint::TensorInfo;
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, os::unix::fs::FileExt};

/// Select the bounded-memory text loader for new Flash conversions.
pub const TEXT_RUNTIME: &str = "qwen4_exp_exl3_v1";

/// Supported uniform widths, with no rounding of fractional budgets.
pub fn uniform_bits(bits: f64) -> Option<u32> {
    match bits {
        2.0 => Some(2),
        4.0 => Some(4),
        6.0 => Some(6),
        _ => None,
    }
}

fn resolve_mtp_layers(direct: Option<u64>, nested: Option<u64>) -> Option<usize> {
    let count = direct.or(nested).unwrap_or(0);
    (count <= 1 && nested.is_none_or(|n| n == count)).then_some(count as usize)
}

/// Read both published spellings of the MTP depth. A missing MTP section is valid.
pub fn mtp_layers(text: &serde_json::Value) -> Result<usize> {
    let number = |value: Option<&serde_json::Value>| -> Result<Option<u64>> {
        value
            .map(|n| n.as_u64().context("invalid Flash MTP layer count"))
            .transpose()
    };
    let direct = number(text.get("mtp_num_hidden_layers"))?;
    let nested = number(text["mtp"].get("num_hidden_layers"))?;
    resolve_mtp_layers(direct, nested).context("inconsistent or unsupported Flash MTP layer count")
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExpertProjection {
    Down,
    Gate,
    Up,
}

impl ExpertProjection {
    /// Physical order within a single SSD record.
    pub const ORDER: [Self; 3] = [Self::Down, Self::Gate, Self::Up];

    pub fn name(self) -> &'static str {
        match self {
            Self::Down => "down_proj",
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
        }
    }

    pub fn shape(self, hidden: usize, intermediate: usize) -> [usize; 2] {
        match self {
            Self::Down => [hidden, intermediate],
            _ => [intermediate, hidden],
        }
    }
}

#[derive(Clone)]
pub struct ExpertBank {
    gate_up: TensorInfo,
    down: TensorInfo,
    experts: usize,
    matrix_bytes: usize,
}

fn projection_range(
    expert: usize,
    count: usize,
    size: usize,
    projection: ExpertProjection,
) -> Option<(usize, usize)> {
    if expert >= count || size == 0 {
        return None;
    }
    let index = match projection {
        ExpertProjection::Down => expert,
        ExpertProjection::Gate => expert.checked_mul(2)?,
        ExpertProjection::Up => expert.checked_mul(2)?.checked_add(1)?,
    };
    let start = size.checked_mul(index)?;
    Some((start, start.checked_add(size)?))
}

impl ExpertBank {
    pub fn from_tensors(
        tensors: &BTreeMap<String, TensorInfo>,
        prefix: &str,
        experts: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Self> {
        ensure!(
            experts > 0 && hidden > 0 && intermediate > 0,
            "empty Flash expert dimensions"
        );
        let get = |suffix: &str, shape: [usize; 3]| -> Result<TensorInfo> {
            let key = format!("{prefix}.{suffix}");
            let t = tensors
                .get(&key)
                .with_context(|| format!("missing {key}"))?;
            ensure!(
                t.dtype == "BF16" && t.shape == shape,
                "{key}: expected BF16 {shape:?}, found {} {:?}",
                t.dtype,
                t.shape
            );
            Ok(t.clone())
        };
        let both = intermediate
            .checked_mul(2)
            .context("gate/up row count overflow")?;
        Ok(Self {
            gate_up: get("gate_up_proj", [experts, both, hidden])?,
            down: get("down_proj", [experts, hidden, intermediate])?,
            experts,
            matrix_bytes: hidden
                .checked_mul(intermediate)
                .and_then(|n| n.checked_mul(2))
                .context("expert matrix size overflow")?,
        })
    }

    pub fn read(&self, expert: usize, projection: ExpertProjection) -> Result<Vec<f32>> {
        let info = if projection == ExpertProjection::Down {
            &self.down
        } else {
            &self.gate_up
        };
        let (start, end) = projection_range(expert, self.experts, self.matrix_bytes, projection)
            .context("invalid Flash expert range")?;
        let (file, base) = info.source()?;
        ensure!(
            (end as u64) <= info.data_offsets[1] - info.data_offsets[0],
            "Flash expert exceeds source tensor"
        );
        let offset = base
            .checked_add(start as u64)
            .context("invalid expert file offset")?;
        let mut bytes = vec![0; self.matrix_bytes];
        file.read_exact_at(&mut bytes, offset)?;
        let values = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_le_bytes(*b).to_f32())
            .collect::<Vec<_>>();
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite Flash expert {expert} {projection:?}"
        );
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn accepts_only_the_three_exact_flash_widths() {
        for bits in [2, 4, 6] {
            assert_eq!(uniform_bits(f64::from(bits)), Some(bits));
        }
        for value in [2.01, 3.0, 3.99, 5.0, 7.0, 8.0, f64::INFINITY, f64::NAN] {
            assert_eq!(uniform_bits(value), None);
        }
    }

    #[test]
    fn resolves_mtp_depth_for_capture_and_export() -> Result<()> {
        use serde_json::json;
        assert_eq!(mtp_layers(&json!({}))?, 0);
        assert_eq!(mtp_layers(&json!({"mtp_num_hidden_layers": 0}))?, 0);
        assert_eq!(mtp_layers(&json!({"mtp_num_hidden_layers": 1}))?, 1);
        assert_eq!(mtp_layers(&json!({"mtp": {"num_hidden_layers": 1}}))?, 1);
        assert_eq!(
            mtp_layers(&json!({"mtp_num_hidden_layers": 1, "mtp": {"num_hidden_layers": 1}}))?,
            1
        );
        for invalid in [
            json!({"mtp_num_hidden_layers": 0, "mtp": {"num_hidden_layers": 1}}),
            json!({"mtp_num_hidden_layers": -1}),
            json!({"mtp": {"num_hidden_layers": "1"}}),
            json!({"mtp_num_hidden_layers": 2}),
        ] {
            assert!(mtp_layers(&invalid).is_err());
        }
        Ok(())
    }

    #[test]
    fn splits_fused_bf16_experts_without_reading_neighbours() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("model.safetensors");
        let header = serde_json::json!({
            "bank.gate_up_proj":{"dtype":"BF16","shape":[2,4,3],"data_offsets":[0,48]},
            "bank.down_proj":{"dtype":"BF16","shape":[2,3,2],"data_offsets":[48,72]}
        })
        .to_string();
        let mut out = std::fs::File::create(&file)?;
        out.write_all(&(header.len() as u64).to_le_bytes())?;
        out.write_all(header.as_bytes())?;
        for i in 0..36 {
            out.write_all(&half::bf16::from_f32(i as f32).to_le_bytes())?;
        }
        drop(out);
        let mut map = crate::checkpoint::read_header(&file)?;
        let bank = ExpertBank::from_tensors(&map, "bank", 2, 3, 2)?;
        for (expert, projection, expected) in [
            (0, ExpertProjection::Gate, 0),
            (0, ExpertProjection::Up, 6),
            (0, ExpertProjection::Down, 24),
            (1, ExpertProjection::Gate, 12),
            (1, ExpertProjection::Up, 18),
            (1, ExpertProjection::Down, 30),
        ] {
            assert_eq!(
                bank.read(expert, projection)?,
                (expected..expected + 6)
                    .map(|v| v as f32)
                    .collect::<Vec<_>>()
            );
        }
        assert!(bank.read(2, ExpertProjection::Up).is_err());
        let bad = map.get_mut("bank.down_proj").unwrap();
        bad.shape.swap(1, 2);
        assert!(ExpertBank::from_tensors(&map, "bank", 2, 3, 2).is_err());
        Ok(())
    }
}

#[cfg(kani)]
#[kani::proof]
fn flash_uniform_budgets_are_exact_and_match_packed_tiles() {
    let budget: f64 = kani::any();
    let width = uniform_bits(budget);
    assert_eq!(width.is_some(), [2.0, 4.0, 6.0].contains(&budget));
    if let Some(bits) = width {
        assert_eq!(f64::from(bits), budget);
        let tiles = usize::from(kani::any::<u8>());
        let words = crate::contracts::packed_words(tiles * 256, bits as usize).unwrap();
        assert_eq!(words * 16, tiles * 256 * bits as usize);
        kani::cover!(bits == 2 && tiles > 0);
        kani::cover!(bits == 4 && tiles > 0);
        kani::cover!(bits == 6 && tiles > 0);
    }
    kani::cover!(width.is_none());
}

#[cfg(kani)]
#[kani::proof]
fn flash_mtp_declarations_agree_on_supported_depth() {
    let direct: Option<u64> = kani::any();
    let nested: Option<u64> = kani::any();
    let result = resolve_mtp_layers(direct, nested);
    let valid = direct.is_none_or(|n| n <= 1)
        && nested.is_none_or(|n| n <= 1)
        && (direct.is_none() || nested.is_none() || direct == nested);
    assert_eq!(result.is_some(), valid);
    if let Some(depth) = result {
        assert!(depth <= 1);
        assert_eq!(depth == 1, direct == Some(1) || nested == Some(1));
    }
    kani::cover!(direct.is_none() && nested == Some(1));
    kani::cover!(direct == Some(0) && nested == Some(1));
}

#[cfg(kani)]
#[kani::proof]
fn flash_source_expert_slice_is_a_complete_projection() {
    let count = usize::from(kani::any::<u8>());
    let expert = usize::from(kani::any::<u8>());
    let size = usize::from(kani::any::<u16>());
    // Each interval is exactly one matrix. The fused bank dedicates consecutive
    // slots 2*expert and 2*expert+1 to gate and up, so these exact endpoints
    // also establish that neither slice crosses into the next expert.
    let expected = |slot: usize| {
        (expert < count && size > 0).then(|| {
            let first = size * slot;
            (first, first + size)
        })
    };
    let down = projection_range(expert, count, size, ExpertProjection::Down);
    let gate = projection_range(expert, count, size, ExpertProjection::Gate);
    let up = projection_range(expert, count, size, ExpertProjection::Up);
    assert_eq!(down, expected(expert));
    assert_eq!(gate, expected(2 * expert));
    assert_eq!(up, expected(2 * expert + 1));
    kani::cover!(expert > 0 && down.is_some());
    kani::cover!(expert > 0 && gate.is_some());
    kani::cover!(expert > 0 && up.is_some());
    kani::cover!(down.is_none() && gate.is_none() && up.is_none());
}
