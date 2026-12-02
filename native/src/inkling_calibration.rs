//! An unpublished F16 safetensors file for routed calibration. Slots are fixed
//! when the file is opened; a cold expert cannot disappear from the inventory.
//! Reservoir sampling lets later loop visits contribute after the first visit
//! has already filled an expert. One expert's incoming rows are held at a time.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{io::Write, os::unix::fs::FileExt, path::Path};
use tempfile::NamedTempFile;

#[derive(Clone, Copy, Deserialize)]
pub(crate) struct Layout {
    pub num_hidden_layers: usize,
    pub n_routed_experts: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
}

#[derive(Default)]
struct Record {
    /// Absolute file offsets of gate, up and down activation matrices.
    starts: [u64; 3],
    seen: u64,
    rng: u64,
}

pub(crate) struct CaptureFile {
    temp: NamedTempFile,
    layout: Layout,
    rows: usize,
    records: Vec<Record>,
    keys: Vec<String>,
}

fn row_offset(start: u64, width: u64, row: u64, rows: u64) -> Option<u64> {
    if width == 0 || row >= rows {
        return None;
    }
    start.checked_add(width.checked_mul(2)?.checked_mul(row)?)
}

impl CaptureFile {
    pub fn create(output: &Path, layout: Layout, rows: usize) -> Result<Self> {
        ensure!(
            rows > 0
                && layout.num_hidden_layers > 0
                && layout.n_routed_experts > 0
                && layout.hidden_size > 0
                && layout.intermediate_size > 0,
            "empty Inkling calibration layout"
        );
        let mut temp = NamedTempFile::new_in(output.parent().context("missing output parent")?)?;
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), serde_json::json!({
            "engine": "mlxl3 capture-calibration", "model_type": "inkling2_loop",
            "sampling": "deterministic reservoir of routed rows across token sequences and loop visits"
        }));
        let mut offset = 0u64;
        let mut records = Vec::new();
        let mut keys = Vec::new();
        for layer in 0..layout.num_hidden_layers {
            for expert in 0..layout.n_routed_experts {
                let mut record = Record {
                    rng: (records.len() as u64).wrapping_add(1),
                    ..Record::default()
                };
                for (i, (projection, width)) in [
                    ("gate_proj", layout.hidden_size),
                    ("up_proj", layout.hidden_size),
                    ("down_proj", layout.intermediate_size),
                ]
                .iter()
                .enumerate()
                {
                    let bytes = (rows as u64)
                        .checked_mul(*width as u64)
                        .and_then(|n| n.checked_mul(2))
                        .context("calibration size overflow")?;
                    let end = offset
                        .checked_add(bytes)
                        .context("calibration offset overflow")?;
                    let name =
                        format!("model.llm.layers.{layer}.mlp.experts.{expert}.{projection}");
                    header.insert(name.clone(), serde_json::json!({"dtype":"F16", "shape":[rows, width], "data_offsets":[offset,end]}));
                    keys.push(name);
                    record.starts[i] = offset;
                    offset = end;
                }
                records.push(record);
            }
        }
        let mut header = serde_json::to_vec(&header)?;
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let header_len = u64::try_from(header.len())?;
        let base = header_len
            .checked_add(8)
            .context("calibration header overflow")?;
        let total = base
            .checked_add(offset)
            .context("calibration file size overflow")?;
        temp.write_all(&header_len.to_le_bytes())?;
        temp.write_all(&header)?;
        temp.as_file().set_len(total)?;
        for record in &mut records {
            for start in &mut record.starts {
                *start += base;
            }
        }
        Ok(Self {
            temp,
            layout,
            rows,
            records,
            keys,
        })
    }

    pub fn complete(&self) -> bool {
        self.records.iter().all(|e| e.seen >= self.rows as u64)
    }

    pub fn record(
        &mut self,
        layer: usize,
        expert: usize,
        inputs: &[u8],
        down: &[u8],
    ) -> Result<()> {
        let layout = self.layout;
        ensure!(
            layer < layout.num_hidden_layers && expert < layout.n_routed_experts,
            "unknown calibration expert"
        );
        let key = layer * layout.n_routed_experts + expert;
        let record = &mut self.records[key];
        let input_bytes = layout
            .hidden_size
            .checked_mul(2)
            .context("invalid input width")?;
        let down_bytes = layout
            .intermediate_size
            .checked_mul(2)
            .context("invalid down width")?;
        let n = inputs.len() / input_bytes;
        ensure!(
            n > 0
                && inputs.len().is_multiple_of(input_bytes)
                && n.checked_mul(down_bytes) == Some(down.len()),
            "expert calibration shape mismatch"
        );
        ensure!(
            inputs
                .as_chunks::<2>()
                .0
                .iter()
                .chain(down.as_chunks::<2>().0.iter())
                .all(|b| half::f16::from_le_bytes(*b).is_finite()),
            "nonfinite calibration in layer {layer}, expert {expert}"
        );
        for (input, down) in inputs
            .chunks_exact(input_bytes)
            .zip(down.chunks_exact(down_bytes))
        {
            let prev = record.seen;
            record.seen = prev
                .checked_add(1)
                .context("expert calibration count overflow")?;
            let slot = if prev < self.rows as u64 {
                prev
            } else {
                // Algorithm R, independent reproducible stream per expert.
                let mut rng = record.rng;
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                record.rng = rng;
                rng.wrapping_mul(0x2545_f491_4f6c_dd1d) % record.seen
            };
            if slot < self.rows as u64 {
                for (start, bytes) in record.starts.iter().zip([input, input, down]) {
                    let offset =
                        row_offset(*start, (bytes.len() / 2) as u64, slot, self.rows as u64)
                            .context("invalid calibration slot")?;
                    self.temp.as_file().write_all_at(bytes, offset)?;
                }
            }
        }
        Ok(())
    }

    pub fn finish(self, output: &Path) -> Result<(Vec<String>, u64)> {
        let mut missing = self
            .records
            .iter()
            .enumerate()
            .filter(|(_, r)| r.seen < self.rows as u64);
        if let Some((index, record)) = missing.next() {
            anyhow::bail!(
                "too few routed rows for {} Inkling experts; layer {}, expert {} received {} of {}. Supply a longer, more varied calibration text or raise --max-seqs",
                1 + missing.count(),
                index / self.layout.n_routed_experts,
                index % self.layout.n_routed_experts,
                record.seen,
                self.rows
            );
        }
        let min_seen = self
            .records
            .iter()
            .map(|r| r.seen)
            .min()
            .context("empty calibration")?;
        self.temp.as_file().sync_all()?;
        self.temp
            .persist_noclobber(output)
            .map_err(|error| error.error)
            .with_context(|| format!("cannot publish {}", output.display()))?;
        Ok((self.keys, min_seen))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn bytes(rows: &[f32]) -> Vec<u8> {
        rows.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    }
    #[test]
    fn disk_capture_is_routed_complete_and_atomic() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rows.safetensors");
        let layout = Layout {
            num_hidden_layers: 1,
            n_routed_experts: 2,
            hidden_size: 2,
            intermediate_size: 1,
        };
        let mut cold = CaptureFile::create(&path, layout, 2)?;
        cold.record(0, 0, &bytes(&[2., 3., 5., 7.]), &bytes(&[11., 13.]))?;
        assert!(!cold.complete());
        assert!(
            cold.finish(&path)
                .unwrap_err()
                .to_string()
                .contains("expert 1 received 0 of 2")
        );
        assert!(!path.exists());
        let mut c = CaptureFile::create(&path, layout, 2)?;
        for expert in 0..2 {
            let v = expert as f32 * 42.;
            c.record(
                0,
                expert,
                &bytes(&[2. + v, 3., 5., 7.]),
                &bytes(&[11., 13. + v]),
            )?;
        }
        assert!(c.complete());
        assert!(c.record(1, 0, &[0; 4], &[0; 2]).is_err());
        assert!(c.record(0, 0, &[0; 4], &[0; 4]).is_err());
        assert!(
            c.record(0, 0, &bytes(&[0., f32::INFINITY]), &[0; 2])
                .is_err()
        );
        assert_eq!(c.finish(&path)?.1, 2);
        let header = crate::checkpoint::read_header(&path)?;
        assert_eq!(header.len(), 6);
        for expert in 0..2 {
            let key = format!("model.llm.layers.0.mlp.experts.{expert}");
            let v = expert as f32 * 42.;
            for projection in ["gate_proj", "up_proj"] {
                assert_eq!(
                    header[&format!("{key}.{projection}")].read_bytes()?,
                    bytes(&[2. + v, 3., 5., 7.])
                );
            }
            assert_eq!(
                header[&format!("{key}.down_proj")].read_bytes()?,
                bytes(&[11., 13. + v])
            );
        }
        Ok(())
    }

    #[test]
    fn later_loop_visits_contribute_without_unpairing_rows() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rows.safetensors");
        let layout = Layout {
            num_hidden_layers: 1,
            n_routed_experts: 1,
            hidden_size: 1,
            intermediate_size: 1,
        };
        let mut c = CaptureFile::create(&path, layout, 4)?;
        for i in 0..32 {
            c.record(0, 0, &bytes(&[i as f32]), &bytes(&[(64 + i) as f32]))?;
        }
        assert_eq!(c.finish(&path)?.1, 32);
        let tensors = crate::checkpoint::read_header(&path)?;
        let get = |projection: &str| -> Result<Vec<f32>> {
            Ok(
                tensors[&format!("model.llm.layers.0.mlp.experts.0.{projection}")]
                    .read_bytes()?
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| half::f16::from_le_bytes(*p).to_f32())
                    .collect(),
            )
        };
        let gate = get("gate_proj")?;
        assert!(gate.iter().any(|&v| v >= 4.));
        assert_eq!(gate, get("up_proj")?);
        assert_eq!(
            gate.iter().map(|x| x + 64.).collect::<Vec<_>>(),
            get("down_proj")?
        );
        Ok(())
    }
}

#[cfg(kani)]
mod proofs {
    #[kani::proof]
    fn inkling_capture_slots_use_the_correct_byte_range() {
        let start = kani::any::<u64>();
        let width = u64::from(kani::any::<u8>());
        let row = u64::from(kani::any::<u8>());
        let limit = u64::from(kani::any::<u8>());
        let result = super::row_offset(start, width, row, limit);
        let distance = 2 * width * row;
        assert_eq!(
            result.is_some(),
            width > 0 && row < limit && start <= u64::MAX - distance
        );
        if let Some(value) = result {
            assert_eq!(value - start, distance);
        }
        kani::cover!(row == 0 && result.is_some());
        kani::cover!(row >= limit && result.is_none());
        kani::cover!(row < limit && width > 0 && result.is_none());
    }
}
