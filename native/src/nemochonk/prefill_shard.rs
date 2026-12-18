// SPDX-License-Identifier: GPL-3.0-or-later
// One immutable table per routed layer on the loaded model. The file is the
// same open handle used by checkpoint::read_shard, even after a path rename.
struct NanoShard {
    file: std::sync::Arc<fs::File>,
    bytes: u32,
    modified: std::time::SystemTime,
    // Absolute byte offsets in the order of the native Expert structure,
    // followed by the W2 tile rate and a reserved word.
    experts: Box<[[u32; 8]]>,
}

// The exact Metal expert has no optional bias or alternate codebook.
// Validate format support here. NanoShard::inspect still validates the
// complete partition and all markers on the pinned file before dispatch.
fn nano_expert_tensor(name: &str, t: &TensorInfo) -> bool {
    let Some((projection, part)) = name.rsplit_once('.') else {
        return false;
    };
    let up = projection.ends_with(".w1");
    if !up && !projection.ends_with(".w2") {
        return false;
    }
    match part {
        "trellis" if up => t.dtype == "I16" && nano_exact_trellis(true, &t.shape),
        "trellis" => t.dtype == "I16" && nano_exact_trellis(false, &t.shape),
        "suh" => t.dtype == "F16" && t.shape == [if up { LATENT } else { INNER }],
        "svh" => t.dtype == "F16" && t.shape == [if up { INNER } else { LATENT }],
        "mcg" => t.dtype == "I32" && t.shape.is_empty(),
        _ => false,
    }
}

// Use the very same Arc identity as NanoShard::inspect. All handles are
// held by the checkpoint throughout this pass. The addresses are only keys.
fn nano_expert_banks(tensors: &BTreeMap<String, TensorInfo>) -> bool {
    let mut banks = [None; PATTERN.len()];
    let mut shared = Vec::new();
    let mut counts = [0usize; PATTERN.len()];
    let decimal = |text: &str| {
        if text.starts_with('+') || (text.len() > 1 && text.starts_with('0')) {
            return None;
        }
        text.parse::<usize>().ok()
    };
    for (name, tensor) in tensors {
        let handle = tensor
            .handle
            .as_ref()
            .map(|f| std::sync::Arc::as_ptr(f).addr());
        if let Some((prefix, suffix)) = name.split_once(".experts.") {
            let Some((id, projection)) = suffix.split_once('.') else {
                return false;
            };
            if decimal(id).is_none_or(|id| id >= EXPERTS)
                || !matches!(projection.split_once('.'),Some(("w1" | "w2", part)) if !part.contains('.'))
            {
                return false;
            }
            let layer = prefix.strip_prefix("layers.").and_then(decimal);
            let (Some(i), Some(file)) = (layer, handle) else {
                return false;
            };
            if !accept_nano_bank(&mut banks, i, file)
                || !nano_expert_tensor(name, tensor)
                || !nano_native_span(
                    tensor.payload_offset,
                    tensor.data_offsets,
                    tensor.dtype == "I32",
                )
            {
                return false;
            }
            // The key set bounds this counter. The layer index was just checked.
            counts[i] += 1;
        } else if let Some(file) = handle {
            shared.push(file);
        }
    }
    counts.into_iter().all(|n| n == 0 || n == EXPERTS * 8)
        && !shared.into_iter().any(|id| banks.contains(&Some(id)))
}

impl Weights {
    fn nano_shard(&self, layer: usize) -> Result<&NanoShard> {
        let slot = self.nano_shards.get(layer).context("invalid Nano layer")?;
        let shard = match slot.get() {
            Some(shard) => shard,
            None => {
                let table = NanoShard::inspect(&self.checkpoint.tensors, layer)?;
                slot.get_or_init(|| table)
            }
        };
        let now = shard.file.metadata()?;
        ensure!(
            now.len() == u64::from(shard.bytes) && now.modified()? == shard.modified,
            "Nano expert shard changed at layer {layer}"
        );
        Ok(shard)
    }
}

impl NanoShard {
    fn inspect(tensors: &BTreeMap<String, TensorInfo>, layer: usize) -> Result<Self> {
        use crate::contracts::{absolute_data_range, tensor_bytes, valid_data_range};
        use std::{os::unix::fs::FileExt, sync::Arc};

        let first = tensors
            .get(&format!("layers.{layer}.experts.0.w1.trellis"))
            .context("missing Nano expert shard")?;
        let file = first
            .handle
            .as_ref()
            .context("missing inspected Nano file")?;
        let metadata = file.metadata()?;
        let bytes = u32::try_from(metadata.len()).context("Nano shard exceeds 32-bit offsets")?;
        let base = first.payload_offset;
        ensure!(
            metadata.is_file()
                && (16..=8 + (8 << 20)).contains(&base)
                && base.is_multiple_of(8)
                && base <= metadata.len(),
            "invalid Nano expert header size"
        );
        let mut header = [0; 8];
        file.read_exact_at(&mut header, 0)?;
        ensure!(
            u64::from_le_bytes(header) == base - 8,
            "changed Nano header size"
        );

        let same_file = |t: &TensorInfo| t.handle.as_ref().is_some_and(|f| Arc::ptr_eq(file, f));
        // Every tensor pins the file. The 4096 distinct expected keys checked
        // below account for that many strong refs. Only scan the full index if
        // extra references could hide additional (even zero-length) tensors.
        if Arc::strong_count(file) > EXPERTS * 8 {
            ensure!(
                tensors.values().filter(|t| same_file(t)).count() == EXPERTS * 8,
                "expected an expert-only Nano shard"
            );
        }

        let mut spans = Vec::with_capacity(EXPERTS * 8);
        let mut markers = Vec::with_capacity(EXPERTS * 2);
        let mut experts = Vec::with_capacity(EXPERTS);
        for id in 0..EXPERTS {
            let prefix = format!("layers.{layer}.experts.{id}");
            let get = |suffix: &str| {
                tensors
                    .get(&format!("{prefix}.{suffix}"))
                    .with_context(|| format!("missing {prefix}.{suffix}"))
            };
            let mut offset = |suffix: &str, dtype: &str, shape: &[usize]| -> Result<u32> {
                let t = get(suffix)?;
                ensure!(
                    same_file(t)
                        && t.payload_offset == base
                        && t.dtype == dtype
                        && t.shape == shape,
                    "invalid Nano tensor {prefix}.{suffix}"
                );
                let len = tensor_bytes(shape, checkpoint::dtype_size(dtype)?)
                    .context("Nano tensor size overflow")?;
                let [start, end] =
                    absolute_data_range(base, t.data_offsets).context("Nano offset overflow")?;
                ensure!(
                    valid_data_range(start, end, metadata.len(), len)
                        && start.is_multiple_of(if dtype == "I32" { 4 } else { 8 }),
                    "invalid Nano span {prefix}.{suffix}"
                );
                spans.push((start, end));
                Ok(u32::try_from(start)?)
            };
            let k = match get("w2.trellis")?.shape.as_slice() {
                [256, 48, 16] => 1,
                [256, 48, 32] => 2,
                _ => anyhow::bail!("invalid Nano W2 layout at {prefix}"),
            };
            markers.push(offset("w1.mcg", "I32", &[])?);
            markers.push(offset("w2.mcg", "I32", &[])?);
            experts.push([
                offset("w1.trellis", "I16", &[48, 256, 32])?,
                offset("w2.trellis", "I16", &[256, 48, 16 * k])?,
                offset("w1.suh", "F16", &[768])?,
                offset("w1.svh", "F16", &[4096])?,
                offset("w2.suh", "F16", &[4096])?,
                offset("w2.svh", "F16", &[768])?,
                k as u32,
                0,
            ]);
        }
        // Parallel readers write to the original offsets in a shared buffer.
        // Recheck the partition even if the caller supplied a modified index.
        spans.sort_unstable();
        let mut cursor = base;
        for (start, end) in spans {
            ensure!(start == cursor, "gap or overlap in Nano expert shard");
            cursor = end;
        }
        ensure!(
            cursor == metadata.len(),
            "trailing data in Nano expert shard"
        );

        // Check every multiplier, including modules omitted by a sidecar.
        // The usual export stores them together, requiring just one read.
        markers.sort_unstable();
        let mut words = [0u8; EXPERTS * 8];
        for run in markers.chunk_by(|a, b| b - a == 4) {
            let values = &mut words[..run.len() * 4];
            file.read_exact_at(values, u64::from(run[0]))?;
            ensure!(
                values
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|v| u32::from_le_bytes(*v) == 0xcbac1fed),
                "invalid Nano MCG multiplier"
            );
        }
        Ok(Self {
            file: Arc::clone(file),
            bytes,
            modified: metadata.modified()?,
            experts: experts.into_boxed_slice(),
        })
    }
}

#[cfg(test)]
mod nano_shard_tests {
    use super::*;
    use std::{io::Write, os::unix::fs::FileExt};

    // Sparse file. Materialize only the header and MCG words. Put scales in
    // reverse order and alternate K1/K2, independently of native table order.
    fn fixture(path: &Path) -> Result<Weights> {
        layout(path, false, 0)
    }

    fn layout(path: &Path, unaligned: bool, padding: usize) -> Result<Weights> {
        let mut header = serde_json::Map::new();
        let mut end = 0u64;
        let mut add = |id: usize, suffix: &str, dtype: &str, shape: &[usize], bytes: u64| {
            let start = end;
            end += bytes;
            header.insert(
                format!("layers.5.experts.{id}.{suffix}"),
                json!({"dtype":dtype,"shape":shape,"data_offsets":[start,end]}),
            );
        };
        for id in 0..EXPERTS {
            add(id, "w1.mcg", "I32", &[], 4);
            if !unaligned || id != EXPERTS - 1 {
                add(id, "w2.mcg", "I32", &[], 4);
            }
        }
        for id in 0..EXPERTS {
            let k = 1 + id % 2;
            add(id, "w2.svh", "F16", &[768], 1536);
            if unaligned && id == 0 {
                add(EXPERTS - 1, "w2.mcg", "I32", &[], 4);
            }
            add(id, "w2.suh", "F16", &[4096], 8192);
            add(id, "w1.svh", "F16", &[4096], 8192);
            add(id, "w1.suh", "F16", &[768], 1536);
            add(id, "w1.trellis", "I16", &[48, 256, 32], 786432);
            add(
                id,
                "w2.trellis",
                "I16",
                &[256, 48, 16 * k],
                393216 * k as u64,
            );
        }
        let mut json = serde_json::to_vec(&header)?;
        json.resize(json.len().next_multiple_of(8).max(padding), b' ');
        let mut file = fs::File::create(path)?;
        file.write_all(&(json.len() as u64).to_le_bytes())?;
        file.write_all(&json)?;
        let word = 0xcbac1fedu32.to_le_bytes();
        file.write_all(&word.repeat(2 * EXPERTS - usize::from(unaligned)))?;
        if unaligned {
            file.write_all_at(&word, 8 + json.len() as u64 + 4092 + 1536)?;
        }
        let size_bytes = 8 + json.len() as u64 + end;
        file.set_len(size_bytes)?;
        let (mut checkpoint, _) = sparse_nano_checkpoint("BF16")?;
        checkpoint.tensors.extend(checkpoint::read_header(path)?);
        Weights::load(checkpoint)
    }

    #[test]
    fn exact_layout_respects_alignment_and_header_limit() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut results = Vec::new();
        for (unaligned, padding) in [(false, 8 << 20), (false, (8 << 20) + 8), (true, 0)] {
            let path = dir
                .path()
                .join(format!("part-{unaligned}-{padding}.safetensors"));
            let w = layout(&path, unaligned, padding)?;
            let info = &w.checkpoint.tensors["layers.5.experts.0.w2.svh"];
            let data = info.read_bytes()?;
            assert_eq!(data, vec![0; 1536]);
            assert_eq!(
                w.checkpoint.tensors["layers.5.experts.511.w2.mcg"].read_bytes()?,
                0xcbac1fedu32.to_le_bytes()
            );
            let compatible = !unaligned && padding <= 8 << 20;
            assert_eq!(w.nano_shard(5).is_ok(), compatible);
            results.push(w.exact_expert_layout);
        }
        assert_eq!(results, [true, false, false]);
        Ok(())
    }

    #[test]
    fn exact_layout_checks_expert_keys_on_other_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for layer in [1, 2] {
            for suffix in ["bias", "mul1"] {
                let w = fixture(&dir.path().join("model.safetensors"))?;
                assert!(w.exact_expert_layout);
                let mut cp = w.checkpoint;
                let name = format!("layers.5.experts.511.w{layer}.{suffix}");
                let size = if layer == 1 { INNER } else { LATENT };
                let (dtype, shape, len) = if suffix == "bias" {
                    ("F16", vec![size], size * 2)
                } else {
                    ("I32", vec![], 4)
                };
                let mut extra = tempfile::NamedTempFile::new_in(dir.path())?;
                let header = serde_json::to_vec(&json!({
                    (name): {"dtype":dtype,"shape":shape,"data_offsets":[0,len]}
                }))?;
                extra.write_all(&(header.len() as u64).to_le_bytes())?;
                extra.write_all(&header)?;
                extra.write_all(&vec![1u8; len])?;
                cp.tensors.extend(checkpoint::read_header(extra.path())?);
                // The old per-file layout oracle cannot see the extra tensor.
                assert!(NanoShard::inspect(&cp.tensors, 5).is_ok());
                let w = Weights::load(cp)?;
                assert!(!w.exact_expert_layout);
            }
        }
        Ok(())
    }

    #[test]
    fn exact_layout_rejects_split_and_shared_banks() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let w = fixture(&path)?;
        let mut tensors = w.checkpoint.tensors;
        assert!(nano_expert_banks(&tensors));
        let key = "layers.5.experts.511.w2.svh";
        let original = tensors[key].clone();
        let other_path = dir.path().join("part.safetensors");
        // Valid shape and length, new handle on disk.
        let mut part = fs::File::create(&other_path)?;
        let header = serde_json::to_vec(&json!({
            (key): {"dtype":"F16", "shape":[768], "data_offsets":[0,1536]}
        }))?;
        part.write_all(&(header.len() as u64).to_le_bytes())?;
        part.write_all(&header)?;
        part.write_all(&[0; 1536])?;
        drop(part);
        tensors.extend(checkpoint::read_header(&other_path)?);
        assert!(nano_expert_tensor(key, &tensors[key]));
        assert!(!nano_expert_banks(&tensors));
        tensors.insert(key.into(), original.clone());
        assert!(nano_expert_banks(&tensors));
        for other in [
            "layers.7.experts.0.w2.svh",
            "layers.5.experts.512.w2.svh",
            "layers.5.experts.0.xx.w2.svh",
            "layers.05.experts.511.w2.svh",
            "layers.5.experts.+511.w2.svh",
            "layers.5.experts.0.w2.w2.svh",
            "layers.5.attention.wv.svh",
            "layers.72.experts.0.w2.svh",
            "layers.bad.experts.0.w2.svh",
        ] {
            tensors.insert(other.into(), original.clone());
            assert!(!nano_expert_banks(&tensors), "{other}");
            tensors.remove(key);
            assert!(!nano_expert_banks(&tensors), "{other}");
            tensors.remove(other);
            tensors.insert(key.into(), original.clone());
        }
        tensors.remove(key);
        assert!(!nano_expert_banks(&tensors));
        tensors.insert(key.into(), original);
        tensors.get_mut(key).unwrap().handle = None;
        assert!(!nano_expert_banks(&tensors));
        Ok(())
    }

    #[test]
    fn mixed_layout_pins_the_inspected_file_and_detects_changes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let w = fixture(&path)?;
        let base = w.checkpoint.tensors["layers.5.experts.0.w1.mcg"].payload_offset as u32;
        let shard = w.nano_shard(5)?;
        let s = base + 4096;
        assert_eq!(shard.experts.len(), 512);
        assert_eq!(
            shard.experts[0],
            [
                s + 19456,
                s + 805888,
                s + 17920,
                s + 9728,
                s + 1536,
                s,
                1,
                0
            ]
        );
        assert_eq!(shard.experts[511][6], 2);
        assert_eq!(shard.experts[511][1] + 786432, shard.bytes);
        let old = dir.path().join("old");
        fs::rename(&path, &old)?;
        fs::write(&path, b"replacement")?;
        assert!(std::ptr::eq(w.nano_shard(5)?, shard));
        fs::OpenOptions::new().write(true).open(old)?.set_len(16)?;
        assert!(w.nano_shard(5).is_err());
        Ok(())
    }

    #[test]
    fn rejects_invalid_spans_and_markers_without_caching_failures() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let mut w = fixture(&path)?;
        let name = "layers.5.experts.0.w1.suh";
        let valid = w.checkpoint.tensors[name].clone();
        let other = w.checkpoint.tensors["layers.5.experts.0.w2.svh"].data_offsets;
        for offsets in [other, [u64::MAX; 2], [4, 1540]] {
            w.checkpoint.tensors.get_mut(name).unwrap().data_offsets = offsets;
            assert!(w.nano_shard(5).is_err());
        }
        w.checkpoint.tensors.insert(name.into(), valid);
        let offset = w.checkpoint.tensors["layers.5.experts.511.w2.mcg"]
            .source()?
            .1;
        let file = fs::OpenOptions::new().write(true).open(path)?;
        file.write_all_at(&[0; 4], offset)?;
        assert!(w.nano_shard(5).is_err());
        file.write_all_at(&0xcbac1fedu32.to_le_bytes(), offset)?;
        assert!(w.nano_shard(5).is_ok());
        assert!(w.nano_shard(PATTERN.len()).is_err());
        Ok(())
    }
}
