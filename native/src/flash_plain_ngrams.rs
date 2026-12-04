//! The original PLE embedding, split over BF16 row shards. Read one row for
//! each hash head from the inspected file descriptors (no full-table allocation).
use crate::{
    checkpoint::{Checkpoint, TensorInfo},
    flash_support,
};
use anyhow::{Context, Result, ensure};
use std::os::unix::fs::FileExt;

pub struct PlainNgrams {
    shards: Vec<TensorInfo>,
    ends: Vec<u64>,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
    multipliers: [u64; 3],
    heads_per_ngram: usize,
    row_width: usize,
    eos: u32,
    pub previous: [u32; 2],
}

impl PlainNgrams {
    pub fn load(
        c: &Checkpoint,
        prefix: &str,
        eos: u32,
        heads_per_ngram: usize,
        embedding_dim: usize,
    ) -> Result<Self> {
        Self::from_tensors(&c.tensors, prefix, eos, heads_per_ngram, embedding_dim)
    }

    pub(crate) fn from_tensors(
        tensors: &std::collections::BTreeMap<String, TensorInfo>,
        prefix: &str,
        eos: u32,
        heads_per_ngram: usize,
        embedding_dim: usize,
    ) -> Result<Self> {
        let heads = heads_per_ngram
            .checked_mul(2)
            .context("too many PLE hash heads")?;
        ensure!(
            heads > 0 && embedding_dim > 0 && embedding_dim.is_multiple_of(heads),
            "invalid Flash PLE dimensions"
        );
        let row_width = embedding_dim / heads;
        let parent = prefix
            .strip_suffix(".ngram_embedding")
            .context("invalid PLE prefix")?;
        let integers = |suffix: &str, count: usize| -> Result<Vec<u64>> {
            let name = format!("{parent}.{suffix}");
            let t = tensors
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                t.dtype == "I64" && t.shape == [count],
                "invalid PLE metadata {name}"
            );
            Ok(t.read_bytes()?
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .collect())
        };
        let sizes = integers("ngram_heads_vocab_sizes", heads)?;
        let offsets = integers("ngram_heads_offsets", heads)?;
        let multipliers = integers("layer_multipliers", 3)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("wrong PLE multiplier count"))?;
        let mut logical_rows = 0u64;
        for (&size, &offset) in sizes.iter().zip(&offsets) {
            ensure!(
                size > 0 && size <= i64::MAX as u64 && offset == logical_rows,
                "invalid PLE head range"
            );
            logical_rows = logical_rows
                .checked_add(size)
                .context("PLE size overflow")?;
        }
        let shard_prefix = format!("{prefix}.shard_");
        let mut sorted = std::collections::BTreeMap::new();
        for (name, t) in tensors.range(shard_prefix.clone()..) {
            let Some(suffix) = name.strip_prefix(&shard_prefix) else {
                break;
            };
            let index: usize = suffix
                .strip_suffix(".weight")
                .context("mixed or invalid PLE shard format")?
                .parse()?;
            ensure!(
                t.dtype == "BF16"
                    && t.shape.len() == 2
                    && t.shape[0] > 0
                    && t.shape[1] == row_width,
                "invalid BF16 PLE shard {name}"
            );
            ensure!(
                sorted.insert(index, t.clone()).is_none(),
                "duplicate PLE shard index"
            );
        }
        let mut shards = Vec::new();
        let mut ends = Vec::new();
        let mut allocated = 0u64;
        for (index, t) in sorted {
            ensure!(index == shards.len(), "missing PLE shard {}", shards.len());
            allocated = allocated
                .checked_add(t.shape[0] as u64)
                .context("PLE shard rows overflow")?;
            ends.push(allocated);
            shards.push(t);
        }
        ensure!(allocated >= logical_rows, "incomplete BF16 PLE table");
        Ok(Self {
            shards,
            ends,
            offsets,
            sizes,
            multipliers,
            heads_per_ngram,
            row_width,
            eos,
            previous: [eos; 2],
        })
    }

    pub fn reset(&mut self) {
        self.previous = [self.eos; 2];
    }

    pub fn read(&mut self, token: u32) -> Result<Vec<u16>> {
        self.read_with(token, |value| {
            let half = half::f16::from_f32(value.to_f32());
            half.is_finite().then_some(half.to_bits())
        })
    }

    /// Return the original BF16 words so a source teacher can expand directly to FP32.
    pub fn read_bf16(&mut self, token: u32) -> Result<Vec<u16>> {
        self.read_with(token, |value| value.is_finite().then_some(value.to_bits()))
    }

    /// File and byte offset of the row of every hash head for one n-gram history.
    fn locate(&self, history: [u32; 3], width_bytes: u64) -> Result<Vec<(&std::fs::File, u64)>> {
        let mut rows = Vec::with_capacity(self.sizes.len());
        for (head, (&offset, &size)) in self.offsets.iter().zip(&self.sizes).enumerate() {
            let row = flash_support::ngram_row(
                history,
                self.multipliers,
                2 + head / self.heads_per_ngram,
                offset,
                size,
            )
            .context("invalid PLE hash")?;
            let index = self.ends.partition_point(|&end| end <= row);
            let shard = self.shards.get(index).context("PLE row outside shards")?;
            let base_row = if index == 0 { 0 } else { self.ends[index - 1] };
            let (file, base) = shard.source()?;
            let offset =
                flash_support::row_offset(base, row - base_row, shard.shape[0] as u64, width_bytes)
                    .context("invalid PLE offset")?;
            rows.push((file, offset));
        }
        Ok(rows)
    }

    fn read_with(
        &mut self,
        token: u32,
        encode: impl Fn(half::bf16) -> Option<u16>,
    ) -> Result<Vec<u16>> {
        let history = flash_support::segment_tokens(token, self.previous, self.eos);
        let width_bytes = self
            .row_width
            .checked_mul(2)
            .context("PLE row size overflow")?;
        let mut bytes = vec![0; width_bytes];
        let mut output = Vec::with_capacity(self.row_width * self.sizes.len());
        for (file, offset) in self.locate(history, width_bytes as u64)? {
            file.read_exact_at(&mut bytes, offset)?;
            for word in bytes.as_chunks::<2>().0 {
                output.push(
                    encode(half::bf16::from_le_bytes(*word))
                        .context("nonfinite Flash PLE embedding")?,
                );
            }
        }
        self.previous = [token, self.previous[0]];
        Ok(output)
    }

    /// SPEED-2026-12-04-QWEN4-P1: the F16 words of [`Self::read`] for each of `tokens` in
    /// turn, concatenated, with the rows fetched by up to `threads` concurrent positioned reads.
    /// The history advances only when every row was read and converted.
    pub fn read_many(&mut self, tokens: &[u32], threads: usize) -> Result<Vec<u16>> {
        let width_bytes = self
            .row_width
            .checked_mul(2)
            .context("PLE row size overflow")?;
        let mut previous = self.previous;
        let mut jobs = Vec::with_capacity(tokens.len() * self.sizes.len());
        for &token in tokens {
            let history = flash_support::segment_tokens(token, previous, self.eos);
            jobs.extend(self.locate(history, width_bytes as u64)?);
            previous = [token, previous[0]];
        }
        let mut bytes = vec![0u8; jobs.len() * width_bytes];
        let per_thread = jobs.len().div_ceil(threads.max(1)).max(1);
        std::thread::scope(|scope| -> Result<()> {
            let readers = bytes
                .chunks_mut(per_thread * width_bytes)
                .zip(jobs.chunks(per_thread))
                .map(|(buffer, part)| {
                    scope.spawn(move || -> std::io::Result<()> {
                        for ((file, offset), row) in part.iter().zip(buffer.chunks_mut(width_bytes))
                        {
                            file.read_exact_at(row, *offset)?;
                        }
                        Ok(())
                    })
                })
                .collect::<Vec<_>>();
            for reader in readers {
                reader
                    .join()
                    .map_err(|_| anyhow::anyhow!("PLE reader thread panicked"))??;
            }
            Ok(())
        })?;
        let output = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| {
                let half = half::f16::from_f32(half::bf16::from_le_bytes(*word).to_f32());
                half.is_finite()
                    .then_some(half.to_bits())
                    .context("nonfinite Flash PLE embedding")
            })
            .collect::<Result<Vec<_>>>()?;
        drop(jobs);
        self.previous = previous;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn fixture(path: &std::path::Path) -> Result<Checkpoint> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut put = |name: &str, dtype: &str, shape: &[usize], bytes: Vec<u8>| {
            let from = data.len();
            data.extend(bytes);
            header.insert(
                format!("ple.{name}"),
                serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[from,data.len()]}),
            );
        };
        for (name, values) in [
            ("layer_multipliers", vec![1i64, 3, 7]),
            ("ngram_heads_offsets", vec![0, 2]),
            ("ngram_heads_vocab_sizes", vec![2, 3]),
        ] {
            put(
                name,
                "I64",
                &[values.len()],
                values.into_iter().flat_map(i64::to_le_bytes).collect(),
            );
        }
        // Physical split at row three. Row five is upstream padding.
        for shard in 0..2 {
            let mut rows = Vec::new();
            for r in 3 * shard..3 * shard + 3 {
                for j in 0..2 {
                    rows.extend(half::bf16::from_f32((10 * r + j) as f32).to_le_bytes());
                }
            }
            put(
                &format!("ngram_embedding.shard_{shard}.weight"),
                "BF16",
                &[3, 2],
                rows,
            );
        }
        let name = path.join("model.safetensors");
        let text = serde_json::to_vec(&header)?;
        let mut file = std::fs::File::create(&name)?;
        file.write_all(&(text.len() as u64).to_le_bytes())?;
        file.write_all(&text)?;
        file.write_all(&data)?;
        let tensors = crate::checkpoint::read_header(&name)?;
        Ok(Checkpoint {
            path: path.to_owned(),
            model_type: "qwen4_exp".into(),
            bits: None,
            modules: Vec::new(),
            size_bytes: 0,
            tensors,
        })
    }

    #[test]
    fn source_ple_preserves_bf16_values_outside_the_half_range() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let c = fixture(dir.path())?;
        let mut bank = PlainNgrams::load(&c, "ple.ngram_embedding", 9, 1, 4)?;
        let (_, start) = bank.shards[0].source()?;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&bank.shards[0].file)?;
        let large = half::bf16::from_f32(131072.);
        let tiny = half::bf16::from_bits(1);
        file.write_all_at(&large.to_le_bytes(), start + 4)?;
        file.write_all_at(&tiny.to_le_bytes(), start + 6)?;
        assert!(bank.read(2).is_err());
        assert_eq!(bank.previous, [9, 9]);
        let row = bank.read_bf16(2)?;
        assert_eq!(&row[..2], &[large.to_bits(), tiny.to_bits()]);
        assert_eq!(bank.previous, [2, 9]);
        bank.reset();
        file.write_all_at(&half::bf16::NAN.to_le_bytes(), start + 4)?;
        assert!(bank.read_bf16(2).is_err());
        assert_eq!(bank.previous, [9, 9]);
        Ok(())
    }

    /// P1: the parallel reader returns the words of one `read` per token, in order, for any
    /// thread count, and keeps the history across calls; a failed batch leaves it unchanged.
    #[test]
    fn read_many_matches_serial_reads() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let c = fixture(dir.path())?;
        let prefix = "ple.ngram_embedding";
        let tokens = [2u32, 9, 1, 2, 2, 5, 9, 9, 3, 1, 0, 2, 7];
        let mut serial = PlainNgrams::load(&c, prefix, 9, 1, 4)?;
        let mut expected = Vec::new();
        for &t in &tokens {
            expected.extend(serial.read(t)?);
        }
        for threads in [1, 2, 3, 5, 16, 64] {
            for split in [0, 1, 4, tokens.len()] {
                let mut bank = PlainNgrams::load(&c, prefix, 9, 1, 4)?;
                let mut got = bank.read_many(&tokens[..split], threads)?;
                got.extend(bank.read_many(&tokens[split..], threads)?);
                assert_eq!(got, expected, "threads {threads} split {split}");
                assert_eq!(bank.previous, serial.previous);
            }
        }
        let mut bank = PlainNgrams::load(&c, prefix, 9, 1, 4)?;
        bank.read_many(&tokens[..3], 4)?;
        let before = bank.previous;
        let old = bank.shards[1].data_offsets;
        bank.shards[1].data_offsets = [u64::MAX; 2];
        assert!(bank.read_many(&tokens, 4).is_err());
        assert_eq!(bank.previous, before);
        bank.shards[1].data_offsets = old;
        assert!(bank.read_many(&[], 4)?.is_empty());
        Ok(())
    }

    #[test]
    fn original_ple_reads_across_shards_and_resets_history_at_eos() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut c = fixture(dir.path())?;
        let prefix = "ple.ngram_embedding";
        let mut bank = PlainNgrams::load(&c, prefix, 9, 1, 4)?;
        let row = |a: usize, b: usize| {
            [a * 10, a * 10 + 1, b * 10, b * 10 + 1]
                .map(|v| half::f16::from_f32(v as f32).to_bits())
        };
        // For token 2: (2 XOR 27) mod 2 = 1; (2 XOR 27 XOR 63) mod 3 + 2 = 4.
        assert_eq!(bank.read(2)?, row(1, 4));
        assert_eq!(bank.read(9)?, row(1, 2));
        // EOS at the preceding position masks the older token 2 in the 3-gram.
        assert_eq!(bank.read(1)?, row(0, 3));
        bank.reset();
        assert_eq!(bank.previous, [9, 9]);
        let old = bank.shards[1].data_offsets;
        bank.shards[1].data_offsets = [u64::MAX; 2];
        assert!(bank.read(2).is_err());
        assert_eq!(bank.previous, [9, 9]);
        bank.shards[1].data_offsets = old;
        assert_eq!(bank.read(2)?, row(1, 4));
        let removed = c
            .tensors
            .remove("ple.ngram_embedding.shard_1.weight")
            .unwrap();
        assert!(PlainNgrams::load(&c, prefix, 9, 1, 4).is_err());
        c.tensors
            .insert("ple.ngram_embedding.shard_2.weight".into(), removed);
        assert!(PlainNgrams::load(&c, prefix, 9, 1, 4).is_err());
        Ok(())
    }
}
