//! The original PLE embedding, split over BF16 row shards. Read one row for
//! each hash head from the inspected file descriptors (no full-table allocation).
use crate::{
    checkpoint::{Checkpoint, TensorInfo},
    codec::{self, Codebook},
    flash_support,
};
use anyhow::{Context, Result, ensure};
use std::os::unix::fs::FileExt;

#[path = "flash_plain_ngrams/packed_rows.rs"]
mod packed_rows;

/// EXL3 n-gram trellis rows (`exl3_ngram_trellis`, ExLlamaV3 `ngram_codec.py`): word 0 holds the
/// row's f16 scale, then a ring of `width * k` bits where bits `[i k, (i + 1) k)` are the low `k`
/// bits of position `i`'s 16-bit state. A value is `f16(mul1(state) * scale + head_bias)`.
struct Trellis {
    k: usize,
    words: usize,
    bias: Vec<half::f16>,
}

impl Trellis {
    /// The state of position `i`: its bit `m` is ring bit `((i - m / k) mod width) * k + m % k`.
    fn state(words: &[u16], k: usize, width: usize, i: usize) -> Option<u16> {
        let mut state = 0u16;
        for m in 0..16 {
            let from = ((i + width - (m / k) % width) % width) * k + m % k;
            let word = words.get(1 + from / 16)?;
            state |= ((word >> (from % 16)) & 1) << m;
        }
        Some(state)
    }

    fn decode(&self, head: usize, width: usize, bytes: &[u8], output: &mut Vec<u16>) -> Result<()> {
        let words: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        ensure!(words.len() == self.words, "invalid PLE trellis row");
        let scale = half::f16::from_bits(words[0]).to_f32();
        ensure!(scale.is_finite(), "nonfinite PLE row scale");
        let bias = self
            .bias
            .get(head * width..(head + 1) * width)
            .context("PLE head outside the bias")?;
        for (i, bias) in bias.iter().enumerate() {
            let state =
                Self::state(&words, self.k, width, i).context("PLE component outside row")?;
            let value = half::f16::from_f32(
                codec::decode_codeword(state, Codebook::Mul1).to_f32() * scale + bias.to_f32(),
            );
            ensure!(value.is_finite(), "nonfinite PLE embedding");
            output.push(value.to_bits());
        }
        Ok(())
    }
}

/// Width of one rotated group of a trellis token embedding row.
#[cfg_attr(not(feature = "mlx"), allow(dead_code))]
pub(crate) const EMBEDDING_GROUP: usize = 256;

/// ENGINE-2026-12-04-QWEN4-EMBED-TRELLIS: token embedding rows stored as rotated trellis groups
/// (ExLlamaV3 `modules/embedding.py` `TableEmbedding`, `ngram_codec.py` `dequant_rows` with
/// `signs`). A row is `groups` rings of [`EMBEDDING_GROUP`] positions back to back, each
/// `1 + 16 K` words with the ring's f16 scale in word 0. A group decodes to
/// `f16(hadamard(mul1(state) * scale) / 16 * signs[g])`, the orthonormal Walsh-Hadamard transform
/// computed in f32 in the reference butterfly order; the row is then cut to `hidden`.
#[cfg_attr(not(feature = "mlx"), allow(dead_code))]
pub(crate) struct TrellisEmbedding {
    k: usize,
    groups: usize,
    hidden: usize,
    signs: Vec<f32>,
}

#[cfg_attr(not(feature = "mlx"), allow(dead_code))]
impl TrellisEmbedding {
    pub(crate) fn new(
        row_words: usize,
        signs: &[half::f16],
        groups: usize,
        hidden: usize,
    ) -> Result<Self> {
        ensure!(
            groups > 0 && signs.len() == groups * EMBEDDING_GROUP,
            "invalid trellis embedding signs"
        );
        ensure!(
            hidden > (groups - 1) * EMBEDDING_GROUP && hidden <= groups * EMBEDDING_GROUP,
            "trellis embedding groups do not cover the hidden size"
        );
        ensure!(
            row_words.is_multiple_of(groups),
            "trellis embedding rows of {row_words} words"
        );
        let ring = row_words / groups;
        ensure!(
            ring > 1 && (ring - 1).is_multiple_of(16) && (1..=8).contains(&((ring - 1) / 16)),
            "unsupported trellis embedding rings of {ring} words"
        );
        ensure!(
            signs.iter().all(|s| s.is_finite()),
            "nonfinite trellis embedding sign"
        );
        Ok(Self {
            k: (ring - 1) / 16,
            groups,
            hidden,
            signs: signs.iter().map(|s| s.to_f32()).collect(),
        })
    }

    pub(crate) fn row_words(&self) -> usize {
        self.groups * (1 + 16 * self.k)
    }

    /// The 16-bit states of one ring (`1 + 16 k` words, scale first), as [`Trellis::state`] at
    /// width [`EMBEDDING_GROUP`]: the symbol of every position is read through a two-word window
    /// (the ring wraps), and state `i` stacks the symbols of positions `i, i - 1, ...` from bit 0.
    fn states(ring: &[u16], k: usize) -> [u16; EMBEDDING_GROUP] {
        let stream = &ring[1..];
        let mask = (1u32 << k) - 1;
        let mut symbols = [0u32; EMBEDDING_GROUP];
        for (i, symbol) in symbols.iter_mut().enumerate() {
            let bit = i * k;
            let window = u32::from(stream[bit / 16])
                | (u32::from(stream[(bit / 16 + 1) % stream.len()]) << 16);
            *symbol = (window >> (bit % 16)) & mask;
        }
        std::array::from_fn(|i| {
            let mut state = 0u32;
            for j in 0..(15 + k) / k {
                state |= symbols[(i + EMBEDDING_GROUP - j) % EMBEDDING_GROUP] << (j * k);
            }
            state as u16
        })
    }

    /// Decodes one row of little-endian words into `hidden` f16 bit patterns.
    pub(crate) fn decode_row(&self, bytes: &[u8], output: &mut [u16]) -> Result<()> {
        let ring = 1 + 16 * self.k;
        ensure!(
            bytes.len() == 2 * self.row_words() && output.len() == self.hidden,
            "invalid trellis embedding row"
        );
        let words: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        let mut x = [0f32; EMBEDDING_GROUP];
        for g in 0..self.groups {
            let words = &words[g * ring..(g + 1) * ring];
            let scale = half::f16::from_bits(words[0]).to_f32();
            ensure!(scale.is_finite(), "nonfinite trellis embedding scale");
            for (value, state) in x.iter_mut().zip(Self::states(words, self.k)) {
                *value = codec::decode_codeword(state, Codebook::Mul1).to_f32() * scale;
            }
            let mut h = 1;
            while h < EMBEDDING_GROUP {
                for block in x.chunks_exact_mut(2 * h) {
                    let (low, high) = block.split_at_mut(h);
                    for (a, b) in low.iter_mut().zip(high) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
                h *= 2;
            }
            let norm = (EMBEDDING_GROUP as f32).sqrt().recip();
            let start = g * EMBEDDING_GROUP;
            for (i, value) in x.iter().enumerate().take(self.hidden.saturating_sub(start)) {
                let half = half::f16::from_f32(value * norm * self.signs[start + i]);
                ensure!(half.is_finite(), "nonfinite trellis embedding value");
                output[start + i] = half.to_bits();
            }
        }
        Ok(())
    }

    /// Decodes a whole table of `rows` rows on `threads` threads, into `rows * hidden` f16 bit
    /// patterns.
    pub(crate) fn decode_table(
        &self,
        bytes: &[u8],
        rows: usize,
        threads: usize,
    ) -> Result<Vec<u16>> {
        let row_bytes = 2 * self.row_words();
        ensure!(
            Some(bytes.len()) == rows.checked_mul(row_bytes),
            "trellis embedding table size"
        );
        let mut output = vec![0u16; rows.checked_mul(self.hidden).context("embedding size")?];
        if rows == 0 {
            return Ok(output);
        }
        let per_thread = rows.div_ceil(threads.max(1));
        std::thread::scope(|scope| {
            let workers: Vec<_> = output
                .chunks_mut(per_thread * self.hidden)
                .zip(bytes.chunks(per_thread * row_bytes))
                .map(|(output, bytes)| {
                    scope.spawn(move || -> Result<()> {
                        for (output, bytes) in output
                            .chunks_exact_mut(self.hidden)
                            .zip(bytes.chunks_exact(row_bytes))
                        {
                            self.decode_row(bytes, output)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            workers.into_iter().try_for_each(|worker| {
                worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("trellis embedding worker panicked"))?
            })
        })?;
        Ok(output)
    }

    /// The codec of a `[vocab, words]` trellis table and its `[groups, 256]` f16 `signs`, as
    /// stored for the token embeddings of an EXL3 checkpoint.
    pub(crate) fn from_tensors(
        trellis: &TensorInfo,
        signs: &TensorInfo,
        vocab: usize,
        hidden: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(trellis.dtype.as_str(), "I16" | "U16")
                && trellis.shape.len() == 2
                && trellis.shape[0] == vocab
                && signs.dtype == "F16"
                && signs.shape.len() == 2
                && signs.shape[1] == EMBEDDING_GROUP,
            "unsupported trellis token embedding"
        );
        let sign_values: Vec<half::f16> = signs
            .read_bytes()?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b))
            .collect();
        Self::new(trellis.shape[1], &sign_values, signs.shape[0], hidden)
    }
}

/// Rows read on one thread below this count (a decode step reads one, a verification four).
#[cfg_attr(not(feature = "mlx"), allow(dead_code))]
const EMBEDDING_PARALLEL_ROWS: usize = 64;

/// SPEED-2026-12-04-QWEN4-EMBED-LAZY: token embedding rows read from the checkpoint when a token
/// needs them, in place of a resident `[vocab, hidden]` table. A row is `hidden` stored 16-bit
/// floats, returned as stored, or a trellis row decoded to f16 by [`TrellisEmbedding`]: the
/// values a whole-table load gives for that row.
#[cfg_attr(not(feature = "mlx"), allow(dead_code))]
enum EmbeddingCodec {
    Stored,
    Trellis(TrellisEmbedding),
    Int8Row(TensorInfo),
}

#[cfg_attr(not(feature = "mlx"), allow(dead_code))]
pub(crate) struct EmbeddingRows {
    table: TensorInfo,
    vocab: usize,
    hidden: usize,
    row_bytes: usize,
    codec: EmbeddingCodec,
}

#[cfg_attr(not(feature = "mlx"), allow(dead_code))]
impl EmbeddingRows {
    /// Rows of an F16 or BF16 `[vocab, hidden]` table.
    pub(crate) fn stored(table: &TensorInfo, vocab: usize, hidden: usize) -> Result<Self> {
        ensure!(
            matches!(table.dtype.as_str(), "F16" | "BF16") && table.shape == [vocab, hidden],
            "unsupported stored token embedding"
        );
        let row_bytes = hidden.checked_mul(2).context("embedding row size")?;
        Self::new(table, vocab, hidden, row_bytes, EmbeddingCodec::Stored)
    }

    /// Rows of a trellis table with its `signs`.
    pub(crate) fn trellis(
        table: &TensorInfo,
        signs: &TensorInfo,
        vocab: usize,
        hidden: usize,
    ) -> Result<Self> {
        let codec = TrellisEmbedding::from_tensors(table, signs, vocab, hidden)?;
        let row_bytes = 2 * codec.row_words();
        Self::new(
            table,
            vocab,
            hidden,
            row_bytes,
            EmbeddingCodec::Trellis(codec),
        )
    }

    pub(crate) fn int8row(
        table: &TensorInfo,
        scale: &TensorInfo,
        vocab: usize,
        hidden: usize,
    ) -> Result<Self> {
        packed_rows::validate_int8(table, scale, vocab, hidden)?;
        scale.source()?;
        Self::new(
            table,
            vocab,
            hidden,
            hidden,
            EmbeddingCodec::Int8Row(scale.clone()),
        )
    }

    fn new(
        table: &TensorInfo,
        vocab: usize,
        hidden: usize,
        row_bytes: usize,
        codec: EmbeddingCodec,
    ) -> Result<Self> {
        let [start, end] = table.data_offsets;
        ensure!(
            vocab > 0
                && hidden > 0
                && vocab
                    .checked_mul(row_bytes)
                    .and_then(|bytes| u64::try_from(bytes).ok())
                    == end.checked_sub(start),
            "token embedding table size"
        );
        // the shard is open and still holds the whole table
        table.source()?;
        Ok(Self {
            table: table.clone(),
            vocab,
            hidden,
            row_bytes,
            codec,
        })
    }

    pub(crate) fn hidden(&self) -> usize {
        self.hidden
    }

    /// The rows of `tokens`, in order: `tokens.len() * hidden` 16-bit patterns (f16 for a
    /// trellis table, the stored type otherwise). [`EMBEDDING_PARALLEL_ROWS`] rows or more are
    /// read on up to `threads` threads.
    pub(crate) fn read(&self, tokens: &[u32], threads: usize) -> Result<Vec<u16>> {
        ensure!(
            tokens.iter().all(|&token| (token as usize) < self.vocab),
            "embedding token outside the vocabulary"
        );
        let size = tokens
            .len()
            .checked_mul(self.hidden)
            .context("embedding rows size")?;
        let mut output = vec![0u16; size];
        if tokens.is_empty() {
            return Ok(output);
        }
        let (file, base) = self.table.source()?;
        let scale = match &self.codec {
            EmbeddingCodec::Int8Row(t) => Some(t.source()?),
            _ => None,
        };
        let fill = |tokens: &[u32], output: &mut [u16]| -> Result<()> {
            let mut bytes = vec![0u8; self.row_bytes];
            for (&token, row) in tokens.iter().zip(output.chunks_exact_mut(self.hidden)) {
                // token < vocab and vocab * row_bytes is the table's size: within the tensor
                file.read_exact_at(&mut bytes, base + u64::from(token) * self.row_bytes as u64)?;
                match &self.codec {
                    EmbeddingCodec::Trellis(codec) => codec.decode_row(&bytes, row)?,
                    EmbeddingCodec::Int8Row(_) => {
                        let (file, base) = scale.context("missing FITQ token scale")?;
                        let mut raw = [0; 2];
                        file.read_exact_at(&mut raw, base + 2 * u64::from(token))?;
                        packed_rows::int8(&bytes, raw, row)?;
                    }
                    EmbeddingCodec::Stored => {
                        for (value, pair) in row.iter_mut().zip(bytes.as_chunks::<2>().0) {
                            *value = u16::from_le_bytes(*pair);
                        }
                    }
                }
            }
            Ok(())
        };
        if tokens.len() < EMBEDDING_PARALLEL_ROWS || threads < 2 {
            fill(tokens, &mut output)?;
            return Ok(output);
        }
        let per_thread = tokens.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let workers: Vec<_> = tokens
                .chunks(per_thread)
                .zip(output.chunks_mut(per_thread * self.hidden))
                .map(|(tokens, output)| scope.spawn(|| fill(tokens, output)))
                .collect();
            workers.into_iter().try_for_each(|worker| {
                worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("embedding row worker panicked"))?
            })
        })?;
        Ok(output)
    }
}

type Source<'a> = (&'a std::fs::File, u64);

/// Within a batch, remember only successful validations of the inspected tensor handles.
fn verified_shard<T: Copy, E>(
    sources: &mut [Option<T>],
    index: usize,
    verify: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    let slot = &mut sources[index];
    match *slot {
        Some(source) => Ok(source),
        None => Ok(*slot.insert(verify()?)),
    }
}

#[cfg(kani)]
#[kani::proof]
fn batch_shard_validation_preserves_identity_and_errors() {
    // Two logical shards, each backed by a distinct value; an error must leave its slot empty.
    let mut sources = [None; 2];
    let first = usize::from(kani::any::<bool>());
    let second = usize::from(kani::any::<bool>());
    let valid: bool = kani::any();
    let result = verified_shard(&mut sources, first, || valid.then_some(first).ok_or(()));
    assert_eq!(result, valid.then_some(first).ok_or(()));
    assert_eq!(sources[first], valid.then_some(first));
    assert_eq!(sources[1 - first], None);
    let mut called = false;
    let result = verified_shard(&mut sources, second, || {
        called = true;
        Ok::<_, ()>(second)
    });
    assert_eq!(result, Ok(second));
    assert_eq!(called, !valid || first != second);
    assert_eq!(sources[second], Some(second));
    kani::cover!(valid && first == second);
    kani::cover!(!valid && first == second);
    kani::cover!(first != second);
}

enum PleEncoding {
    Bf16,
    Trellis(Trellis),
    Nf4(usize),
    Int8Row(Vec<TensorInfo>),
}

#[derive(Clone, Copy)]
struct RowSource<'a> {
    data: Source<'a>,
    scale: Option<Source<'a>>,
}

impl RowSource<'_> {
    fn read(self, buf: &mut [u8]) -> std::io::Result<()> {
        if let Some((file, offset)) = self.scale {
            let (row, scale) = buf.split_at_mut(buf.len() - 2);
            file.read_exact_at(scale, offset)?;
            self.data.0.read_exact_at(row, self.data.1)
        } else {
            self.data.0.read_exact_at(buf, self.data.1)
        }
    }
}

pub struct PlainNgrams {
    encoding: PleEncoding,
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
        let heads = heads_per_ngram
            .checked_mul(2)
            .context("too many PLE hash heads")?;
        let width = embedding_dim
            .checked_div(heads)
            .context("invalid PLE head count")?;
        let external = packed_rows::sidecar(c, prefix, width)?;
        Self::from_sources(
            &c.tensors,
            prefix,
            eos,
            heads_per_ngram,
            embedding_dim,
            external,
        )
    }

    #[cfg(all(target_os = "macos", feature = "direct-metal"))]
    pub(crate) fn from_tensors(
        tensors: &std::collections::BTreeMap<String, TensorInfo>,
        prefix: &str,
        eos: u32,
        heads_per_ngram: usize,
        embedding_dim: usize,
    ) -> Result<Self> {
        Self::from_sources(tensors, prefix, eos, heads_per_ngram, embedding_dim, None)
    }

    fn from_sources(
        tensors: &std::collections::BTreeMap<String, TensorInfo>,
        prefix: &str,
        eos: u32,
        heads_per_ngram: usize,
        embedding_dim: usize,
        external: Option<(TensorInfo, Option<usize>)>,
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
        // ENGINE-2026-12-04-QWEN4-NGRAM-TRELLIS: a trellis table keeps its metadata under the
        // table's own prefix, with a per-head bias.
        let trellis = tensors.contains_key(&format!("{prefix}.head_bias"));
        let integers = |suffix: &str, count: usize| -> Result<Vec<u64>> {
            let name = if trellis {
                format!("{prefix}.{}", suffix.replace("ngram_heads_", "head_"))
            } else {
                format!("{parent}.{suffix}")
            };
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
        let trellis = if trellis {
            let name = format!("{prefix}.head_bias");
            let bias = &tensors[&name];
            ensure!(
                bias.dtype == "F16" && bias.shape == [heads, row_width],
                "invalid PLE head bias {name}"
            );
            let bias = bias
                .read_bytes()?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_le_bytes(*b))
                .collect();
            Some(bias)
        } else {
            None
        };
        let is_fitq = tensors.contains_key(&format!("{prefix}.shard_0.fitq_streams"));
        ensure!(!(is_fitq && trellis.is_some()), "mixed FITQ and EXL3 PLE");
        let shard_suffix = if is_fitq {
            ".fitq_streams"
        } else if trellis.is_some() {
            ".trellis"
        } else {
            ".weight"
        };
        let mut words = None;
        let mut scales = std::collections::BTreeMap::new();
        let shard_prefix = format!("{prefix}.shard_");
        let mut sorted = std::collections::BTreeMap::new();
        for (name, t) in tensors.range(shard_prefix.clone()..) {
            let Some(suffix) = name.strip_prefix(&shard_prefix) else {
                break;
            };
            ensure!(external.is_none(), "multiple PLE storage formats");
            // The FITQ container also exposes the byte stream under its original HF weight name.
            if is_fitq && let Some(number) = suffix.strip_suffix(".weight") {
                let key = format!("{shard_prefix}{number}.fitq_streams");
                let stream = tensors
                    .get(&key)
                    .context("missing FITQ PLE stream for weight alias")?;
                ensure!(
                    t.dtype == stream.dtype
                        && t.shape == stream.shape
                        && t.file == stream.file
                        && t.payload_offset == stream.payload_offset
                        && t.data_offsets == stream.data_offsets,
                    "mismatched FITQ PLE weight alias"
                );
                continue;
            }
            if is_fitq && let Some(number) = suffix.strip_suffix(".fitq_s_row") {
                let index: usize = number.parse()?;
                ensure!(
                    scales.insert(index, t.clone()).is_none(),
                    "duplicate FITQ PLE scale index"
                );
                continue;
            }
            let index: usize = suffix
                .strip_suffix(shard_suffix)
                .context("mixed or invalid PLE shard format")?
                .parse()?;
            ensure!(
                t.shape.len() == 2 && t.shape[0] > 0,
                "invalid PLE shard {name}"
            );
            if is_fitq {
                let scale_name = name
                    .strip_suffix(".fitq_streams")
                    .context("invalid FITQ PLE stream")?;
                let scale = tensors
                    .get(&format!("{scale_name}.fitq_s_row"))
                    .context("missing FITQ PLE row scales")?;
                packed_rows::validate_int8(t, scale, t.shape[0], row_width)?;
            } else if trellis.is_some() {
                ensure!(
                    matches!(t.dtype.as_str(), "I16" | "U16")
                        && t.shape[1] > 1
                        && *words.get_or_insert(t.shape[1]) == t.shape[1],
                    "invalid PLE trellis shard {name}"
                );
            } else {
                ensure!(
                    t.dtype == "BF16" && t.shape[1] == row_width,
                    "invalid BF16 PLE shard {name}"
                );
            }
            ensure!(
                sorted.insert(index, t.clone()).is_none(),
                "duplicate PLE shard index"
            );
        }
        let nf4_stride = match external {
            Some((table, stride)) => {
                ensure!(trellis.is_none(), "multiple PLE storage formats");
                sorted.insert(0, table);
                stride
            }
            None => None,
        };
        ensure!(
            !is_fitq || scales.len() == sorted.len(),
            "unmatched FITQ PLE scale"
        );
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
        ensure!(allocated >= logical_rows, "incomplete PLE table");
        let encoding = match trellis {
            Some(bias) => {
                let words = words.context("PLE trellis without shards")?;
                let bits = (words - 1) * 16;
                ensure!(
                    bits.is_multiple_of(row_width) && (1..=8).contains(&(bits / row_width)),
                    "unsupported PLE trellis rows of {words} words"
                );
                PleEncoding::Trellis(Trellis {
                    k: bits / row_width,
                    words,
                    bias,
                })
            }
            None if is_fitq => PleEncoding::Int8Row(scales.into_values().collect()),
            None => nf4_stride.map_or(PleEncoding::Bf16, PleEncoding::Nf4),
        };
        Ok(Self {
            encoding,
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
        ensure!(
            matches!(self.encoding, PleEncoding::Bf16),
            "packed PLE data has no original BF16 rows"
        );
        self.read_with(token, |value| value.is_finite().then_some(value.to_bits()))
    }

    /// Bytes of one stored row: BF16 values, or the packed trellis words.
    fn row_bytes(&self) -> Result<usize> {
        match &self.encoding {
            PleEncoding::Bf16 => self.row_width.checked_mul(2),
            PleEncoding::Trellis(codec) => codec.words.checked_mul(2),
            PleEncoding::Nf4(stride) => Some(*stride),
            PleEncoding::Int8Row(_) => self.row_width.checked_add(2),
        }
        .context("PLE row size overflow")
    }

    fn source<'a>(&'a self, index: usize, shard: &'a TensorInfo) -> Result<RowSource<'a>> {
        let scale = match &self.encoding {
            PleEncoding::Int8Row(scales) => Some(
                scales
                    .get(index)
                    .context("missing FITQ PLE scale shard")?
                    .source()?,
            ),
            _ => None,
        };
        Ok(RowSource {
            data: shard.source()?,
            scale,
        })
    }

    fn decode(
        &self,
        head: usize,
        bytes: &[u8],
        output: &mut Vec<u16>,
        encode: &impl Fn(half::bf16) -> Option<u16>,
    ) -> Result<()> {
        match &self.encoding {
            PleEncoding::Bf16 => {
                for &word in bytes.as_chunks::<2>().0 {
                    output.push(
                        encode(half::bf16::from_le_bytes(word))
                            .context("nonfinite Flash PLE embedding")?,
                    );
                }
                Ok(())
            }
            PleEncoding::Trellis(codec) => codec.decode(head, self.row_width, bytes, output),
            PleEncoding::Nf4(_) => packed_rows::nf4(bytes, self.row_width, output),
            PleEncoding::Int8Row(_) => {
                let (data, scale) = bytes
                    .split_at_checked(self.row_width)
                    .context("short FITQ PLE embedding row")?;
                let start = output.len();
                output.resize(
                    start
                        .checked_add(self.row_width)
                        .context("PLE output size overflow")?,
                    0,
                );
                packed_rows::int8(data, scale.try_into()?, &mut output[start..])
            }
        }
    }

    /// File and byte offset of the row of every hash head for one n-gram history.
    fn locate<'a>(
        &'a self,
        history: [u32; 3],
        width_bytes: u64,
        rows: &mut Vec<RowSource<'a>>,
        mut source: impl FnMut(usize, &'a TensorInfo) -> Result<RowSource<'a>>,
    ) -> Result<()> {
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
            let mut location = source(index, shard)?;
            let local_row = row - base_row;
            let n = shard.shape[0] as u64;
            if let Some((_, scale)) = &mut location.scale {
                (location.data.1, *scale) = packed_rows::int8_offsets(
                    location.data.1,
                    *scale,
                    local_row,
                    n,
                    self.row_width as u64,
                )
                .context("invalid FITQ PLE row offset")?;
            } else {
                location.data.1 =
                    flash_support::row_offset(location.data.1, local_row, n, width_bytes)
                        .context("invalid PLE offset")?;
            }
            rows.push(location);
        }
        Ok(())
    }

    fn read_with(
        &mut self,
        token: u32,
        encode: impl Fn(half::bf16) -> Option<u16>,
    ) -> Result<Vec<u16>> {
        let history = flash_support::segment_tokens(token, self.previous, self.eos);
        let width_bytes = self.row_bytes()?;
        let mut bytes = vec![0; width_bytes];
        let mut output = Vec::with_capacity(self.row_width * self.sizes.len());
        let mut locations = Vec::with_capacity(self.sizes.len());
        self.locate(
            history,
            width_bytes as u64,
            &mut locations,
            |index, shard| self.source(index, shard),
        )?;
        for (head, location) in locations.into_iter().enumerate() {
            location.read(&mut bytes)?;
            self.decode(head, &bytes, &mut output, &encode)?;
        }
        self.previous = [token, self.previous[0]];
        Ok(output)
    }

    /// SPEED-2026-12-04-QWEN4-P1: the F16 words of [`Self::read`] for each of `tokens` in
    /// turn, concatenated, with the rows fetched by up to `threads` concurrent positioned reads.
    /// The history advances only when every row was read and converted.
    pub fn read_many(&mut self, tokens: &[u32], threads: usize) -> Result<Vec<u16>> {
        let width_bytes = self.row_bytes()?;
        let mut previous = self.previous;
        let job_count = tokens
            .len()
            .checked_mul(self.sizes.len())
            .context("PLE job count overflow")?;
        let mut jobs = Vec::with_capacity(job_count);
        let mut sources = vec![None; self.shards.len()];
        for &token in tokens {
            let history = flash_support::segment_tokens(token, previous, self.eos);
            self.locate(history, width_bytes as u64, &mut jobs, |index, shard| {
                verified_shard(&mut sources, index, || self.source(index, shard))
            })?;
            previous = [token, previous[0]];
        }
        let mut bytes = vec![
            0u8;
            jobs.len()
                .checked_mul(width_bytes)
                .context("PLE batch size overflow")?
        ];
        let per_thread = jobs.len().div_ceil(threads.max(1)).max(1);
        std::thread::scope(|scope| -> Result<()> {
            let readers = bytes
                .chunks_mut(per_thread * width_bytes)
                .zip(jobs.chunks(per_thread))
                .map(|(buffer, part)| {
                    scope.spawn(move || -> std::io::Result<()> {
                        for (location, row) in part.iter().zip(buffer.chunks_mut(width_bytes)) {
                            location.read(row)?;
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
        let mut output = Vec::with_capacity(
            job_count
                .checked_mul(self.row_width)
                .context("PLE output size overflow")?,
        );
        for (index, row) in bytes.chunks_exact(width_bytes).enumerate() {
            self.decode(index % self.sizes.len(), row, &mut output, &|v| {
                let half = half::f16::from_f32(v.to_f32());
                half.is_finite().then_some(half.to_bits())
            })?;
        }
        drop(jobs);
        self.previous = previous;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Each state is the previous one shifted by `k` with this position's `k` ring bits below,
    /// wrapping around the row (tail-biting); `k = 4`, width 160 is Flash Next's reader.
    #[test]
    fn trellis_states_shift_k_ring_bits_and_match_the_flash_reader() {
        let mut seed = 0x2026_1204_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u16
        };
        for (k, width) in [(1, 16), (2, 128), (4, 160), (6, 128), (8, 32), (3, 16)] {
            let words: Vec<u16> = (0..1 + width * k / 16).map(|_| next()).collect();
            let bit = |at: usize| (words[1 + at / 16] >> (at % 16)) & 1;
            for i in 0..width {
                let state = Trellis::state(&words, k, width, i).unwrap();
                let own = (0..k).fold(0u16, |acc, b| acc | (bit(i * k + b) << b));
                assert_eq!(state & ((1 << k) - 1), own, "k {k} position {i}");
                let previous = Trellis::state(&words, k, width, (i + width - 1) % width).unwrap();
                assert_eq!(state >> k, previous & (u16::MAX >> k), "k {k} position {i}");
            }
            assert!(Trellis::state(&words[..words.len() - 1], k, width, width - 1).is_none());
        }
        let words: Vec<u16> = (0..41).map(|_| next()).collect();
        let flash: [u16; 41] = words.clone().try_into().unwrap();
        for i in 0..160 {
            assert_eq!(
                Trellis::state(&words, 4, 160, i),
                flash_support::ple_codeword(&flash, i)
            );
        }
    }

    fn words(seed: &mut u64, count: usize) -> Vec<u16> {
        (0..count)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                *seed as u16
            })
            .collect()
    }

    /// ENGINE-2026-12-04-QWEN4-EMBED-TRELLIS: the windowed state reader of embedding rings gives
    /// the bit-by-bit [`Trellis::state`] at every K and position, wrap included.
    #[test]
    fn embedding_ring_states_match_the_trellis_reader() {
        let mut seed = 0x5eed_2026_u64;
        for k in 1..=8 {
            for _ in 0..4 {
                let ring = words(&mut seed, 1 + 16 * k);
                let states = TrellisEmbedding::states(&ring, k);
                for (i, &state) in states.iter().enumerate() {
                    assert_eq!(
                        Some(state),
                        Trellis::state(&ring, k, EMBEDDING_GROUP, i),
                        "k {k} position {i}"
                    );
                }
            }
        }
    }

    /// A group is `signs * H(mul1(state) * scale) / 16` with H the ±1 Walsh-Hadamard matrix
    /// (`H[i][j] = (-1)^popcount(i & j)`): checked in f64 against the matrix form to within the
    /// f16 rounding of the result. The row is cut to `hidden`; whole tables decode as rows do on
    /// any thread count; bad shapes, signs and scales are refused.
    #[test]
    fn trellis_embedding_decodes_rotated_groups() -> Result<()> {
        let mut seed = 0x000e_3bed_u64;
        let (k, groups, hidden) = (6, 2, 300);
        let signs: Vec<half::f16> = words(&mut seed, groups * EMBEDDING_GROUP)
            .into_iter()
            .map(|w| half::f16::from_f32(if w & 1 == 0 { 1.0 } else { -1.0 }))
            .collect();
        let table = TrellisEmbedding::new(groups * (1 + 16 * k), &signs, groups, hidden)?;
        let rows = 7;
        let mut raw = words(&mut seed, rows * table.row_words());
        for row in 0..rows {
            for g in 0..groups {
                // finite scales between 2^-8 and 2^-5
                raw[row * table.row_words() + g * (1 + 16 * k)] =
                    half::f16::from_f32((1 + (row + g) % 8) as f32 / 256.0).to_bits();
            }
        }
        let bytes: Vec<u8> = raw.iter().flat_map(|w| w.to_le_bytes()).collect();
        let row_bytes = 2 * table.row_words();
        let mut rows_out = Vec::new();
        for row in 0..rows {
            let mut out = vec![0u16; hidden];
            table.decode_row(&bytes[row * row_bytes..(row + 1) * row_bytes], &mut out)?;
            let ring_words = &raw[row * table.row_words()..(row + 1) * table.row_words()];
            for g in 0..groups {
                let ring = &ring_words[g * (1 + 16 * k)..(g + 1) * (1 + 16 * k)];
                let scale = f64::from(half::f16::from_bits(ring[0]).to_f32());
                let x: Vec<f64> = TrellisEmbedding::states(ring, k)
                    .iter()
                    .map(|&s| f64::from(codec::decode_codeword(s, Codebook::Mul1).to_f32()) * scale)
                    .collect();
                for i in 0..EMBEDDING_GROUP {
                    let index = g * EMBEDDING_GROUP + i;
                    if index >= hidden {
                        break;
                    }
                    let rotated: f64 = x
                        .iter()
                        .enumerate()
                        .map(|(j, v)| {
                            if (i & j).count_ones() % 2 == 0 {
                                *v
                            } else {
                                -*v
                            }
                        })
                        .sum::<f64>()
                        / 16.0
                        * f64::from(signs[index].to_f32());
                    let got = half::f16::from_bits(out[index]);
                    let ulp = f64::from(half::f16::from_bits(got.to_bits() + 1).to_f32())
                        - f64::from(got.to_f32());
                    assert!(
                        (f64::from(got.to_f32()) - rotated).abs() <= ulp.abs(),
                        "row {row} index {index}: {got} vs {rotated}"
                    );
                }
            }
            rows_out.extend(out);
        }
        for threads in [1, 2, 3, 16] {
            assert_eq!(table.decode_table(&bytes, rows, threads)?, rows_out);
        }
        assert!(table.decode_table(&bytes[2..], rows, 2).is_err());
        assert!(table.decode_table(&[], 0, 4)?.is_empty());
        let mut broken = bytes.clone();
        broken[row_bytes..row_bytes + 2].copy_from_slice(&half::f16::INFINITY.to_le_bytes());
        assert!(table.decode_table(&broken, rows, 3).is_err());
        assert!(TrellisEmbedding::new(groups * (1 + 16 * k), &signs, groups, 256).is_err());
        assert!(TrellisEmbedding::new(groups * (1 + 16 * k), &signs, groups, 513).is_err());
        assert!(TrellisEmbedding::new(groups * (1 + 16 * k) + 2, &signs, groups, 300).is_err());
        assert!(TrellisEmbedding::new(groups * (1 + 16 * 9), &signs, groups, 300).is_err());
        assert!(TrellisEmbedding::new(groups * (1 + 16 * k), &signs[1..], groups, 300).is_err());
        let mut nan = signs.clone();
        nan[3] = half::f16::NAN;
        assert!(TrellisEmbedding::new(groups * (1 + 16 * k), &nan, groups, 300).is_err());
        Ok(())
    }

    /// ENGINE-2026-12-04-QWEN4-EMBED-TRELLIS: token embedding rows of turboderp's Qwen4 EXL3
    /// build against ExLlamaV3's `ngram_codec.dequant_rows` with `signs` (the CPU path of
    /// `TableEmbedding.decode`, cases written by `embed_oracle.py`), bit for bit.
    #[test]
    #[ignore = "needs a turboderp Qwen4 EXL3 checkpoint and its oracle file"]
    fn real_embedding_rows_match_the_exllamav3_codec() -> Result<()> {
        let model =
            std::env::var_os("MLXL3_QWEN4_EMBED_MODEL").context("MLXL3_QWEN4_EMBED_MODEL")?;
        let oracle =
            std::env::var_os("MLXL3_QWEN4_EMBED_ORACLE").context("MLXL3_QWEN4_EMBED_ORACLE")?;
        let c = crate::checkpoint::inspect(std::path::Path::new(&model))?;
        let key = "model.language_model.embed_tokens";
        let trellis = c
            .tensors
            .get(&format!("{key}.trellis"))
            .context("trellis")?;
        let signs = c.tensors.get(&format!("{key}.signs")).context("signs")?;
        let sign_values: Vec<half::f16> = signs
            .read_bytes()?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b))
            .collect();
        let oracle: serde_json::Value = serde_json::from_slice(&std::fs::read(oracle)?)?;
        let hidden = oracle["hidden"].as_u64().context("hidden")? as usize;
        let table = TrellisEmbedding::new(trellis.shape[1], &sign_values, signs.shape[0], hidden)?;
        ensure!(oracle["K"] == table.k && oracle["groups"] == table.groups);
        let cases = oracle["cases"].as_array().context("cases")?;
        ensure!(cases.len() >= 50, "only {} oracle rows", cases.len());
        let (file, base) = trellis.source()?;
        let row_bytes = 2 * table.row_words();
        let mut decoded = Vec::new();
        let mut expected_all = Vec::new();
        for case in cases {
            let row = case["row"].as_u64().context("row")?;
            let mut bytes = vec![0; row_bytes];
            file.read_exact_at(&mut bytes, base + row * row_bytes as u64)?;
            let mut values = vec![0u16; hidden];
            table.decode_row(&bytes, &mut values)?;
            let expected: Vec<u16> = serde_json::from_value(case["bits"].clone())?;
            ensure!(values == expected, "row {row}");
            decoded.extend(bytes);
            expected_all.extend(expected);
        }
        ensure!(table.decode_table(&decoded, cases.len(), 8)? == expected_all);
        Ok(())
    }

    /// ENGINE-2026-12-04-QWEN4-NGRAM-TRELLIS: rows of a real trellis table against ExLlamaV3's
    /// `ngram_codec.dequant_rows` (cases written by `trellis_oracle.py`), bit for bit.
    #[test]
    #[ignore = "needs the 0xzknw Qwen4 EXL3 n-gram table and its oracle file"]
    fn real_trellis_rows_match_the_exllamav3_codec() -> Result<()> {
        let model =
            std::env::var_os("MLXL3_QWEN4_NGRAM_MODEL").context("MLXL3_QWEN4_NGRAM_MODEL")?;
        let oracle =
            std::env::var_os("MLXL3_QWEN4_NGRAM_ORACLE").context("MLXL3_QWEN4_NGRAM_ORACLE")?;
        let c = crate::checkpoint::inspect(std::path::Path::new(&model))?;
        let prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let bank = PlainNgrams::load(&c, prefix, 248044, 8, 2048)?;
        let PleEncoding::Trellis(trellis) = &bank.encoding else {
            anyhow::bail!("expected a trellis table")
        };
        let oracle: serde_json::Value = serde_json::from_slice(&std::fs::read(oracle)?)?;
        ensure!(oracle["K"] == trellis.k && oracle["width"] == bank.row_width);
        let cases = oracle["cases"].as_array().context("cases")?;
        ensure!(cases.len() >= 100, "only {} oracle rows", cases.len());
        let width_bytes = bank.row_bytes()?;
        for case in cases {
            let shard = &bank.shards[case["shard"].as_u64().context("shard")? as usize];
            let (file, base) = shard.source()?;
            let row = case["row"].as_u64().context("row")?;
            let offset =
                flash_support::row_offset(base, row, shard.shape[0] as u64, width_bytes as u64)
                    .context("offset")?;
            let mut bytes = vec![0; width_bytes];
            file.read_exact_at(&mut bytes, offset)?;
            let mut values = Vec::new();
            trellis.decode(
                case["head"].as_u64().context("head")? as usize,
                bank.row_width,
                &bytes,
                &mut values,
            )?;
            let expected: Vec<u16> = serde_json::from_value(case["bits"].clone())?;
            ensure!(values == expected, "row {row} of shard {}", case["shard"]);
        }
        // the full read path: 16 heads of 128 F16 values per token, history kept
        let mut bank = bank;
        let one = bank.read(42)?;
        ensure!(one.len() == 16 * 128 && bank.previous == [42, 248044]);
        bank.reset();
        let many = bank.read_many(&[42, 7, 99], 4)?;
        bank.reset();
        let mut serial = Vec::new();
        for token in [42, 7, 99] {
            serial.extend(bank.read(token)?);
        }
        ensure!(many == serial && many[..2048] == one[..]);
        ensure!(bank.read_bf16(5).is_err());
        Ok(())
    }

    /// A one-shard safetensors file holding `tensors` (name, dtype, shape, bytes), inspected.
    fn tensor_file(
        path: &std::path::Path,
        tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)>,
    ) -> Result<std::collections::BTreeMap<String, TensorInfo>> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let from = data.len();
            data.extend(bytes);
            header.insert(
                name.to_owned(),
                serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[from,data.len()]}),
            );
        }
        let text = serde_json::to_vec(&header)?;
        let mut file = std::fs::File::create(path)?;
        file.write_all(&(text.len() as u64).to_le_bytes())?;
        file.write_all(&text)?;
        file.write_all(&data)?;
        drop(file);
        Ok(crate::checkpoint::read_header(path)?.into_iter().collect())
    }

    /// Boundary ids (first, second, last, repeats), then enough pseudo-random ones to take the
    /// threaded path.
    fn embedding_ids(seed: &mut u64, vocab: usize) -> Vec<u32> {
        let last = vocab as u32 - 1;
        let mut ids = vec![0, 1, last, last, 0];
        ids.extend(
            words(seed, 3 * EMBEDDING_PARALLEL_ROWS)
                .into_iter()
                .map(|w| u32::from(w) % vocab as u32),
        );
        ids
    }

    /// SPEED-2026-12-04-QWEN4-EMBED-LAZY: the rows read on demand from a trellis table are the
    /// rows of the table decoded whole, for boundary, repeated and random ids, on any thread
    /// count; ids past the vocabulary, tables that do not match their shape and a file cut after
    /// inspection are refused.
    #[test]
    fn lazy_trellis_embedding_rows_are_the_decoded_table_rows() -> Result<()> {
        let mut seed = 0x1a2b_2026_1204_u64;
        let (k, groups, hidden, vocab) = (6usize, 2usize, 300usize, 131usize);
        let ring = 1 + 16 * k;
        let row_words = groups * ring;
        let mut raw = words(&mut seed, vocab * row_words);
        for row in 0..vocab {
            for g in 0..groups {
                raw[row * row_words + g * ring] =
                    half::f16::from_f32((1 + (row + 3 * g) % 13) as f32 / 512.0).to_bits();
            }
        }
        let table: Vec<u8> = raw.iter().flat_map(|w| w.to_le_bytes()).collect();
        let signs: Vec<u8> = words(&mut seed, groups * EMBEDDING_GROUP)
            .into_iter()
            .flat_map(|w| half::f16::from_f32(if w & 1 == 0 { 1.0 } else { -1.0 }).to_le_bytes())
            .collect();
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let tensors = tensor_file(
            &path,
            vec![
                ("e.trellis", "I16", vec![vocab, row_words], table.clone()),
                (
                    "e.signs",
                    "F16",
                    vec![groups, EMBEDDING_GROUP],
                    signs.clone(),
                ),
                (
                    "e.short",
                    "I16",
                    vec![vocab - 1, row_words],
                    table[..(vocab - 1) * 2 * row_words].to_vec(),
                ),
                (
                    "e.float",
                    "F32",
                    vec![groups, EMBEDDING_GROUP / 2],
                    signs.clone(),
                ),
            ],
        )?;
        let (trellis, sign_info) = (&tensors["e.trellis"], &tensors["e.signs"]);
        let whole = TrellisEmbedding::from_tensors(trellis, sign_info, vocab, hidden)?
            .decode_table(&table, vocab, 3)?;
        ensure!(whole.len() == vocab * hidden);
        let rows = EmbeddingRows::trellis(trellis, sign_info, vocab, hidden)?;
        ensure!(rows.hidden() == hidden);
        let ids = embedding_ids(&mut seed, vocab);
        let expected: Vec<u16> = ids
            .iter()
            .flat_map(|&id| whole[id as usize * hidden..(id as usize + 1) * hidden].to_vec())
            .collect();
        ensure!(ids.len() >= EMBEDDING_PARALLEL_ROWS && expected.len() == ids.len() * hidden);
        // rows differ from one another, so a shifted or swapped row cannot pass
        ensure!(whole[..hidden] != whole[hidden..2 * hidden]);
        for threads in [0, 1, 2, 3, 8, 1000] {
            ensure!(rows.read(&ids, threads)? == expected, "{threads} threads");
        }
        for (i, &id) in ids.iter().enumerate().take(8) {
            ensure!(rows.read(&[id], 8)? == expected[i * hidden..(i + 1) * hidden]);
        }
        ensure!(rows.read(&[], 8)?.is_empty());
        // one id past the table, alone and at the end of a threaded batch
        ensure!(rows.read(&[vocab as u32], 1).is_err());
        let mut past = ids.clone();
        past.push(vocab as u32);
        ensure!(rows.read(&past, 8).is_err() && rows.read(&[u32::MAX], 1).is_err());
        // shapes and types the table does not have
        ensure!(EmbeddingRows::trellis(trellis, sign_info, vocab + 1, hidden).is_err());
        ensure!(
            EmbeddingRows::trellis(trellis, sign_info, vocab, 2 * EMBEDDING_GROUP + 1).is_err()
        );
        ensure!(EmbeddingRows::trellis(&tensors["e.short"], sign_info, vocab, hidden).is_err());
        ensure!(EmbeddingRows::trellis(trellis, &tensors["e.float"], vocab, hidden).is_err());
        ensure!(EmbeddingRows::trellis(sign_info, sign_info, groups, hidden).is_err());
        ensure!(EmbeddingRows::stored(trellis, vocab, row_words).is_err());
        // a nonfinite scale is refused when its row is read, not before
        let mut bad = raw.clone();
        bad[5 * row_words] = half::f16::INFINITY.to_bits();
        let bad_path = dir.path().join("bad.safetensors");
        let bad_bytes: Vec<u8> = bad.iter().flat_map(|w| w.to_le_bytes()).collect();
        let bad_tensors = tensor_file(
            &bad_path,
            vec![
                ("e.trellis", "I16", vec![vocab, row_words], bad_bytes),
                ("e.signs", "F16", vec![groups, EMBEDDING_GROUP], signs),
            ],
        )?;
        let bad_rows = EmbeddingRows::trellis(
            &bad_tensors["e.trellis"],
            &bad_tensors["e.signs"],
            vocab,
            hidden,
        )?;
        ensure!(
            bad_rows.read(&[4, 6], 1)?
                == [
                    &whole[4 * hidden..5 * hidden],
                    &whole[6 * hidden..7 * hidden]
                ]
                .concat()
        );
        ensure!(bad_rows.read(&[5], 1).is_err());
        // the file shrinks after inspection: reads fail instead of returning other bytes
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)?
            .set_len(trellis.payload_offset + trellis.data_offsets[1] - 2)?;
        ensure!(rows.read(&[0], 1).is_err());
        Ok(())
    }

    /// SPEED-2026-12-04-QWEN4-EMBED-LAZY: rows of a stored BF16 or F16 table come back with the
    /// stored bits, values outside the f16 range and NaN payloads included.
    #[test]
    fn lazy_stored_embedding_rows_are_the_stored_bits() -> Result<()> {
        let mut seed = 0x0bf1_6000_2026_u64;
        let (vocab, hidden) = (97usize, 37usize);
        let mut raw = words(&mut seed, vocab * hidden);
        raw[0] = half::bf16::from_f32(1.0e30).to_bits();
        raw[1] = 0x7fc1;
        raw[vocab * hidden - 1] = half::bf16::from_f32(-3.5).to_bits();
        let bytes: Vec<u8> = raw.iter().flat_map(|w| w.to_le_bytes()).collect();
        let dir = tempfile::tempdir()?;
        let tensors = tensor_file(
            &dir.path().join("model.safetensors"),
            vec![
                ("e.weight", "BF16", vec![vocab, hidden], bytes.clone()),
                ("e.half", "F16", vec![vocab, hidden], bytes.clone()),
                (
                    "e.wide",
                    "F32",
                    vec![vocab, hidden / 2],
                    bytes[..vocab * (hidden / 2) * 4].to_vec(),
                ),
                ("e.flat", "BF16", vec![vocab * hidden], bytes),
            ],
        )?;
        let ids = embedding_ids(&mut seed, vocab);
        let expected: Vec<u16> = ids
            .iter()
            .flat_map(|&id| raw[id as usize * hidden..(id as usize + 1) * hidden].to_vec())
            .collect();
        for name in ["e.weight", "e.half"] {
            let rows = EmbeddingRows::stored(&tensors[name], vocab, hidden)?;
            for threads in [1, 4, 8] {
                ensure!(
                    rows.read(&ids, threads)? == expected,
                    "{name}, {threads} threads"
                );
            }
            ensure!(rows.read(&[vocab as u32 - 1], 1)? == raw[(vocab - 1) * hidden..]);
            ensure!(rows.read(&[vocab as u32], 1).is_err());
        }
        ensure!(EmbeddingRows::stored(&tensors["e.wide"], vocab, hidden / 2).is_err());
        ensure!(EmbeddingRows::stored(&tensors["e.flat"], vocab, hidden).is_err());
        ensure!(EmbeddingRows::stored(&tensors["e.weight"], hidden, vocab).is_err());
        ensure!(EmbeddingRows::stored(&tensors["e.weight"], vocab - 1, hidden).is_err());
        Ok(())
    }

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
    fn fitq_token_and_ple_rows_use_signed_scales_and_local_shard_positions() -> Result<()> {
        use crate::trellis::fitq::{Kind, Spec};
        let dir = tempfile::tempdir()?;
        let mut c = fixture(dir.path())?;
        let prefix = "ple.ngram_embedding";
        let part =
            |name: &str, data: &[u8], dtype: &str, shape: Vec<usize>| -> Result<TensorInfo> {
                let path = dir.path().join(name);
                std::fs::write(&path, data)?;
                Ok(TensorInfo {
                    dtype: dtype.into(),
                    shape,
                    data_offsets: [0, data.len() as u64],
                    handle: Some(std::fs::File::open(&path)?.into()),
                    file: path,
                    payload_offset: 0,
                    packed: None,
                    affine_input: None,
                    fitq: None,
                })
            };
        let scales = [[1., -2., 0.25], [2., -0.5, 1.]];
        for (index, values) in scales.into_iter().enumerate() {
            let p = format!("{prefix}.shard_{index}");
            let key = format!("{p}.weight");
            let mut table = part(
                &format!("stream{index}"),
                &[0, 255, 129, 130, 128, 127],
                "U8",
                vec![3, 2],
            )?;
            table.fitq = Some(
                Spec {
                    kind: Kind::Int8Row,
                    input: 2,
                    output: 3,
                    unit: 1.,
                    code: 0,
                    rot_in: 1,
                    rot_out: 1,
                    a8: false,
                }
                .into(),
            );
            let bytes: Vec<u8> = values
                .into_iter()
                .flat_map(|x| half::f16::from_f32(x).to_le_bytes())
                .collect();
            let scale = part(&format!("scale{index}"), &bytes, "F16", vec![3])?;
            if index == 0 {
                let rows = EmbeddingRows::int8row(&table, &scale, 3, 2)?;
                let expected =
                    [-2., -4., -128., 127., 0., -0.25].map(|v| half::f16::from_f32(v).to_bits());
                assert_eq!(rows.read(&[1, 0, 2], 1)?, expected);
                let repeated: Vec<_> = (0..32).flat_map(|_| [1, 0, 2]).collect();
                assert_eq!(rows.read(&repeated, 4)?, expected.repeat(32));
                assert!(rows.read(&[3], 1).is_err());
            }
            c.tensors.insert(key, table.clone());
            c.tensors.insert(format!("{p}.fitq_streams"), table);
            c.tensors.insert(format!("{p}.fitq_s_row"), scale);
        }
        let mut bank = PlainNgrams::load(&c, prefix, 9, 1, 4)?;
        // First token addresses global rows 1 and 4 (local row 1 in two different shards).
        let row_2 = [-2., -4., -0.5, -1.].map(|v| half::f16::from_f32(v).to_bits());
        let row_9 = [-2., -4., 0., -0.25].map(|v| half::f16::from_f32(v).to_bits());
        assert_eq!(bank.read(2)?, row_2);
        assert_eq!(bank.read(9)?, row_9);
        bank.reset();
        assert_eq!(bank.read_many(&[2, 9], 3)?, [row_2, row_9].concat());
        bank.reset();
        assert!(bank.read_bf16(2).is_err());
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(dir.path().join("scale1"))?;
        f.write_all_at(&half::f16::NAN.to_le_bytes(), 2)?;
        assert!(bank.read_many(&[9, 2, 2], 2).is_err());
        assert_eq!(bank.previous, [9, 9]);
        f.set_len(3)?;
        assert!(bank.read(2).is_err());
        assert_eq!(bank.previous, [9, 9]);
        c.tensors.remove(&format!("{prefix}.shard_1.fitq_s_row"));
        assert!(PlainNgrams::load(&c, prefix, 9, 1, 4).is_err());
        Ok(())
    }

    #[test]
    fn exlr8_ple_sidecar_preserves_global_rows_and_validates_geometry() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut c = fixture(dir.path())?;
        c.model_type = "qwen4_moe".into();
        let name = "model.language_model.layers.1.ple.ple_embedding";
        let prefix = format!("{name}.ngram_embedding");
        c.tensors = c
            .tensors
            .into_iter()
            .filter(|(k, _)| !k.contains("shard_"))
            .map(|(k, v)| (k.replacen("ple", name, 1), v))
            .collect();
        // A Q8 head identifies the archive as EXLR8 to Checkpoint::format_name.
        let mut marker = c.tensors[&format!("{name}.layer_multipliers")].clone();
        marker.dtype = "I8".into();
        marker.shape = vec![3, 8];
        c.tensors.insert("lm_head.q8".into(), marker);
        let ple = dir.path().join("ple");
        std::fs::create_dir(&ple)?;
        let manifest = ple.join("exlr8-ple-L001.json");
        let binary = ple.join("exlr8-ple-L001.bin");
        let mut metadata = serde_json::json!({"format":"g6ple-v1","layer":1,"dtype":"nf4_row","dim":2,"rows":6,"row_bytes":3,"file":"exlr8-ple-L001.bin","file_bytes":18,"shards":2,"shard_rows":[3,3]});
        std::fs::write(&manifest, serde_json::to_vec(&metadata)?)?;
        let mut blob = Vec::new();
        // Width two, low nibble = -1, high nibble = +1. Use distinct BF16 scales by global row.
        for r in 1..=6 {
            blob.push(0xf0);
            blob.extend(half::bf16::from_f32(r as f32).to_le_bytes());
        }
        std::fs::write(&binary, &blob)?;
        let mut bank = PlainNgrams::load(&c, &prefix, 9, 1, 4)?;
        let first = [-2., 2., -5., 5.].map(|v| half::f16::from_f32(v).to_bits());
        let second = [-2., 2., -3., 3.].map(|v| half::f16::from_f32(v).to_bits());
        assert_eq!(bank.read(2)?, first);
        bank.reset();
        assert_eq!(bank.read_many(&[2, 9], 2)?, [first, second].concat());
        bank.reset();
        assert!(bank.read_bf16(2).is_err());
        let f = std::fs::OpenOptions::new().write(true).open(&binary)?;
        f.write_all_at(&half::bf16::from_f32(-1.).to_le_bytes(), 4 * 3 + 1)?;
        assert!(bank.read(2).is_err(), "negative absmax");
        assert_eq!(bank.previous, [9, 9]);
        f.write_all_at(&half::bf16::ZERO.to_le_bytes(), 4 * 3 + 1)?;
        let zero = bank.read(2)?;
        assert!(
            zero.len() == 4
                && zero[2..]
                    .iter()
                    .all(|&b| half::f16::from_bits(b).to_f32() == 0.)
        );
        bank.reset();
        f.write_all_at(&half::bf16::INFINITY.to_le_bytes(), 4 * 3 + 1)?;
        assert!(bank.read(2).is_err());
        assert_eq!(bank.previous, [9, 9]);
        f.set_len(17)?;
        assert!(bank.read_many(&[9, 2], 2).is_err());
        assert_eq!(bank.previous, [9, 9]);
        assert!(PlainNgrams::load(&c, &prefix, 9, 1, 4).is_err());
        std::fs::write(&binary, &blob)?;
        metadata["shard_rows"] = serde_json::json!([3, 1]);
        std::fs::write(&manifest, serde_json::to_vec(&metadata)?)?;
        assert!(PlainNgrams::load(&c, &prefix, 9, 1, 4).is_err());
        metadata["shard_rows"] = serde_json::json!([3, 3]);
        metadata["file"] = serde_json::json!("../exlr8-ple-L001.bin");
        std::fs::write(&manifest, serde_json::to_vec(&metadata)?)?;
        assert!(PlainNgrams::load(&c, &prefix, 9, 1, 4).is_err());
        Ok(())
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
    fn read_many_revalidates_only_touched_shards_on_every_call() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let checkpoint = fixture(dir.path())?;
        let mut bank = PlainNgrams::load(&checkpoint, "ple.ngram_embedding", 9, 1, 4)?;
        let words = |values: [u16; 4]| values.map(|v| half::f16::from_f32(v as f32).to_bits());
        let expected = [words([10, 11, 40, 41]), words([10, 11, 20, 21])].concat();
        assert_eq!(bank.read_many(&[2, 9], 2)?, expected);
        bank.reset();

        // Both tensors share one file. Only the unused padding row of the second tensor is cut.
        let shard = &bank.shards[1];
        let end = shard.payload_offset + shard.data_offsets[1];
        let file = std::fs::OpenOptions::new().write(true).open(&shard.file)?;
        file.set_len(end - 1)?;
        assert_eq!(bank.read_many(&[9], 2)?, words([0, 1, 20, 21]));
        let previous = bank.previous;
        let error = bank.read_many(&[9, 2], 2).unwrap_err();
        assert!(error.to_string().contains("truncated"), "{error}");
        assert_eq!(bank.previous, previous);

        file.set_len(end)?;
        assert_eq!(bank.read_many(&[2, 9], 2)?, expected);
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
