//! Qwen4-MoE (`qwen4_moe`) text inference with EXL3, EXLR8 or FITQ expert banks.
//!
//! The trunk is Qwen3.5-MoE (Gated DeltaNet on three layers of four, gated GQA attention on the
//! fourth, 256 routed experts plus a shared expert) with the Qwen3.8 Flash Next additions:
//! four gated-residual hyper-connection streams in place of the layer norms, QSA sparse full
//! attention (an indexer keeps `indexer_budget` tokens of compressed blocks once the context is
//! longer than that), a sigmoid-gated GDN output norm, and a PLE layer that injects hashed n-gram
//! embeddings read from the BF16 table on disk. Every operation runs on `[T, ...]` rows, so a
//! prompt chunk is one batched pass; the semantics of each block follow the Flash Next
//! implementation in `qwen4.rs` (single-row) generalized to the configured dimensions.
//!
//! Architecture: Qwen / transformers / ExLlamaV3 (Apache-2.0 / MIT); see THIRD_PARTY_NOTICES.md.
use crate::{
    array::{self, Array, Dtype},
    checkpoint::Checkpoint,
    convert_qwen_flash::{EmbeddingRows, PlainNgrams, TrellisEmbedding},
    lfm2::{Projection, half_weight},
    linear::checkpoint_array,
    qwen4_mask::qsa_mask_grid,
    qwen35::{GatedDelta, Moe},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    fs::File,
    path::{Path, PathBuf},
};

/// Hyper-connection streams (the GPU mixing kernels assume four).
const STREAMS: i32 = 4;
/// Longest supported request, as the SourceHat release card states (262,144 tokens).
const MAX_CONTEXT: i32 = 262_144;
/// Prompt rows per batched pass; bounds the QSA mask (`rows x context` halves).
pub const PREFILL_CHUNK: usize = crate::contracts::mia_prefill::CHUNK;
/// Dilation of the PLE causal convolution (taps at t-9, t-6, t-3, t).
/// Rows from which a PLE batch reads its n-gram rows on [`PLE_READ_THREADS`] threads.
const PLE_PARALLEL_ROWS: usize = 8;
const PLE_READ_THREADS: usize = 16;
const PLE_DILATION: i32 = 3;

#[derive(Deserialize)]
struct Root {
    model_type: String,
    text_config: TextConfig,
}

#[derive(Deserialize)]
struct RopeParameters {
    rope_theta: f32,
    partial_rotary_factor: f32,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TokenIds {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Deserialize)]
struct TextConfig {
    hidden_size: i32,
    hc_count: i32,
    hc_lowrank: i32,
    num_hidden_layers: usize,
    num_attention_heads: i32,
    num_key_value_heads: i32,
    head_dim: i32,
    linear_num_key_heads: i32,
    linear_num_value_heads: i32,
    linear_key_head_dim: i32,
    linear_value_head_dim: i32,
    linear_conv_kernel_dim: i32,
    num_experts: i32,
    num_experts_per_tok: usize,
    moe_intermediate_size: i32,
    shared_expert_intermediate_size: i32,
    indexer_n_heads: i32,
    indexer_kv_heads: i32,
    indexer_head_dim: i32,
    indexer_budget: i32,
    indexer_compress_ratio: i32,
    output_gate_type: String,
    ple_layer_ids: Vec<usize>,
    ple_embed_dim: i32,
    ple_conv_kernel_size: i32,
    ngram_size: i32,
    heads_per_ngram: usize,
    eos_token_id: TokenIds,
    vocab_size: i32,
    max_position_embeddings: i64,
    rms_norm_eps: f32,
    rope_parameters: RopeParameters,
    layer_types: Vec<String>,
    tie_word_embeddings: bool,
}

/// Validated model dimensions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Dims {
    pub hidden: i32,
    pub lowrank: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub rope_dims: i32,
    pub index_heads: i32,
    pub index_dim: i32,
    pub index_rope_dims: i32,
    /// Compressed blocks kept by the indexer (`indexer_budget / indexer_compress_ratio`).
    pub index_blocks: i32,
    pub ratio: i32,
    pub vocab: i32,
    pub context: i32,
    pub eps: f32,
    pub theta: f32,
    pub eos: u32,
}

impl TextConfig {
    fn eos(&self) -> Option<u32> {
        match &self.eos_token_id {
            TokenIds::One(id) => Some(*id),
            TokenIds::Many(ids) => ids.first().copied(),
        }
    }

    fn dims(&self) -> Result<Dims> {
        let rotary = self.rope_parameters.partial_rotary_factor;
        ensure!(
            rotary > 0. && rotary <= 1.,
            "invalid Qwen4 partial rotary factor"
        );
        let rope_dims = (self.head_dim as f32 * rotary) as i32;
        // ENGINE-2026-12-05-QWEN4-INDEX-ROPE: the indexer rotates with the attention's rope (its
        // partial width and frequencies), as transformers `qwen4_exp` and ExLlamaV3 do
        let index_rope_dims = rope_dims;
        ensure!(
            self.hidden_size > 0
                && self.hc_count == STREAMS
                && self.hc_lowrank > 0
                && self.num_hidden_layers > 0
                && self.layer_types.len() == self.num_hidden_layers
                && self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self.num_attention_heads % self.num_key_value_heads == 0
                && self.head_dim > 0
                && rope_dims > 0
                && rope_dims % 2 == 0
                && rope_dims <= self.head_dim
                && self.linear_conv_kernel_dim > 0
                && self.num_experts > 0
                && self.num_experts_per_tok > 0
                && self.num_experts_per_tok <= self.num_experts as usize
                && self.moe_intermediate_size > 0
                && self.shared_expert_intermediate_size > 0
                && self.vocab_size > 0
                && !self.tie_word_embeddings,
            "unsupported Qwen4-MoE dimensions"
        );
        ensure!(
            self.indexer_n_heads > 0
                && self.indexer_kv_heads == 1
                && self.indexer_head_dim > 0
                && index_rope_dims > 0
                && index_rope_dims % 2 == 0
                && index_rope_dims <= self.indexer_head_dim
                && self.indexer_compress_ratio > 0
                && self.indexer_budget > 0
                && self.indexer_budget % self.indexer_compress_ratio == 0,
            "unsupported Qwen4-MoE QSA indexer"
        );
        ensure!(
            self.output_gate_type == "sigmoid",
            "unsupported Qwen4-MoE GDN output gate {:?}",
            self.output_gate_type
        );
        ensure!(
            self.ple_layer_ids.len() <= 1
                && self
                    .ple_layer_ids
                    .iter()
                    .all(|&id| id >= 1 && id <= self.num_hidden_layers)
                && self.ple_embed_dim == self.hidden_size
                && self.ple_conv_kernel_size == 4
                && self.ngram_size == PLE_DILATION
                && self.heads_per_ngram > 0,
            "unsupported Qwen4-MoE PLE layer"
        );
        for kind in &self.layer_types {
            ensure!(
                kind == "linear_attention" || kind == "full_attention",
                "unsupported Qwen4-MoE layer type {kind}"
            );
        }
        ensure!(
            self.rms_norm_eps.is_finite()
                && self.rms_norm_eps > 0.
                && self.rope_parameters.rope_theta.is_finite()
                && self.rope_parameters.rope_theta > 0.,
            "invalid Qwen4-MoE numerical configuration"
        );
        let context = i32::try_from(self.max_position_embeddings.clamp(1, MAX_CONTEXT as i64))?;
        Ok(Dims {
            hidden: self.hidden_size,
            lowrank: self.hc_lowrank,
            heads: self.num_attention_heads,
            kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            rope_dims,
            index_heads: self.indexer_n_heads,
            index_dim: self.indexer_head_dim,
            index_rope_dims,
            index_blocks: self.indexer_budget / self.indexer_compress_ratio,
            ratio: self.indexer_compress_ratio,
            vocab: self.vocab_size,
            context,
            eps: self.rms_norm_eps,
            theta: self.rope_parameters.rope_theta,
            eos: self.eos().context("missing Qwen4-MoE eos_token_id")?,
        })
    }
}

/// RMS norm over `groups` slices of `width`, with `(1 + w)` gains when `zero_centered`.
struct Norm {
    gain: Array,
    width: i32,
    groups: i32,
    eps: f32,
    zero_centered: bool,
}

impl Norm {
    fn load(
        c: &Checkpoint,
        name: &str,
        width: i32,
        groups: i32,
        eps: f32,
        zero_centered: bool,
    ) -> Result<Self> {
        let raw = checkpoint_array(c, name)?;
        ensure!(
            raw.shape() == [width * groups]
                && matches!(
                    raw.dtype(),
                    Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32
                ),
            "invalid Qwen4 norm {name}"
        );
        let gain = raw.astype(Dtype::Float32)?;
        gain.eval()?;
        Ok(Self {
            gain,
            width,
            groups,
            eps,
            zero_centered,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        ensure!(
            x.shape().last() == Some(&(self.width * self.groups)),
            "invalid Qwen4 norm input shape"
        );
        if self.zero_centered && hc_glue::norm_ready(x, &self.gain, self.width, self.groups) {
            return hc_glue::norm(x, &self.gain, self.eps, self.width, self.groups);
        }
        let mut shape = x.shape().to_vec();
        if self.groups > 1 {
            *shape.last_mut().context("empty Qwen4 norm input")? = self.groups;
            shape.push(self.width);
        }
        let grouped = x.reshape(&shape)?;
        let value = if self.zero_centered {
            let gain = if self.groups > 1 {
                self.gain.reshape(&[self.groups, self.width])?
            } else {
                self.gain.try_clone()?
            };
            grouped.qwen4_rms_norm(&gain, self.eps)?
        } else {
            grouped.rms_norm(&self.gain, self.eps)?
        };
        value.reshape(x.shape())
    }
}

/// Gated-residual hyper-connection site: reads one branch input from the four streams and,
/// with `inject`, the per-stream weights its branch output is written back with.
struct Hc {
    norm: Norm,
    down: Projection,
    up: Projection,
    inject: Option<Projection>,
    hidden: i32,
    mia_mlp: bool,
}

#[cfg(test)]
thread_local! {
    static HC_PAIR_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl Hc {
    fn load(c: &Checkpoint, p: &str, d: &Dims, combine: bool) -> Result<Self> {
        let width = d.hidden * STREAMS;
        // The layout is verified in the local layer, including the integer K2
        // MUL1 marker. Other numeric profiles and the MTP draft use stock HC.
        let mia_mlp = p
            .strip_suffix(".mlp_hyper_connection")
            .is_some_and(|layer| {
                if !layer.starts_with("model.language_model.layers.") {
                    return false;
                }
                let gate = format!("{layer}.mlp.experts.0.gate_proj");
                c.tensors.contains_key(&format!("{gate}.mul1"))
                    && c.tensors.get(&format!("{gate}.trellis")).is_some_and(|t| {
                        matches!(t.dtype.as_str(), "I16" | "U16") && t.shape == [128, 32, 32]
                    })
            });
        Ok(Self {
            norm: Norm::load(
                c,
                &format!("{p}.hc_norm.weight"),
                d.hidden,
                STREAMS,
                d.eps,
                true,
            )?,
            down: Projection::load(
                c,
                &format!("{p}.input_mix_weight_down"),
                width,
                d.lowrank,
                false,
            )?,
            up: Projection::load(
                c,
                &format!("{p}.input_mix_weight_up"),
                d.lowrank,
                width,
                false,
            )?,
            inject: combine
                .then(|| {
                    Projection::load(
                        c,
                        &format!("{p}.block_inject_weight"),
                        width,
                        STREAMS,
                        false,
                    )
                })
                .transpose()?,
            hidden: d.hidden,
            mia_mlp,
        })
    }

    /// `streams [T, 4H]` (F32) to the branch input `[T, H]` and the injection gates `[T, 4]`.
    fn read(&self, streams: &Array) -> Result<(Array, Option<Array>)> {
        let normalized = self.norm.forward(streams)?;
        self.read_normalized(&normalized)
    }

    fn read_normalized(&self, normalized: &Array) -> Result<(Array, Option<Array>)> {
        let rows = normalized.shape()[0];
        let weights = self
            .up
            .forward(&self.down.forward(normalized)?.qwen4_hc_activate()?)?;
        let mixed = Self::mix(&weights, normalized, rows, self.hidden)?;
        let injection = self
            .inject
            .as_ref()
            .map(|p| {
                p.forward(normalized)?
                    .qwen4_hc_gate()?
                    .reshape(&[rows, STREAMS])
            })
            .transpose()?;
        Ok((mixed, injection))
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: [`Self::read`] of verification rows `[1, 4H]`, one result
    /// per row. Norm, activation, mix and gate run on each row alone, as in a decode row; the
    /// three weight matrices are read once for all rows ([`Projection::forward_rows`]).
    fn read_rows(&self, rows: &[Array]) -> Result<Vec<(Array, Option<Array>)>> {
        if let [row] = rows {
            return Ok(vec![self.read(row)?]);
        }
        let normalized = rows
            .iter()
            .map(|row| self.norm.forward(row))
            .collect::<Result<Vec<_>>>()?;
        static HC_PAIR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if rows.len() == 2
            && *HC_PAIR.get_or_init(|| std::env::var("MLXL3_MIA_V2_HC").as_deref() == Ok("1"))
            && hc_glue::enabled()
            && let Some(mixed) = self.down.hc_pair_mix(&self.up, &normalized, self.hidden)?
        {
            #[cfg(test)]
            HC_PAIR_CALLS.with(|counter| counter.set(counter.get() + 1));
            let injections = self
                .inject
                .as_ref()
                .map(|p| p.forward_rows(&normalized))
                .transpose()?;
            return mixed
                .into_iter()
                .enumerate()
                .map(|(i, row)| {
                    let gate = injections
                        .as_ref()
                        .map(|a| a[i].qwen4_hc_gate()?.reshape(&[1, STREAMS]))
                        .transpose()?;
                    Ok((row, gate))
                })
                .collect();
        }
        let lowrank = self
            .down
            .forward_rows(&normalized)?
            .iter()
            .map(Array::qwen4_hc_activate)
            .collect::<Result<Vec<_>>>()?;
        let weights = self.up.forward_rows(&lowrank)?;
        let injections = self
            .inject
            .as_ref()
            .map(|p| p.forward_rows(&normalized))
            .transpose()?;
        weights
            .iter()
            .zip(&normalized)
            .enumerate()
            .map(|(index, (weights, normalized))| {
                let mixed = Self::mix(weights, normalized, 1, self.hidden)?;
                let injection = injections
                    .as_ref()
                    .map(|rows| rows[index].qwen4_hc_gate()?.reshape(&[1, STREAMS]))
                    .transpose()?;
                Ok((mixed, injection))
            })
            .collect()
    }

    /// Mean over the streams of `sigmoid(weights) * normalized`, `[rows, hidden]`.
    fn mix(weights: &Array, normalized: &Array, rows: i32, hidden: i32) -> Result<Array> {
        if hc_glue::mix_ready(weights, normalized, hidden) {
            return hc_glue::mix(weights, normalized, hidden);
        }
        weights.qwen4_hc_mix(normalized)?.reshape(&[rows, hidden])
    }

    /// `streams + gate (x) branch`, per stream.
    fn write(streams: &Array, branch: &Array, gate: &Array, hidden: i32) -> Result<Array> {
        if hc_glue::write_ready(streams, branch, gate, hidden) {
            return hc_glue::write(streams, branch, gate, hidden);
        }
        let rows = streams.shape()[0];
        streams.add(
            &branch
                .astype(Dtype::Float32)?
                .reshape(&[rows, 1, hidden])?
                .mul(&gate.reshape(&[rows, STREAMS, 1])?)?
                .reshape(&[rows, STREAMS * hidden])?,
        )
    }
}

/// Strict `MLXL3_QWEN4_GDN_GLUE` parser (SPEED-2026-12-06-QWEN4-MIA-GDN-PREFILL-GLUE): `1` runs
/// the GDN convolution, SiLU, Q/K norms and output gate of whole prompt chunks fused (the
/// default: + 3 to + 6 % prefill, same bits); `0` keeps the MLX chains.
fn gdn_glue_setting(value: Option<&str>) -> Option<bool> {
    crate::contracts::binary_setting(value, true)
}

/// Rows of a prompt chunk whose GDN glue runs fused, read once.
fn gdn_glue_rows() -> Option<i32> {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| {
            gdn_glue_setting(std::env::var("MLXL3_QWEN4_GDN_GLUE").ok().as_deref()).unwrap_or(true)
        })
        .then_some(PREFILL_CHUNK as i32)
}

/// SPEED-2026-12-06-QWEN4-MIA-HC-GLUE: the hyper-connection norm, stream mix and write as one
/// Metal dispatch each, with the floating-point operations of the MLX chains in their order.
/// On by default; `MLXL3_QWEN4_HC_GLUE=0` keeps the MLX chains.
mod hc_glue {
    use super::{Norm, STREAMS};
    use crate::array::{self, Array, Dtype};
    use anyhow::{Context, Result, ensure};

    /// Strict `MLXL3_QWEN4_HC_GLUE` parser.
    pub(super) fn setting(value: Option<&str>) -> Option<bool> {
        crate::contracts::binary_setting(value, true)
    }

    #[cfg(test)]
    thread_local! {
        static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        static MIX_ORDER_TEST: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
        static WRITE_NORM_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
        pub(super) static WRITE_NORM_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[cfg(test)]
    pub(super) fn with_write_norm<T>(mode: u8, run: impl FnOnce() -> T) -> T {
        struct Restore(Option<u8>);
        impl Drop for Restore {
            fn drop(&mut self) {
                WRITE_NORM_TEST.with(|v| v.set(self.0));
            }
        }
        let _restore = Restore(WRITE_NORM_TEST.with(|v| v.replace(Some(mode))));
        run()
    }

    fn write_norm_enabled() -> bool {
        #[cfg(test)]
        if let Some(value) = WRITE_NORM_TEST.with(std::cell::Cell::get) {
            return value != 0;
        }
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("TRELLIS_MIA_PREFILL_HC").as_deref() == Ok("1"))
    }

    /// Runs `run` with the fused glue on or off on this thread.
    #[cfg(test)]
    pub(super) fn with<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                TEST.with(|cell| cell.set(self.0));
            }
        }
        let _restore = Restore(TEST.with(|cell| cell.replace(Some(enabled))));
        run()
    }

    /// Runs `run` with a deliberately different stream association in the mix (non-vacuity).
    #[cfg(test)]
    pub(super) fn with_wrong_mix_order<T>(run: impl FnOnce() -> T) -> T {
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                MIX_ORDER_TEST.with(|cell| cell.set(0));
            }
        }
        let _restore = Restore;
        MIX_ORDER_TEST.with(|cell| cell.set(1));
        run()
    }

    pub(super) fn enabled() -> bool {
        #[cfg(test)]
        if let Some(value) = TEST.with(std::cell::Cell::get) {
            return value;
        }
        static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *VALUE.get_or_init(|| {
            setting(std::env::var("MLXL3_QWEN4_HC_GLUE").ok().as_deref()).unwrap_or(true)
        })
    }

    /// A float constant as MLX 0.32.2 writes it into a compiled kernel: seven significant
    /// digits, then read back as F32 (`1 / 2048` becomes `0.0004882812`).
    pub(super) fn compiled_constant(value: f64) -> Result<f32> {
        format!("{value:.6e}")
            .parse::<f32>()
            .context("compiled constant")
    }

    fn norm_header(width: i32, groups: i32, eps: f32) -> Result<String> {
        Ok(format!(
            "#define WIDTH {width}u\n#define GROUPS {groups}u\n#define SIMDGROUPS {}u\n#define INVERSE_BITS {}u\n#define EPS_BITS {}u\n",
            width / 4 / 32,
            compiled_constant(1.0 / f64::from(width))?.to_bits(),
            eps.to_bits()
        ))
    }

    /// Whether [`norm`] reproduces the MLX chain for this slice: the order of the MLX row
    /// reduction (512 threads of four contiguous elements) and its printed `1 / width` constant
    /// were checked against MLX 0.32.2 for 2048 columns only.
    pub(super) fn norm_ready(x: &Array, gain: &Array, width: i32, groups: i32) -> bool {
        enabled()
            && groups == STREAMS
            && width == 2048
            && x.dtype() == Dtype::Float32
            && gain.dtype() == Dtype::Float32
            && x.shape().len() == 2
            && x.shape()[1] == width * groups
            && x.shape()[0] >= 1
    }

    /// `x [rows, groups * width]` (F32) normalized per `width` slice, with `(1 + gain)` gains.
    pub(super) fn norm(
        x: &Array,
        gain: &Array,
        eps: f32,
        width: i32,
        groups: i32,
    ) -> Result<Array> {
        ensure!(
            norm_ready(x, gain, width, groups),
            "invalid fused Qwen4 norm"
        );
        let rows = x.shape()[0];
        let threads = width / 4;
        let header = norm_header(width, groups, eps)?;
        Ok(array::metal_kernel(
            &format!("mlxl3_rs_qwen4_hc_norm_{width}_{groups}_{}", eps.to_bits()),
            &["x", "gain"],
            &["out"],
            &header,
            include_str!("../shaders/qwen4_hc_norm.metal"),
            &[x, &gain.reshape(&[groups * width])?],
            &[vec![rows, groups * width]],
            &[Dtype::Float32],
            [
                threads,
                rows.checked_mul(groups).context("norm grid overflow")?,
                1,
            ],
            [threads, 1, 1],
        )?
        .remove(0))
    }

    pub(super) fn mix_ready(weights: &Array, normalized: &Array, hidden: i32) -> bool {
        enabled()
            && weights.dtype() == Dtype::Float32
            && normalized.dtype() == Dtype::Float32
            && weights.shape().len() == 2
            && weights.shape() == normalized.shape()
            && weights.shape()[1] == hidden * STREAMS
            && weights.shape()[0] >= 1
    }

    /// Mean over the streams of `sigmoid(weights) * normalized`, `[rows, hidden]`.
    pub(super) fn mix(weights: &Array, normalized: &Array, hidden: i32) -> Result<Array> {
        ensure!(
            mix_ready(weights, normalized, hidden),
            "invalid fused Qwen4 mix"
        );
        let rows = weights.shape()[0];
        #[cfg(test)]
        let order = MIX_ORDER_TEST.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let order = 0;
        let header = format!(
            "#define HIDDEN {hidden}u\n#define STREAMS {STREAMS}u\n#define MIX_ORDER {order}\n#define INVERSE_BITS {}u\n",
            compiled_constant(1.0 / f64::from(STREAMS))?.to_bits()
        );
        Ok(array::metal_kernel(
            &format!("mlxl3_rs_qwen4_hc_mix_{hidden}_o{order}"),
            &["weights", "normalized"],
            &["out"],
            &header,
            include_str!("../shaders/qwen4_hc_mix.metal"),
            &[weights, normalized],
            &[vec![rows, hidden]],
            &[Dtype::Float32],
            [hidden, rows, 1],
            [hidden.min(64), 1, 1],
        )?
        .remove(0))
    }

    pub(super) fn write_ready(streams: &Array, branch: &Array, gate: &Array, hidden: i32) -> bool {
        enabled()
            && streams.dtype() == Dtype::Float32
            && gate.dtype() == Dtype::Float32
            && matches!(branch.dtype(), Dtype::Float16 | Dtype::Float32)
            && streams.shape().len() == 2
            && streams.shape()[1] == hidden * STREAMS
            && streams.shape()[0] >= 1
            && branch.shape() == [streams.shape()[0], hidden]
            && gate.shape() == [streams.shape()[0], STREAMS]
    }

    /// Return the updated streams and their MLP norm from the same register values.
    pub(super) fn write_norm(
        streams: &Array,
        branch: &Array,
        gate: &Array,
        norm: &Norm,
    ) -> Result<Option<(Array, Array)>> {
        if !write_norm_enabled()
            || !norm.zero_centered
            || !write_ready(streams, branch, gate, norm.width)
            || !norm_ready(streams, &norm.gain, norm.width, norm.groups)
        {
            return Ok(None);
        }
        let Some(grid) =
            crate::contracts::mia_hc::write_norm_grid(streams.shape()[0], norm.width, norm.groups)
        else {
            return Ok(None);
        };
        if !array::is_m5_gpu()? {
            return Ok(None);
        }
        let source = include_str!("../shaders/qwen4_hc_write_norm.metal");
        let name = format!(
            "mlxl3_rs_mia_hc_write_norm_{:?}_{}",
            branch.dtype(),
            norm.eps.to_bits()
        );
        #[cfg(test)]
        let mutant = (WRITE_NORM_TEST.with(std::cell::Cell::get) == Some(2))
            .then(|| source.replace("b * gate[group]", "-b * gate[group]"));
        #[cfg(test)]
        let name = if mutant.is_some() {
            format!("{name}_mutant")
        } else {
            name
        };
        #[cfg(test)]
        let source = mutant.as_deref().unwrap_or(source);
        let shape = streams.shape().to_vec();
        let mut both = array::metal_kernel(
            &name,
            &["streams", "branch", "gate", "gain"],
            &["state", "normalized"],
            &norm_header(norm.width, norm.groups, norm.eps)?,
            source,
            &[streams, branch, gate, &norm.gain],
            &[shape.clone(), shape],
            &[Dtype::Float32, Dtype::Float32],
            grid,
            [grid[0], 1, 1],
        )?
        .into_iter();
        let state = both.next().context("missing HC residual")?;
        let normalized = both.next().context("missing HC norm")?;
        #[cfg(test)]
        WRITE_NORM_CALLS.with(|n| n.set(n.get() + 1));
        Ok(Some((state, normalized)))
    }

    /// `streams + gate (x) branch`, per stream.
    pub(super) fn write(
        streams: &Array,
        branch: &Array,
        gate: &Array,
        hidden: i32,
    ) -> Result<Array> {
        ensure!(
            write_ready(streams, branch, gate, hidden),
            "invalid fused Qwen4 write"
        );
        let rows = streams.shape()[0];
        let header = format!("#define HIDDEN {hidden}u\n#define STREAMS {STREAMS}u\n");
        Ok(array::metal_kernel(
            &format!("mlxl3_rs_qwen4_hc_write_{hidden}_{:?}", branch.dtype()),
            &["streams", "branch", "gate"],
            &["out"],
            &header,
            include_str!("../shaders/qwen4_hc_write.metal"),
            &[streams, branch, gate],
            &[vec![rows, hidden * STREAMS]],
            &[Dtype::Float32],
            [hidden, rows, 1],
            [hidden.min(64), 1, 1],
        )?
        .remove(0))
    }
}

/// Test-only per-stage GPU timing: with profiling on, every stage is evaluated and timed.
mod profile {
    use crate::array::Array;
    use anyhow::Result;

    /// Start of the current stage and the stages timed so far.
    #[cfg(test)]
    pub(super) type Stages = (std::time::Instant, Vec<(&'static str, f64)>);

    #[cfg(test)]
    thread_local! {
        pub(super) static TIMES: std::cell::RefCell<Option<Stages>> =
            const { std::cell::RefCell::new(None) };
    }

    #[cfg(test)]
    pub(super) fn stage(label: &'static str, value: Array) -> Result<Array> {
        let on = TIMES.with(|t| t.borrow().is_some());
        if on {
            value.eval()?;
            TIMES.with(|t| {
                if let Some((last, times)) = t.borrow_mut().as_mut() {
                    let now = std::time::Instant::now();
                    times.push((label, (now - *last).as_secs_f64()));
                    *last = now;
                }
            });
        }
        Ok(value)
    }

    #[cfg(not(test))]
    #[inline(always)]
    pub(super) fn stage(_label: &'static str, value: Array) -> Result<Array> {
        Ok(value)
    }

    /// [`stage`] for a group of arrays (the rows of a verification).
    #[cfg(test)]
    pub(super) fn stage_all(label: &'static str, values: &[&Array]) -> Result<()> {
        let on = TIMES.with(|t| t.borrow().is_some());
        if on {
            Array::eval_many(values)?;
            TIMES.with(|t| {
                if let Some((last, times)) = t.borrow_mut().as_mut() {
                    let now = std::time::Instant::now();
                    times.push((label, (now - *last).as_secs_f64()));
                    *last = now;
                }
            });
        }
        Ok(())
    }

    #[cfg(not(test))]
    #[inline(always)]
    pub(super) fn stage_all(_label: &'static str, _values: &[&Array]) -> Result<()> {
        Ok(())
    }
}

/// Hashed n-gram embedding injected into the streams ahead of one layer.
struct Ple {
    rows: PlainNgrams,
    key: Projection,
    value: Projection,
    norm_key: Norm,
    norm_query: Norm,
    norm_conv: Norm,
    /// `[4, 4H]` F32 taps of the depthwise causal convolution, oldest tap first.
    taps: Array,
    /// The last `3 * PLE_DILATION` normalized rows `[9, 4H]` (F32).
    history: Option<Array>,
    hidden: i32,
}

impl Ple {
    fn load(c: &Checkpoint, p: &str, d: &Dims, heads_per_ngram: usize) -> Result<Self> {
        let width = d.hidden * STREAMS;
        let conv = half_weight(c, &format!("{p}.conv1d.weight"), Some(&[width, 1, 4]))?;
        let taps = conv
            .reshape(&[width, 4])?
            .transpose(&[1, 0])?
            .astype(Dtype::Float32)?;
        taps.eval()?;
        Ok(Self {
            rows: PlainNgrams::load(
                c,
                &format!("{p}.ple_embedding.ngram_embedding"),
                d.eos,
                heads_per_ngram,
                usize::try_from(d.hidden)?,
            )?,
            key: Projection::load(c, &format!("{p}.key_proj"), d.hidden, width, false)?,
            value: Projection::load(c, &format!("{p}.value_proj"), d.hidden, d.hidden, false)?,
            norm_key: Norm::load(
                c,
                &format!("{p}.norm_key.weight"),
                d.hidden,
                STREAMS,
                d.eps,
                true,
            )?,
            norm_query: Norm::load(
                c,
                &format!("{p}.norm_query.weight"),
                d.hidden,
                STREAMS,
                d.eps,
                true,
            )?,
            norm_conv: Norm::load(
                c,
                &format!("{p}.norm_conv.weight"),
                d.hidden,
                STREAMS,
                d.eps,
                true,
            )?,
            taps,
            history: None,
            hidden: d.hidden,
        })
    }

    fn forward(&mut self, streams: &Array, tokens: &[u32]) -> Result<Array> {
        let rows = i32::try_from(tokens.len())?;
        let hidden = self.hidden;
        let width = hidden * STREAMS;
        // SPEED-2026-12-04-QWEN4-P1: prompt chunks fetch their n-gram rows in parallel.
        let bits = if tokens.len() >= PLE_PARALLEL_ROWS {
            self.rows.read_many(tokens, PLE_READ_THREADS)?
        } else {
            let mut bits = Vec::with_capacity(tokens.len() * hidden as usize);
            for &token in tokens {
                bits.extend(self.rows.read(token)?);
            }
            bits
        };
        let embedding = Array::from_f16_bits(&bits, &[rows, hidden])?;
        let key = self
            .norm_key
            .forward(&self.key.forward(&embedding)?)?
            .reshape(&[rows, STREAMS, hidden])?;
        let query = self
            .norm_query
            .forward(streams)?
            .reshape(&[rows, STREAMS, hidden])?;
        let raw = key
            .mul(&query)?
            .sum(2, true)?
            .div(&Array::from_f32(&[(hidden as f32).sqrt()], &[])?)?;
        let gate = raw.qwen4_ple_gate()?;
        let gated = self
            .value
            .forward(&embedding)?
            .astype(Dtype::Float32)?
            .reshape(&[rows, 1, hidden])?
            .mul(&gate)?
            .reshape(&[rows, width])?;
        let normed = self.norm_conv.forward(&gated)?.astype(Dtype::Float32)?;
        let span = 3 * PLE_DILATION;
        let history = match &self.history {
            Some(history) => history.try_clone()?,
            None => Array::zeros(&[span, width])?,
        };
        let input = Array::concatenate(&[&history, &normed], 0)?;
        self.history = Some(input.slice(0, rows, rows + span)?);
        let mut convolution: Option<Array> = None;
        for tap in 0..4 {
            let start = tap * PLE_DILATION;
            let term =
                input
                    .slice(0, start, start + rows)?
                    .mul(&self.taps.slice(0, tap, tap + 1)?)?;
            convolution = Some(match convolution {
                Some(sum) => sum.add(&term)?,
                None => term,
            });
        }
        let convolution = convolution
            .context("empty PLE convolution")?
            .compiled_silu()?;
        streams.add(&gated.add(&convolution)?)
    }

    fn reset(&mut self) {
        self.rows.reset();
        self.history = None;
    }

    /// SPEED-2026-12-04-QWEN4-PCACHE: the convolution history and the n-gram hash history.
    fn state(&self) -> Result<PleState> {
        Ok((
            self.history.as_ref().map(Array::try_clone).transpose()?,
            self.rows.previous,
        ))
    }

    fn set_state(&mut self, state: &PleState) -> Result<()> {
        self.history = state.0.as_ref().map(Array::try_clone).transpose()?;
        self.rows.previous = state.1;
        Ok(())
    }
}

/// What a prefix keeps of a PLE layer: its last normalized rows and the two previous tokens.
type PleState = (Option<Array>, [u32; 2]);

thread_local! {
    /// SPEED-2026-12-05-QWEN4-CACHE-TRIM: a [`Cache`] of this thread left a smaller buffer behind
    /// since the last [`Qwen4Moe::trim_allocator`].
    static CACHE_GREW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// SPEED-2026-12-05-QWEN4-CACHE-TRIM: whether the allocator's free buffers are returned after a
/// pass of `rows` rows: after a prompt (its temporaries are not the sizes decoding reuses) and
/// after a cache grew (its former buffer has a size nothing asks for again).
fn trim_after(enabled: bool, rows: usize, grew: bool) -> bool {
    enabled && (rows > 1 || grew)
}

/// Strict `MLXL3_QWEN4_CACHE_TRIM` parser: unset or `1` trims, `0` leaves the allocator cache
/// to its limit as before.
fn cache_trim_setting(value: Option<&str>) -> Option<bool> {
    match value {
        None | Some("1") => Some(true),
        Some("0") => Some(false),
        Some(_) => None,
    }
}

/// Grow-in-place `[1, heads, capacity, dim]` cache; `view` is its `[0, len)` prefix.
#[derive(Default)]
struct Cache {
    buffer: Option<Array>,
    view: Option<Array>,
    len: i32,
}

impl Cache {
    fn append(&mut self, value: &Array) -> Result<()> {
        let [_, heads, time, dim]: [i32; 4] = value
            .shape()
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid Qwen4 cache rows"))?;
        let end = self.len.checked_add(time).context("Qwen4 cache overflow")?;
        if self
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.shape()[2] < end)
        {
            let capacity = end
                .checked_add(1023)
                .map(|n| n / 1024 * 1024)
                .context("Qwen4 cache overflow")?;
            let mut grown = Array::zeros_dtype(&[1, heads, capacity, dim], value.dtype())?;
            if let Some(prefix) = self.view.take() {
                grown = grown.slice_update(&prefix, &[0, 0, 0, 0])?;
                CACHE_GREW.with(|grew| grew.set(true));
            }
            self.buffer = Some(grown);
        }
        self.view = None;
        let buffer = self.buffer.take().context("missing Qwen4 cache")?;
        let updated = buffer.slice_update(value, &[0, 0, self.len, 0])?;
        drop(buffer);
        self.view = Some(updated.slice(2, 0, end)?);
        self.buffer = Some(updated);
        self.len = end;
        Ok(())
    }

    fn view(&self) -> Result<&Array> {
        self.view.as_ref().context("empty Qwen4 cache")
    }

    /// SPEED-2026-12-04-QWEN4-PCACHE: goes back to the first `len` rows. The buffer still holds
    /// them: an append only writes from `len` on.
    fn rewind(&mut self, len: i32) -> Result<()> {
        ensure!(len > 0 && len <= self.len, "invalid Qwen4 cache rewind");
        let buffer = self.buffer.as_ref().context("empty Qwen4 cache")?;
        self.view = Some(buffer.slice(2, 0, len)?);
        self.len = len;
        Ok(())
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
thread_local! {
    /// RESEARCH-2026-12-06 step 0 diagnostics: the block scores `(reduced, start, end)` of every
    /// sparse attention pass made while a recording is open (tests only).
    static QSA_TAPE: std::cell::RefCell<Option<Vec<(Array, i32, i32)>>> =
        const { std::cell::RefCell::new(None) };
}

/// SPEED-2026-12-05-QWEN4-QSA-SLICES: bytes of one F16 score matrix a masked prompt attention
/// may hold; larger passes are cut in row slices.
const QSA_SLICE_BUDGET_DEFAULT: u64 = 256 << 20;

/// Row slices are 256, 128 or 64 rows: multiples of the 64-row GEMM tile, never the few rows
/// MLX gives to another attention kernel.
const QSA_SLICE_ROWS: [i32; 3] = [256, 128, 64];

/// Strict `MLXL3_QWEN4_QSA_SLICE_MIB` parser: the score budget in MiB, 1 to 4096; `0` keeps
/// every prompt chunk in one pass, as before.
fn qsa_slice_setting(value: &str) -> Option<u64> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match value.parse::<u64>().ok()? {
        0 => Some(0),
        mib @ 1..=4096 => Some(mib << 20),
        _ => None,
    }
}

/// SPEED-2026-12-05-QWEN4-QSA-SLICES: the row ranges `[from, to)` a masked attention of `rows`
/// prompt rows over `keys` keys runs in. One range while its F16 scores (`heads * rows * keys`
/// values) fit `budget` bytes, or with a zero budget; otherwise slices of the largest of
/// [`QSA_SLICE_ROWS`] that fits (64 when none does), the last one taking a remainder shorter
/// than half a slice. The ranges cover `[0, rows)` in order.
fn qsa_row_slices(rows: i32, keys: i32, heads: i32, budget: u64) -> Vec<(i32, i32)> {
    let per_row =
        2 * u64::from(heads.max(0).unsigned_abs()) * u64::from(keys.max(0).unsigned_abs());
    if budget == 0 || rows <= 0 || per_row.saturating_mul(u64::from(rows.unsigned_abs())) <= budget
    {
        return vec![(0, rows.max(0))];
    }
    let slice = QSA_SLICE_ROWS
        .into_iter()
        .find(|&slice| per_row.saturating_mul(u64::from(slice.unsigned_abs())) <= budget)
        .unwrap_or(QSA_SLICE_ROWS[QSA_SLICE_ROWS.len() - 1]);
    let mut slices = Vec::new();
    let mut from = 0;
    while rows - from >= slice + slice / 2 {
        slices.push((from, from + slice));
        from += slice;
    }
    slices.push((from, rows));
    slices
}

/// QSA full attention: gated GQA whose keys are restricted, once the context holds more than
/// `index_blocks` compressed blocks, to the top-scoring blocks plus the uncompressed tail.
/// ENGINE-2026-12-05-QWEN4-VISION: half-split RoPE of the first `dims` values of the last axis
/// of `x [..., rows, width]` at explicit `(t, h, w)` row positions, in F32, frequency `i`
/// (`theta^(-2i / dims)`) reading axis `qwen4_vision::mrope_axis(i)`.
fn mrope(x: &Array, dims: i32, theta: f32, positions: &[[i64; 3]]) -> Result<Array> {
    let shape = x.shape();
    let rank = shape.len();
    let rows = i32::try_from(positions.len())?;
    ensure!(
        rank >= 2
            && shape[rank - 2] == rows
            && dims > 0
            && dims % 2 == 0
            && dims <= shape[rank - 1],
        "invalid M-RoPE input"
    );
    let width = shape[rank - 1];
    let half = dims / 2;
    let mut cos = Vec::with_capacity(positions.len() * half as usize);
    let mut sin = Vec::with_capacity(positions.len() * half as usize);
    for position in positions {
        for i in 0..half {
            let inverse = 1. / f64::from(theta).powf(f64::from(2 * i) / f64::from(dims));
            let angle = position[crate::qwen4_vision::mrope_axis(i as usize)] as f64 * inverse;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    let cos = Array::from_f32(&cos, &[rows, half])?;
    let sin = Array::from_f32(&sin, &[rows, half])?;
    let axis = i32::try_from(rank - 1)?;
    let f = x.astype(Dtype::Float32)?;
    let x1 = f.slice(axis, 0, half)?;
    let x2 = f.slice(axis, half, dims)?;
    let mut parts = vec![
        x1.mul(&cos)?.sub(&x2.mul(&sin)?)?,
        x2.mul(&cos)?.add(&x1.mul(&sin)?)?,
    ];
    if dims < width {
        parts.push(f.slice(axis, dims, width)?);
    }
    Array::concatenate(&parts.iter().collect::<Vec<_>>(), axis)?.astype(x.dtype())
}

struct Qsa {
    q: Projection,
    k: Projection,
    v: Projection,
    out: Projection,
    index: Projection,
    q_norm: Norm,
    k_norm: Norm,
    iq_norm: Norm,
    ik_norm: Norm,
    /// Inverse frequencies of the indexer rotary half, for block keys at arbitrary positions.
    index_inv_freq: Vec<f32>,
    keys: Cache,
    values: Cache,
    /// Raw indexer keys of the current incomplete block `[r, index_dim]` (F16).
    index_tail: Option<Array>,
    /// Pooled, normalized and rotated block keys `[blocks, index_dim]` (F16).
    blocks: Option<Array>,
    offset: i32,
    /// SPEED-2026-12-05-QWEN4-QSA-SLICES: score bytes of one masked prompt pass (0: no slices).
    slice_budget: u64,
    /// ENGINE-2026-12-05-QWEN4-VISION: rotary positions of the rows (empty: row index).
    positions: crate::qwen4_vision::Positions,
    d: Dims,
}

impl Qsa {
    fn load(c: &Checkpoint, p: &str, d: &Dims) -> Result<Self> {
        let slice_budget = match std::env::var("MLXL3_QWEN4_QSA_SLICE_MIB") {
            Ok(value) => qsa_slice_setting(&value)
                .context("MLXL3_QWEN4_QSA_SLICE_MIB must be an integer in 0..=4096")?,
            Err(std::env::VarError::NotPresent) => QSA_SLICE_BUDGET_DEFAULT,
            Err(error) => return Err(error.into()),
        };
        let proj = |name: &str, output| {
            Projection::load(c, &format!("{p}.{name}"), d.hidden, output, false)
        };
        let half = d.index_rope_dims / 2;
        let index_inv_freq = (0..half)
            .map(|i| 1. / d.theta.powf((2 * i) as f32 / d.index_rope_dims as f32))
            .collect();
        Ok(Self {
            q: proj("q_proj", d.heads * d.head_dim * 2)?,
            k: proj("k_proj", d.kv_heads * d.head_dim)?,
            v: proj("v_proj", d.kv_heads * d.head_dim)?,
            out: Projection::load(
                c,
                &format!("{p}.o_proj"),
                d.heads * d.head_dim,
                d.hidden,
                false,
            )?,
            index: proj("indexer.index_qk_proj", (d.index_heads + 1) * d.index_dim)?,
            q_norm: Norm::load(c, &format!("{p}.q_norm.weight"), d.head_dim, 1, d.eps, true)?,
            k_norm: Norm::load(c, &format!("{p}.k_norm.weight"), d.head_dim, 1, d.eps, true)?,
            iq_norm: Norm::load(
                c,
                &format!("{p}.indexer.q_layernorm.weight"),
                d.index_dim,
                1,
                d.eps,
                true,
            )?,
            ik_norm: Norm::load(
                c,
                &format!("{p}.indexer.k_layernorm.weight"),
                d.index_dim,
                1,
                d.eps,
                true,
            )?,
            index_inv_freq,
            keys: Cache::default(),
            values: Cache::default(),
            index_tail: None,
            blocks: None,
            offset: 0,
            slice_budget,
            positions: Default::default(),
            d: *d,
        })
    }

    /// ENGINE-2026-12-05-QWEN4-VISION: half-split RoPE of the last axis's first `dims` values of
    /// `x [..., rows, width]`, rows `start..start + rows`. Text rows go through the fast RoPE at
    /// their shifted position (a prompt without images: shift 0, the former call); a run with
    /// image rows gets each row's `(t, h, w)` under the interleaved M-RoPE.
    fn rotate(&self, x: &Array, dims: i32, start: i32, rows: i32) -> Result<Array> {
        use crate::qwen4_vision::RowPositions;
        match self.positions.rows(start, rows) {
            RowPositions::Shifted(shift) => x.rope(
                dims,
                self.d.theta,
                start.checked_add(shift).context("QSA position overflow")?,
            ),
            RowPositions::Grid(positions) => mrope(x, dims, self.d.theta, &positions),
        }
    }

    /// Half-split RoPE of `x [n, dim]` (F16) at explicit `(t, h, w)` positions, computed in F32
    /// (frequency `i` reads axis `qwen4_vision::mrope_axis(i)`; a text row has one position).
    fn rope_rows(&self, x: &Array, positions: &[[i64; 3]]) -> Result<Array> {
        let n = i32::try_from(positions.len())?;
        let dim = self.d.index_dim;
        let rot = self.d.index_rope_dims;
        let half = rot / 2;
        ensure!(x.shape() == [n, dim], "invalid QSA block rotation input");
        let mut cos = Vec::with_capacity(positions.len() * half as usize);
        let mut sin = Vec::with_capacity(positions.len() * half as usize);
        for position in positions {
            for (i, &inv) in self.index_inv_freq.iter().enumerate() {
                let axis = crate::qwen4_vision::mrope_axis(i);
                let angle = position[axis] as f64 * f64::from(inv);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        let cos = Array::from_f32(&cos, &[n, half])?;
        let sin = Array::from_f32(&sin, &[n, half])?;
        let x = x.astype(Dtype::Float32)?;
        let x1 = x.slice(1, 0, half)?;
        let x2 = x.slice(1, half, rot)?;
        let mut parts = vec![
            x1.mul(&cos)?.sub(&x2.mul(&sin)?)?,
            x2.mul(&cos)?.add(&x1.mul(&sin)?)?,
        ];
        if rot < dim {
            parts.push(x.slice(1, rot, dim)?);
        }
        Array::concatenate(&parts.iter().collect::<Vec<_>>(), 1)?.astype(Dtype::Float16)
    }

    /// Appends the indexer keys of `rows` new tokens; completes and stores every full block.
    fn append_index(&mut self, raw: &Array) -> Result<()> {
        let ratio = self.d.ratio;
        let pending = self.offset % ratio;
        let tail = match &self.index_tail {
            Some(tail) => Array::concatenate(&[tail, raw], 0)?,
            None => raw.try_clone()?,
        };
        let total = tail.shape()[0];
        let full = total / ratio;
        if full > 0 {
            let pooled = tail
                .slice(0, 0, full * ratio)?
                .reshape(&[full, ratio, self.d.index_dim])?
                .astype(Dtype::Float32)?
                .sum(1, false)?
                .scalar_mul(1. / ratio as f32)?
                .astype(Dtype::Float16)?;
            let normed = self.ik_norm.forward(&pooled)?;
            let first = self.offset - pending;
            let positions = (0..full)
                .map(|block| self.positions.position(first + block * ratio))
                .collect::<Vec<_>>();
            let rotated = self.rope_rows(&normed, &positions)?;
            self.blocks = Some(match &self.blocks {
                Some(blocks) => Array::concatenate(&[blocks, &rotated], 0)?,
                None => rotated,
            });
        }
        self.index_tail = (full * ratio < total)
            .then(|| tail.slice(0, full * ratio, total))
            .transpose()?;
        Ok(())
    }

    /// Reduced block scores `[T, blocks]`: `sum_h relu(q_h . block) / sqrt(index_dim)`, and
    /// `-inf` for blocks the row may not see yet.
    fn block_scores(&self, iq: &Array, rows: i32, start: i32) -> Result<Array> {
        let blocks = self.blocks.as_ref().context("missing QSA blocks")?;
        let count = blocks.shape()[0];
        let scores = iq
            .astype(Dtype::Float32)?
            .matmul(&blocks.astype(Dtype::Float32)?.transpose(&[1, 0])?)?;
        let heads = self.d.index_heads;
        array::metal_kernel(
            &format!(
                "mlxl3_qwen4_qsa_scores_h{heads}_r{}_d{}",
                self.d.ratio, self.d.index_dim
            ),
            &["scores", "params"],
            &["out"],
            &format!(
                "#define HEADS {heads}\n#define RATIO {}\n#define SCALE {:.9}f\n",
                self.d.ratio,
                1. / (self.d.index_dim as f32).sqrt()
            ),
            "uint i = thread_position_in_grid.x;
int rows = params[0]; int blocks = params[1]; int start = params[2];
if (i >= uint(rows * blocks)) return;
int r = int(i) / blocks; int b = int(i) % blocks;
int visible = (start + r + 1) / RATIO;
if (b >= visible) { out[i] = -INFINITY; return; }
float value = 0.0f;
for (int h = 0; h < HEADS; h++) value += max(scores[(h * rows + r) * blocks + b], 0.0f);
out[i] = value * SCALE;",
            &[&scores, &Array::from_i32(&[rows, count, start], &[3])?],
            &[vec![rows, count]],
            &[Dtype::Float32],
            [rows * count, 1, 1],
            [256, 1, 1],
        )?
        .pop()
        .context("missing QSA block scores")
    }

    fn forward(&mut self, x: &Array) -> Result<Array> {
        let rows = x.shape()[0];
        let start = self.offset;
        let (index, key, value) = (
            self.index.forward(x)?,
            self.k.forward(x)?,
            self.v.forward(x)?,
        );
        let qk = self.store(&index, &key, &value, rows)?;
        let gated = self.attention(
            &qk,
            &self.q.forward(x)?,
            rows,
            start,
            self.keys.view()?,
            self.values.view()?,
        )?;
        self.out.forward(&gated)?.astype(Dtype::Float32)
    }

    /// Cache-writing half of a pass over `rows` rows, from the raw `index`, `key` and `value`
    /// projections: block keys, K/V rows and offset. Returns the indexer rows
    /// `[rows, index_heads + 1, index_dim]` (F16) the attention reads its queries from.
    fn store(&mut self, index: &Array, key: &Array, value: &Array, rows: i32) -> Result<Array> {
        let start = self.offset;
        let end = start.checked_add(rows).context("QSA offset overflow")?;
        let qk = self.index_rows(index, rows)?;
        self.keys.append(&self.key_rows(key, rows, start)?)?;
        self.values.append(&self.value_rows(value, rows)?)?;
        self.offset = end;
        Ok(qk)
    }

    /// Indexer rows `[rows, index_heads + 1, index_dim]` (F16) of the raw `index` projection:
    /// queries for the attention, block keys appended to the cache (rows from `self.offset`).
    fn index_rows(&mut self, index: &Array, rows: i32) -> Result<Array> {
        let d = self.d;
        let qk = index
            .astype(Dtype::Float16)?
            .reshape(&[rows, d.index_heads + 1, d.index_dim])?;
        self.append_index(
            &qk.slice(1, d.index_heads, d.index_heads + 1)?
                .reshape(&[rows, d.index_dim])?,
        )?;
        Ok(qk)
    }

    /// Normalized, rotated cache keys `[1, kv_heads, rows, head_dim]` of rows from `start`.
    fn key_rows(&self, key: &Array, rows: i32, start: i32) -> Result<Array> {
        let d = self.d;
        let keys = self
            .k_norm
            .forward(
                &key.astype(Dtype::Float16)?
                    .reshape(&[rows, d.kv_heads, d.head_dim])?,
            )?
            .transpose(&[1, 0, 2])?
            .reshape(&[1, d.kv_heads, rows, d.head_dim])?;
        self.rotate(&keys, d.rope_dims, start, rows)
    }

    /// Cache values `[1, kv_heads, rows, head_dim]`.
    fn value_rows(&self, value: &Array, rows: i32) -> Result<Array> {
        let d = self.d;
        value
            .astype(Dtype::Float16)?
            .reshape(&[rows, d.kv_heads, d.head_dim])?
            .transpose(&[1, 0, 2])?
            .reshape(&[1, d.kv_heads, rows, d.head_dim])
    }

    /// Attention half of a pass whose `rows` rows start at `start` and are already stored:
    /// the gated attention output `[rows, heads * head_dim]` of the raw `query` projection.
    /// `keys` and `values` are the cache rows up to the last of these rows.
    fn attention(
        &self,
        qk: &Array,
        query: &Array,
        rows: i32,
        start: i32,
        keys: &Array,
        values: &Array,
    ) -> Result<Array> {
        let d = self.d;
        let end = start.checked_add(rows).context("QSA offset overflow")?;
        ensure!(
            end == self.offset && keys.shape()[2] == end && values.shape()[2] == end,
            "QSA attention rows are not the stored rows"
        );
        // Gated queries.
        let qg = query
            .astype(Dtype::Float16)?
            .reshape(&[rows, d.heads, 2 * d.head_dim])?;
        let gate = qg
            .slice(2, d.head_dim, 2 * d.head_dim)?
            .reshape(&[rows, d.heads * d.head_dim])?;
        let query = self
            .q_norm
            .forward(&qg.slice(2, 0, d.head_dim)?)?
            .transpose(&[1, 0, 2])?
            .reshape(&[1, d.heads, rows, d.head_dim])?;
        let query = self.rotate(&query, d.rope_dims, start, rows)?;
        let scale = 1. / (d.head_dim as f32).sqrt();
        let visible_last = end / d.ratio;
        let attention = if visible_last <= d.index_blocks {
            Array::sdpa(&query, keys, values, scale, rows > 1)?
        } else {
            let iq = self
                .iq_norm
                .forward(&qk.slice(1, 0, d.index_heads)?)?
                .transpose(&[1, 0, 2])?
                .reshape(&[d.index_heads, rows, d.index_dim])?;
            let iq = self.rotate(&iq, d.index_rope_dims, start, rows)?;
            let query = profile::stage("qsa.qkv", query)?;
            let reduced = profile::stage("qsa.scores", self.block_scores(&iq, rows, start)?)?;
            #[cfg(test)]
            QSA_TAPE.with(|tape| -> Result<()> {
                if let Some(tape) = tape.borrow_mut().as_mut() {
                    tape.push((reduced.try_clone()?, start, end));
                }
                Ok(())
            })?;
            if rows == 1 {
                self.sparse_gather(&query, &reduced, end)?
            } else {
                let mask =
                    profile::stage("qsa.mask", self.sparse_mask(&reduced, rows, start, end)?)?;
                profile::stage(
                    "qsa.sdpa",
                    self.masked_attention(&query, keys, values, scale, &mask)?,
                )?
            }
        };
        attention
            .transpose(&[0, 2, 1, 3])?
            .reshape(&[rows, d.heads * d.head_dim])?
            .mul(&gate.sigmoid()?)
    }

    /// SPEED-2026-12-05-QWEN4-QSA-SLICES: the masked attention of prompt rows, `query
    /// [1, heads, T, head_dim]` against all the keys under `mask [1, 1, T, keys]`. MLX
    /// materializes the `[heads, T, keys]` scores of such a pass; past the budget the rows go
    /// through in slices, each with its own rows of the mask and the same keys and values, so
    /// that only one slice of scores exists at a time. A row's result depends on no other row.
    fn masked_attention(
        &self,
        query: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        mask: &Array,
    ) -> Result<Array> {
        let rows = query.shape()[2];
        let slices = qsa_row_slices(rows, keys.shape()[2], self.d.heads, self.slice_budget);
        if slices.len() == 1 {
            return Array::sdpa_mask(query, keys, values, scale, mask);
        }
        let parts = slices
            .into_iter()
            .map(|(from, to)| {
                Array::sdpa_mask(
                    &query.slice(2, from, to)?,
                    keys,
                    values,
                    scale,
                    &mask.slice(2, from, to)?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Array::concatenate(&parts.iter().collect::<Vec<_>>(), 2)
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: verification rows `[1, hidden]` appended with the
    /// arithmetic of a decode row (norms, RoPE, indexer and attention per row); the five
    /// projections read their weights once for all rows, and the K/V rows are written in one
    /// append, each row attending over the cache cut at its own position (appending row by row
    /// would copy the whole cache for every row still to evaluate). Returns each row's branch
    /// output and the position after it, for a partial commit.
    fn verify_rows(&mut self, rows: &[Array]) -> Result<(Vec<Array>, Vec<QsaMark>)> {
        let count = i32::try_from(rows.len())?;
        let start = self.offset;
        start.checked_add(count).context("QSA offset overflow")?;
        let index = self.index.forward_rows(rows)?;
        let key = self.k.forward_rows(rows)?;
        let value = self.v.forward_rows(rows)?;
        let query = self.q.forward_rows(rows)?;
        let mut keys = Vec::with_capacity(rows.len());
        let mut values = Vec::with_capacity(rows.len());
        for (row, position) in (start..).enumerate().take(rows.len()) {
            keys.push(self.key_rows(&key[row], 1, position)?);
            values.push(self.value_rows(&value[row], 1)?);
        }
        self.keys
            .append(&Array::concatenate(&keys.iter().collect::<Vec<_>>(), 2)?)?;
        self.values
            .append(&Array::concatenate(&values.iter().collect::<Vec<_>>(), 2)?)?;
        let mut gated = Vec::with_capacity(rows.len());
        let mut marks = Vec::with_capacity(rows.len());
        for (row, position) in (start..).enumerate().take(rows.len()) {
            let qk = self.index_rows(&index[row], 1)?;
            self.offset = position + 1;
            let visible_keys = self.keys.view()?.slice(2, 0, position + 1)?;
            let visible_values = self.values.view()?.slice(2, 0, position + 1)?;
            gated.push(self.attention(
                &qk,
                &query[row],
                1,
                position,
                &visible_keys,
                &visible_values,
            )?);
            marks.push(self.mark()?);
        }
        let outputs = self
            .out
            .forward_rows(&gated)?
            .iter()
            .map(|output| output.astype(Dtype::Float32))
            .collect::<Result<Vec<_>>>()?;
        Ok((outputs, marks))
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: the cache rows of `x [T, hidden]` without their attention
    /// output (known history of the MTP head).
    fn append_cache(&mut self, x: &Array) -> Result<()> {
        let rows = x.shape()[0];
        let (index, key, value) = (
            self.index.forward(x)?,
            self.k.forward(x)?,
            self.v.forward(x)?,
        );
        self.store(&index, &key, &value, rows)?;
        Ok(())
    }

    /// ENGINE-2026-12-04-QWEN4-MTP-BOOSTS (Q4M-CHAIN): [`Self::append_cache`] of rows
    /// `[1, hidden]`, one after the other, with the arithmetic of [`Self::verify_rows`]: the
    /// three projections read their weights once, norms and RoPE run per row and the K/V rows
    /// go in with one append. Meant to leave the bits of one `append_cache` per row (checked on
    /// a GPU: `mtp_batched_extend_matches_row_extend`).
    fn append_cache_rows(&mut self, rows: &[Array]) -> Result<()> {
        if let [row] = rows {
            return self.append_cache(row);
        }
        ensure!(!rows.is_empty(), "empty QSA cache rows");
        let count = i32::try_from(rows.len())?;
        let start = self.offset;
        start.checked_add(count).context("QSA offset overflow")?;
        let index = self.index.forward_rows(rows)?;
        let key = self.k.forward_rows(rows)?;
        let value = self.v.forward_rows(rows)?;
        let mut keys = Vec::with_capacity(rows.len());
        let mut values = Vec::with_capacity(rows.len());
        for (row, position) in (start..).enumerate().take(rows.len()) {
            keys.push(self.key_rows(&key[row], 1, position)?);
            values.push(self.value_rows(&value[row], 1)?);
        }
        self.keys
            .append(&Array::concatenate(&keys.iter().collect::<Vec<_>>(), 2)?)?;
        self.values
            .append(&Array::concatenate(&values.iter().collect::<Vec<_>>(), 2)?)?;
        for (row, position) in (start..).enumerate().take(rows.len()) {
            self.index_rows(&index[row], 1)?;
            self.offset = position + 1;
        }
        Ok(())
    }

    /// Evaluates the cache rows, block keys and indexer tail.
    fn eval_cache(&self) -> Result<()> {
        let arrays = [
            self.keys.view.as_ref(),
            self.values.view.as_ref(),
            self.blocks.as_ref(),
            self.index_tail.as_ref(),
        ];
        Array::eval_many(&arrays.into_iter().flatten().collect::<Vec<_>>())
    }

    /// The current position: what [`Self::restore`] needs to come back to it.
    fn mark(&self) -> Result<QsaMark> {
        Ok(QsaMark {
            offset: self.offset,
            blocks: self.blocks.as_ref().map_or(0, |blocks| blocks.shape()[0]),
            tail: self.index_tail.as_ref().map(Array::try_clone).transpose()?,
        })
    }

    /// Goes back to `mark`, a position at or before the current one whose rows are still in
    /// the caches (any position, not only a block boundary: the mark carries the indexer tail).
    fn restore(&mut self, mark: &QsaMark) -> Result<()> {
        let ratio = self.d.ratio;
        ensure!(
            qsa_mark_valid(
                mark.offset,
                mark.blocks,
                mark.tail.as_ref().map_or(0, |tail| tail.shape()[0]),
                self.offset,
                self.blocks.as_ref().map_or(0, |blocks| blocks.shape()[0]),
                ratio,
            ),
            "invalid QSA mark"
        );
        if mark.offset == 0 {
            self.reset();
            return Ok(());
        }
        self.keys.rewind(mark.offset)?;
        self.values.rewind(mark.offset)?;
        self.blocks = match &self.blocks {
            Some(blocks) if mark.blocks > 0 => Some(blocks.slice(0, 0, mark.blocks)?),
            _ => None,
        };
        self.index_tail = mark.tail.as_ref().map(Array::try_clone).transpose()?;
        self.offset = mark.offset;
        Ok(())
    }

    /// SPEED-2026-12-04-QWEN4-PCACHE: goes back to `offset` rows, a whole number of blocks. The
    /// keys, values and block keys of those rows are still in the caches.
    fn rewind(&mut self, offset: i32) -> Result<()> {
        let ratio = self.d.ratio;
        ensure!(
            offset > 0 && offset <= self.offset && offset % ratio == 0,
            "invalid QSA rewind"
        );
        self.keys.rewind(offset)?;
        self.values.rewind(offset)?;
        let count = offset / ratio;
        let kept = {
            let blocks = self.blocks.as_ref().context("missing QSA blocks")?;
            ensure!(
                blocks.shape()[0] >= count,
                "QSA blocks end before the rewind position"
            );
            blocks.slice(0, 0, count)?
        };
        self.blocks = Some(kept);
        self.index_tail = None;
        self.offset = offset;
        Ok(())
    }

    /// One decode row: attend over the top `index_blocks` blocks and the uncompressed tail.
    fn sparse_gather(&self, query: &Array, reduced: &Array, end: i32) -> Result<Array> {
        let d = self.d;
        let count = reduced.shape()[1];
        let top = reduced
            .reshape(&[count])?
            .argsort()?
            .slice(0, count - d.index_blocks, count)?
            .reshape(&[d.index_blocks, 1])?;
        let steps = (0..d.ratio).map(|s| s as u32).collect::<Vec<_>>();
        let selected = top
            .mul(&Array::from_u32(&[d.ratio as u32], &[])?)?
            .add(&Array::from_u32(&steps, &[1, d.ratio])?)?
            .reshape(&[d.index_blocks * d.ratio])?;
        let tail = (count * d.ratio..end).map(|i| i as u32).collect::<Vec<_>>();
        let positions = if tail.is_empty() {
            selected
        } else {
            Array::concatenate(
                &[&selected, &Array::from_u32(&tail, &[tail.len() as i32])?],
                0,
            )?
        };
        let keys = self.keys.view()?.take(&positions, 2)?;
        let values = self.values.view()?.take(&positions, 2)?;
        Array::sdpa(
            query,
            &keys,
            &values,
            1. / (d.head_dim as f32).sqrt(),
            false,
        )
    }

    /// Additive `[1, 1, T, end]` mask for prompt rows: causal everywhere, restricted to the
    /// selected blocks plus the tail on rows that see more than `index_blocks` blocks.
    fn sparse_mask(&self, reduced: &Array, rows: i32, start: i32, end: i32) -> Result<Array> {
        let d = self.d;
        let grid = qsa_mask_grid(rows, start, end, d.ratio).context("invalid QSA mask grid")?;
        let blocks = end / d.ratio;
        ensure!(
            d.index_blocks > 0
                && blocks > 0
                && reduced.shape() == [rows, blocks]
                && reduced.dtype() == Dtype::Float32,
            "invalid QSA mask scores or budget"
        );
        let order = reduced.argsort()?;
        array::metal_kernel(
            &format!(
                "mlxl3_qwen4_qsa_mask_by_rank_k{}_r{}",
                d.index_blocks, d.ratio
            ),
            &["order", "params"],
            &["out"],
            &format!(
                "#define KEEP {}\n#define RATIO {}\n",
                d.index_blocks, d.ratio
            ),
            include_str!("../shaders/qwen4_qsa_mask.metal"),
            &[&order, &Array::from_i32(&[rows, blocks, start, end], &[4])?],
            &[vec![1, 1, rows, end]],
            &[Dtype::Float16],
            grid,
            [256, 1, 1],
        )?
        .pop()
        .context("missing QSA mask")
    }

    fn reset(&mut self) {
        self.keys.reset();
        self.values.reset();
        self.index_tail = None;
        self.blocks = None;
        self.offset = 0;
    }
}

/// ENGINE-2026-12-04-QWEN4-MTP: a position of a QSA cache: rows, complete blocks and the raw
/// indexer keys of the incomplete block.
struct QsaMark {
    offset: i32,
    blocks: i32,
    tail: Option<Array>,
}

/// Whether a mark (`offset` rows, `blocks` block keys, `tail` pending indexer rows) is a
/// position a cache now holding `live_offset` rows and `live_blocks` block keys can go back to.
fn qsa_mark_valid(
    offset: i32,
    blocks: i32,
    tail: i32,
    live_offset: i32,
    live_blocks: i32,
    ratio: i32,
) -> bool {
    ratio > 0
        && offset >= 0
        && offset <= live_offset
        && blocks == offset / ratio
        && tail == offset % ratio
        && blocks <= live_blocks
}

enum Mixer {
    Gdn(Box<GatedDelta>),
    Qsa(Box<Qsa>),
}

struct Layer {
    attn_hc: Hc,
    mlp_hc: Hc,
    mixer: Mixer,
    moe: Moe,
    ple: Option<Ple>,
    hidden: i32,
}

impl Layer {
    fn load(c: &Checkpoint, index: usize, config: &TextConfig, d: &Dims) -> Result<Self> {
        Self::load_at(
            c,
            &format!("model.language_model.layers.{index}"),
            config.layer_types[index] == "linear_attention",
            config.ple_layer_ids.contains(&(index + 1)),
            config,
            d,
        )
    }

    /// The layer stored under `p`: a GDN mixer when `linear`, QSA otherwise; `ple` adds the
    /// n-gram injection ahead of it.
    fn load_at(
        c: &Checkpoint,
        p: &str,
        linear: bool,
        ple: bool,
        config: &TextConfig,
        d: &Dims,
    ) -> Result<Self> {
        let mixer = if linear {
            Mixer::Gdn(Box::new(
                GatedDelta::load(
                    c,
                    &format!("{p}.linear_attn"),
                    d.hidden,
                    config.linear_num_key_heads,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                    config.linear_conv_kernel_dim,
                    d.eps,
                )?
                .with_sigmoid_output_gate()
                .with_prompt_glue(gdn_glue_rows()),
            ))
        } else {
            Mixer::Qsa(Box::new(Qsa::load(c, &format!("{p}.self_attn"), d)?))
        };
        Ok(Self {
            attn_hc: Hc::load(c, &format!("{p}.attn_hyper_connection"), d, true)?,
            mlp_hc: Hc::load(c, &format!("{p}.mlp_hyper_connection"), d, true)?,
            mixer,
            moe: Moe::load(
                c,
                &format!("{p}.mlp"),
                d.hidden,
                config.shared_expert_intermediate_size,
                config.num_experts,
                config.num_experts_per_tok,
            )?,
            ple: ple
                .then(|| Ple::load(c, &format!("{p}.ple"), d, config.heads_per_ngram))
                .transpose()?,
            hidden: d.hidden,
        })
    }

    fn forward(&mut self, streams: &Array, tokens: &[u32]) -> Result<Array> {
        let part = self.mix(streams, tokens)?;
        let output = profile::stage("moe", self.moe.forward(&part.input)?)?;
        Hc::write(&part.streams, &output, &part.gate, self.hidden)
    }

    /// [`Self::forward`] of consecutive prompt chunks including an optional partial last chunk
    /// (`streams[i]` holds the rows of chunk `i` of `tokens`). PLE, both hyper-connection reads,
    /// GDN or attention and the writes keep each chunk's own call, in order; only the MoE sees
    /// the rows of every chunk at once, with its router and shared gate per chunk
    /// ([`crate::qwen35::Moe::forward_slices`]): the bits of the per-chunk calls.
    fn forward_group(
        &mut self,
        streams: &[Array],
        tokens: &[u32],
        overlap: bool,
    ) -> Result<Vec<Array>> {
        ensure!(
            streams.len() >= 2 && streams.len() == tokens.len().div_ceil(PREFILL_CHUNK),
            "invalid Qwen4-MoE prompt group"
        );
        let mut parts = Vec::with_capacity(streams.len());
        let mut pending = false;
        for (index, (rows, chunk)) in streams.iter().zip(tokens.chunks(PREFILL_CHUNK)).enumerate() {
            ensure!(
                rows.shape().first().copied() == Some(i32::try_from(chunk.len())?),
                "invalid stream length"
            );
            // Build at most one more graph while the previous projection is in flight.
            // Keep each chunk's cache operations in order on the same MLX stream.
            let mixed = self.mix(rows, chunk);
            if pending {
                let previous: &Mixed = &parts[index - 1];
                Array::eval_many(&[&previous.input, &previous.streams, &previous.gate])?;
            }
            let part = mixed?;
            let inputs = [&part.input, &part.streams, &part.gate];
            pending = crate::contracts::mia_prefill::submit_early(index, streams.len(), overlap);
            if pending {
                Array::async_eval_all(&inputs)?;
                #[cfg(test)]
                PAIR_SUBMITS.with(|n| n.set(n.get() + 1));
            } else {
                Array::eval_many(&inputs)?;
            }
            parts.push(part);
        }
        debug_assert!(!pending);
        let input =
            Array::concatenate(&parts.iter().map(|part| &part.input).collect::<Vec<_>>(), 0)?;
        let width = i32::try_from(PREFILL_CHUNK)?;
        let output = profile::stage("moe", self.moe.forward_slices(&input, width)?)?;
        parts
            .iter()
            .zip(0..)
            .map(|(part, index): (&Mixed, i32)| {
                Hc::write(
                    &part.streams,
                    &output.slice(0, index * width, index * width + part.input.shape()[0])?,
                    &part.gate,
                    self.hidden,
                )
            })
            .collect()
    }

    /// ENGINE-2026-12-04-QWEN4-MTP-BOOSTS (Q4M-CHAIN): [`Self::forward`] of a layer without
    /// PLE, where tokens only count rows: the MTP head's draft rows, whose token stays on the
    /// device. The placeholder IDs are never read.
    fn forward_without_ple(&mut self, streams: &Array) -> Result<Array> {
        ensure!(
            self.ple.is_none() && streams.shape().len() == 2,
            "only a layer without PLE runs without its tokens"
        );
        let rows = usize::try_from(streams.shape()[0])?;
        self.forward(streams, &vec![0; rows])
    }

    /// Everything of `forward` ahead of the MoE.
    fn mix(&mut self, streams: &Array, tokens: &[u32]) -> Result<Mixed> {
        let rows = i32::try_from(tokens.len())?;
        let streams = match &mut self.ple {
            Some(ple) => profile::stage("ple", ple.forward(streams, tokens)?)?,
            None => streams.try_clone()?,
        };
        let (mixed, gate) = self.attn_hc.read(&streams)?;
        let mixed = profile::stage("attn_hc.read", mixed)?;
        let branch = match &mut self.mixer {
            Mixer::Gdn(gdn) => profile::stage(
                "gdn",
                gdn.forward(
                    &mixed
                        .astype(Dtype::Float16)?
                        .reshape(&[1, rows, self.hidden])?,
                )?
                .reshape(&[rows, self.hidden])?,
            )?,
            Mixer::Qsa(qsa) => profile::stage("qsa", qsa.forward(&mixed)?)?,
        };
        let gate = gate.context("missing attention injection")?;
        let fused = if self.mlp_hc.mia_mlp {
            hc_glue::write_norm(&streams, &branch, &gate, &self.mlp_hc.norm)?
        } else {
            None
        };
        let (streams, (mixed, gate)) = if let Some((updated, normalized)) = fused {
            let updated = profile::stage("attn_hc.write_norm", updated)?;
            (updated, self.mlp_hc.read_normalized(&normalized)?)
        } else {
            let updated = profile::stage(
                "attn_hc.write",
                Hc::write(&streams, &branch, &gate, self.hidden)?,
            )?;
            let read = self.mlp_hc.read(&updated)?;
            (updated, read)
        };
        let input = profile::stage("mlp_hc.read", mixed)?;
        Ok(Mixed {
            streams,
            input,
            gate: gate.context("missing MoE injection")?,
        })
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: [`Self::forward`] of 2 to 8 verification rows, each a
    /// `[1, 4H]` stream array replaced by its output. Every row keeps the arithmetic of a
    /// decode row; only the weight reads are shared between rows (EXL3 projections batched,
    /// dense F16 weights through the multi-row GEMV, GDN through its verification pass).
    /// Returns what a partial commit needs to come back to the state after each row.
    fn verify(&mut self, rows: &mut [Array], tokens: &[u32]) -> Result<LayerMarks> {
        ensure!(
            rows.len() == tokens.len() && (2..=8).contains(&rows.len()),
            "invalid Qwen4-MoE verification rows"
        );
        let count = i32::try_from(rows.len())?;
        let hidden = self.hidden;
        let mut marks = LayerMarks::default();
        if let Some(ple) = &mut self.ple {
            // the PLE reads one table row per token and keeps a history: one row at a time
            for (row, &token) in rows.iter_mut().zip(tokens) {
                *row = ple.forward(row, &[token])?;
                marks.ple.push(ple.state()?);
            }
            profile::stage_all("v.ple", &rows.iter().collect::<Vec<_>>())?;
        }
        let read = self.attn_hc.read_rows(rows)?;
        profile::stage_all(
            "v.attn_hc.read",
            &read.iter().map(|(mixed, _)| mixed).collect::<Vec<_>>(),
        )?;
        let gdn_layer = matches!(self.mixer, Mixer::Gdn(_));
        let branches = match &mut self.mixer {
            Mixer::Gdn(gdn) => {
                let inputs = read
                    .iter()
                    .map(|(mixed, _)| mixed.astype(Dtype::Float16)?.reshape(&[1, 1, hidden]))
                    .collect::<Result<Vec<_>>>()?;
                let output = gdn.forward_verification_dflash(&Array::concatenate(
                    &inputs.iter().collect::<Vec<_>>(),
                    1,
                )?)?;
                (0..count)
                    .map(|row| output.slice(1, row, row + 1)?.reshape(&[1, hidden]))
                    .collect::<Result<Vec<_>>>()?
            }
            Mixer::Qsa(qsa) => {
                let inputs = read
                    .iter()
                    .map(|(mixed, _)| mixed.try_clone())
                    .collect::<Result<Vec<_>>>()?;
                let (outputs, positions) = qsa.verify_rows(&inputs)?;
                marks.qsa = positions;
                outputs
            }
        };
        profile::stage_all(
            if gdn_layer { "v.gdn" } else { "v.qsa" },
            &branches.iter().collect::<Vec<_>>(),
        )?;
        let mut streams = Vec::with_capacity(rows.len());
        for ((row, branch), (_, gate)) in rows.iter().zip(&branches).zip(&read) {
            streams.push(Hc::write(
                row,
                branch,
                gate.as_ref().context("missing attention injection")?,
                hidden,
            )?);
        }
        profile::stage_all("v.attn_hc.write", &streams.iter().collect::<Vec<_>>())?;
        let read = self.mlp_hc.read_rows(&streams)?;
        let inputs = read
            .iter()
            .map(|(mixed, _)| mixed.try_clone())
            .collect::<Result<Vec<_>>>()?;
        profile::stage_all("v.mlp_hc.read", &inputs.iter().collect::<Vec<_>>())?;
        let outputs = self.moe.forward_verification_rows(&inputs)?;
        profile::stage_all("v.moe", &outputs.iter().collect::<Vec<_>>())?;
        for (((row, streams), output), (_, gate)) in
            rows.iter_mut().zip(&streams).zip(&outputs).zip(&read)
        {
            *row = Hc::write(
                streams,
                output,
                gate.as_ref().context("missing MoE injection")?,
                hidden,
            )?;
        }
        profile::stage_all("v.mlp_hc.write", &rows.iter().collect::<Vec<_>>())?;
        Ok(marks)
    }

    /// Keeps the first `retained` of the `total` rows of the last [`Self::verify`].
    fn commit(&mut self, marks: &LayerMarks, retained: i32, total: i32) -> Result<()> {
        ensure!(
            retained > 0 && retained <= total,
            "invalid Qwen4-MoE verification commit"
        );
        let kept = usize::try_from(retained - 1)?;
        match &mut self.mixer {
            // always called: it also drops the tape of the verification
            Mixer::Gdn(gdn) => gdn.commit_verification_prefix(retained, total)?,
            Mixer::Qsa(qsa) if retained < total => {
                qsa.restore(
                    marks
                        .qsa
                        .get(kept)
                        .context("missing QSA verification mark")?,
                )?;
            }
            Mixer::Qsa(_) => {}
        }
        if retained < total
            && let Some(ple) = &mut self.ple
        {
            ple.set_state(
                marks
                    .ple
                    .get(kept)
                    .context("missing PLE verification state")?,
            )?;
        }
        Ok(())
    }

    fn reset(&mut self) {
        match &mut self.mixer {
            Mixer::Gdn(gdn) => gdn.reset(),
            Mixer::Qsa(qsa) => qsa.reset(),
        }
        if let Some(ple) = &mut self.ple {
            ple.reset();
        }
    }

    /// SPEED-2026-12-04-QWEN4-PCACHE: the states a rewind of the live caches cannot give back.
    fn state(&self) -> Result<LayerState> {
        let gdn = match &self.mixer {
            Mixer::Gdn(gdn) => {
                let (conv, recurrent) = gdn.states()?;
                Some((conv.try_clone()?, recurrent.try_clone()?))
            }
            Mixer::Qsa(_) => None,
        };
        Ok(LayerState {
            gdn,
            ple: self.ple.as_ref().map(Ple::state).transpose()?,
        })
    }

    /// Goes back to `state`, taken at `offset`.
    fn resume(&mut self, state: &LayerState, offset: i32) -> Result<()> {
        match (&mut self.mixer, &state.gdn) {
            (Mixer::Gdn(gdn), Some((conv, recurrent))) => {
                gdn.set_state(Some(conv.try_clone()?), Some(recurrent.try_clone()?))?;
            }
            (Mixer::Qsa(qsa), None) => qsa.rewind(offset)?,
            _ => anyhow::bail!("Qwen4 prefix does not match the layer mixers"),
        }
        match (&mut self.ple, &state.ple) {
            (Some(ple), Some(state)) => ple.set_state(state),
            (None, None) => Ok(()),
            _ => anyhow::bail!("Qwen4 prefix does not match the PLE layers"),
        }
    }
}

/// ENGINE-2026-12-04-QWEN4-MTP: the states of one layer after each row of a verification
/// (empty for what the layer does not have; a GDN keeps its own tape).
#[derive(Default)]
struct LayerMarks {
    qsa: Vec<QsaMark>,
    ple: Vec<PleState>,
}

/// A verification pass waiting for [`Qwen4Moe::commit_verified`].
struct Verification {
    /// Position before the pass.
    base: i32,
    layers: Vec<LayerMarks>,
    /// Output streams `[1, 4H]` of every row.
    hidden: Vec<Array>,
}

/// Most rows of one verification: the anchor and three drafts.
pub const MAX_VERIFY_ROWS: usize = 4;

/// Position after keeping `retained` of the `total` rows verified from `base`, when the cache
/// is still where that verification left it (`offset`).
fn verified_offset(base: i32, total: usize, retained: usize, offset: i32) -> Option<i32> {
    let total = i32::try_from(total).ok()?;
    let retained = i32::try_from(retained).ok()?;
    (base > 0 && retained >= 1 && retained <= total && base.checked_add(total)? == offset)
        .then(|| base + retained)
}

/// The streams after the mixer, the MoE input read from them and its injection gates.
struct Mixed {
    streams: Array,
    input: Array,
    gate: Array,
}

/// One layer of a [`Qwen4Prefix`].
struct LayerState {
    /// Convolution and recurrent states of a GDN layer.
    gdn: Option<(Array, Array)>,
    ple: Option<PleState>,
}

impl LayerState {
    /// Copies every view that keeps storage beyond its own rows (same values), so that the
    /// prefix counts and retains only what it needs.
    fn compact(&mut self) -> Result<()> {
        if let Some((conv, recurrent)) = &mut self.gdn {
            *conv = conv.compact_exact_for_cache()?;
            *recurrent = recurrent.compact_exact_for_cache()?;
        }
        if let Some((Some(history), _)) = &mut self.ple {
            *history = history.compact_exact_for_cache()?;
        }
        Ok(())
    }
}

/// SPEED-2026-12-04-QWEN4-PCACHE: a position of the live caches to resume from. The QSA keys,
/// values and block keys stay in the model; the GDN and PLE states are kept here.
pub struct Qwen4Prefix {
    epoch: u64,
    offset: i32,
    layers: Vec<LayerState>,
    /// ENGINE-2026-12-04-QWEN4-MTP: output streams `[1, 4H]` of the prefix's last row, which the
    /// MTP head pairs with the next token.
    hidden: Option<Array>,
    /// ENGINE-2026-12-04-QWEN4-MTP: where the MTP head's own cache was at this position.
    head: Option<mtp::Qwen4MtpPrefix>,
}

impl Qwen4Prefix {
    pub fn offset(&self) -> i32 {
        self.offset
    }

    fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.layers
            .iter()
            .flat_map(|layer| {
                let gdn = layer.gdn.iter().flat_map(|(conv, state)| [conv, state]);
                let ple = layer.ple.iter().filter_map(|(history, _)| history.as_ref());
                gdn.chain(ple)
            })
            .chain(&self.hidden)
            .chain(self.head.iter().filter_map(mtp::Qwen4MtpPrefix::tail))
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: keeps the MTP head's position with this prefix.
    pub fn set_head(&mut self, head: mtp::Qwen4MtpPrefix) {
        self.head = Some(head);
    }

    /// The MTP head's position saved with this prefix, if any.
    pub fn head(&self) -> Option<&mtp::Qwen4MtpPrefix> {
        self.head.as_ref()
    }

    pub fn retained_bytes(&self) -> Result<usize> {
        self.arrays().try_fold(0usize, |total, array| {
            total
                .checked_add(array.retained_bytes()?)
                .context("Qwen4 prefix size overflow")
        })
    }
}

/// SPEED-2026-12-04-QWEN4-PIPE: layers between two starts of a decode row after the first one
/// (+2 to +5 % decode on the 2.46 bpw build, bit-identical logits).
const EARLY_PIPELINE_DEFAULT: usize = 4;

/// Strict `MLXL3_QWEN4_PIPELINE_STRIDE` parser: `k` in 1..=64 starts after layer 0 and then every
/// `k` layers; `0` restores the earlier schedule, every ten layers from layer 10 on.
fn pipeline_stride_setting(value: &str) -> Option<Option<usize>> {
    match value.parse::<usize>().ok()? {
        0 => Some(None),
        stride @ 1..=64 => Some(Some(stride)),
        _ => None,
    }
}

/// SPEED-2026-12-06-QWEN4-MIA-MOE-GROUP: whole prompt chunks whose MoE rows are computed together
/// when nothing is set (1: one MoE call per chunk). Four measured best on the Mia 2.0 bpw build
/// (+9 to +13 % prefill, bit-identical).
const MOE_GROUP_DEFAULT: usize = 4;
const MOE_GROUP_MAX: usize = 8;

/// Strict `MLXL3_QWEN4_MOE_GROUP` parser: whole prompt chunks per MoE call, 1 to 8.
fn moe_group_setting(value: Option<&str>) -> Option<usize> {
    match value {
        None => Some(MOE_GROUP_DEFAULT),
        Some(text) => text
            .parse::<usize>()
            .ok()
            .filter(|group| (1..=MOE_GROUP_MAX).contains(group) && text == group.to_string()),
    }
}

#[cfg(test)]
thread_local! {
    static PAIR_SUBMITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static MOE_GROUP_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Runs `run` with prompt chunks grouped by `group` on this thread.
#[cfg(test)]
fn with_moe_group<T>(group: usize, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MOE_GROUP_TEST.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(MOE_GROUP_TEST.with(|cell| cell.replace(Some(group))));
    run()
}

/// Whether a decode row starts on the GPU after layer `index` of `layers`: every `stride` layers
/// (D3), or with `early` after the first layer and then every `early` layers (the Qwen3.6
/// schedule). Never after the last layer, which the head evaluates.
fn pipeline_point(index: usize, layers: usize, early: Option<usize>, stride: usize) -> bool {
    if index + 1 >= layers {
        return false;
    }
    match early {
        Some(early) => index == 0 || index % early == early - 1,
        None => (index + 1).is_multiple_of(stride),
    }
}

/// SPEED-2026-12-04-QWEN4-D3: decode steps evaluated once, started in slices of ten layers.
fn decode_pipeline() -> bool {
    #[cfg(test)]
    if let Some(enabled) = DECODE_PIPELINE_TEST.with(std::cell::Cell::get) {
        return enabled;
    }
    true
}

#[cfg(test)]
thread_local! {
    static DECODE_PIPELINE_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static PIPELINE_STRIDE_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Layers between two asynchronous starts of a decode row.
fn pipeline_stride() -> usize {
    #[cfg(test)]
    if let stride @ 1.. = PIPELINE_STRIDE_TEST.with(std::cell::Cell::get) {
        return stride;
    }
    10
}

#[cfg(test)]
fn with_decode_pipeline<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DECODE_PIPELINE_TEST.with(|flag| flag.set(self.0));
        }
    }
    let _restore = Restore(DECODE_PIPELINE_TEST.with(|flag| flag.replace(Some(enabled))));
    run()
}

pub struct Qwen4Moe {
    embeddings: Embeddings,
    layers: Vec<Layer>,
    mixer: Hc,
    head: Projection,
    dims: Dims,
    offset: i32,
    /// Bumped by every `reset` and every resumed prefix: a [`Qwen4Prefix`] of an older epoch no
    /// longer matches the live caches.
    epoch: u64,
    /// SPEED-2026-12-04-QWEN4-PIPE: the Qwen3.6 start schedule (`MLXL3_QWEN4_PIPELINE_STRIDE`).
    early_pipeline: Option<usize>,
    /// SPEED-2026-12-06-QWEN4-MIA-MOE-GROUP: whole prompt chunks per MoE call.
    moe_group: usize,
    /// Optional Mia prefill paths. Images, larger groups and checkpoints keep their old boundaries.
    join_tail: bool,
    overlap_pairs: bool,
    /// ENGINE-2026-12-04-QWEN4-MTP: output streams `[1, 4H]` (F32) of the last committed row,
    /// which the MTP head pairs with the next token.
    last_hidden: Option<Array>,
    /// ENGINE-2026-12-04-QWEN4-MTP: verification rows waiting for [`Self::commit_verified`].
    pending: Option<Verification>,
    /// SPEED-2026-12-05-QWEN4-CACHE-TRIM: return the allocator's free buffers after a prompt
    /// and after a cache grew (`MLXL3_QWEN4_CACHE_TRIM`).
    trim_cache: bool,
    /// The checkpoint directory, where the integrated MTP head is read from.
    path: PathBuf,
    /// Whether that checkpoint carries the `mtp.*` head.
    mtp_head: bool,
    /// ENGINE-2026-12-05-QWEN4-VISION: whether the checkpoint carries the vision tower, the
    /// encoder once an image needed it, and the current prompt's image rows `(first row, rows
    /// [n, hidden] F32)` with their rotary positions.
    vision_present: bool,
    vision: Option<Box<crate::qwen4_vision::Vision>>,
    images: Vec<(i32, Array)>,
    positions: crate::qwen4_vision::Positions,
    /// SPEED-2026-12-07-QWEN4-IMAGE-PCACHE: the images of the prompt the live caches were
    /// computed from, and the rows of the last images encoded (most recent last), by digest.
    image_keys: Vec<crate::qwen4_vision::ImageKey>,
    encoded: std::collections::VecDeque<([u8; 32], Array)>,
}

/// SPEED-2026-12-07-QWEN4-IMAGE-PCACHE: encoded images kept for the next prompts (an Agent
/// round reads the pages of the previous ones again); a page is ≈ 2 000 rows, 16 MiB.
const ENCODED_IMAGES: usize = 8;

const EMBEDDINGS: &str = "model.language_model.embed_tokens";

/// Threads a prompt chunk reads its embedding rows on.
const EMBEDDING_READ_THREADS: usize = 8;

/// Strict `MLXL3_QWEN4_EMBED_LAZY` parser: unset or `1` reads embedding rows when a token needs
/// them, `0` keeps the whole table resident.
fn embed_lazy_setting(value: Option<&str>) -> Option<bool> {
    match value {
        None | Some("1") => Some(true),
        Some("0") => Some(false),
        Some(_) => None,
    }
}

/// The token embeddings, F16 or BF16: BF16/F16 `.weight`, or
/// (ENGINE-2026-12-04-QWEN4-EMBED-TRELLIS, turboderp's EXL3 builds) `.trellis` rows with their
/// `.signs`, decoded to F16 like ExLlamaV3's `TableEmbedding`.
enum Embeddings {
    /// The whole `[vocab, hidden]` table, a trellis one decoded once at load.
    Resident(Array),
    /// FITQ resident mode keeps the INT8 payload on device and gathers selected rows in F16.
    Fitq(crate::trellis::fitq::gpu::Matrix),
    /// SPEED-2026-12-04-QWEN4-EMBED-LAZY: rows read from the checkpoint when a token needs them,
    /// with the values the resident table holds for them.
    Lazy { rows: EmbeddingRows, dtype: Dtype },
}

impl Embeddings {
    fn load(c: &Checkpoint, dims: &Dims, lazy: bool) -> Result<Self> {
        let vocab = usize::try_from(dims.vocab)?;
        let hidden = usize::try_from(dims.hidden)?;
        let tensor = |suffix: &str| {
            let name = format!("{EMBEDDINGS}.{suffix}");
            c.tensors
                .get(&name)
                .with_context(|| format!("missing tensor {name}"))
        };
        if c.tensors.contains_key(&format!("{EMBEDDINGS}.scales")) {
            let table = crate::lfm2::half_weight(
                c,
                &format!("{EMBEDDINGS}.weight"),
                Some(&[dims.vocab, dims.hidden]),
            )?;
            return Self::resident(table, dims);
        }
        if let Some(spec) = c.fitq(EMBEDDINGS) {
            ensure!(
                spec.kind == crate::trellis::fitq::Kind::Int8Row
                    && spec.input == hidden
                    && spec.output == vocab,
                "unsupported FITQ Qwen4-MoE token embedding"
            );
            let rows = EmbeddingRows::int8row(
                tensor("fitq_streams")?,
                tensor("fitq_s_row")?,
                vocab,
                hidden,
            )?;
            return if lazy {
                Ok(Self::Lazy {
                    rows,
                    dtype: Dtype::Float16,
                })
            } else {
                let matrix = crate::trellis::fitq::gpu::Matrix::load(c, EMBEDDINGS, spec)?;
                let mut weights = Vec::new();
                matrix.collect(&mut weights);
                Array::eval_many(&weights)?;
                Ok(Self::Fitq(matrix))
            };
        }
        let Some(trellis) = c.tensors.get(&format!("{EMBEDDINGS}.trellis")) else {
            if lazy {
                let weight = tensor("weight")?;
                let dtype = crate::linear::checkpoint_dtype(&weight.dtype, EMBEDDINGS)?;
                return Ok(Self::Lazy {
                    rows: EmbeddingRows::stored(weight, vocab, hidden)
                        .context("unsupported Qwen4-MoE token embedding")?,
                    dtype,
                });
            }
            let table = checkpoint_array(c, &format!("{EMBEDDINGS}.weight"))?;
            return Self::resident(table, dims);
        };
        let signs = tensor("signs")?;
        if lazy {
            return Ok(Self::Lazy {
                rows: EmbeddingRows::trellis(trellis, signs, vocab, hidden)
                    .context("unsupported Qwen4-MoE trellis token embedding")?,
                dtype: Dtype::Float16,
            });
        }
        let table = TrellisEmbedding::from_tensors(trellis, signs, vocab, hidden)
            .context("unsupported Qwen4-MoE trellis token embedding")?;
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let values = table.decode_table(&trellis.read_bytes()?, vocab, threads)?;
        Self::resident(
            Array::from_f16_bits(&values, &[dims.vocab, dims.hidden])?,
            dims,
        )
    }

    fn resident(table: Array, dims: &Dims) -> Result<Self> {
        ensure!(
            table.shape() == [dims.vocab, dims.hidden]
                && matches!(table.dtype(), Dtype::BFloat16 | Dtype::Float16),
            "unsupported Qwen4-MoE token embedding"
        );
        table.eval()?;
        Ok(Self::Resident(table))
    }

    /// The rows `[T, hidden]` of `tokens`, in the table's F16 or BF16.
    fn rows(&self, tokens: &[u32]) -> Result<Array> {
        let count = i32::try_from(tokens.len())?;
        match self {
            Self::Fitq(matrix) => matrix.gather(tokens, Dtype::Float16),
            Self::Resident(table) => {
                let ids = tokens.iter().map(|&t| t as i32).collect::<Vec<_>>();
                table.take(&Array::from_i32(&ids, &[count])?, 0)
            }
            Self::Lazy { rows, dtype } => {
                let bits = rows.read(tokens, EMBEDDING_READ_THREADS)?;
                let hidden = i32::try_from(rows.hidden())?;
                if *dtype == Dtype::Float16 {
                    return Array::from_f16_bits(&bits, &[count, hidden]);
                }
                let bytes: Vec<u8> = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
                Array::from_bytes(&bytes, &[count, hidden], *dtype)
            }
        }
    }
}

impl Qwen4Moe {
    pub fn load(path: &Path) -> Result<Self> {
        let checkpoint = crate::checkpoint::inspect(path)?;
        Self::from_checkpoint(&checkpoint)
    }

    pub fn from_checkpoint(c: &Checkpoint) -> Result<Self> {
        crate::array::set_default_cache_limit(512 << 20)?;
        let root: Root = serde_json::from_reader(File::open(c.path.join("config.json"))?)?;
        ensure!(
            root.model_type == "qwen4_moe" && c.model_type == "qwen4_moe",
            "expected qwen4_moe"
        );
        let config = root.text_config;
        let dims = config.dims()?;
        let lazy = match std::env::var("MLXL3_QWEN4_EMBED_LAZY") {
            Ok(value) => embed_lazy_setting(Some(&value)),
            Err(std::env::VarError::NotPresent) => embed_lazy_setting(None),
            Err(error) => return Err(error.into()),
        }
        .context("MLXL3_QWEN4_EMBED_LAZY must be 0 or 1")?;
        let embeddings = Embeddings::load(c, &dims, lazy)?;
        let trim_cache = match std::env::var("MLXL3_QWEN4_CACHE_TRIM") {
            Ok(value) => cache_trim_setting(Some(&value)),
            Err(std::env::VarError::NotPresent) => cache_trim_setting(None),
            Err(error) => return Err(error.into()),
        }
        .context("MLXL3_QWEN4_CACHE_TRIM must be 0 or 1")?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            layers.push(
                Layer::load(c, index, &config, &dims)
                    .with_context(|| format!("loading Qwen4-MoE layer {index}"))?,
            );
        }
        let mixer = Hc::load(
            c,
            "model.language_model.hyper_connection_mixer",
            &dims,
            false,
        )?;
        let head = Projection::load(c, "lm_head", dims.hidden, dims.vocab, false)?;
        let moe_group = match std::env::var("MLXL3_QWEN4_MOE_GROUP") {
            Ok(value) => moe_group_setting(Some(&value)),
            Err(std::env::VarError::NotPresent) => moe_group_setting(None),
            Err(std::env::VarError::NotUnicode(_)) => None,
        }
        .with_context(|| {
            format!("MLXL3_QWEN4_MOE_GROUP must be an integer from 1 to {MOE_GROUP_MAX}")
        })?;
        match std::env::var("MLXL3_QWEN4_HC_GLUE") {
            Ok(value) => hc_glue::setting(Some(&value)).map(|_| ()),
            Err(std::env::VarError::NotPresent) => Some(()),
            Err(std::env::VarError::NotUnicode(_)) => None,
        }
        .context("MLXL3_QWEN4_HC_GLUE must be 0 or 1")?;
        match std::env::var("MLXL3_QWEN4_GDN_GLUE") {
            Ok(value) => gdn_glue_setting(Some(&value)).map(|_| ()),
            Err(std::env::VarError::NotPresent) => Some(()),
            Err(std::env::VarError::NotUnicode(_)) => None,
        }
        .context("MLXL3_QWEN4_GDN_GLUE must be 0 or 1")?;
        let early_pipeline = match std::env::var("MLXL3_QWEN4_PIPELINE_STRIDE") {
            Ok(value) => pipeline_stride_setting(&value)
                .context("MLXL3_QWEN4_PIPELINE_STRIDE must be an integer in 0..=64")?,
            Err(std::env::VarError::NotPresent) => Some(EARLY_PIPELINE_DEFAULT),
            Err(error) => return Err(error.into()),
        };
        let opt_tail = std::env::var("TRELLIS_MIA_PREFILL_TAIL").as_deref() == Ok("1");
        let opt_pipe = std::env::var("TRELLIS_MIA_PREFILL_PIPE").as_deref() == Ok("1");
        let mia = (opt_tail || opt_pipe)
            && layers.len() == 40
            && dims.hidden == 2048
            && layers.iter().all(|l| l.moe.mia_prefill_bank())
            && array::is_m5_gpu()?;
        Ok(Self {
            join_tail: mia && opt_tail,
            overlap_pairs: mia && opt_pipe,
            embeddings,
            layers,
            mixer,
            head,
            dims,
            offset: 0,
            epoch: 0,
            early_pipeline,
            moe_group,
            last_hidden: None,
            pending: None,
            trim_cache,
            path: c.path.clone(),
            mtp_head: c.tensors.contains_key(mtp::HEAD_MARKER),
            vision_present: crate::qwen4_vision::Vision::present(c),
            vision: None,
            images: Vec::new(),
            positions: Default::default(),
            image_keys: Vec::new(),
            encoded: Default::default(),
        })
    }

    /// ENGINE-2026-12-05-QWEN4-VISION: whether this checkpoint reads images.
    pub fn supports_images(&self) -> bool {
        self.vision_present
    }

    /// ENGINE-2026-12-05-QWEN4-VISION: the rotary positions of the current prompt's rows.
    pub(crate) fn positions(&self) -> &crate::qwen4_vision::Positions {
        &self.positions
    }

    fn set_positions(&mut self, positions: crate::qwen4_vision::Positions) {
        for layer in &mut self.layers {
            if let Mixer::Qsa(qsa) = &mut layer.mixer {
                qsa.positions = positions.clone();
            }
        }
        self.positions = positions;
    }

    /// ENGINE-2026-12-05-QWEN4-VISION: encodes `images` and places their rows at the
    /// `<|image_pad|>` runs of `tokens`: the `i`-th run must hold exactly the `i`-th image's
    /// tokens. The next passes read those rows instead of the placeholder embeddings, and every
    /// row after an image takes its shifted position. An empty list only clears the previous
    /// prompt's images.
    pub fn prepare_images(
        &mut self,
        tokens: &[u32],
        images: &[crate::lfm3::PreparedImage],
    ) -> Result<()> {
        let keys = crate::qwen4_vision::image_keys(tokens, images)?;
        self.prepare_keyed_images(tokens, images, &keys)
    }

    /// [`Self::prepare_images`] with the images' keys ([`crate::qwen4_vision::image_keys`]).
    /// SPEED-2026-12-07-QWEN4-IMAGE-PCACHE: the prompt may go on from a resumed prefix (offset
    /// above 0) whose rows were computed from the same images at the same rows: only the images
    /// that reach the rows still to read are encoded, and an image encoded for a recent prompt
    /// is not encoded again.
    pub fn prepare_keyed_images(
        &mut self,
        tokens: &[u32],
        images: &[crate::lfm3::PreparedImage],
        keys: &[crate::qwen4_vision::ImageKey],
    ) -> Result<()> {
        let previous = std::mem::take(&mut self.image_keys);
        self.images.clear();
        self.set_positions(Default::default());
        let offset = usize::try_from(self.offset)?;
        // the rows already in the caches are those of the same images, or the prompt is invalid
        ensure!(
            crate::qwen4_vision::same_images_before(
                &crate::qwen4_vision::keys_before(&previous, offset),
                keys,
                offset
            ),
            "Qwen4 cached rows were computed from other images"
        );
        if images.is_empty() {
            ensure!(keys.is_empty(), "Qwen4 image keys without images");
            return Ok(());
        }
        ensure!(
            self.vision_present,
            "this Qwen4 checkpoint has no vision encoder"
        );
        let runs = crate::qwen4_vision::image_runs(tokens);
        ensure!(
            runs.len() == images.len()
                && keys.len() == images.len()
                && runs.iter().zip(images).zip(keys).all(
                    |((&(first, length), image), &(key, _))| {
                        length == image.token_count() && first == key
                    }
                ),
            "image placeholders of the prompt do not match its {} images",
            images.len()
        );
        let mut placed = Vec::with_capacity(images.len());
        let mut spans = Vec::with_capacity(images.len());
        for ((&(first, length), image), (_, digest)) in runs.iter().zip(images).zip(keys) {
            let first_row = i32::try_from(first)?;
            spans.push(crate::qwen4_vision::ImageSpan {
                first: first_row,
                rows: i32::try_from(image.height / crate::qwen4_vision::MERGE)?,
                columns: i32::try_from(image.width / crate::qwen4_vision::MERGE)?,
            });
            // rows before the offset are never embedded again
            if first + length <= offset {
                continue;
            }
            let rows = self.encoded_rows(image, digest)?;
            placed.push((first_row, rows));
        }
        self.set_positions(crate::qwen4_vision::Positions::new(spans)?);
        self.images = placed;
        self.image_keys = keys.to_vec();
        Ok(())
    }

    /// SPEED-2026-12-07-QWEN4-IMAGE-PCACHE: the rows `[n, hidden]` (F32 holding F16 values) of
    /// `image`, encoded once for its digest while it stays among the last encoded images.
    fn encoded_rows(
        &mut self,
        image: &crate::lfm3::PreparedImage,
        digest: &[u8; 32],
    ) -> Result<Array> {
        if let Some(index) = self.encoded.iter().position(|(key, _)| key == digest) {
            let entry = self.encoded.remove(index).context("encoded image entry")?;
            let rows = entry.1.try_clone()?;
            self.encoded.push_back(entry);
            return Ok(rows);
        }
        if self.vision.is_none() {
            let checkpoint = crate::checkpoint::inspect(&self.path)?;
            self.vision = Some(Box::new(crate::qwen4_vision::Vision::load(&checkpoint)?));
        }
        let vision = self
            .vision
            .as_ref()
            .context("missing Qwen4 vision encoder")?;
        ensure!(
            vision.output_size() == self.dims.hidden,
            "Qwen4 vision rows do not match the language model"
        );
        // the language model reads them as it reads its embedding rows (F16)
        let rows = vision
            .forward(image)?
            .astype(Dtype::Float16)?
            .astype(Dtype::Float32)?;
        rows.eval()?;
        if encoded_cache_enabled() {
            if self.encoded.len() >= ENCODED_IMAGES {
                self.encoded.pop_front();
            }
            self.encoded.push_back((*digest, rows.try_clone()?));
        }
        Ok(rows)
    }

    /// SPEED-2026-12-07-QWEN4-IMAGE-PCACHE: drops the kept encoded images (the next prompts
    /// encode theirs again).
    pub fn forget_encoded_images(&mut self) {
        self.encoded.clear();
    }

    /// SPEED-2026-12-07-QWEN4-IMAGE-PCACHE: the keys of the images of the current prompt.
    pub fn image_keys(&self) -> &[crate::qwen4_vision::ImageKey] {
        &self.image_keys
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: the checkpoint directory this model was loaded from.
    pub fn checkpoint_path(&self) -> &Path {
        &self.path
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: whether the checkpoint carries the integrated MTP head.
    pub fn has_mtp_head(&self) -> bool {
        self.mtp_head
    }

    pub fn context_limit(&self) -> i32 {
        self.dims.context
    }

    pub fn position(&self) -> i32 {
        self.offset
    }

    pub fn forward(&mut self, token: u32) -> Result<Array> {
        self.forward_tokens(&[token])
    }

    /// Logits `[1, 1, vocab]` of the last of `tokens` after appending all of them, in chunks of
    /// at most `PREFILL_CHUNK` rows. On error the cache is reset.
    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<Array> {
        Ok(self.forward_chunks(tokens)?.0)
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: [`Self::forward_tokens`] of one prompt chunk (at most
    /// [`PREFILL_CHUNK`] tokens), with the output streams `[T, 4H]` (F32) of its rows: the
    /// hidden states an MTP head pairs with the following tokens. Same pass, same logits.
    pub fn forward_chunk_hidden(&mut self, tokens: &[u32]) -> Result<(Array, Array)> {
        ensure!(
            tokens.len() <= PREFILL_CHUNK,
            "Qwen4-MoE prompt chunk is longer than {PREFILL_CHUNK} tokens"
        );
        self.forward_chunks(tokens)
    }

    /// [`Self::forward_tokens`], with the output streams of the last chunk.
    fn forward_chunks(&mut self, tokens: &[u32]) -> Result<(Array, Array)> {
        // SPEED-2026-12-04-QWEN4-D1: single-row F32 projections read their F16 weights in place.
        let result = crate::lfm2::with_mixed_gemv(|| {
            ensure!(!tokens.is_empty(), "empty Qwen4-MoE token batch");
            let mut streams = None;
            let mut start = 0;
            while let Some(end) = self.prefill_end(start, tokens.len(), false) {
                let span = &tokens[start..end];
                let rows = if span.len() > PREFILL_CHUNK {
                    self.run_group(span)?
                        .pop()
                        .context("empty Qwen4-MoE group")?
                } else {
                    self.run_rows(span)?
                };
                // SPEED-2026-12-04-QWEN4-D3: the last chunk is evaluated with the head, in one go.
                if end < tokens.len() || !decode_pipeline() {
                    rows.eval()?;
                }
                streams = Some(rows);
                start = end;
            }
            let streams = streams.context("empty Qwen4-MoE token batch")?;
            let last = streams.shape()[0];
            let logits = self.logits(&streams.slice(0, last - 1, last)?)?;
            // the pass is evaluated: what it freed is free for good
            self.trim_allocator(tokens.len())?;
            Ok((logits, streams))
        });
        if result.is_err() {
            self.reset();
        }
        result
    }

    /// [`Self::forward_chunk_hidden`] of two or more consecutive
    /// prompt chunks whose MoE rows run together, with the output streams of each chunk. Same
    /// logits and streams as the per-chunk calls. On error the cache is reset.
    pub fn forward_group_hidden(&mut self, tokens: &[u32]) -> Result<(Array, Vec<Array>)> {
        let result = crate::lfm2::with_mixed_gemv(|| {
            ensure!(
                tokens.len() <= MOE_GROUP_MAX * PREFILL_CHUNK,
                "Qwen4-MoE prompt group is longer than {MOE_GROUP_MAX} chunks"
            );
            let streams = self.run_group(tokens)?;
            let last = streams.last().context("empty Qwen4-MoE group")?;
            let rows = last.shape()[0];
            let logits = self.logits(&last.slice(0, rows - 1, rows)?)?;
            self.trim_allocator(tokens.len())?;
            Ok((logits, streams))
        });
        if result.is_err() {
            self.reset();
        }
        result
    }

    /// Logits of every position (oracle checks only).
    #[cfg(test)]
    fn forward_all_positions(&mut self, tokens: &[u32]) -> Result<Array> {
        let streams = self.run_rows(tokens)?;
        self.logits(&streams)
    }

    fn logits(&self, streams: &Array) -> Result<Array> {
        let rows = streams.shape()[0];
        let (mixed, _) = self.mixer.read(streams)?;
        let logits = self
            .head
            .forward(&mixed.astype(Dtype::Float16)?)?
            .reshape(&[1, rows, self.dims.vocab])?;
        logits.eval()?;
        Ok(logits)
    }

    /// Streams `[T, 4H]` (F32) after appending `tokens` to every cache.
    fn run_rows(&mut self, tokens: &[u32]) -> Result<Array> {
        ensure!(
            !tokens.is_empty() && tokens.iter().all(|&t| t < self.dims.vocab as u32),
            "Qwen4-MoE token batch is empty or outside vocabulary"
        );
        ensure!(
            self.pending.is_none(),
            "Qwen4-MoE has an uncommitted verification"
        );
        let rows = i32::try_from(tokens.len())?;
        let end = self
            .offset
            .checked_add(rows)
            .context("Qwen4-MoE position overflow")?;
        ensure!(end <= self.dims.context, "Qwen4-MoE context is full");
        let mut streams = self.embed(tokens)?;
        let layers = self.layers.len();
        let early = self.early_pipeline;
        for (index, layer) in self.layers.iter_mut().enumerate() {
            streams = layer.forward(&streams, tokens)?;
            // SPEED-2026-12-04-QWEN4-D3: a decode row starts on the GPU while later layers are
            // still being built.
            if rows == 1
                && decode_pipeline()
                && pipeline_point(index, layers, early, pipeline_stride())
            {
                streams.async_eval()?;
            }
        }
        self.offset = end;
        // ENGINE-2026-12-04-QWEN4-MTP: a view of the pass, evaluated with it
        self.last_hidden = Some(streams.slice(0, rows - 1, rows)?);
        Ok(streams)
    }

    /// SPEED-2026-12-06-QWEN4-MIA-MOE-GROUP: whole prompt chunks per MoE call of a prefill.
    pub fn moe_group(&self) -> usize {
        #[cfg(test)]
        if let Some(group) = MOE_GROUP_TEST.with(std::cell::Cell::get) {
            return group;
        }
        self.moe_group
    }

    /// The bridge requests a checkpoint when it needs the last full boundary for reuse.
    pub fn prefill_end(&self, start: usize, len: usize, checkpoint: bool) -> Option<usize> {
        crate::contracts::mia_prefill::span_end(
            start,
            len,
            self.moe_group(),
            self.join_tail && self.images.is_empty(),
            checkpoint,
        )
    }

    /// [`Self::run_rows`] for a group, layer by layer, with an optional partial last chunk.
    /// Each layer runs the MoE once for all inputs. Returns the streams of each
    /// chunk; those of the last one depend on every row of the group.
    fn run_group(&mut self, tokens: &[u32]) -> Result<Vec<Array>> {
        ensure!(
            tokens.len() > PREFILL_CHUNK
                && (tokens.len().is_multiple_of(PREFILL_CHUNK)
                    || self.prefill_end(0, tokens.len(), false) == Some(tokens.len()))
                && tokens.iter().all(|&t| t < self.dims.vocab as u32),
            "invalid Qwen4-MoE group or token"
        );
        ensure!(
            self.pending.is_none(),
            "Qwen4-MoE has an uncommitted verification"
        );
        let rows = i32::try_from(tokens.len())?;
        let end = self
            .offset
            .checked_add(rows)
            .context("Qwen4-MoE position overflow")?;
        ensure!(end <= self.dims.context, "Qwen4-MoE context is full");
        let width = i32::try_from(PREFILL_CHUNK)?;
        let mut streams = tokens
            .chunks(PREFILL_CHUNK)
            .zip(0..)
            .map(|(chunk, index): (&[u32], i32)| self.embed_at(chunk, self.offset + index * width))
            .collect::<Result<Vec<_>>>()?;
        let overlap = self.overlap_pairs && self.images.is_empty();
        for layer in &mut self.layers {
            streams = layer.forward_group(&streams, tokens, overlap)?;
        }
        self.offset = end;
        let last = streams.last().context("empty Qwen4-MoE group")?;
        let last_rows = last.shape()[0];
        self.last_hidden = Some(last.slice(0, last_rows - 1, last_rows)?);
        Ok(streams)
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: output streams `[1, 4H]` (F32) of the last committed row.
    pub fn mtp_hidden(&self) -> Result<&Array> {
        ensure!(
            self.pending.is_none(),
            "Qwen4-MoE has an uncommitted verification"
        );
        self.last_hidden
            .as_ref()
            .context("Qwen4-MoE has no committed row")
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: the F16/BF16 embedding rows `[T, H]` of `tokens`.
    fn embedding_rows(&self, tokens: &[u32]) -> Result<Array> {
        ensure!(
            !tokens.is_empty() && tokens.iter().all(|&t| t < self.dims.vocab as u32),
            "Qwen4-MoE token batch is empty or outside vocabulary"
        );
        self.embeddings.rows(tokens)
    }

    /// ENGINE-2026-12-04-QWEN4-MTP-BOOSTS (Q4M-CHAIN): [`Self::embedding_rows`] of token IDs
    /// that stay on the device (`[T]` UInt32), the same rows `embedding_rows` reads. The IDs
    /// are an argmax over the vocabulary or entries of a vocabulary subset, so the range check
    /// of `embedding_rows` holds by construction and is not repeated (it would synchronize).
    /// Whether the token embedding table is resident (not read on demand).
    fn embeddings_resident(&self) -> bool {
        matches!(
            self.embeddings,
            Embeddings::Resident(_) | Embeddings::Fitq(_)
        )
    }

    fn embedding_ids(&self, ids: &Array) -> Result<Array> {
        ensure!(
            ids.dtype() == Dtype::UInt32 && ids.shape().len() == 1 && ids.shape()[0] > 0,
            "Qwen4-MoE device token IDs must be a non-empty UInt32 vector"
        );
        match &self.embeddings {
            Embeddings::Resident(table) => table.take(&ids.astype(Dtype::Int32)?, 0),
            Embeddings::Fitq(matrix) => matrix.take(ids, Dtype::Float16),
            // SPEED-2026-12-04-QWEN4-EMBED-LAZY: rows are read on the host, so the IDs come
            // back first (one synchronization per draft level in this mode)
            Embeddings::Lazy { .. } => self.embeddings.rows(&ids.to_u32()?),
        }
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: logits `[1, R, vocab]` of `tokens` (2 to
    /// [`MAX_VERIFY_ROWS`]: an anchor and its draft continuation) appended after the current
    /// position. Each row is computed with the arithmetic of a decode row and only the weight
    /// reads are shared, so row `r` is meant to equal the logits [`Self::forward`] gives after
    /// `tokens[..=r]` (to be checked bit for bit on a GPU: `verify_rows_match_serial_decode`).
    /// The rows stay pending until [`Self::commit_verified`] keeps a prefix of them. On error
    /// the cache is reset.
    pub fn verify_rows(&mut self, tokens: &[u32]) -> Result<Array> {
        // SPEED-2026-12-06-QWEN4-VERIFY-MB: three verified rows share each decoded tile.
        let result = crate::linear::with_verify_mb3(|| {
            crate::lfm2::with_mixed_gemv(|| self.verify_rows_inner(tokens))
        });
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn verify_rows_inner(&mut self, tokens: &[u32]) -> Result<Array> {
        ensure!(
            self.pending.is_none(),
            "Qwen4-MoE has an uncommitted verification"
        );
        ensure!(
            (2..=MAX_VERIFY_ROWS).contains(&tokens.len())
                && tokens.iter().all(|&t| t < self.dims.vocab as u32),
            "invalid Qwen4-MoE verification tokens"
        );
        let base = self.offset;
        ensure!(base > 0, "Qwen4-MoE verification needs a prefilled cache");
        let count = i32::try_from(tokens.len())?;
        let end = base
            .checked_add(count)
            .context("Qwen4-MoE position overflow")?;
        ensure!(end <= self.dims.context, "Qwen4-MoE context is full");
        let mut rows = tokens
            .iter()
            .map(|&token| self.embed(&[token]))
            .collect::<Result<Vec<_>>>()?;
        let layers = self.layers.len();
        let early = self.early_pipeline;
        let mut marks = Vec::with_capacity(layers);
        for (index, layer) in self.layers.iter_mut().enumerate() {
            marks.push(layer.verify(&mut rows, tokens)?);
            if decode_pipeline() && pipeline_point(index, layers, early, pipeline_stride()) {
                Array::async_eval_all(&rows.iter().collect::<Vec<_>>())?;
            }
        }
        let inputs = self
            .mixer
            .read_rows(&rows)?
            .iter()
            .map(|(mixed, _)| mixed.astype(Dtype::Float16))
            .collect::<Result<Vec<_>>>()?;
        let outputs = self.head.forward_rows(&inputs)?;
        let logits = Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?.reshape(&[
            1,
            count,
            self.dims.vocab,
        ])?;
        logits.eval()?;
        profile::stage_all("v.head", &[&logits])?;
        self.offset = end;
        self.pending = Some(Verification {
            base,
            layers: marks,
            hidden: rows,
        });
        Ok(logits)
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: keeps the first `retained` rows of the pending verification
    /// (the anchor and the accepted drafts) and takes the others out of every cache. Returns
    /// the output streams `[1, 4H]` of the retained rows; the last one is the new
    /// [`Self::mtp_hidden`]. On error the cache is reset.
    pub fn commit_verified(&mut self, retained: usize) -> Result<Vec<Array>> {
        let result = self.commit_verified_inner(retained);
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn commit_verified_inner(&mut self, retained: usize) -> Result<Vec<Array>> {
        let Verification {
            base,
            layers,
            mut hidden,
        } = self
            .pending
            .take()
            .context("Qwen4-MoE has no pending verification")?;
        let total = hidden.len();
        let offset = verified_offset(base, total, retained, self.offset)
            .context("invalid Qwen4-MoE verification commit")?;
        ensure!(
            layers.len() == self.layers.len(),
            "Qwen4-MoE verification does not match the layers"
        );
        let (kept, rows) = (i32::try_from(retained)?, i32::try_from(total)?);
        for (layer, marks) in self.layers.iter_mut().zip(&layers) {
            layer.commit(marks, kept, rows)?;
        }
        self.offset = offset;
        hidden.truncate(retained);
        self.last_hidden = Some(
            hidden
                .last()
                .context("empty Qwen4-MoE verification")?
                .try_clone()?,
        );
        // the marks held the buffers a cache grew out of during the verification
        drop(layers);
        self.trim_allocator(1)?;
        Ok(hidden)
    }

    /// SPEED-2026-12-05-QWEN4-CACHE-TRIM: after an evaluated pass of `rows` rows, returns the
    /// allocator's free buffers when [`trim_after`] says so. Values are untouched: only buffers
    /// no array holds are released.
    fn trim_allocator(&self, rows: usize) -> Result<()> {
        let grew = CACHE_GREW.with(|grew| grew.replace(false));
        if trim_after(self.trim_cache, rows, grew) {
            array::clear_cache()?;
        }
        Ok(())
    }

    /// The four streams `[T, 4H]` (F32) of `tokens`, each a copy of the token embedding.
    fn embed(&self, tokens: &[u32]) -> Result<Array> {
        self.embed_at(tokens, self.offset)
    }

    /// [`Self::embed`] of rows that start at position `start`.
    fn embed_at(&self, tokens: &[u32], start: i32) -> Result<Array> {
        let rows = i32::try_from(tokens.len())?;
        let hidden = self.dims.hidden;
        let mut embedded = self.embeddings.rows(tokens)?.astype(Dtype::Float32)?;
        // ENGINE-2026-12-05-QWEN4-VISION: image rows in place of their placeholders
        let end = start + rows;
        for (first, image) in &self.images {
            let (from, to) = ((*first).max(start), (first + image.shape()[0]).min(end));
            if from < to {
                embedded = embedded.slice_update(
                    &image.slice(0, from - first, to - first)?,
                    &[from - start, 0],
                )?;
            }
        }
        embedded
            .reshape(&[rows, 1, hidden])?
            .broadcast_to(&[rows, STREAMS, hidden])?
            .reshape(&[rows, STREAMS * hidden])
    }

    /// SPEED-2026-12-04-QWEN4-PCACHE: the current position, to come back to with
    /// [`Self::resume_prefix`] while the live caches still hold its rows.
    pub fn prefix_snapshot(&self) -> Result<Qwen4Prefix> {
        ensure!(self.offset > 0, "an empty Qwen4-MoE cache has no prefix");
        ensure!(
            self.pending.is_none(),
            "Qwen4-MoE has an uncommitted verification"
        );
        let mut prefix = Qwen4Prefix {
            epoch: self.epoch,
            offset: self.offset,
            layers: self
                .layers
                .iter()
                .map(Layer::state)
                .collect::<Result<Vec<_>>>()?,
            hidden: self
                .last_hidden
                .as_ref()
                .map(Array::try_clone)
                .transpose()?,
            head: None,
        };
        // the saved states must not keep the graph of the pass that produced them
        Array::eval_many(&prefix.arrays().collect::<Vec<_>>())?;
        // nor the chunk a view was cut from: a PLE history is nine rows of a whole chunk
        for layer in &mut prefix.layers {
            layer.compact()?;
        }
        // the last row is a view of its whole prompt chunk
        if let Some(hidden) = &mut prefix.hidden {
            *hidden = hidden.compact_exact_for_cache()?;
        }
        Ok(prefix)
    }

    /// Goes back to `prefix` when the live caches still hold its rows: same epoch (no reset and
    /// no other resume since), at or before the current position, on a block boundary. Returns
    /// whether it did; a refusal changes nothing. On error the cache is reset.
    pub fn resume_prefix(&mut self, prefix: &Qwen4Prefix) -> Result<bool> {
        if self.pending.is_some()
            || prefix.epoch != self.epoch
            || prefix.offset <= 0
            || prefix.offset > self.offset
            || prefix.offset % self.dims.ratio != 0
            || prefix.layers.len() != self.layers.len()
        {
            return Ok(false);
        }
        let result = self
            .layers
            .iter_mut()
            .zip(&prefix.layers)
            .try_for_each(|(layer, state)| layer.resume(state, prefix.offset));
        if let Err(error) = result {
            self.reset();
            return Err(error.context("Qwen4-MoE prefix resume failed; its cache was reset"));
        }
        self.offset = prefix.offset;
        self.last_hidden = prefix.hidden.as_ref().map(Array::try_clone).transpose()?;
        // rows past the prefix are about to be overwritten: later positions are gone
        self.epoch = self.epoch.wrapping_add(1);
        Ok(true)
    }

    /// SPEED-2026-12-04-QWEN4-EMBED-LAZY: reloads the token embeddings of this checkpoint in the
    /// given mode, for the checks that compare both modes on one loaded model.
    #[cfg(test)]
    fn set_lazy_embeddings(&mut self, lazy: bool) -> Result<()> {
        let checkpoint = crate::checkpoint::inspect(&self.path)?;
        self.embeddings = Embeddings::load(&checkpoint, &self.dims, lazy)?;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        self.epoch = self.epoch.wrapping_add(1);
        self.last_hidden = None;
        self.pending = None;
        for layer in &mut self.layers {
            layer.reset();
        }
        self.images.clear();
        self.image_keys.clear();
        if !self.positions.is_empty() {
            self.set_positions(Default::default());
        }
    }
}

/// SPEED-2026-12-07-QWEN4-IMAGE-PCACHE: whether encoded images are kept for the next prompts
/// (`MLXL3_QWEN4_IMAGE_CACHE=0` encodes every image of every prompt, as before).
fn encoded_cache_enabled() -> bool {
    std::env::var("MLXL3_QWEN4_IMAGE_CACHE").as_deref() != Ok("0")
}

mod mtp;
mod store;
pub use mtp::{Qwen4MtpHead, Qwen4MtpPrefix, Qwen4MtpSession};

#[cfg(test)]
mod tests;
