//! Native MiniCPM5 MoE (`minicpm5_moe`) inference using EXL3 projections.
//!
//! Reference: transformers `minicpm5_moe` and the ExLlamaV3 architecture published with
//! `0xzknw/MiniCPM5-15B-A2.5B-EXL3-4.55bpw` (`mcpm5_arch.py`):
//! embeddings -> layers [RMSNorm, gated GQA attention (per head `[q | gate]`, no q/k norm, NeoX RoPE
//! on the whole head), RMSNorm, dense SwiGLU MLP for the first `first_k_dense_replace` layers, else a
//! DeepSeek-V3 router (FP32 logits, sigmoid, selection on score + `e_score_correction_bias`, weights
//! the unbiased scores renormalised over the top-k times `routed_scaling_factor`) over SwiGLU experts
//! plus a shared expert] -> RMSNorm -> untied head.
//!
//! The residual stream stays in FP32 (ExLlamaV3 runs it with `out_dtype=torch.float`); projections,
//! attention and experts take F16 inputs.
use crate::{
    array::{Array, Dtype},
    checkpoint::{self, Checkpoint},
    lfm2::{Projection, half_weight},
    moe::{ExpertBank, GluActivation},
    qwen35::ProjectionBundle,
    router,
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs::File, path::Path};

fn default_one() -> usize {
    1
}

fn default_true() -> bool {
    true
}

fn default_theta() -> f32 {
    5_000_000.
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    vocab_size: i32,
    hidden_size: i32,
    intermediate_size: i32,
    moe_intermediate_size: i32,
    num_hidden_layers: usize,
    num_attention_heads: i32,
    num_key_value_heads: i32,
    head_dim: Option<i32>,
    n_routed_experts: i32,
    #[serde(default = "default_one")]
    n_shared_experts: usize,
    num_experts_per_tok: usize,
    #[serde(default = "default_one")]
    first_k_dense_replace: usize,
    routed_scaling_factor: f32,
    rms_norm_eps: f32,
    #[serde(default = "default_theta")]
    rope_theta: f32,
    max_position_embeddings: i32,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default = "default_true")]
    use_gated_attention: bool,
    #[serde(default = "default_true")]
    norm_topk_prob: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    use_qk_norm: bool,
    #[serde(default = "default_one")]
    n_group: usize,
    #[serde(default = "default_one")]
    topk_group: usize,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    #[serde(default)]
    mlp_layer_types: Option<serde_json::Value>,
    #[serde(default)]
    hidden_act: Option<String>,
}

impl Config {
    fn head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads.max(1))
    }

    /// Variants the native path does not implement are refused, not approximated (the same list as
    /// the ExLlamaV3 architecture the checkpoint was quantized with).
    fn validate(&self) -> Result<()> {
        ensure!(
            self.model_type == "minicpm5_moe",
            "model_type {:?} is not minicpm5_moe",
            self.model_type
        );
        ensure!(
            self.use_gated_attention
                && self.norm_topk_prob
                && !self.attention_bias
                && !self.use_qk_norm
                && self.n_group == 1
                && self.topk_group == 1
                && self
                    .rope_scaling
                    .as_ref()
                    .is_none_or(serde_json::Value::is_null)
                && self
                    .partial_rotary_factor
                    .is_none_or(|factor| factor == 1.0)
                && self
                    .mlp_layer_types
                    .as_ref()
                    .is_none_or(serde_json::Value::is_null)
                && self.hidden_act.as_deref().is_none_or(|act| act == "silu")
                && !self.tie_word_embeddings,
            "unsupported MiniCPM5 variant (gated attention, sigmoid router with one group, \
             no RoPE scaling and an untied head are implemented)"
        );
        let head_dim = self.head_dim();
        ensure!(
            self.vocab_size > 0
                && self.hidden_size > 0
                && self.intermediate_size > 0
                && self.moe_intermediate_size > 0
                && self.num_hidden_layers > 0
                && self.first_k_dense_replace <= self.num_hidden_layers
                && self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self.num_attention_heads % self.num_key_value_heads == 0
                && head_dim > 0
                && head_dim % 2 == 0
                && self.n_routed_experts > 0
                && self.n_routed_experts <= 1024
                && self.n_shared_experts <= 8
                && self.num_experts_per_tok > 0
                && self.num_experts_per_tok <= self.n_routed_experts as usize
                && self.routed_scaling_factor.is_finite()
                && self.routed_scaling_factor > 0.
                && self.rms_norm_eps.is_finite()
                && self.rms_norm_eps > 0.
                && self.rope_theta.is_finite()
                && self.rope_theta > 0.
                && self.max_position_embeddings > 0,
            "invalid MiniCPM5 dimensions"
        );
        let widths = [
            self.num_attention_heads.checked_mul(head_dim * 2),
            self.num_key_value_heads.checked_mul(head_dim),
            self.moe_intermediate_size
                .checked_mul(i32::try_from(self.n_shared_experts.max(1))?),
        ];
        ensure!(
            widths.iter().all(Option::is_some),
            "MiniCPM5 projection widths overflow"
        );
        Ok(())
    }
}

/// F32 copy of a norm weight: the residual stream is FP32.
fn norm(checkpoint: &Checkpoint, name: &str, width: i32) -> Result<Array> {
    let weight = half_weight(checkpoint, name, Some(&[width]))?.astype(Dtype::Float32)?;
    weight.eval()?;
    Ok(weight)
}

/// Exact FP32 copy of a checkpoint tensor (router weight and bias are FP32 in the reference).
fn exact_f32(checkpoint: &Checkpoint, name: &str, shape: &[i32]) -> Result<Array> {
    let value = crate::linear::checkpoint_array(checkpoint, name)?;
    ensure!(
        value.shape() == shape,
        "{name}: shape {:?}, expected {shape:?}",
        value.shape()
    );
    ensure!(
        matches!(
            value.dtype(),
            Dtype::Float16 | Dtype::Float32 | Dtype::BFloat16
        ),
        "{name}: expected floating-point values"
    );
    let value = value.astype(Dtype::Float32)?;
    value.eval()?;
    Ok(value)
}

struct Mlp {
    inputs: ProjectionBundle,
    down: Projection,
}

impl Mlp {
    fn load(checkpoint: &Checkpoint, prefix: &str, hidden: i32, intermediate: i32) -> Result<Self> {
        Ok(Self {
            inputs: ProjectionBundle::load(
                checkpoint,
                hidden,
                vec![
                    (format!("{prefix}.gate_proj"), intermediate),
                    (format!("{prefix}.up_proj"), intermediate),
                ],
            )?,
            down: Projection::load(
                checkpoint,
                &format!("{prefix}.down_proj"),
                intermediate,
                hidden,
                false,
            )?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let inputs = self.inputs.forward(x)?;
        self.down.forward(&inputs[0].swiglu(&inputs[1])?)
    }
}

struct SparseMoe {
    /// `[hidden, experts]` FP32.
    gate_weight: Array,
    /// `[experts]` FP32 `e_score_correction_bias`.
    bias: Array,
    experts: ExpertBank,
    shared: Option<Mlp>,
    hidden: i32,
    top_k: usize,
    scale: f32,
}

impl SparseMoe {
    fn load(checkpoint: &Checkpoint, prefix: &str, config: &Config) -> Result<Self> {
        let gate_weight = exact_f32(
            checkpoint,
            &format!("{prefix}.gate.weight"),
            &[config.n_routed_experts, config.hidden_size],
        )?
        .transpose(&[1, 0])?;
        gate_weight.eval()?;
        let bias = exact_f32(
            checkpoint,
            &format!("{prefix}.gate.e_score_correction_bias"),
            &[config.n_routed_experts],
        )?;
        let shared = (config.n_shared_experts > 0)
            .then(|| {
                Mlp::load(
                    checkpoint,
                    &format!("{prefix}.shared_experts"),
                    config.hidden_size,
                    config.moe_intermediate_size * config.n_shared_experts as i32,
                )
            })
            .transpose()?;
        Ok(Self {
            gate_weight,
            bias,
            experts: ExpertBank::load(
                checkpoint,
                &format!("{prefix}.experts"),
                [
                    config.n_routed_experts,
                    config.num_experts_per_tok as i32,
                    config.hidden_size,
                    config.moe_intermediate_size,
                ],
                GluActivation::Silu,
            )?,
            shared,
            hidden: config.hidden_size,
            top_k: config.num_experts_per_tok,
            scale: config.routed_scaling_factor,
        })
    }

    /// `x`: `[rows, hidden]` F16; returns F32.
    fn forward(&self, x: &Array) -> Result<Array> {
        ensure!(
            x.shape().len() == 2 && x.shape()[0] > 0 && x.shape()[1] == self.hidden,
            "invalid MiniCPM5 MoE input"
        );
        let logits = x.astype(Dtype::Float32)?.matmul(&self.gate_weight)?;
        let (selected, scores) =
            router::grouped_topk_biased(&logits, &self.bias, self.top_k, 1, 1, self.scale)?;
        let routed = self
            .experts
            .forward(x, &selected, &scores)?
            .astype(Dtype::Float32)?;
        match &self.shared {
            Some(shared) => routed.add(&shared.forward(x)?.astype(Dtype::Float32)?),
            None => Ok(routed),
        }
    }
}

enum FeedForward {
    Dense(Box<Mlp>),
    Sparse(Box<SparseMoe>),
}

impl FeedForward {
    fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Dense(mlp) => mlp.forward(x)?.astype(Dtype::Float32),
            Self::Sparse(moe) => moe.forward(x),
        }
    }
}

struct Attention {
    qkv: ProjectionBundle,
    output: Projection,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    theta: f32,
    keys: Option<Array>,
    values: Option<Array>,
    /// Capacity K/V buffers; `keys`/`values` are their `[0, len)` views.
    kv_buffer: Option<(Array, Array)>,
}

impl Attention {
    fn load(checkpoint: &Checkpoint, prefix: &str, config: &Config) -> Result<Self> {
        let head_dim = config.head_dim();
        let query_width = config.num_attention_heads * head_dim * 2;
        let kv_width = config.num_key_value_heads * head_dim;
        Ok(Self {
            qkv: ProjectionBundle::load(
                checkpoint,
                config.hidden_size,
                vec![
                    (format!("{prefix}.q_proj"), query_width),
                    (format!("{prefix}.k_proj"), kv_width),
                    (format!("{prefix}.v_proj"), kv_width),
                ],
            )?,
            output: Projection::load(
                checkpoint,
                &format!("{prefix}.o_proj"),
                config.num_attention_heads * head_dim,
                config.hidden_size,
                false,
            )?,
            heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            head_dim,
            theta: config.rope_theta,
            keys: None,
            values: None,
            kv_buffer: None,
        })
    }

    fn cached(&self) -> i32 {
        self.keys.as_ref().map_or(0, |keys| keys.shape()[2])
    }

    /// Appends `[1, kv_heads, t, head_dim]` keys/values in place after the cached prefix (the
    /// Q27D-11 buffer scheme of the Qwen attention: capacity in multiples of 256 rows).
    fn kv_append(&mut self, k: Array, v: Array) -> Result<()> {
        let len = self.cached();
        let time = k.shape()[2];
        let end = crate::contracts::qwen_kv_end(len, time).context("attention cache overflow")?;
        if self
            .kv_buffer
            .as_ref()
            .is_none_or(|(buffer, _)| buffer.shape()[2] < end)
        {
            let capacity =
                crate::contracts::qwen_kv_capacity(end).context("attention cache overflow")?;
            let shape = [1, self.kv_heads, capacity, self.head_dim];
            let (mut keys, mut values) = (
                Array::zeros_dtype(&shape, k.dtype())?,
                Array::zeros_dtype(&shape, v.dtype())?,
            );
            if let (Some(prefix_keys), Some(prefix_values)) = (self.keys.take(), self.values.take())
            {
                keys = keys.slice_update(&prefix_keys, &[0, 0, 0, 0])?;
                values = values.slice_update(&prefix_values, &[0, 0, 0, 0])?;
            }
            self.kv_buffer = Some((keys, values));
        }
        // Drop the prefix views first so MLX can update the buffers in place.
        self.keys = None;
        self.values = None;
        let (buffer_keys, buffer_values) =
            self.kv_buffer.take().context("missing attention buffer")?;
        let keys = buffer_keys.slice_update(&k, &[0, 0, len, 0])?;
        drop(buffer_keys);
        let values = buffer_values.slice_update(&v, &[0, 0, len, 0])?;
        drop(buffer_values);
        self.keys = Some(keys.slice(2, 0, end)?);
        self.values = Some(values.slice(2, 0, end)?);
        self.kv_buffer = Some((keys, values));
        Ok(())
    }

    /// `x`: `[1, time, hidden]` F16.
    fn forward(&mut self, x: &Array) -> Result<Array> {
        let time = *x.shape().get(1).context("MiniCPM5 attention needs time")?;
        ensure!(
            x.shape().len() == 3 && x.shape()[0] == 1 && time > 0,
            "invalid MiniCPM5 attention input"
        );
        let qkv = self.qkv.forward(x)?;
        let offset = self.cached();
        let q_gate = qkv[0].reshape(&[1, time, self.heads, self.head_dim * 2])?;
        let q = q_gate
            .slice(3, 0, self.head_dim)?
            .transpose(&[0, 2, 1, 3])?
            .rope(self.head_dim, self.theta, offset)?;
        let gate = q_gate
            .slice(3, self.head_dim, self.head_dim * 2)?
            .reshape(&[1, time, self.heads * self.head_dim])?;
        let k = qkv[1]
            .reshape(&[1, time, self.kv_heads, self.head_dim])?
            .transpose(&[0, 2, 1, 3])?
            .rope(self.head_dim, self.theta, offset)?;
        let v = qkv[2]
            .reshape(&[1, time, self.kv_heads, self.head_dim])?
            .transpose(&[0, 2, 1, 3])?;
        self.kv_append(k, v)?;
        let attended = Array::sdpa(
            &q,
            self.keys.as_ref().context("missing attention keys")?,
            self.values.as_ref().context("missing attention values")?,
            (self.head_dim as f32).powf(-0.5),
            time > 1,
        )?
        .transpose(&[0, 2, 1, 3])?
        .reshape(&[1, time, self.heads * self.head_dim])?
        .mul(&gate.sigmoid()?)?;
        self.output.forward(&attended)
    }

    fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.kv_buffer = None;
    }

    /// Keeps the first `rows` cached rows of the in-place buffer; later appends overwrite the rest.
    fn rewind(&mut self, rows: i32) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.cached(),
            "MiniCPM5 rewind outside the cache"
        );
        let (keys, values) = self
            .kv_buffer
            .as_ref()
            .context("missing attention buffer")?;
        let (keys, values) = (keys.slice(2, 0, rows)?, values.slice(2, 0, rows)?);
        self.keys = Some(keys);
        self.values = Some(values);
        Ok(())
    }
}

struct Layer {
    input_norm: Array,
    post_attention_norm: Array,
    attention: Attention,
    feed_forward: FeedForward,
    hidden: i32,
    eps: f32,
}

impl Layer {
    fn load(checkpoint: &Checkpoint, index: usize, config: &Config) -> Result<Self> {
        let prefix = format!("model.layers.{index}");
        Ok(Self {
            input_norm: norm(
                checkpoint,
                &format!("{prefix}.input_layernorm.weight"),
                config.hidden_size,
            )?,
            post_attention_norm: norm(
                checkpoint,
                &format!("{prefix}.post_attention_layernorm.weight"),
                config.hidden_size,
            )?,
            attention: Attention::load(checkpoint, &format!("{prefix}.self_attn"), config)?,
            feed_forward: if index < config.first_k_dense_replace {
                FeedForward::Dense(Box::new(Mlp::load(
                    checkpoint,
                    &format!("{prefix}.mlp"),
                    config.hidden_size,
                    config.intermediate_size,
                )?))
            } else {
                FeedForward::Sparse(Box::new(SparseMoe::load(
                    checkpoint,
                    &format!("{prefix}.mlp"),
                    config,
                )?))
            },
            hidden: config.hidden_size,
            eps: config.rms_norm_eps,
        })
    }

    /// `x`: `[1, time, hidden]` FP32 residual.
    fn forward(&mut self, x: &Array) -> Result<Array> {
        let time = x.shape()[1];
        let attention = self.attention.forward(
            &x.rms_norm(&self.input_norm, self.eps)?
                .astype(Dtype::Float16)?,
        )?;
        let hidden = x.add(&attention.astype(Dtype::Float32)?)?;
        let feed_forward = self.feed_forward.forward(
            &hidden
                .rms_norm(&self.post_attention_norm, self.eps)?
                .astype(Dtype::Float16)?
                .reshape(&[time, self.hidden])?,
        )?;
        hidden.add(&feed_forward.reshape(&[1, time, self.hidden])?)
    }
}

pub struct MiniCpm5 {
    /// Embedding table in its checkpoint dtype (BF16); rows are cast to FP32 when read.
    embeddings: Array,
    norm: Array,
    head: Projection,
    layers: Vec<Layer>,
    vocab: i32,
    context_limit: i32,
    eps: f32,
    offset: i32,
    /// Bumped by every `reset`: a `MiniCpm5Prefix` of an older epoch no longer matches the cache.
    epoch: u64,
}

/// A position of the live K/V cache to come back to (SPEED-2026-12-03-MCPM5-PC). It holds no
/// array: rows before `offset` stay untouched while the same cache goes on, because every later
/// call only writes at positions from its own start onwards.
pub struct MiniCpm5Prefix {
    epoch: u64,
    offset: i32,
}

impl MiniCpm5Prefix {
    pub fn offset(&self) -> i32 {
        self.offset
    }
}

impl MiniCpm5 {
    pub fn load(path: &Path) -> Result<Self> {
        let checkpoint = checkpoint::inspect(path)?;
        Self::from_checkpoint(&checkpoint)
    }

    pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Self> {
        // Without a limit MLX keeps every freed buffer up to its memory limit: the K/V buffers
        // that grow every 256 positions and the prefill intermediates pile up (16k tokens: 18.4
        // GB peak footprint instead of 10.7, SPEED-2026-12-03-MCPM5-MEM-P0).
        crate::array::set_default_cache_limit(512 << 20)?;
        let config: Config =
            serde_json::from_reader(File::open(checkpoint.path.join("config.json"))?)?;
        config.validate()?;
        let embeddings = if checkpoint.tensors.contains_key("model.embed_tokens.scales") {
            half_weight(
                checkpoint,
                "model.embed_tokens.weight",
                Some(&[config.vocab_size, config.hidden_size]),
            )?
        } else {
            crate::linear::checkpoint_array(checkpoint, "model.embed_tokens.weight")?
        };
        ensure!(
            embeddings.shape() == [config.vocab_size, config.hidden_size]
                && matches!(
                    embeddings.dtype(),
                    Dtype::Float16 | Dtype::Float32 | Dtype::BFloat16
                ),
            "model.embed_tokens.weight: shape {:?}, expected [{}, {}] floating point",
            embeddings.shape(),
            config.vocab_size,
            config.hidden_size
        );
        embeddings.eval()?;
        let norm = norm(checkpoint, "model.norm.weight", config.hidden_size)?;
        let head = Projection::load(
            checkpoint,
            "lm_head",
            config.hidden_size,
            config.vocab_size,
            false,
        )?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            layers.push(
                Layer::load(checkpoint, index, &config)
                    .with_context(|| format!("loading MiniCPM5 layer {index}"))?,
            );
        }
        Ok(Self {
            embeddings,
            norm,
            head,
            layers,
            vocab: config.vocab_size,
            context_limit: config.max_position_embeddings,
            eps: config.rms_norm_eps,
            offset: 0,
            epoch: 0,
        })
    }

    pub fn forward(&mut self, token: u32) -> Result<Array> {
        self.forward_tokens(&[token])
    }

    /// Logits of the last of `tokens`, after appending all of them to the cache. On error the
    /// cache is reset.
    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<Array> {
        match self.run(tokens) {
            Ok(logits) => Ok(logits),
            Err(error) => {
                self.reset();
                Err(error.context("MiniCPM5 forward failed; its cache was reset"))
            }
        }
    }

    /// One token at a time, the head only on the last one; on error the cache is reset.
    pub fn prefill_serial(&mut self, tokens: &[u32]) -> Result<Array> {
        let result = (|| {
            let (&last, prefix) = tokens.split_last().context("empty MiniCPM5 prefill")?;
            for &token in prefix {
                self.run_hidden(&[token])?.eval()?;
            }
            self.run(&[last])
        })();
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn run(&mut self, tokens: &[u32]) -> Result<Array> {
        let hidden = self.run_hidden(tokens)?;
        let logits = self.head.forward(&hidden)?;
        logits.eval()?;
        Ok(logits)
    }

    /// Final-norm F16 hidden state of the last token, `[1, 1, hidden]`.
    fn run_hidden(&mut self, tokens: &[u32]) -> Result<Array> {
        let (hidden, time) = self.run_rows(tokens)?;
        hidden
            .slice(1, time - 1, time)?
            .rms_norm(&self.norm, self.eps)?
            .astype(Dtype::Float16)
    }

    /// Logits of every position of `tokens` (oracle checks of the batched path only).
    #[cfg(test)]
    fn forward_all_positions(&mut self, tokens: &[u32]) -> Result<Array> {
        let (hidden, _) = self.run_rows(tokens)?;
        let logits = self.head.forward(
            &hidden
                .rms_norm(&self.norm, self.eps)?
                .astype(Dtype::Float16)?,
        )?;
        logits.eval()?;
        Ok(logits)
    }

    /// FP32 residual of every position, `[1, time, hidden]`, after appending `tokens` to the cache.
    fn run_rows(&mut self, tokens: &[u32]) -> Result<(Array, i32)> {
        ensure!(
            !tokens.is_empty() && tokens.iter().all(|&token| token < self.vocab as u32),
            "MiniCPM5 token batch is empty or outside vocabulary"
        );
        let time = i32::try_from(tokens.len())?;
        let end = self
            .offset
            .checked_add(time)
            .context("MiniCPM5 position overflow")?;
        ensure!(end <= self.context_limit, "MiniCPM5 context is full");
        let ids = tokens.iter().map(|&token| token as i32).collect::<Vec<_>>();
        let id = Array::from_i32(&ids, &[1, time])?;
        let mut hidden = self.embeddings.take(&id, 0)?.astype(Dtype::Float32)?;
        for layer in &mut self.layers {
            hidden = layer.forward(&hidden)?;
        }
        self.offset = end;
        Ok((hidden, time))
    }

    pub fn context_limit(&self) -> i32 {
        self.context_limit
    }

    /// Cached tokens.
    pub fn position(&self) -> i32 {
        self.offset
    }

    /// Read-only K/V cache views for numerical parity checks.
    pub fn state_arrays(&self) -> Vec<(String, &Array)> {
        let mut states = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            for (suffix, value) in [
                ("keys", &layer.attention.keys),
                ("values", &layer.attention.values),
            ] {
                if let Some(value) = value {
                    states.push((format!("model.layers.{index}.{suffix}"), value));
                }
            }
        }
        states
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        self.epoch = self.epoch.wrapping_add(1);
        for layer in &mut self.layers {
            layer.attention.reset();
        }
    }

    /// The current position of this cache, to resume with `resume_prefix`.
    pub fn prefix_snapshot(&self) -> MiniCpm5Prefix {
        MiniCpm5Prefix {
            epoch: self.epoch,
            offset: self.offset,
        }
    }

    /// Goes back to `prefix` when this cache still holds its rows (same epoch, no reset since,
    /// at least as many rows); `false` leaves the cache unchanged.
    pub fn resume_prefix(&mut self, prefix: &MiniCpm5Prefix) -> Result<bool> {
        if prefix.epoch != self.epoch || prefix.offset <= 0 || prefix.offset > self.offset {
            return Ok(false);
        }
        let result = self
            .layers
            .iter_mut()
            .try_for_each(|layer| layer.attention.rewind(prefix.offset));
        if let Err(error) = result {
            self.reset();
            return Err(error.context("MiniCPM5 prefix resume failed; its cache was reset"));
        }
        self.offset = prefix.offset;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RELEASE_CONFIG: &str = r#"{
        "architectures": ["MiniCPM5MoEForCausalLM"], "bos_token_id": 0, "eos_token_id": [1, 130073],
        "hidden_act": "silu", "hidden_size": 2048, "intermediate_size": 8192,
        "max_position_embeddings": 524288, "model_type": "minicpm5_moe", "num_attention_heads": 32,
        "num_hidden_layers": 28, "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_scaling": null,
        "rope_theta": 5000000, "tie_word_embeddings": false, "vocab_size": 130560, "head_dim": 128,
        "moe_intermediate_size": 512, "n_routed_experts": 160, "n_shared_experts": 1,
        "num_experts_per_tok": 16, "first_k_dense_replace": 1, "routed_scaling_factor": 3.66,
        "use_gated_attention": true
    }"#;

    fn with(edit: impl FnOnce(&mut serde_json::Value)) -> Result<Config> {
        let mut value: serde_json::Value = serde_json::from_str(RELEASE_CONFIG)?;
        edit(&mut value);
        Ok(serde_json::from_value(value)?)
    }

    #[test]
    fn release_config_is_accepted_with_reference_defaults() -> Result<()> {
        let config = with(|_| {})?;
        config.validate()?;
        assert_eq!(config.head_dim(), 128);
        assert_eq!((config.n_group, config.topk_group), (1, 1));
        assert!(config.norm_topk_prob && !config.use_qk_norm && !config.attention_bias);
        assert_eq!(config.rope_theta, 5_000_000.);
        Ok(())
    }

    #[test]
    fn unimplemented_variants_are_refused() -> Result<()> {
        let edits: [(&str, serde_json::Value); 11] = [
            ("model_type", "minicpm5".into()),
            ("use_gated_attention", false.into()),
            ("norm_topk_prob", false.into()),
            ("attention_bias", true.into()),
            ("use_qk_norm", true.into()),
            ("n_group", 2.into()),
            ("topk_group", 2.into()),
            (
                "rope_scaling",
                serde_json::json!({"type": "yarn", "factor": 4.0}),
            ),
            ("partial_rotary_factor", 0.5.into()),
            ("tie_word_embeddings", true.into()),
            ("hidden_act", "gelu".into()),
        ];
        for (key, value) in edits {
            let config = with(|config| config[key] = value.clone())?;
            assert!(config.validate().is_err(), "{key} = {value} was accepted");
        }
        for (key, value) in [
            ("num_key_value_heads", serde_json::Value::from(3)),
            ("num_experts_per_tok", 161.into()),
            ("num_experts_per_tok", 0.into()),
            ("first_k_dense_replace", 29.into()),
            ("n_routed_experts", 2048.into()),
            ("head_dim", 127.into()),
            ("routed_scaling_factor", 0.0.into()),
        ] {
            let config = with(|config| config[key] = value.clone())?;
            assert!(config.validate().is_err(), "{key} = {value} was accepted");
        }
        Ok(())
    }

    #[test]
    fn absent_optional_keys_take_the_reference_defaults() -> Result<()> {
        let config = with(|config| {
            let object = config.as_object_mut().unwrap();
            for key in [
                "head_dim",
                "n_shared_experts",
                "first_k_dense_replace",
                "rope_theta",
                "use_gated_attention",
                "tie_word_embeddings",
            ] {
                object.remove(key);
            }
        })?;
        config.validate()?;
        assert_eq!(config.head_dim(), 2048 / 32);
        assert_eq!(config.n_shared_experts, 1);
        assert_eq!(config.first_k_dense_replace, 1);
        assert_eq!(config.rope_theta, 5_000_000.);
        Ok(())
    }

    const LOCAL: &str = "models/MiniCPM5-15B-A2.5B-EXL3-4.55bpw";

    fn local_model() -> Result<MiniCpm5> {
        let path = std::env::var("MLXL3_MINICPM5_MODEL").unwrap_or_else(|_| LOCAL.into());
        MiniCpm5::load(Path::new(&path))
    }

    fn max_diff(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len());
        left.iter()
            .zip(right)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    #[ignore = "requires the local MiniCPM5 EXL3 checkpoint and Apple GPU"]
    fn serial_prefill_matches_token_by_token_exactly() -> Result<()> {
        let mut model = local_model()?;
        for length in [1u32, 2, 17, 255, 256, 257] {
            let tokens: Vec<_> = (0..length).map(|i| 1000 + i * 37).collect();
            model.reset();
            let mut expected = None;
            for &token in &tokens {
                expected = Some(model.forward(token)?);
            }
            let expected = expected.unwrap().to_f16_bits()?;
            let expected_state = model
                .state_arrays()
                .iter()
                .map(|(_, value)| value.to_bytes())
                .collect::<Result<Vec<_>>>()?;
            model.reset();
            assert_eq!(model.prefill_serial(&tokens)?.to_f16_bits()?, expected);
            let state = model
                .state_arrays()
                .iter()
                .map(|(_, value)| value.to_bytes())
                .collect::<Result<Vec<_>>>()?;
            assert_eq!(state, expected_state);
            assert_eq!(model.position(), length as i32);
        }
        assert!(model.prefill_serial(&[u32::MAX]).is_err());
        assert_eq!(model.position(), 0);
        assert!(model.forward_tokens(&[]).is_err());
        Ok(())
    }

    fn state_bytes(model: &MiniCpm5) -> Result<Vec<Vec<u8>>> {
        model
            .state_arrays()
            .iter()
            .map(|(_, value)| value.to_bytes())
            .collect()
    }

    /// Prefill in 256-token chunks from `start`, as the engine's prefill does; last logits.
    fn prefill_chunks(model: &mut MiniCpm5, tokens: &[u32], start: usize) -> Result<Array> {
        let mut logits = None;
        let mut position = start;
        while position < tokens.len() {
            let end = (position / 256 + 1) * 256;
            let end = end.min(tokens.len());
            logits = Some(model.forward_tokens(&tokens[position..end])?);
            position = end;
        }
        logits.context("no prefill")
    }

    /// SPEED-2026-12-03-MCPM5-PC: a prompt resumed from a saved boundary of the live cache, after
    /// the previous turn went on past it (rest of its prompt, decoded tokens), gives the same
    /// logits and K/V bits as the cold prefill of the whole new prompt.
    #[test]
    #[ignore = "requires the local MiniCPM5 EXL3 checkpoint and Apple GPU"]
    fn resumed_prefix_matches_cold_prefill_bits() -> Result<()> {
        let mut model = local_model()?;
        let next: Vec<u32> = (0..700u32).map(|i| 1000 + i * 37 % 50000).collect();
        let previous = &next[..600];
        model.reset();
        let cold = prefill_chunks(&mut model, &next, 0)?.to_f16_bits()?;
        let cold_state = state_bytes(&model)?;

        // first turn: the boundary is the last multiple of 256 of its prompt
        model.reset();
        prefill_chunks(&mut model, &previous[..512], 0)?;
        let prefix = model.prefix_snapshot();
        assert_eq!(prefix.offset(), 512);
        prefill_chunks(&mut model, previous, 512)?;
        for token in [7u32, 8, 9, 10, 11] {
            model.forward(token)?;
        }
        assert!(model.resume_prefix(&prefix)?);
        assert_eq!(model.position(), 512);
        let resumed = prefill_chunks(&mut model, &next, 512)?.to_f16_bits()?;
        assert_eq!(resumed, cold, "resumed logits differ from the cold prefill");
        assert_eq!(state_bytes(&model)?, cold_state, "resumed K/V differ");

        // stale rows (mutation: no rewind of the K/V views) are caught by the same oracle
        model.reset();
        prefill_chunks(&mut model, previous, 0)?;
        let stale = model.prefix_snapshot();
        let stale_prefix = MiniCpm5Prefix {
            epoch: stale.epoch,
            offset: 512,
        };
        model.offset = stale_prefix.offset;
        let wrong = prefill_chunks(&mut model, &next, 512)?.to_f16_bits()?;
        assert_ne!(wrong, cold, "the oracle misses stale rows");

        // a prefix of an older epoch, or beyond the cache, is refused and changes nothing
        model.reset();
        prefill_chunks(&mut model, &next[..300], 0)?;
        let position = model.position();
        assert!(!model.resume_prefix(&prefix)?);
        let beyond = MiniCpm5Prefix {
            epoch: model.epoch,
            offset: position + 1,
        };
        assert!(!model.resume_prefix(&beyond)?);
        assert_eq!(model.position(), position);
        let empty = MiniCpm5Prefix {
            epoch: model.epoch,
            offset: 0,
        };
        assert!(!model.resume_prefix(&empty)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires the local MiniCPM5 EXL3 checkpoint and Apple GPU"]
    fn batched_prefill_matches_serial_within_tolerance() -> Result<()> {
        let mut model = local_model()?;
        let tokens: Vec<u32> = (0..300).map(|i| 500 + (i * 7919) % 120_000).collect();
        // three chunks crossing the 256-row buffer growth
        model.forward_tokens(&tokens[..100])?;
        model.forward_tokens(&tokens[100..260])?;
        let batch = model.forward_tokens(&tokens[260..])?.to_f32()?;
        let batch_states = model
            .state_arrays()
            .into_iter()
            .map(|(name, value)| Ok((name, value.to_f32()?)))
            .collect::<Result<Vec<_>>>()?;
        model.reset();
        let serial = model.prefill_serial(&tokens)?.to_f32()?;
        assert!(batch.iter().all(|x| x.is_finite()) && batch.len() == 130_560);
        // F16 projections differ between the batched and one-row kernels and a router can flip an
        // expert on near ties, so elements drift (up to ~8 % of an array's max in layer 21 of 27);
        // the contract is the distribution: same argmax, tiny KL, small mean K/V error. Measured
        // 2026-12-03: KL 4.5e-5 and worst mean relative K/V 0.019 (layer 25 values); mutations: a
        // RoPE offset shifted by one in batched calls gives K/V 0.079 (logits unchanged: relative
        // positions are kept), a non-causal batched mask KL 4.5 and K/V 0.89.
        let log_softmax = |x: &[f32]| {
            let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) as f64;
            let sum = x.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
            x.iter().map(|&v| v as f64 - max - sum).collect::<Vec<_>>()
        };
        let (p, q) = (log_softmax(&serial), log_softmax(&batch));
        let kl = p
            .iter()
            .zip(&q)
            .map(|(a, b)| a.exp() * (a - b))
            .sum::<f64>();
        let mut worst = (0.0f64, String::new());
        for ((name, left), (other, right)) in batch_states.iter().zip(model.state_arrays()) {
            assert_eq!(name, &other);
            let right = right.to_f32()?;
            assert_eq!(left.len(), right.len());
            assert!(left.iter().chain(&right).all(|x| x.is_finite()));
            let error = left
                .iter()
                .zip(&right)
                .map(|(a, b)| (a - b).abs() as f64)
                .sum::<f64>();
            let scale = right.iter().map(|x| x.abs() as f64).sum::<f64>().max(1e-6);
            if error / scale > worst.0 {
                worst = (error / scale, name.clone());
            }
        }
        let argmax = |x: &[f32]| {
            x.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        eprintln!(
            "MiniCPM5 batch/serial: max logits {}, KL {kl:.6}, worst mean relative K/V {:.5} ({})",
            max_diff(&batch, &serial),
            worst.0,
            worst.1
        );
        assert_eq!(argmax(&batch), argmax(&serial));
        assert!(kl < 0.01, "batched prefill logits diverged");
        assert!(worst.0 < 0.04, "batched prefill cache diverged");
        Ok(())
    }

    /// ENGINE-2026-12-03-MCPM5 oracle dump: decode logits of every position of the reference rows
    /// (`MLXL3_MINICPM5_ROWS`, rows.json from the Modal `macref` step) as raw F16, in row order, to
    /// `MLXL3_MINICPM5_DUMP`; the KL against Transformers FP32 and ExLlamaV3 is computed outside, in
    /// Python. Also checks that a batched prefill of a prefix ends on the decode logits.
    #[test]
    #[ignore = "requires the local MiniCPM5 EXL3 checkpoint, reference rows and Apple GPU"]
    fn dump_decode_logits_for_reference_rows() -> Result<()> {
        #[derive(Deserialize)]
        struct Row {
            name: String,
            ids: Vec<u32>,
        }
        let rows: Vec<Row> =
            serde_json::from_reader(File::open(std::env::var("MLXL3_MINICPM5_ROWS")?)?)?;
        let out_path = std::env::var("MLXL3_MINICPM5_DUMP")?;
        let mut model = local_model()?;
        let mut out = std::io::BufWriter::new(File::create(&out_path)?);
        // batched path: every position of each row in one prefill call (one 256-token chat chunk)
        let mut batched = std::io::BufWriter::new(File::create(format!("{out_path}.batch"))?);
        for row in &rows {
            model.reset();
            let logits = model.forward_all_positions(&row.ids)?;
            assert_eq!(
                logits.shape().iter().product::<i32>(),
                130_560 * row.ids.len() as i32
            );
            for value in logits.to_f16_bits()? {
                assert!(value & 0x7c00 != 0x7c00, "{}: non-finite logits", row.name);
                std::io::Write::write_all(&mut batched, &value.to_le_bytes())?;
            }
        }
        std::io::Write::flush(&mut batched)?;
        for row in &rows {
            assert!(!row.ids.is_empty());
            model.reset();
            let mut decoded = Vec::with_capacity(row.ids.len());
            let started = std::time::Instant::now();
            for &token in &row.ids {
                let logits = model.forward(token)?;
                assert_eq!(logits.shape().iter().product::<i32>(), 130_560);
                let bits = logits.to_f16_bits()?;
                assert!(
                    bits.iter().all(|&b| b & 0x7c00 != 0x7c00),
                    "{}: non-finite logits",
                    row.name
                );
                for value in &bits {
                    std::io::Write::write_all(&mut out, &value.to_le_bytes())?;
                }
                decoded.push(logits.to_f32()?);
            }
            eprintln!(
                "{}: {} positions decoded in {:.1} s",
                row.name,
                row.ids.len(),
                started.elapsed().as_secs_f64()
            );
            for prefix in [32usize, 100, row.ids.len()] {
                if prefix > row.ids.len() {
                    continue;
                }
                model.reset();
                let batch = model.forward_tokens(&row.ids[..prefix])?.to_f32()?;
                let serial = &decoded[prefix - 1];
                let argmax = |x: &[f32]| {
                    x.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0
                };
                eprintln!(
                    "{} prefix {prefix}: batch/decode max logits {} argmax {}",
                    row.name,
                    max_diff(&batch, serial),
                    argmax(&batch) == argmax(serial)
                );
            }
        }
        std::io::Write::flush(&mut out)?;
        Ok(())
    }

    /// Decode time per component of one MoE layer (diagnostic; each part evaluated alone, so the
    /// sum exceeds a pipelined step).
    /// Decode step time after a synthetic prefill of each context in `MLXL3_MINICPM5_CONTEXTS`
    /// (default `0,2048,8192,16384`), split into host graph construction and the rest.
    #[test]
    #[ignore = "requires the local MiniCPM5 EXL3 checkpoint and Apple GPU"]
    fn profile_decode_by_context() -> Result<()> {
        let contexts = std::env::var("MLXL3_MINICPM5_CONTEXTS")
            .unwrap_or_else(|_| "0,2048,8192,16384".into())
            .split(',')
            .map(|value| value.trim().parse::<usize>())
            .collect::<Result<Vec<_>, _>>()?;
        let mut model = local_model()?;
        for context in contexts {
            model.reset();
            let prompt = (0..context)
                .map(|index| 1000 + (index * 7919 % 60000) as u32)
                .collect::<Vec<_>>();
            for chunk in prompt.chunks(256) {
                model.forward_tokens(chunk)?;
            }
            for token in [1000u32, 1001, 1002, 1003] {
                model.forward(token)?;
            }
            let (mut build, mut total) = (0f64, 0f64);
            let steps = 32;
            for step in 0..steps {
                let started = std::time::Instant::now();
                let hidden = model.run_hidden(&[3000 + step as u32])?;
                let logits = model.head.forward(&hidden)?;
                build += started.elapsed().as_secs_f64();
                logits.eval()?;
                total += started.elapsed().as_secs_f64();
            }
            eprintln!(
                "context {context}: step {:.3} ms ({:.1} tok/s), host graph build {:.3} ms",
                total * 1000. / steps as f64,
                steps as f64 / total,
                build * 1000. / steps as f64
            );
        }
        Ok(())
    }

    /// Writes `MLXL3_MINICPM5_ROW_COUNT` (default 64) decode rows of log probabilities as raw
    /// little-endian f32 to `MLXL3_MINICPM5_ROWS_OUT`, drawing each next token at T = 1, top-p 0.95
    /// (the Desktop thinking preset), for sampler timing on real rows.
    #[test]
    #[ignore = "requires the local MiniCPM5 EXL3 checkpoint and Apple GPU"]
    fn dump_sampled_log_prob_rows() -> Result<()> {
        let out = std::env::var("MLXL3_MINICPM5_ROWS_OUT").context("MLXL3_MINICPM5_ROWS_OUT")?;
        let count = std::env::var("MLXL3_MINICPM5_ROW_COUNT")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(64);
        let mut model = local_model()?;
        let sampler = crate::sampling::Sampler::new(1.0, 0, 0.95, 1.0, 0.0)?;
        let history = crate::sampling::History::default();
        let mut random = crate::sampling::seeded_state(5);
        // MLXL3_MINICPM5_PROMPT_IDS: the token ids of a rendered chat prompt (comma separated)
        let prompt = std::env::var("MLXL3_MINICPM5_PROMPT_IDS")
            .context("MLXL3_MINICPM5_PROMPT_IDS")?
            .split(',')
            .map(|id| id.trim().parse::<u32>())
            .collect::<Result<Vec<_>, _>>()?;
        let mut logits = model.forward_tokens(&prompt)?;
        let mut bytes = Vec::new();
        for _ in 0..count {
            let row = logits.log_probs()?.to_f32()?;
            bytes.extend(row.iter().flat_map(|v| v.to_le_bytes()));
            let token = sampler
                .distribution(row, &history, &[])?
                .sample(&mut random);
            logits = model.forward(token)?;
        }
        std::fs::write(out, bytes)?;
        Ok(())
    }

    /// GPU time of each decode component chained over every layer with one evaluation at the
    /// end, so per-call synchronisation does not inflate it.
    #[test]
    #[ignore = "requires the local MiniCPM5 EXL3 checkpoint and Apple GPU"]
    fn profile_decode_chains() -> Result<()> {
        let mut model = local_model()?;
        for token in [1000u32, 1001, 1002] {
            model.forward(token)?.eval()?;
        }
        let x16 = model
            .embeddings
            .take(&Array::from_i32(&[1000], &[1, 1])?, 0)?
            .astype(Dtype::Float16)?
            .reshape(&[1, 2048])?;
        x16.eval()?;
        let x32 = x16.astype(Dtype::Float32)?.reshape(&[1, 1, 2048])?;
        x32.eval()?;
        let layers = &model.layers;
        let time = |name: &str, f: &dyn Fn() -> Result<Array>| -> Result<()> {
            f()?.eval()?;
            let started = std::time::Instant::now();
            for _ in 0..10 {
                f()?.eval()?;
            }
            eprintln!(
                "{name}: {:.3} ms per token",
                started.elapsed().as_secs_f64() * 100.
            );
            Ok(())
        };
        let sparse = || {
            layers.iter().filter_map(|layer| match &layer.feed_forward {
                FeedForward::Sparse(moe) => Some(moe),
                FeedForward::Dense(_) => None,
            })
        };
        // Chain through a scalar dependency so every call waits for the previous one.
        let chain = |value: &Array, input: &Array| -> Result<Array> {
            input.add(
                &value
                    .slice(1, 0, 1)?
                    .mul(&Array::from_f32(&[0.0], &[1, 1])?.astype(input.dtype())?)?
                    .astype(input.dtype())?,
            )
        };
        time("MoE whole x27", &|| {
            let mut x = x16.try_clone()?;
            for moe in sparse() {
                x = chain(&moe.forward(&x)?.astype(Dtype::Float16)?, &x16)?;
            }
            Ok(x)
        })?;
        time("router matmul+topk x27", &|| {
            let mut x = x16.try_clone()?;
            for moe in sparse() {
                let logits = x.astype(Dtype::Float32)?.matmul(&moe.gate_weight)?;
                let (_, scores) = router::grouped_topk_biased(&logits, &moe.bias, 16, 1, 1, 3.66)?;
                x = chain(&scores.astype(Dtype::Float16)?, &x16)?;
            }
            Ok(x)
        })?;
        time("routed experts x27", &|| {
            let mut x = x16.try_clone()?;
            for moe in sparse() {
                let logits = x16.astype(Dtype::Float32)?.matmul(&moe.gate_weight)?;
                let (selected, scores) =
                    router::grouped_topk_biased(&logits, &moe.bias, 16, 1, 1, 3.66)?;
                x = chain(&moe.experts.forward(&x, &selected, &scores)?, &x16)?;
            }
            Ok(x)
        })?;
        time("shared expert x27", &|| {
            let mut x = x16.try_clone()?;
            for moe in sparse() {
                x = chain(&moe.shared.as_ref().unwrap().forward(&x)?, &x16)?;
            }
            Ok(x)
        })?;
        time("attention projections (qkv+o) x28", &|| {
            let mut x = x16.reshape(&[1, 1, 2048])?;
            for layer in layers {
                let qkv = layer.attention.qkv.forward(&x)?;
                let o = layer.attention.output.forward(&qkv[0].slice(2, 0, 4096)?)?;
                x = chain(&o.reshape(&[1, 2048])?, &x16)?.reshape(&[1, 1, 2048])?;
            }
            Ok(x)
        })?;
        time("norms+residual glue x28", &|| {
            let mut x = x32.try_clone()?;
            for layer in layers {
                let a = x
                    .rms_norm(&layer.input_norm, layer.eps)?
                    .astype(Dtype::Float16)?;
                let h = x.add(&a.astype(Dtype::Float32)?)?;
                let b = h
                    .rms_norm(&layer.post_attention_norm, layer.eps)?
                    .astype(Dtype::Float16)?;
                x = h.add(&b.astype(Dtype::Float32)?)?;
            }
            Ok(x)
        })?;
        let head_input = x16.reshape(&[1, 1, 2048])?;
        time("head", &|| model.head.forward(&head_input))?;
        let started = std::time::Instant::now();
        for token in 0..32u32 {
            model.forward(2000 + token)?.eval()?;
        }
        eprintln!(
            "full decode step: {:.3} ms",
            started.elapsed().as_secs_f64() * 1000. / 32.
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the local MiniCPM5 EXL3 checkpoint and Apple GPU"]
    fn profile_decode_components() -> Result<()> {
        let mut model = local_model()?;
        for token in [1000u32, 1001, 1002] {
            model.forward(token)?.eval()?;
        }
        let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
            f()?;
            let started = std::time::Instant::now();
            for _ in 0..20 {
                f()?;
            }
            Ok(started.elapsed().as_secs_f64() * 1000. / 20.)
        };
        let started = std::time::Instant::now();
        for token in 0..32u32 {
            model.forward(2000 + token)?.eval()?;
        }
        eprintln!(
            "full decode step: {:.3} ms",
            started.elapsed().as_secs_f64() * 1000. / 32.
        );
        let x16 = model
            .embeddings
            .take(&Array::from_i32(&[1000], &[1, 1])?, 0)?
            .astype(Dtype::Float16)?
            .reshape(&[1, 2048])?;
        x16.eval()?;
        let FeedForward::Sparse(moe) = &model.layers[5].feed_forward else {
            unreachable!()
        };
        let logits = x16.astype(Dtype::Float32)?.matmul(&moe.gate_weight)?;
        logits.eval()?;
        let route = time(&mut || {
            let (s, w) = router::grouped_topk_biased(&logits, &moe.bias, 16, 1, 1, 3.66)?;
            s.eval()?;
            w.eval()
        })?;
        let gate = time(&mut || x16.astype(Dtype::Float32)?.matmul(&moe.gate_weight)?.eval())?;
        let (selected, scores) = router::grouped_topk_biased(&logits, &moe.bias, 16, 1, 1, 3.66)?;
        let experts = time(&mut || moe.experts.forward(&x16, &selected, &scores)?.eval())?;
        let shared = time(&mut || moe.shared.as_ref().unwrap().forward(&x16)?.eval())?;
        let whole = time(&mut || moe.forward(&x16)?.eval())?;
        let head_input = x16.reshape(&[1, 1, 2048])?;
        let head = time(&mut || model.head.forward(&head_input)?.eval())?;
        eprintln!(
            "MoE layer: gate matmul {gate:.3} ms, router {route:.3} ms, experts {experts:.3} ms, shared {shared:.3} ms, whole {whole:.3} ms; head {head:.3} ms"
        );
        Ok(())
    }
}
