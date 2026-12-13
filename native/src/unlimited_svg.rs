//! Native baidu/Unlimited-SVG (image -> SVG) with EXL3 projections.
//!
//! Language model: DeepSeek-V2 without MLA (DeepSeek-OCR): 12 layers, multi-head attention with NeoX RoPE, layer 0
//! dense SiLU MLP, layers 1.. sparse MoE (softmax over all experts in FP32, greedy top-k, weights NOT renormalized,
//! routed scaling 1) plus shared experts. Checkpoint: `0xzknw/Unlimited-SVG-EXL3-8bpw` (ExLlamaV3 1.6.8 layout,
//! `config.json` keeps the original nested `language_config`).
//!
//! The image enters as 1057 rows of hidden-size features (see `unlimited_svg_vision`) that replace the `<image>`
//! placeholder embeddings of the prompt `BOS <image>x1057 " SVG:"`.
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
use serde_json::Value;
use std::{fs::File, path::Path};

pub const MODEL_TYPE: &str = "deepseek_vl_v2";
pub const IMAGE_TOKEN: u32 = 128_815;
pub const BOS: u32 = 0;
pub const EOS: u32 = 1;
/// `<image>` rows of one 2048 x 2048 global view without tiles: 32 x (32 + newline) + view separator.
pub const IMAGE_ROWS: i32 = 1057;
/// " SVG:" after the image (tokenizer of baidu/Unlimited-SVG).
pub const PROMPT_SUFFIX: [u32; 2] = [125_430, 28];

#[derive(Deserialize)]
struct LanguageConfig {
    vocab_size: i32,
    hidden_size: i32,
    intermediate_size: i32,
    moe_intermediate_size: i32,
    num_hidden_layers: usize,
    num_attention_heads: i32,
    #[serde(default)]
    num_key_value_heads: Option<i32>,
    n_routed_experts: i32,
    num_experts_per_tok: usize,
    n_shared_experts: i32,
    first_k_dense_replace: usize,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_positions")]
    max_position_embeddings: i32,
    #[serde(default)]
    use_mla: bool,
    #[serde(default = "default_topk_method")]
    topk_method: String,
    #[serde(default = "default_scoring")]
    scoring_func: String,
    #[serde(default)]
    norm_topk_prob: bool,
    #[serde(default = "default_scaling")]
    routed_scaling_factor: f32,
    #[serde(default)]
    rope_scaling: Option<Value>,
    #[serde(default = "default_theta")]
    rope_theta: f32,
    #[serde(default)]
    q_lora_rank: Option<i32>,
    #[serde(default)]
    tie_word_embeddings: bool,
}

fn default_eps() -> f32 {
    1e-6
}
fn default_positions() -> i32 {
    8192
}
fn default_topk_method() -> String {
    "greedy".into()
}
fn default_scoring() -> String {
    "softmax".into()
}
fn default_scaling() -> f32 {
    1.0
}
fn default_theta() -> f32 {
    10_000.0
}

impl LanguageConfig {
    fn read(path: &Path) -> Result<Self> {
        let config: Value = serde_json::from_reader(File::open(path.join("config.json"))?)?;
        ensure!(
            config["model_type"] == MODEL_TYPE,
            "not an Unlimited-SVG / DeepSeek-OCR checkpoint"
        );
        let language = config
            .get("language_config")
            .context("missing language_config")?
            .clone();
        let config: Self = serde_json::from_value(language).context("invalid language_config")?;
        config.validate()?;
        Ok(config)
    }

    /// Variants this implementation does not cover are refused, not approximated.
    fn validate(&self) -> Result<()> {
        ensure!(
            !self.use_mla
                && self.topk_method == "greedy"
                && self.scoring_func == "softmax"
                && !self.norm_topk_prob
                && self.routed_scaling_factor == 1.0
                && self.rope_scaling.as_ref().is_none_or(Value::is_null)
                && self.q_lora_rank.is_none()
                && !self.tie_word_embeddings,
            "unsupported Unlimited-SVG language configuration"
        );
        let kv_heads = self.num_key_value_heads.unwrap_or(self.num_attention_heads);
        ensure!(
            self.vocab_size > IMAGE_TOKEN as i32
                && self.hidden_size > 0
                && self.num_attention_heads > 0
                && kv_heads == self.num_attention_heads
                && self.hidden_size % self.num_attention_heads == 0
                && (self.hidden_size / self.num_attention_heads) % 2 == 0
                && self.num_hidden_layers > 0
                && self.first_k_dense_replace <= self.num_hidden_layers
                && self.n_routed_experts > 0
                && self.n_routed_experts <= 1024
                && self.num_experts_per_tok > 0
                && self.num_experts_per_tok <= self.n_routed_experts as usize
                && self.n_shared_experts > 0
                && self.intermediate_size > 0
                && self.moe_intermediate_size > 0
                && self.rms_norm_eps > 0.0
                && self.rope_theta > 0.0
                && self.max_position_embeddings > IMAGE_ROWS + 3,
            "invalid Unlimited-SVG language dimensions"
        );
        Ok(())
    }
}

struct Mlp {
    inputs: ProjectionBundle,
    down: Projection,
    /// Logical width; grouped EXL3 projections return the 128-aligned stored width (6848 -> 6912 for layer 0)
    intermediate: i32,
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
            intermediate,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let inputs = self.inputs.forward(x)?;
        let logical = |value: &Array| -> Result<Array> {
            let axis = value.shape().len() as i32 - 1;
            if value.shape()[axis as usize] == self.intermediate {
                value.try_clone()
            } else {
                value.slice(axis, 0, self.intermediate)
            }
        };
        self.down
            .forward(&logical(&inputs[0])?.swiglu(&logical(&inputs[1])?)?)
    }
}

/// DeepSeek-V2 `MoEGate` (softmax, greedy) + routed experts + shared experts.
struct SparseMoe {
    /// (hidden, experts) FP32
    gate_weight: Array,
    experts: ExpertBank,
    shared: Mlp,
    hidden: i32,
    top_k: usize,
}

impl SparseMoe {
    fn load(checkpoint: &Checkpoint, prefix: &str, config: &LanguageConfig) -> Result<Self> {
        let gate_weight = half_weight(
            checkpoint,
            &format!("{prefix}.gate.weight"),
            Some(&[config.n_routed_experts, config.hidden_size]),
        )?
        .astype(Dtype::Float32)?
        .transpose(&[1, 0])?;
        gate_weight.eval()?;
        Ok(Self {
            gate_weight,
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
            shared: Mlp::load(
                checkpoint,
                &format!("{prefix}.shared_experts"),
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
            )?,
            hidden: config.hidden_size,
            top_k: config.num_experts_per_tok,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        ensure!(
            x.shape().len() == 2 && x.shape()[0] > 0 && x.shape()[1] == self.hidden,
            "invalid Unlimited-SVG MoE input"
        );
        // MoEGate: logits in FP32, softmax over every expert, top-k of the probabilities, no renormalization
        let probabilities = x
            .astype(Dtype::Float32)?
            .matmul(&self.gate_weight)?
            .softmax_precise()?;
        let (selected, scores) = router::topk(&probabilities, self.top_k, false)?;
        self.experts
            .forward(x, &selected, &scores)?
            .astype(Dtype::Float16)?
            .add(&self.shared.forward(x)?)
    }
}

enum FeedForward {
    Dense(Box<Mlp>),
    Sparse(Box<SparseMoe>),
}

impl FeedForward {
    fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::Sparse(moe) => moe.forward(x),
        }
    }
}

/// Positions added to a layer's key/value buffers at a time.
const KV_STEP: i32 = 256;

/// Keys and values of one attention layer: (1, heads, capacity, head_dim) buffers filled up to `length`.
///
/// Growing them by concatenation allocated a new full-length pair per layer and token: a copy that grows with the
/// sequence, in buffers of a new size every token that the allocator cache kept but could never reuse (the engine
/// reached 17 GB on a 24 GB Mac after ~500 SVG tokens). The buffers now grow by `KV_STEP` positions and each token
/// is written in place; attention reads the same values through a view.
#[derive(Default)]
struct KvBuffer {
    storage: Option<(Array, Array)>,
    length: i32,
}

impl KvBuffer {
    #[cfg(test)]
    fn capacity(&self) -> i32 {
        self.storage.as_ref().map_or(0, |(keys, _)| keys.shape()[2])
    }

    /// Appends (1, heads, time, head_dim) keys and values; returns views of every stored position. On error the
    /// buffer is emptied (the model resets its whole cache then).
    fn append(&mut self, keys: &Array, values: &Array) -> Result<(Array, Array)> {
        let result = self.try_append(keys, values);
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn try_append(&mut self, keys: &Array, values: &Array) -> Result<(Array, Array)> {
        let shape = keys.shape();
        ensure!(
            shape.len() == 4
                && shape[2] > 0
                && values.shape() == shape
                && values.dtype() == keys.dtype(),
            "invalid Unlimited-SVG key/value block"
        );
        let end = self
            .length
            .checked_add(shape[2])
            .context("Unlimited-SVG key/value length overflow")?;
        let (stored_keys, stored_values) = match self.storage.take() {
            Some(pair) if end <= pair.0.shape()[2] => pair,
            previous => {
                let capacity = end
                    .checked_add(KV_STEP - 1)
                    .context("Unlimited-SVG key/value capacity overflow")?
                    / KV_STEP
                    * KV_STEP;
                let grown = [shape[0], shape[1], capacity, shape[3]];
                let mut fresh_keys = Array::zeros_dtype(&grown, keys.dtype())?;
                let mut fresh_values = Array::zeros_dtype(&grown, keys.dtype())?;
                if let Some((old_keys, old_values)) = previous
                    && self.length > 0
                {
                    let origin = [0, 0, 0, 0];
                    fresh_keys =
                        fresh_keys.slice_update(&old_keys.slice(2, 0, self.length)?, &origin)?;
                    fresh_values = fresh_values
                        .slice_update(&old_values.slice(2, 0, self.length)?, &origin)?;
                }
                (fresh_keys, fresh_values)
            }
        };
        // The previous handles are dropped here, so MLX can write the new rows into the same buffers.
        let at = [0, 0, self.length, 0];
        let stored_keys = stored_keys.slice_update(keys, &at)?;
        let stored_values = stored_values.slice_update(values, &at)?;
        let views = (
            stored_keys.slice(2, 0, end)?,
            stored_values.slice(2, 0, end)?,
        );
        self.storage = Some((stored_keys, stored_values));
        self.length = end;
        Ok(views)
    }

    fn reset(&mut self) {
        self.storage = None;
        self.length = 0;
    }
}

/// `LlamaAttention` of modeling_deepseekv2.py (use_mla = False): MHA, no bias, NeoX RoPE on the whole head.
struct Attention {
    qkv: ProjectionBundle,
    output: Projection,
    cache: KvBuffer,
    heads: i32,
    head_dim: i32,
    theta: f32,
}

impl Attention {
    fn load(checkpoint: &Checkpoint, prefix: &str, config: &LanguageConfig) -> Result<Self> {
        let width = config.hidden_size;
        Ok(Self {
            qkv: ProjectionBundle::load(
                checkpoint,
                width,
                vec![
                    (format!("{prefix}.q_proj"), width),
                    (format!("{prefix}.k_proj"), width),
                    (format!("{prefix}.v_proj"), width),
                ],
            )?,
            output: Projection::load(checkpoint, &format!("{prefix}.o_proj"), width, width, false)?,
            cache: KvBuffer::default(),
            heads: config.num_attention_heads,
            head_dim: width / config.num_attention_heads,
            theta: config.rope_theta,
        })
    }

    fn forward(&mut self, x: &Array, offset: i32) -> Result<Array> {
        let time = x.shape()[1];
        let projected = self.qkv.forward(x)?;
        let split = |value: &Array| {
            value
                .reshape(&[1, time, self.heads, self.head_dim])?
                .transpose(&[0, 2, 1, 3])
        };
        let q = split(&projected[0])?.rope(self.head_dim, self.theta, offset)?;
        let k = split(&projected[1])?.rope(self.head_dim, self.theta, offset)?;
        let v = split(&projected[2])?;
        let (keys, values) = self.cache.append(&k, &v)?;
        let scale = (self.head_dim as f32).powf(-0.5);
        let length = keys.shape()[2];
        let attended = if time == 1 {
            Array::sdpa(&q, &keys, &values, scale, false)?
        } else if length == time {
            Array::sdpa(&q, &keys, &values, scale, true)?
        } else {
            let prefix = length - time;
            let causal = (0..time)
                .flat_map(|query| {
                    (0..length).map(move |key| {
                        if key <= prefix + query {
                            0.0
                        } else {
                            f32::NEG_INFINITY
                        }
                    })
                })
                .collect::<Vec<_>>();
            let mask = Array::from_f32(&causal, &[1, 1, time, length])?.astype(q.dtype())?;
            Array::sdpa_mask(&q, &keys, &values, scale, &mask)?
        };
        self.output
            .forward(&attended.transpose(&[0, 2, 1, 3])?.reshape(&[
                1,
                time,
                self.heads * self.head_dim,
            ])?)
    }

    fn reset(&mut self) {
        self.cache.reset();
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
    fn load(checkpoint: &Checkpoint, index: usize, config: &LanguageConfig) -> Result<Self> {
        let prefix = format!("model.layers.{index}");
        let width = config.hidden_size;
        Ok(Self {
            input_norm: half_weight(
                checkpoint,
                &format!("{prefix}.input_layernorm.weight"),
                Some(&[width]),
            )?,
            post_attention_norm: half_weight(
                checkpoint,
                &format!("{prefix}.post_attention_layernorm.weight"),
                Some(&[width]),
            )?,
            attention: Attention::load(checkpoint, &format!("{prefix}.self_attn"), config)?,
            feed_forward: if index >= config.first_k_dense_replace {
                FeedForward::Sparse(Box::new(SparseMoe::load(
                    checkpoint,
                    &format!("{prefix}.mlp"),
                    config,
                )?))
            } else {
                FeedForward::Dense(Box::new(Mlp::load(
                    checkpoint,
                    &format!("{prefix}.mlp"),
                    width,
                    config.intermediate_size,
                )?))
            },
            hidden: width,
            eps: config.rms_norm_eps,
        })
    }

    fn forward(&mut self, x: &Array, offset: i32) -> Result<Array> {
        let time = x.shape()[1];
        let hidden = x.add(
            &self
                .attention
                .forward(&x.rms_norm(&self.input_norm, self.eps)?, offset)?,
        )?;
        let feed_forward = self.feed_forward.forward(
            &hidden
                .rms_norm(&self.post_attention_norm, self.eps)?
                .reshape(&[time, self.hidden])?,
        )?;
        hidden.add(&feed_forward.reshape(&[1, time, self.hidden])?)
    }
}

/// Position of the `<image>` run in a prompt: (first index, count). The run must be one contiguous block of
/// exactly `IMAGE_ROWS` tokens; anything else is refused.
pub fn image_span(tokens: &[u32]) -> Result<(usize, usize)> {
    let first = tokens
        .iter()
        .position(|&t| t == IMAGE_TOKEN)
        .context("prompt has no <image> token")?;
    let count = tokens[first..]
        .iter()
        .take_while(|&&t| t == IMAGE_TOKEN)
        .count();
    ensure!(
        count == IMAGE_ROWS as usize && !tokens[first + count..].contains(&IMAGE_TOKEN),
        "prompt must hold exactly one run of {IMAGE_ROWS} <image> tokens"
    );
    Ok((first, count))
}

/// The prompt of `infer(prompt="<image> SVG:", crop_mode=False)`: BOS, 1057 `<image>`, " SVG:".
pub fn svg_prompt() -> Vec<u32> {
    let mut tokens = Vec::with_capacity(1 + IMAGE_ROWS as usize + PROMPT_SUFFIX.len());
    tokens.push(BOS);
    tokens.extend(std::iter::repeat_n(IMAGE_TOKEN, IMAGE_ROWS as usize));
    tokens.extend(PROMPT_SUFFIX);
    tokens
}

pub struct UnlimitedSvg {
    embeddings: Array,
    norm: Array,
    head: Projection,
    layers: Vec<Layer>,
    vocab: i32,
    hidden: i32,
    context_limit: i32,
    eps: f32,
    offset: i32,
}

impl UnlimitedSvg {
    pub fn load(path: &Path) -> Result<Self> {
        let checkpoint = checkpoint::inspect(path)?;
        Self::from_checkpoint(&checkpoint)
    }

    pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Self> {
        let config = LanguageConfig::read(&checkpoint.path)?;
        let embeddings = half_weight(
            checkpoint,
            "model.embed_tokens.weight",
            Some(&[config.vocab_size, config.hidden_size]),
        )?;
        let norm = half_weight(checkpoint, "model.norm.weight", Some(&[config.hidden_size]))?;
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
                    .with_context(|| format!("layer {index}"))?,
            );
        }
        Ok(Self {
            embeddings,
            norm,
            head,
            layers,
            vocab: config.vocab_size,
            hidden: config.hidden_size,
            context_limit: config.max_position_embeddings,
            eps: config.rms_norm_eps,
            offset: 0,
        })
    }

    pub fn hidden_size(&self) -> i32 {
        self.hidden
    }

    pub fn vocab_size(&self) -> i32 {
        self.vocab
    }

    pub fn context_limit(&self) -> i32 {
        self.context_limit
    }

    pub fn offset(&self) -> i32 {
        self.offset
    }

    fn embed(&self, tokens: &[u32]) -> Result<Array> {
        ensure!(
            !tokens.is_empty() && tokens.iter().all(|&token| token < self.vocab as u32),
            "Unlimited-SVG token batch is empty or outside vocabulary"
        );
        let ids = tokens.iter().map(|&token| token as i32).collect::<Vec<_>>();
        let id = Array::from_i32(&ids, &[1, i32::try_from(tokens.len())?])?;
        self.embeddings.take(&id, 0)
    }

    /// Token embeddings with the `<image>` run replaced by `features` (IMAGE_ROWS x hidden, any float dtype).
    pub fn embed_with_image(&self, tokens: &[u32], features: &Array) -> Result<Array> {
        ensure!(
            features.shape() == [IMAGE_ROWS, self.hidden],
            "image features must be {IMAGE_ROWS} x {}",
            self.hidden
        );
        let (first, count) = image_span(tokens)?;
        let features = features
            .astype(Dtype::Float16)?
            .reshape(&[1, IMAGE_ROWS, self.hidden])?;
        let mut parts = Vec::with_capacity(3);
        if first > 0 {
            parts.push(self.embed(&tokens[..first])?);
        }
        parts.push(features);
        if first + count < tokens.len() {
            parts.push(self.embed(&tokens[first + count..])?);
        }
        let refs = parts.iter().collect::<Vec<_>>();
        Array::concatenate(&refs, 1)
    }

    /// Runs `hidden` (1, T, hidden) through the layers at the current offset. Returns the logits of every
    /// position (1, T, vocab) when `all_positions`, else of the last one (1, 1, vocab).
    pub fn forward_embeddings(&mut self, hidden: &Array, all_positions: bool) -> Result<Array> {
        let result = self.run_embeddings(hidden, all_positions);
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn run_embeddings(&mut self, hidden: &Array, all_positions: bool) -> Result<Array> {
        ensure!(
            hidden.shape().len() == 3
                && hidden.shape()[0] == 1
                && hidden.shape()[1] > 0
                && hidden.shape()[2] == self.hidden,
            "Unlimited-SVG hidden input must be (1, T, {})",
            self.hidden
        );
        let time = hidden.shape()[1];
        ensure!(
            self.offset
                .checked_add(time)
                .is_some_and(|end| end <= self.context_limit),
            "Unlimited-SVG context is full"
        );
        let mut hidden = hidden.astype(Dtype::Float16)?;
        for layer in &mut self.layers {
            hidden = layer.forward(&hidden, self.offset)?;
        }
        let hidden = if all_positions {
            hidden
        } else {
            hidden.slice(1, time - 1, time)?
        };
        let logits = self.head.forward(&hidden.rms_norm(&self.norm, self.eps)?)?;
        logits.eval()?;
        self.offset += time;
        Ok(logits)
    }

    /// Prefill of the SVG prompt for one image: returns the last-position logits (1, 1, vocab).
    pub fn prefill_image(&mut self, features: &Array) -> Result<Array> {
        self.reset();
        let hidden = self.embed_with_image(&svg_prompt(), features)?;
        self.forward_embeddings(&hidden, false)
    }

    /// One decode step.
    pub fn forward(&mut self, token: u32) -> Result<Array> {
        let hidden = match self.embed(&[token]) {
            Ok(hidden) => hidden,
            Err(error) => {
                self.reset();
                return Err(error);
            }
        };
        self.forward_embeddings(&hidden, false)
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        for layer in &mut self.layers {
            layer.attention.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_prompt_matches_the_official_infer_layout() {
        let prompt = svg_prompt();
        assert_eq!(prompt.len(), 1060);
        assert_eq!(prompt[0], BOS);
        assert_eq!(image_span(&prompt).unwrap(), (1, 1057));
        assert_eq!(&prompt[1058..], &PROMPT_SUFFIX);
    }

    #[test]
    fn image_span_refuses_split_short_or_missing_runs() {
        let mut prompt = svg_prompt();
        prompt[500] = 5;
        assert!(image_span(&prompt).is_err());
        let short = [BOS, IMAGE_TOKEN, 28];
        assert!(image_span(&short).is_err());
        assert!(image_span(&[BOS, 28]).is_err());
        let mut extra = svg_prompt();
        extra.push(IMAGE_TOKEN);
        assert!(image_span(&extra).is_err());
    }

    #[test]
    fn language_config_refuses_unimplemented_variants() {
        let base = serde_json::json!({
            "vocab_size": 129280, "hidden_size": 1280, "intermediate_size": 6848,
            "moe_intermediate_size": 896, "num_hidden_layers": 12, "num_attention_heads": 10,
            "num_key_value_heads": 10, "n_routed_experts": 64, "num_experts_per_tok": 6,
            "n_shared_experts": 2, "first_k_dense_replace": 1, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 8192, "use_mla": false, "topk_method": "greedy"
        });
        let parse = |value: Value| {
            serde_json::from_value::<LanguageConfig>(value)
                .unwrap()
                .validate()
        };
        assert!(parse(base.clone()).is_ok());
        for (key, value) in [
            ("use_mla", serde_json::json!(true)),
            ("norm_topk_prob", serde_json::json!(true)),
            ("topk_method", serde_json::json!("noaux_tc")),
            ("scoring_func", serde_json::json!("sigmoid")),
            ("routed_scaling_factor", serde_json::json!(2.5)),
            ("q_lora_rank", serde_json::json!(1536)),
            ("num_key_value_heads", serde_json::json!(2)),
            ("rope_scaling", serde_json::json!({"type": "yarn"})),
        ] {
            let mut variant = base.clone();
            variant[key] = value;
            assert!(parse(variant).is_err(), "{key} must be refused");
        }
    }

    /// Deterministic FP16 block (1, heads, time, head_dim) in [-2, 2).
    fn block(seed: &mut u64, heads: i32, time: i32, dim: i32) -> Result<Array> {
        let values = (0..heads * time * dim)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect::<Vec<_>>();
        Array::from_f32(&values, &[1, heads, time, dim])?.astype(Dtype::Float16)
    }

    #[test]
    #[ignore = "physical Apple GPU"]
    fn kv_buffer_matches_concatenation_bit_for_bit() -> Result<()> {
        let (heads, dim) = (10, 128);
        let scale = (dim as f32).powf(-0.5);
        let mut seed = 20_261_202;
        let mut buffer = KvBuffer::default();
        let (mut keys, mut values): (Option<Array>, Option<Array>) = (None, None);
        // Prefill across the first step, single tokens across a growth, then a multi-token block (masked path).
        let mut blocks = vec![300];
        blocks.extend(std::iter::repeat_n(1, 230));
        blocks.push(3);
        let mut grown = 0;
        for time in blocks {
            let (k, v) = (
                block(&mut seed, heads, time, dim)?,
                block(&mut seed, heads, time, dim)?,
            );
            let q = block(&mut seed, heads, time, dim)?;
            let before = buffer.capacity();
            let (view_keys, view_values) = buffer.append(&k, &v)?;
            if buffer.capacity() != before {
                grown += 1;
            }
            let oracle_keys = match &keys {
                Some(previous) => Array::concatenate(&[previous, &k], 2)?,
                None => k.try_clone()?,
            };
            let oracle_values = match &values {
                Some(previous) => Array::concatenate(&[previous, &v], 2)?,
                None => v.try_clone()?,
            };
            let length = oracle_keys.shape()[2];
            assert_eq!(buffer.length, length);
            assert_eq!(view_keys.shape(), oracle_keys.shape());
            assert!(buffer.capacity() % KV_STEP == 0 && buffer.capacity() - length < KV_STEP);
            assert_eq!(view_keys.to_f16_bits()?, oracle_keys.to_f16_bits()?);
            assert_eq!(view_values.to_f16_bits()?, oracle_values.to_f16_bits()?);
            let attend = |k: &Array, v: &Array| -> Result<Array> {
                if time == 1 {
                    Array::sdpa(&q, k, v, scale, false)
                } else if length == time {
                    Array::sdpa(&q, k, v, scale, true)
                } else {
                    let prefix = length - time;
                    let mask = (0..time)
                        .flat_map(|row| {
                            (0..length).map(move |col| {
                                if col <= prefix + row {
                                    0.0
                                } else {
                                    f32::NEG_INFINITY
                                }
                            })
                        })
                        .collect::<Vec<_>>();
                    let mask =
                        Array::from_f32(&mask, &[1, 1, time, length])?.astype(Dtype::Float16)?;
                    Array::sdpa_mask(&q, k, v, scale, &mask)
                }
            };
            let got = attend(&view_keys, &view_values)?.to_f16_bits()?;
            let want = attend(&oracle_keys, &oracle_values)?.to_f16_bits()?;
            assert_eq!(got.len(), (heads * time * dim) as usize);
            assert!(got == want, "attention differs at length {length}");
            keys = Some(oracle_keys);
            values = Some(oracle_values);
        }
        assert_eq!(buffer.length, 533);
        assert_eq!(buffer.capacity(), 768);
        assert_eq!(
            grown, 2,
            "empty -> 512 at the prefill, 512 -> 768 at position 513"
        );
        // A malformed block empties the buffer instead of leaving a half-written state.
        let k = block(&mut seed, heads, 1, dim)?;
        let wrong = block(&mut seed, heads, 2, dim)?;
        assert!(buffer.append(&k, &wrong).is_err());
        assert_eq!((buffer.length, buffer.capacity()), (0, 0));
        let other = block(&mut seed, heads + 1, 1, dim)?;
        buffer.append(&k, &k.try_clone()?)?;
        assert!(buffer.append(&other, &other.try_clone()?).is_err());
        assert_eq!((buffer.length, buffer.capacity()), (0, 0));
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------- repetition stop

/// Tokens per n-gram compared by [`RepetitionGuard`].
pub const REPEAT_NGRAM: usize = 32;
/// Recent tokens over which [`RepetitionGuard`] measures repetition.
pub const REPEAT_WINDOW: usize = 1024;
/// Repeated n-grams among the last [`REPEAT_WINDOW`] that stop the generation (90 %, rounded up).
pub const REPEAT_MIN: usize = 922;

/// Detects a generation stuck in a loop: the model repeats the same stretch of tokens forever.
///
/// After each token, the `REPEAT_NGRAM`-token n-gram ending there is flagged when it already occurred earlier in
/// the generation. The guard fires once `REPEAT_MIN` of the last `REPEAT_WINDOW` flags are set. Over Baidu's
/// reference outputs (vLLM BF16, 184 images), finished SVGs reached at most 35 % of such repeats, and a stuck
/// generation reached 100 % (see `opti.md`, `FEAT-2026-12-02-USVG-REPEAT`). Shapes that merely share coordinates
/// stay far below the threshold.
#[derive(Default)]
pub struct RepetitionGuard {
    seen: std::collections::HashSet<[u32; REPEAT_NGRAM]>,
    /// `flags[i]`: the n-gram ending at token `i` already occurred (false while `i + 1 < REPEAT_NGRAM`).
    flags: Vec<bool>,
    /// Set flags among the last `REPEAT_WINDOW`.
    recent: usize,
}

impl RepetitionGuard {
    /// Records the token just appended to `tokens` (called once per token, with the whole generation so far).
    /// Returns how many tokens to keep when the generation loops: the text before the repeated copies, ending
    /// with one copy of the repeated stretch.
    pub fn observe(&mut self, tokens: &[u32]) -> Option<usize> {
        debug_assert_eq!(tokens.len(), self.flags.len() + 1, "one observe per token");
        let flag = tokens.len() >= REPEAT_NGRAM && {
            let mut gram = [0; REPEAT_NGRAM];
            gram.copy_from_slice(&tokens[tokens.len() - REPEAT_NGRAM..]);
            !self.seen.insert(gram)
        };
        self.flags.push(flag);
        self.recent += usize::from(flag);
        if self.flags.len() > REPEAT_WINDOW {
            self.recent -= usize::from(self.flags[self.flags.len() - 1 - REPEAT_WINDOW]);
        }
        (self.recent >= REPEAT_MIN).then(|| self.keep())
    }

    /// Start of the repeated copies: walking back from the end, the last set flag before a run of
    /// `2 * REPEAT_NGRAM` unset flags (one changed token unsets at most `REPEAT_NGRAM` flags). Its n-gram is the
    /// first repeat, so the tokens before that n-gram are kept.
    fn keep(&self) -> usize {
        let mut start = self.flags.len();
        let mut unset = 0;
        for (index, &flag) in self.flags.iter().enumerate().rev() {
            if flag {
                start = index;
                unset = 0;
            } else {
                unset += 1;
                if unset == 2 * REPEAT_NGRAM {
                    break;
                }
            }
        }
        // A set flag ends a full n-gram, so `start + 1 >= REPEAT_NGRAM`.
        start + 1 - REPEAT_NGRAM
    }
}

#[cfg(test)]
mod repetition_tests {
    use super::{REPEAT_MIN, REPEAT_NGRAM, REPEAT_WINDOW, RepetitionGuard};

    /// Feeds `tokens` one by one; the first stop as (tokens generated, tokens kept).
    fn run(tokens: impl IntoIterator<Item = u32>) -> Option<(usize, usize)> {
        let mut guard = RepetitionGuard::default();
        let mut ids = Vec::new();
        for token in tokens {
            ids.push(token);
            if let Some(keep) = guard.observe(&ids) {
                return Some((ids.len(), keep));
            }
        }
        None
    }

    fn distinct(base: u32, count: usize) -> Vec<u32> {
        (0..count as u32).map(|index| base + index).collect()
    }

    #[test]
    fn exact_loop_stops_at_the_threshold_and_keeps_one_copy() {
        let (prefix, period) = (500, 300);
        let body = distinct(50_000, period);
        let tokens = distinct(1_000, prefix)
            .into_iter()
            .chain(body.iter().copied().cycle().take(20_000));
        // Fixed numbers: the first repeat ends at token 831 (500 + 300 + 31), and 90 % of 1024 rounds up to 922.
        assert_eq!(run(tokens), Some((831 + 922, 800)));
        assert_eq!((REPEAT_NGRAM, REPEAT_WINDOW, REPEAT_MIN), (32, 1024, 922));
    }

    #[test]
    fn short_and_single_token_loops_keep_one_copy() {
        for period in [
            1,
            2,
            7,
            REPEAT_NGRAM - 1,
            REPEAT_NGRAM,
            REPEAT_NGRAM + 1,
            900,
        ] {
            let tokens = distinct(1_000, 40)
                .into_iter()
                .chain(distinct(9_000, period).into_iter().cycle().take(30_000));
            let (stopped, kept) =
                run(tokens).unwrap_or_else(|| panic!("period {period} not stopped"));
            assert_eq!(kept, 40 + period, "period {period}");
            assert!(
                stopped < 40 + period + REPEAT_NGRAM + REPEAT_WINDOW,
                "period {period}: {stopped}"
            );
        }
    }

    #[test]
    fn loop_from_the_first_token_keeps_one_copy() {
        assert_eq!(
            run(distinct(7, 300).into_iter().cycle().take(5_000)).map(|(_, kept)| kept),
            Some(300)
        );
    }

    /// One token of every copy differs (a counter): it unsets the REPEAT_NGRAM n-grams that contain it.
    fn varied_loop(period: usize, copies: usize) -> Vec<u32> {
        let mut tokens = distinct(1_000, 200);
        for copy in 0..copies as u32 {
            let mut body = distinct(50_000, period);
            body[period / 2] = 90_000 + copy;
            tokens.extend(body);
        }
        tokens
    }

    #[test]
    fn varied_loop_below_the_threshold_continues() {
        // 32 of every 256 n-grams are new: every window holds exactly 896 repeats (87.5 %).
        assert_eq!(run(varied_loop(256, 120)), None);
    }

    #[test]
    fn varied_loop_above_the_threshold_stops_after_the_first_copy() {
        // 32 of every 512 n-grams are new: windows hold 960 repeats (93.75 %). The cut walks over those 32-token
        // gaps back to the first copy.
        let (_, kept) = run(varied_loop(512, 60)).expect("stopped");
        assert_eq!(kept, 200 + 512);
    }

    #[test]
    fn varied_sequences_never_stop() {
        // Pseudo-random tokens over a small alphabet (short n-grams repeat often, 32-grams almost never).
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let tokens = (0..40_000).map(move |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 16) as u32
        });
        assert_eq!(run(tokens), None);
        assert_eq!(run(std::iter::empty()), None);
        assert_eq!(run(distinct(0, REPEAT_NGRAM - 1)), None);
    }

    /// Replays Baidu's reference outputs (vLLM BF16, token ids) through the guard:
    /// `MLXL3_USVG_TEACHER=build/svg-loop/teacher.json cargo test --lib teacher_outputs -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs the Unlimited-SVG reference outputs (MLXL3_USVG_TEACHER)"]
    fn teacher_outputs() {
        let path = std::env::var("MLXL3_USVG_TEACHER").expect("MLXL3_USVG_TEACHER");
        let outputs: std::collections::BTreeMap<String, serde_json::Value> =
            serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
        let (mut closed, mut closed_stops, mut capped_stops) = (0, Vec::new(), Vec::new());
        for (name, output) in &outputs {
            let ids: Vec<u32> = output["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_u64().unwrap() as u32)
                .take_while(|&id| id != super::EOS)
                .collect();
            assert!(!ids.is_empty(), "{name}");
            let stop = run(ids.iter().copied());
            let stopped = output["finish_reason"] == "stop";
            closed += usize::from(stopped);
            println!(
                "{name}\t{}\t{}\t{stop:?}",
                output["finish_reason"],
                ids.len()
            );
            if let Some(stop) = stop {
                if stopped {
                    &mut closed_stops
                } else {
                    &mut capped_stops
                }
                .push((name.clone(), stop));
            }
        }
        println!(
            "closed {closed}, stopped {closed_stops:?}; capped {}, stopped {capped_stops:?}",
            outputs.len() - closed
        );
        assert_eq!(outputs.len(), 184);
        assert_eq!(closed, 147);
        assert!(closed_stops.is_empty(), "{closed_stops:?}");
        assert!(
            capped_stops
                .iter()
                .any(|(name, _)| name == "illustration-cal-028"),
            "{capped_stops:?}"
        );
    }
}

// ---------------------------------------------------------------------------------------------- image -> SVG

#[cfg(feature = "chat")]
pub use pipeline::{StopReason, SvgOptions, SvgOutput, SvgPipeline, extract_svg};

#[cfg(feature = "chat")]
mod pipeline {
    use super::{EOS, RepetitionGuard, UnlimitedSvg};
    use crate::{
        array, checkpoint,
        sampling::{Draw, History, Sampler},
        unlimited_svg_vision::{self, VisionEncoder},
    };
    use anyhow::{Context, Result, ensure};
    use std::{path::Path, time::Instant};

    /// Allocator cache kept between buffers, as for the other models (`MLXL3_ALLOCATOR_CACHE_MIB` overrides it).
    const SVG_CACHE_LIMIT: u64 = 512 << 20;

    #[derive(Clone, Debug)]
    pub struct SvgOptions {
        /// Generated tokens at most (the prompt takes 1060 of the context).
        pub max_tokens: usize,
        /// 0 = greedy (Baidu's advice for icons, illustrations and charts); ~0.6 for photos.
        pub temperature: f32,
        pub top_p: f32,
        pub seed: u64,
        /// Progress callback period in tokens.
        pub progress_every: usize,
        /// Stop when the model loops (see [`RepetitionGuard`]).
        pub repetition_stop: bool,
    }

    impl Default for SvgOptions {
        fn default() -> Self {
            Self {
                max_tokens: 12_288,
                temperature: 0.0,
                top_p: 1.0,
                seed: 0,
                progress_every: 64,
                repetition_stop: true,
            }
        }
    }

    /// Why the generation ended.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum StopReason {
        /// The model ended the SVG.
        Eos,
        /// `max_tokens` reached.
        MaxTokens,
        /// The model looped; the text stops before the repeated copies.
        Repetition,
    }

    impl StopReason {
        pub fn as_str(self) -> &'static str {
            match self {
                Self::Eos => "eos",
                Self::MaxTokens => "max_tokens",
                Self::Repetition => "repetition",
            }
        }
    }

    #[derive(Clone, Debug)]
    pub struct SvgOutput {
        /// Decoded model output (special tokens skipped).
        pub text: String,
        /// `<svg ...>...</svg>` cut from `text`, when complete.
        pub svg: Option<String>,
        /// Generated tokens (a repetition stop keeps fewer of them in `text`).
        pub tokens: usize,
        /// The model ended with EOS (not cut by `max_tokens` or a repetition stop).
        pub finished: bool,
        pub stop_reason: StopReason,
        pub encode_seconds: f64,
        pub prefill_seconds: f64,
        pub decode_seconds: f64,
    }

    /// First `<svg` up to the last `</svg>` (inclusive).
    pub fn extract_svg(text: &str) -> Option<String> {
        let start = text.find("<svg")?;
        let end = text.rfind("</svg>")? + "</svg>".len();
        (end > start).then(|| text[start..end].to_owned())
    }

    pub struct SvgPipeline {
        model: UnlimitedSvg,
        vision: VisionEncoder,
        tokenizer: tokenizers::Tokenizer,
    }

    impl SvgPipeline {
        pub fn load(path: &Path) -> Result<Self> {
            // Like the other models: freed buffers beyond this are returned to the system instead of piling up in
            // the allocator cache (no limit let the engine keep ~9 GB of dead vision and key/value buffers).
            array::set_default_cache_limit(SVG_CACHE_LIMIT)?;
            let checkpoint = checkpoint::inspect(path)?;
            let model = UnlimitedSvg::from_checkpoint(&checkpoint)?;
            let vision = VisionEncoder::from_checkpoint(&checkpoint, model.hidden_size())?;
            let tokenizer =
                tokenizers::Tokenizer::from_file(checkpoint.path.join("tokenizer.json"))
                    .map_err(|error| anyhow::anyhow!("tokenizer: {error}"))?;
            Ok(Self {
                model,
                vision,
                tokenizer,
            })
        }

        fn decode(&self, ids: &[u32]) -> Result<String> {
            self.tokenizer
                .decode(ids, true)
                .map_err(|error| anyhow::anyhow!("decode: {error}"))
        }

        /// Image file -> SVG. `progress(tokens, text_so_far)` is called every `progress_every` tokens; an error
        /// from it stops the generation (cancellation).
        pub fn generate(
            &mut self,
            image: &Path,
            options: &SvgOptions,
            mut progress: impl FnMut(usize, &str) -> Result<()>,
        ) -> Result<SvgOutput> {
            let prompt = super::svg_prompt().len();
            ensure!(
                options.max_tokens > 0
                    && prompt + options.max_tokens <= self.model.context_limit() as usize,
                "max tokens must be between 1 and {}",
                self.model.context_limit() as usize - prompt
            );
            ensure!(
                options.temperature.is_finite()
                    && options.temperature >= 0.0
                    && options.top_p > 0.0
                    && options.top_p <= 1.0,
                "invalid sampling options"
            );
            let started = Instant::now();
            let pixel = unlimited_svg_vision::load_image(image)?;
            let features = self.vision.encode(&pixel)?;
            let encode_seconds = started.elapsed().as_secs_f64();
            let started = Instant::now();
            let mut logits = self.model.prefill_image(&features)?;
            let prefill_seconds = started.elapsed().as_secs_f64();
            let sampler = Sampler::new(options.temperature, 0, options.top_p, 1.0, 0.0)?;
            let mut random = options.seed ^ 0x9e37_79b9_7f4a_7c15;
            let mut history = History::from_tokens(&[]);
            let mut ids = Vec::new();
            let mut stop_reason = StopReason::MaxTokens;
            let mut kept = None;
            let mut guard = RepetitionGuard::default();
            let started = Instant::now();
            let result = (|| -> Result<()> {
                loop {
                    let token = if sampler.is_greedy() {
                        let id = logits.reshape(&[1, -1])?.log_probs()?.argmax()?.to_u32()?;
                        *id.first().context("empty argmax")?
                    } else {
                        let rows = logits.reshape(&[1, -1])?;
                        Draw {
                            sampler,
                            history: &history,
                            random: &mut random,
                        }
                        .sample_last_row(&rows)?
                    };
                    if token == EOS {
                        stop_reason = StopReason::Eos;
                        return Ok(());
                    }
                    ids.push(token);
                    history.push(token);
                    if options.repetition_stop
                        && let Some(keep) = guard.observe(&ids)
                    {
                        stop_reason = StopReason::Repetition;
                        kept = Some(keep);
                        return Ok(());
                    }
                    if options.progress_every > 0
                        && ids.len().is_multiple_of(options.progress_every)
                    {
                        progress(ids.len(), &self.decode(&ids)?)?;
                    }
                    if ids.len() >= options.max_tokens {
                        return Ok(());
                    }
                    logits = self.model.forward(token)?;
                }
            })();
            self.model.reset();
            let cleared = array::clear_cache();
            result?;
            cleared?;
            let decode_seconds = started.elapsed().as_secs_f64();
            let text = self.decode(&ids[..kept.unwrap_or(ids.len())])?;
            Ok(SvgOutput {
                svg: extract_svg(&text),
                text,
                tokens: ids.len(),
                finished: stop_reason == StopReason::Eos,
                stop_reason,
                encode_seconds,
                prefill_seconds,
                decode_seconds,
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::extract_svg;

        #[test]
        fn extract_svg_cuts_the_outer_document() {
            assert_eq!(
                extract_svg("x <svg a=\"1\"><g/></svg> y").as_deref(),
                Some("<svg a=\"1\"><g/></svg>")
            );
            assert_eq!(
                extract_svg("<svg><svg></svg></svg>").as_deref(),
                Some("<svg><svg></svg></svg>")
            );
            assert_eq!(extract_svg("<svg><path d=\"M0"), None);
            assert_eq!(extract_svg("</svg><svg"), None);
        }
    }
}
