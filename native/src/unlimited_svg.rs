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
    moe::Exl3SwitchGlu,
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
    experts: Exl3SwitchGlu,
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
            experts: Exl3SwitchGlu::from_checkpoint(
                checkpoint,
                &format!("{prefix}.experts"),
                config.n_routed_experts,
                config.num_experts_per_tok as i32,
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

// ---------------------------------------------------------------------------------------------- image -> SVG

#[cfg(feature = "chat")]
pub use pipeline::{SvgOptions, SvgOutput, SvgPipeline, extract_svg};

#[cfg(feature = "chat")]
mod pipeline {
    use super::{EOS, UnlimitedSvg};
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
    }

    impl Default for SvgOptions {
        fn default() -> Self {
            Self {
                max_tokens: 12_288,
                temperature: 0.0,
                top_p: 1.0,
                seed: 0,
                progress_every: 64,
            }
        }
    }

    #[derive(Clone, Debug)]
    pub struct SvgOutput {
        /// Decoded model output (special tokens skipped).
        pub text: String,
        /// `<svg ...>...</svg>` cut from `text`, when complete.
        pub svg: Option<String>,
        pub tokens: usize,
        /// The model ended with EOS (not cut by `max_tokens`).
        pub finished: bool,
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
            let mut finished = false;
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
                        finished = true;
                        return Ok(());
                    }
                    ids.push(token);
                    history.push(token);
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
            let text = self.decode(&ids)?;
            Ok(SvgOutput {
                svg: extract_svg(&text),
                text,
                tokens: ids.len(),
                finished,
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
