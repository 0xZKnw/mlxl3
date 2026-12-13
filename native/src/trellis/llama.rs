//! Dense Llama and Qwen3 text backbones with shared native projection dispatch.
use crate::array::Dtype;

use crate::{array::Array, checkpoint::Checkpoint, lfm2::Projection, linear::checkpoint_array};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{f32::consts::TAU, fs::File};

#[derive(Deserialize)]
struct Config {
    model_type: String,
    hidden_size: i32,
    intermediate_size: i32,
    num_attention_heads: i32,
    num_key_value_heads: Option<i32>,
    head_dim: Option<i32>,
    num_hidden_layers: usize,
    max_position_embeddings: i32,
    vocab_size: i32,
    rms_norm_eps: f32,
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_parameters: Value,
    #[serde(default)]
    rope_interleaved: bool,
    #[serde(default)]
    rope_scaling: Value,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    hidden_act: String,
    #[serde(default)]
    use_sliding_window: bool,
}

struct Layer {
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    gate: Projection,
    up: Projection,
    down: Projection,
    input_norm: Array,
    post_norm: Array,
    qk_norm: Option<(Array, Array)>,
    cache: Option<(Array, Array)>,
}

pub struct Llama {
    config: Config,
    dim: i32,
    kv: i32,
    position: i32,
    freqs: Vec<f32>,
    embed: crate::embedding::Embedding,
    norm: Array,
    head: Projection,
    layers: Vec<Layer>,
}

// HF Llama RMSNorm rounds the normalized activations before applying the gain.
fn rms(x: &Array, w: &Array, eps: f32) -> Result<Array> {
    x.astype(Dtype::Float32)?
        .rms_norm_without_weight(eps)?
        .astype(x.dtype())?
        .mul(w)
}

fn rope_freqs(c: &Config, dim: i32) -> Result<Vec<f32>> {
    let s = &c.rope_scaling;
    let kind = s["rope_type"].as_str().or(s["type"].as_str());
    let theta = c.rope_theta.unwrap_or(10000.);
    let mut freq: Vec<f32> = (0..dim / 2)
        .map(|i| theta.powf((2 * i) as f32 / dim as f32))
        .collect();
    if s.is_null() || kind == Some("default") {
        return Ok(freq);
    }
    let factor = s["factor"]
        .as_f64()
        .context("missing RoPE scaling factor")? as f32;
    ensure!(factor.is_finite() && factor >= 1., "invalid RoPE factor");
    match kind {
        Some("linear") => {
            for f in &mut freq {
                *f *= factor;
            }
        }
        Some("llama3") => {
            let low = s["low_freq_factor"]
                .as_f64()
                .context("missing RoPE low frequency")? as f32;
            let high = s["high_freq_factor"]
                .as_f64()
                .context("missing RoPE high frequency")? as f32;
            let context = s["original_max_position_embeddings"]
                .as_u64()
                .context("missing original RoPE context")? as f32;
            ensure!(
                high > low && low > 0. && context > 0.,
                "invalid llama3 RoPE scaling"
            );
            for f in &mut freq {
                let blend = ((context / (TAU * *f) - low) / (high - low)).clamp(0., 1.);
                *f /= (1. - blend) / factor + blend;
            }
        }
        _ => bail!("unsupported RoPE scaling {kind:?}"),
    }
    Ok(freq)
}

impl Llama {
    pub fn from_checkpoint(cp: &Checkpoint) -> Result<Self> {
        let mut c: Config = serde_json::from_reader(File::open(cp.path.join("config.json"))?)?;
        if !c.rope_parameters.is_null() {
            ensure!(
                c.rope_parameters.is_object() && c.rope_scaling.is_null(),
                "ambiguous RoPE configuration"
            );
            if let Some(t) = c.rope_parameters.get("rope_theta") {
                c.rope_theta = Some(t.as_f64().context("invalid RoPE base")? as f32);
            }
            c.rope_scaling = std::mem::take(&mut c.rope_parameters);
        }
        ensure!(
            matches!(c.model_type.as_str(), "llama" | "qwen3")
                && c.hidden_act == "silu"
                && !c.use_sliding_window
                && !c.rope_interleaved,
            "unsupported text architecture, activation or sliding attention"
        );
        ensure!(
            c.hidden_size > 0
                && c.intermediate_size > 0
                && c.num_attention_heads > 0
                && (1..=4096).contains(&c.num_hidden_layers)
                && c.max_position_embeddings > 0
                && c.vocab_size > 0
                && c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.
                && c.rope_theta.unwrap_or(10000.).is_finite()
                && c.rope_theta.unwrap_or(10000.) > 0.,
            "invalid text model dimensions"
        );
        if c.head_dim.is_none() {
            ensure!(
                c.hidden_size % c.num_attention_heads == 0,
                "non-integral head size"
            );
        }
        let dim = c.head_dim.unwrap_or(c.hidden_size / c.num_attention_heads);
        let kv = c.num_key_value_heads.unwrap_or(c.num_attention_heads);
        ensure!(
            dim > 0 && dim % 2 == 0 && kv > 0 && c.num_attention_heads % kv == 0,
            "invalid grouped-query geometry"
        );
        let qsize = dim
            .checked_mul(c.num_attention_heads)
            .context("query size overflow")?;
        let ksize = dim.checked_mul(kv).context("KV size overflow")?;
        let h = c.hidden_size;
        let m = c.intermediate_size;
        let weight = |name: &str, shape: &[i32]| {
            let a = checkpoint_array(cp, name)?;
            ensure!(
                a.shape() == shape
                    && matches!(a.dtype(), Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32),
                "{name}: invalid weight shape or type"
            );
            Ok::<_, anyhow::Error>(a)
        };
        let norm = weight("model.norm.weight", &[h])?;
        let (embed, head) = if let Some(table) = crate::embedding::Embedding::fitq(
            cp,
            "model.embed_tokens",
            [c.vocab_size, h],
            norm.dtype(),
        )? {
            (
                table,
                Projection::load(cp, "lm_head", h, c.vocab_size, false)?,
            )
        } else {
            let e = if cp.tensors.contains_key("model.embed_tokens.scales") {
                crate::lfm2::half_weight(cp, "model.embed_tokens.weight", Some(&[c.vocab_size, h]))?
            } else {
                weight("model.embed_tokens.weight", &[c.vocab_size, h])?
            };
            let head = if c.tie_word_embeddings
                && cp.fitq("lm_head").is_none()
                && cp.packed("lm_head").is_none()
                && !cp.tensors.contains_key("lm_head.weight")
            {
                Projection::tied("lm_head", e.try_clone()?)?
            } else {
                Projection::load(cp, "lm_head", h, c.vocab_size, false)?
            };
            (crate::embedding::Embedding::Dense(e), head)
        };
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            let base = format!("model.layers.{i}");
            let proj = |n: &str, k: i32, o: i32, b: bool| {
                Projection::load(cp, &format!("{base}.{n}"), k, o, b)
            };
            let norm = |n: &str, d: i32| weight(&format!("{base}.{n}.weight"), &[d]);
            layers.push(Layer {
                q: proj("self_attn.q_proj", h, qsize, c.attention_bias)?,
                k: proj("self_attn.k_proj", h, ksize, c.attention_bias)?,
                v: proj("self_attn.v_proj", h, ksize, c.attention_bias)?,
                o: proj("self_attn.o_proj", qsize, h, c.attention_bias)?,
                gate: proj("mlp.gate_proj", h, m, c.mlp_bias)?,
                up: proj("mlp.up_proj", h, m, c.mlp_bias)?,
                down: proj("mlp.down_proj", m, h, c.mlp_bias)?,
                input_norm: norm("input_layernorm", h)?,
                post_norm: norm("post_attention_layernorm", h)?,
                qk_norm: if c.model_type == "qwen3" {
                    Some((
                        norm("self_attn.q_norm", dim)?,
                        norm("self_attn.k_norm", dim)?,
                    ))
                } else {
                    None
                },
                cache: None,
            });
        }
        let freqs = rope_freqs(&c, dim)?;
        Ok(Self {
            config: c,
            dim,
            kv,
            position: 0,
            freqs,
            embed,
            norm,
            head,
            layers,
        })
    }
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.cache = None;
        }
        self.position = 0;
    }
    pub fn context_limit(&self) -> i32 {
        self.config.max_position_embeddings
    }
    pub fn name(&self) -> &'static str {
        if self.config.model_type == "qwen3" {
            "Qwen3"
        } else {
            "Llama"
        }
    }
    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<Array> {
        let n = i32::try_from(tokens.len())?;
        let end = self.position.checked_add(n).context("position overflow")?;
        ensure!(
            n > 0
                && end <= self.context_limit()
                && tokens.iter().all(|&t| t < self.config.vocab_size as u32),
            "invalid token IDs or context"
        );
        // Bound the query dimension of the causal attention matrix during long prefills.
        let mut last = None;
        for chunk in tokens.chunks(256) {
            let rows = chunk.len() as i32;
            match self.run(chunk, rows) {
                Ok(logits) => {
                    self.position += rows;
                    last = Some(logits);
                }
                Err(error) => {
                    self.reset();
                    return Err(error);
                }
            }
        }
        last.context("empty token sequence")
    }
    fn run(&mut self, tokens: &[u32], n: i32) -> Result<Array> {
        let c = &self.config;
        let mut x = self.embed.take(&Array::from_u32(tokens, &[n])?, 0)?;
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        for position in self.position..self.position + n {
            for f in &self.freqs {
                let (s, c) = (position as f32 / f).sin_cos();
                cos.push(c);
                sin.push(s);
            }
        }
        let cos = Array::from_f32(&cos, &[n, self.dim / 2])?.astype(x.dtype())?;
        let sin = Array::from_f32(&sin, &[n, self.dim / 2])?.astype(x.dtype())?;
        let rotate = |a: Array| -> Result<Array> {
            let lo = a.slice(3, 0, self.dim / 2)?;
            let hi = a.slice(3, self.dim / 2, self.dim)?;
            Array::concatenate(
                &[
                    &lo.mul(&cos)?.sub(&hi.mul(&sin)?)?,
                    &hi.mul(&cos)?.add(&lo.mul(&sin)?)?,
                ],
                3,
            )
        };
        let mask = if n > 1 {
            let total = self.position + n;
            let values: Vec<_> = (0..n)
                .flat_map(|row| {
                    (0..total).map(move |col| {
                        if col > total - n + row {
                            f32::NEG_INFINITY
                        } else {
                            0.
                        }
                    })
                })
                .collect();
            Some(Array::from_f32(&values, &[n, total])?)
        } else {
            None
        };
        for l in &mut self.layers {
            let norm = rms(&x, &l.input_norm, c.rms_norm_eps)?;
            let split = |p: &Projection, heads: i32| {
                p.forward(&norm)?
                    .reshape(&[1, n, heads, self.dim])?
                    .transpose(&[0, 2, 1, 3])
            };
            let mut q = split(&l.q, c.num_attention_heads)?;
            let mut k = split(&l.k, self.kv)?;
            let v = split(&l.v, self.kv)?;
            if let Some((qn, kn)) = &l.qk_norm {
                q = rms(&q, qn, c.rms_norm_eps)?;
                k = rms(&k, kn, c.rms_norm_eps)?;
            }
            let q = rotate(q)?;
            let k = rotate(k)?;
            let (k, v) = if let Some((old_k, old_v)) = &l.cache {
                (
                    Array::concatenate(&[old_k, &k], 2)?,
                    Array::concatenate(&[old_v, &v], 2)?,
                )
            } else {
                (k, v)
            };
            // HF eager attention rounds scores and probabilities in the activation dtype.
            let g = c.num_attention_heads / self.kv;
            let keys = k
                .reshape(&[self.kv, 1, -1, self.dim])?
                .transpose(&[0, 1, 3, 2])?;
            let values = v.reshape(&[self.kv, 1, -1, self.dim])?;
            let scores = q
                .reshape(&[self.kv, g, n, self.dim])?
                .matmul(&keys)?
                .scalar_mul((self.dim as f32).sqrt().recip())?
                .astype(Dtype::Float32)?;
            let scores = if let Some(mask) = &mask {
                scores.add(mask)?
            } else {
                scores
            };
            let att = scores
                .softmax_precise()?
                .astype(q.dtype())?
                .matmul(&values)?
                .reshape(&[1, c.num_attention_heads, n, self.dim])?
                .transpose(&[0, 2, 1, 3])?
                .reshape(&[n, -1])?;
            l.cache = Some((k, v));
            x = x.add(&l.o.forward(&att)?)?;
            let z = rms(&x, &l.post_norm, c.rms_norm_eps)?;
            x = x.add(
                &l.down.forward(
                    &l.gate
                        .forward(&z)?
                        .astype(Dtype::Float32)?
                        .silu()?
                        .astype(z.dtype())?
                        .mul(&l.up.forward(&z)?)?,
                )?,
            )?;
        }
        self.head
            .forward(&rms(&x.slice(0, n - 1, n)?, &self.norm, c.rms_norm_eps)?)
    }
}
