//! Layer-at-a-time execution of the original BF16 Flash Next checkpoint. Only the
//! selected expert matrices and accessed lexical rows are materialized. The same
//! text path reads native EXL3 exports, including their original BF16 lexical tables.
use super::Norm;
use crate::flash_calibration::{CaptureFile, Layout};
use crate::{
    array::{Array, Dtype},
    checkpoint::Checkpoint,
    convert_qwen_flash::{ExpertBank, ExpertProjection, PlainNgrams},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;

#[derive(Deserialize)]
struct Rope {
    rope_theta: f32,
    partial_rotary_factor: f32,
}
#[derive(Deserialize)]
struct Geometry {
    hidden_size: i32,
    hc_count: i32,
    hc_lowrank: i32,
    vocab_size: i32,
    eos_token_id: u32,
    num_hidden_layers: usize,
    num_experts: i32,
    num_experts_per_tok: i32,
    moe_intermediate_size: i32,
    shared_expert_intermediate_size: i32,
    #[serde(default = "normalized_routes")]
    norm_topk_prob: bool,
    rms_norm_eps: f32,
    layer_types: Vec<String>,
    max_position_embeddings: i32,
    rope_parameters: Rope,
    num_attention_heads: i32,
    num_key_value_heads: i32,
    head_dim: i32,
    indexer_n_heads: i32,
    indexer_kv_heads: i32,
    indexer_head_dim: i32,
    indexer_compress_ratio: i32,
    indexer_budget: i32,
    linear_key_head_dim: i32,
    linear_value_head_dim: i32,
    linear_num_key_heads: i32,
    linear_num_value_heads: i32,
    linear_conv_kernel_dim: i32,
    ple_layer_ids: Vec<usize>,
    ngram_size: i32,
    heads_per_ngram: usize,
    ple_embed_dim: i32,
    ple_conv_kernel_size: i32,
    #[serde(skip)]
    mtp_num_hidden_layers: usize,
}
fn normalized_routes() -> bool {
    true
}
impl Geometry {
    fn load(c: &Checkpoint) -> Result<Self> {
        let root: serde_json::Value =
            serde_json::from_slice(&std::fs::read(c.path.join("config.json"))?)?;
        let text = &root["text_config"];
        let mut g: Self = serde_json::from_value(text.clone())?;
        g.mtp_num_hidden_layers = crate::convert_qwen_flash::mtp_layers(text)?;
        let dims = [
            g.hidden_size,
            g.hc_count,
            g.hc_lowrank,
            g.moe_intermediate_size,
            g.shared_expert_intermediate_size,
            g.num_experts,
            g.head_dim,
            g.num_attention_heads,
            g.num_key_value_heads,
            g.linear_num_key_heads,
            g.linear_num_value_heads,
            g.linear_value_head_dim,
            g.indexer_n_heads,
            g.indexer_head_dim,
            g.indexer_budget,
            g.ple_embed_dim,
        ];
        ensure!(
            dims.iter().all(|&d| (1..=32768).contains(&d))
                && g.hc_count <= 16
                && g.num_attention_heads <= 256
                && g.linear_num_key_heads <= 256
                && g.linear_num_value_heads <= 256
                && g.indexer_n_heads <= 256
                && g.vocab_size > 0
                && g.eos_token_id < g.vocab_size as u32
                && g.max_position_embeddings > 0
                && g.num_hidden_layers > 0
                && g.num_hidden_layers == g.layer_types.len()
                && g.num_hidden_layers <= 1024,
            "unsupported Flash dimensions"
        );
        ensure!(
            g.layer_types
                .iter()
                .all(|s| matches!(s.as_str(), "linear_attention" | "full_attention"))
                && g.ple_layer_ids
                    .iter()
                    .all(|&id| (1..=g.num_hidden_layers).contains(&id))
                && g.mtp_num_hidden_layers <= 1
                && (g.mtp_num_hidden_layers == 0
                    || text["mtp"]["layer_types"] == serde_json::json!(["full_attention"])),
            "unsupported Flash layer/PLE/MTP layout"
        );
        ensure!(
            g.num_experts <= 1024
                && (1..=g.num_experts).contains(&g.num_experts_per_tok)
                && g.num_attention_heads % g.num_key_value_heads == 0
                && g.indexer_kv_heads == 1
                && g.indexer_compress_ratio == 4
                && g.indexer_budget % 4 == 0
                && g.linear_key_head_dim == 128
                && g.linear_num_value_heads % g.linear_num_key_heads == 0
                && g.linear_value_head_dim % 8 == 0
                && (1..=16).contains(&g.linear_conv_kernel_dim)
                && g.ngram_size == 3
                && (1..=16).contains(&g.ple_conv_kernel_size),
            "unsupported Flash attention/routing layout"
        );
        ensure!(
            g.rope_parameters.rope_theta.is_finite()
                && g.rope_parameters.rope_theta > 0.
                && g.rope_parameters.partial_rotary_factor == 0.25
                && g.head_dim % 8 == 0
                && g.indexer_head_dim >= g.head_dim / 4
                && g.rms_norm_eps.is_finite()
                && g.rms_norm_eps > 0.
                && text["output_gate_type"] == "sigmoid",
            "unsupported Flash numerical configuration"
        );
        Ok(g)
    }
    fn width(&self) -> i32 {
        self.hidden_size * self.hc_count
    }
    fn layout(&self) -> Layout {
        Layout {
            num_hidden_layers: self.num_hidden_layers,
            mtp: self.mtp_num_hidden_layers == 1,
            num_experts: self.num_experts as usize,
            hidden_size: self.hidden_size as usize,
            moe_intermediate_size: self.moe_intermediate_size as usize,
        }
    }
}

struct LayerWeights<'a> {
    c: &'a Checkpoint,
    prefix: String,
    g: &'a Geometry,
}
impl LayerWeights<'_> {
    fn name(&self, s: &str) -> String {
        if self.prefix.is_empty() {
            s.to_owned()
        } else {
            format!("{}.{s}", self.prefix)
        }
    }
    fn linear(&self, name: &str, x: &Array, width: i32) -> Result<Array> {
        let cols = *x.shape().last().context("missing projection features")?;
        let name = self.name(&format!("{name}.weight"));
        let weight = self
            .c
            .tensors
            .get(&name)
            .with_context(|| format!("missing {name}"))?;
        let dtype = crate::linear::checkpoint_dtype(&weight.dtype, &name)?;
        ensure!(
            cols > 0
                && width > 0
                && weight.shape == [width as usize, cols as usize]
                && matches!(dtype, Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32),
            "invalid Flash projection {name}"
        );
        let (file, base) = weight.source()?;
        let input = x.astype(Dtype::Float32)?;
        // Widen BF16 exactly for the reference forward. Bound each widened weight tile to
        // 16 MiB even for the vocabulary head (248320 x 2560 in the published source).
        let tile = (4 * 1024 * 1024 / cols).max(1);
        let mut outputs = Vec::new();
        for start in (0..width).step_by(tile as usize) {
            let rows = (width - start).min(tile);
            let offset = crate::flash_support::row_offset(
                base,
                start as u64,
                width as u64,
                cols as u64 * dtype.item_size() as u64,
            )
            .context("Flash dense weight offset overflow")?;
            let weight =
                Array::from_file(file, offset, &[rows, cols], dtype)?.astype(Dtype::Float32)?;
            let y = input.matmul(&weight.transpose(&[1, 0])?)?;
            y.eval()?;
            outputs.push(y);
        }
        Array::concatenate(&outputs.iter().collect::<Vec<_>>(), -1)
    }
    fn raw(&self, name: &str, shape: &[i32]) -> Result<Array> {
        let a = crate::linear::checkpoint_array(self.c, &self.name(name))?;
        ensure!(
            a.shape() == shape
                && matches!(a.dtype(), Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32),
            "invalid {}",
            self.name(name)
        );
        a.astype(Dtype::Float32)
    }
    fn norm(&self, name: &str, x: &Array, width: i32, groups: i32, center: bool) -> Result<Array> {
        Norm::load(
            self.c,
            &self.name(name),
            width,
            groups,
            self.g.rms_norm_eps,
            center,
        )?
        .forward(x)
    }
    fn hc(&self, name: &str, streams: &Array, inject: bool) -> Result<(Array, Option<Array>)> {
        let g = self.g;
        let t = streams.shape()[0];
        let x = self.norm(
            &format!("{name}.hc_norm.weight"),
            streams,
            g.hidden_size,
            g.hc_count,
            true,
        )?;
        let narrow = self
            .linear(&format!("{name}.input_mix_weight_down"), &x, g.hc_lowrank)?
            .astype(Dtype::Float32)?
            .scalar_mul(1. / g.hc_count as f32)?
            .silu()?;
        let coeff = self
            .linear(&format!("{name}.input_mix_weight_up"), &narrow, g.width())?
            .astype(Dtype::Float32)?
            .sigmoid()?;
        let y = coeff
            .mul(&x)?
            .reshape(&[t, g.hc_count, g.hidden_size])?
            .sum(1, false)?
            .scalar_mul(1. / g.hc_count as f32)?;
        let injection = inject
            .then(|| {
                self.linear(&format!("{name}.block_inject_weight"), &x, g.hc_count)?
                    .astype(Dtype::Float32)?
                    .scalar_mul(1. / g.hc_count as f32)?
                    .sigmoid()?
                    .scalar_mul(2.)
            })
            .transpose()?;
        Ok((y, injection))
    }
    fn write_hc(&self, x: &Array, value: &Array, gates: Option<Array>) -> Result<Array> {
        let g = self.g;
        let n = x.shape()[0];
        x.add(
            &value
                .reshape(&[n, 1, g.hidden_size])?
                .mul(
                    &gates
                        .context("missing Flash injection")?
                        .reshape(&[n, g.hc_count, 1])?,
                )?
                .reshape(&[n, g.width()])?,
        )
    }

    fn ple(
        &self,
        x: &Array,
        tokens: &[u32],
        rows: &mut PlainNgrams,
        history: &mut Option<Array>,
    ) -> Result<Array> {
        let g = self.g;
        let n = x.shape()[0];
        let mut words = Vec::new();
        for &token in tokens {
            words.extend(
                rows.read_bf16(token)?
                    .into_iter()
                    .map(|bits| half::bf16::from_bits(bits).to_f32()),
            );
        }
        let embedding = Array::from_f32(&words, &[n, g.ple_embed_dim])?;
        let k = self
            .norm(
                "ple.norm_key.weight",
                &self.linear("ple.key_proj", &embedding, g.width())?,
                g.hidden_size,
                g.hc_count,
                true,
            )?
            .reshape(&[n, g.hc_count, g.hidden_size])?;
        let q = self
            .norm("ple.norm_query.weight", x, g.hidden_size, g.hc_count, true)?
            .reshape(&[n, g.hc_count, g.hidden_size])?;
        let gates = k
            .mul(&q)?
            .sum(2, true)?
            .scalar_mul(1. / (g.hidden_size as f32).sqrt())?
            .qwen4_ple_gate()?;
        let value = self
            .linear("ple.value_proj", &embedding, g.hidden_size)?
            .reshape(&[n, 1, g.hidden_size])?
            .mul(&gates)?
            .reshape(&[n, g.width()])?;
        let normalized = self
            .norm(
                "ple.norm_conv.weight",
                &value,
                g.hidden_size,
                g.hc_count,
                true,
            )?
            .astype(Dtype::Float32)?;
        let kernel = g.ple_conv_kernel_size;
        let past = (kernel - 1) * g.ngram_size;
        let old = match history.as_ref() {
            Some(h) => h.try_clone()?,
            None => Array::zeros(&[past, g.width()])?,
        };
        let all = Array::concatenate(&[&old, &normalized], 0)?;
        let w = self
            .raw("ple.conv1d.weight", &[g.width(), 1, kernel])?
            .reshape(&[g.width(), kernel])?;
        let mut conv = Array::zeros(&[n, g.width()])?;
        for i in 0..kernel {
            let at = i * g.ngram_size;
            conv = conv.add(
                &all.slice(0, at, at + n)?
                    .mul(&w.slice(1, i, i + 1)?.reshape(&[g.width()])?)?,
            )?;
        }
        *history = Some(all.slice(0, n, n + past)?);
        x.add(&value.add(&conv.silu()?)?)
    }
}

#[derive(Default)]
struct State {
    bank: Option<ExpertBank>,
    conv: Option<Array>,
    recurrent: Option<Array>,
    keys: Option<Array>,
    values: Option<Array>,
    index_tail: Option<Array>,
    blocks: Option<Array>,
    lex: Option<PlainNgrams>,
    lex_history: Option<Array>,
}

impl LayerWeights<'_> {
    fn gdn(&self, x: &Array, state: &mut State) -> Result<Array> {
        let g = self.g;
        let n = x.shape()[0];
        let hk = g.linear_num_key_heads;
        let hv = g.linear_num_value_heads;
        let dk = g.linear_key_head_dim;
        let dv = g.linear_value_head_dim;
        let kdim = hk * dk;
        let vdim = hv * dv;
        let width = 2 * kdim + vdim;
        let kernel = g.linear_conv_kernel_dim;
        let qkv = self.linear("linear_attn.in_proj_qkv", x, width)?;
        let w = self
            .raw("linear_attn.conv1d.weight", &[width, 1, kernel])?
            .transpose(&[0, 2, 1])?;
        let old = match state.conv.as_ref() {
            Some(h) => h.try_clone()?,
            None => Array::zeros(&[1, kernel - 1, width])?,
        };
        let all = Array::concatenate(&[&old, &qkv.reshape(&[1, n, width])?], 1)?;
        state.conv = Some(all.slice(1, n, n + kernel - 1)?);
        let conv = all.conv1d(&w, width)?.silu()?;
        let norm = |a: Array| -> Result<Array> {
            let v = a.astype(Dtype::Float32)?;
            v.mul(&v)?
                .sum(3, true)?
                .add(&Array::from_f32(&[1e-6], &[])?)?
                .rsqrt()?
                .mul(&v)
        };
        let q = norm(conv.slice(2, 0, kdim)?.reshape(&[1, n, hk, dk])?)?
            .scalar_mul(1. / (dk as f32).sqrt())?;
        let k = norm(conv.slice(2, kdim, 2 * kdim)?.reshape(&[1, n, hk, dk])?)?;
        let v = conv.slice(2, 2 * kdim, width)?.reshape(&[1, n, hv, dv])?;
        let a = self
            .linear("linear_attn.in_proj_a", x, hv)?
            .reshape(&[1, n, hv])?;
        let b = self
            .linear("linear_attn.in_proj_b", x, hv)?
            .reshape(&[1, n, hv])?;
        let a_log = self.raw("linear_attn.A_log", &[hv])?;
        let bias = self.raw("linear_attn.dt_bias", &[hv])?;
        let expand = |x: &Array| -> Result<Array> {
            x.reshape(&[n, hk, 1, dk])?
                .broadcast_to(&[n, hk, hv / hk, dk])?
                .reshape(&[n, hv, dk, 1])
        };
        let q = expand(&q)?;
        let k = expand(&k)?;
        let v = v.reshape(&[n, hv, 1, dv])?;
        let beta = b.sigmoid()?.reshape(&[n, hv, 1, 1])?;
        let softplus = a.add(&bias)?.logaddexp(&Array::from_f32(&[0.], &[])?)?;
        let decay = softplus
            .mul(&a_log.exp()?)?
            .negative()?
            .exp()?
            .reshape(&[n, hv, 1, 1])?;
        let mut recurrent = match state.recurrent.take() {
            Some(h) => h,
            None => Array::zeros(&[1, hv, dk, dv])?,
        };
        let mut outputs = Vec::new();
        // The source reference accumulates the recurrent update in FP32, including its
        // queries, keys and values. Rounding them to F16 can flip a later top-1 route.
        for i in 0..n {
            let key = k.slice(0, i, i + 1)?;
            let decayed = recurrent.mul(&decay.slice(0, i, i + 1)?)?;
            let old = decayed.mul(&key)?.sum(2, true)?;
            let delta = v
                .slice(0, i, i + 1)?
                .sub(&old)?
                .mul(&beta.slice(0, i, i + 1)?)?;
            recurrent = decayed.add(&key.mul(&delta)?)?;
            let out = recurrent.mul(&q.slice(0, i, i + 1)?)?.sum(2, false)?;
            outputs.push(out);
            if (i + 1) % 8 == 0 || i + 1 == n {
                let mut pending = outputs[(i as usize / 8) * 8..].iter().collect::<Vec<_>>();
                pending.push(&recurrent);
                Array::eval_many(&pending)?;
            }
        }
        let recurrent_output =
            Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?.reshape(&[1, n, hv, dv])?;
        state.recurrent = Some(recurrent);
        let z = self
            .linear("linear_attn.in_proj_z", x, vdim)?
            .reshape(&[1, n, hv, dv])?
            .astype(Dtype::Float32)?
            .sigmoid()?;
        let gated = self
            .norm("linear_attn.norm.weight", &recurrent_output, dv, 1, false)?
            .astype(Dtype::Float32)?
            .mul(&z)?
            .reshape(&[n, vdim])?;
        self.linear("linear_attn.out_proj", &gated, g.hidden_size)
    }

    fn qsa(&self, x: &Array, state: &mut State, offset: i32) -> Result<Array> {
        let g = self.g;
        let n = x.shape()[0];
        let hq = g.num_attention_heads;
        let hk = g.num_key_value_heads;
        let d = g.head_dim;
        let di = g.indexer_head_dim;
        let hi = g.indexer_n_heads;
        let ratio = g.indexer_compress_ratio;
        // The indexer and attention receive the same rotary frequencies from the text model.
        let rope = |a: &Array, at: i32| a.rope(d / 4, g.rope_parameters.rope_theta, at);
        let qg = self
            .linear("self_attn.q_proj", x, 2 * hq * d)?
            .reshape(&[1, n, hq, 2 * d])?;
        let query = rope(
            &self
                .norm("self_attn.q_norm.weight", &qg.slice(3, 0, d)?, d, 1, true)?
                .transpose(&[0, 2, 1, 3])?,
            offset,
        )?;
        let k = self
            .linear("self_attn.k_proj", x, hk * d)?
            .reshape(&[1, n, hk, d])?;
        let k = rope(
            &self
                .norm("self_attn.k_norm.weight", &k, d, 1, true)?
                .transpose(&[0, 2, 1, 3])?,
            offset,
        )?;
        let v = self
            .linear("self_attn.v_proj", x, hk * d)?
            .reshape(&[1, n, hk, d])?
            .transpose(&[0, 2, 1, 3])?;
        let keys = super::Qsa::append(&state.keys, &k, 2)?;
        let values = super::Qsa::append(&state.values, &v, 2)?;
        let index = self
            .linear("self_attn.indexer.index_qk_proj", x, (hi + 1) * di)?
            .reshape(&[n, hi + 1, di])?;
        let raw = index.slice(1, hi, hi + 1)?.reshape(&[n, di])?;
        let with_tail = super::Qsa::append(&state.index_tail, &raw, 0)?;
        let first = offset - offset % ratio;
        let count = with_tail.shape()[0] / ratio;
        if count > 0 {
            let pooled = with_tail
                .slice(0, 0, count * ratio)?
                .reshape(&[count, ratio, di])?
                .astype(Dtype::Float32)?
                .sum(1, false)?
                .scalar_mul(1. / ratio as f32)?;
            let norm = self.norm("self_attn.indexer.k_layernorm.weight", &pooled, di, 1, true)?;
            let mut blocks = Vec::new();
            for i in 0..count {
                blocks.push(rope(
                    &norm.slice(0, i, i + 1)?.reshape(&[1, 1, 1, di])?,
                    first + i * ratio,
                )?);
            }
            state.blocks = Some(super::Qsa::append(
                &state.blocks,
                &Array::concatenate(&blocks.iter().collect::<Vec<_>>(), 2)?,
                2,
            )?);
        }
        state.index_tail = if with_tail.shape()[0] > count * ratio {
            Some(with_tail.slice(0, count * ratio, with_tail.shape()[0])?)
        } else {
            None
        };
        let nblocks = g.indexer_budget / ratio;
        let mut ys = Vec::new();
        for i in 0..n {
            let end = offset + i + 1;
            let available = end / ratio;
            let (kk, vv) = if available > nblocks {
                let iq = index.slice(0, i, i + 1)?.slice(1, 0, hi)?;
                let iq = rope(
                    &self
                        .norm("self_attn.indexer.q_layernorm.weight", &iq, di, 1, true)?
                        .reshape(&[1, hi, 1, di])?,
                    end - 1,
                )?;
                let blocks = state
                    .blocks
                    .as_ref()
                    .context("missing QSA block keys")?
                    .slice(2, 0, available)?;
                let scores = iq
                    .astype(Dtype::Float32)?
                    .matmul(&blocks.astype(Dtype::Float32)?.transpose(&[0, 1, 3, 2])?)?
                    .maximum(&Array::from_f32(&[0.], &[])?)?
                    .sum(1, false)?
                    .reshape(&[available])?;
                let mut selected = scores
                    .argsort()?
                    .slice(0, available - nblocks, available)?
                    .to_u32()?;
                selected.sort_unstable();
                let mut positions = Vec::new();
                for b in selected {
                    positions.extend((0..ratio as u32).map(|p| b * ratio as u32 + p));
                }
                positions.extend((available * ratio..end).map(|p| p as u32));
                let ids = Array::from_u32(&positions, &[i32::try_from(positions.len())?])?;
                (keys.take(&ids, 2)?, values.take(&ids, 2)?)
            } else {
                (keys.slice(2, 0, end)?, values.slice(2, 0, end)?)
            };
            ys.push(
                Array::sdpa(
                    &query.slice(2, i, i + 1)?,
                    &kk,
                    &vv,
                    1. / (d as f32).sqrt(),
                    false,
                )?
                .reshape(&[1, hq * d])?,
            );
        }
        state.keys = Some(keys);
        state.values = Some(values);
        let y = Array::concatenate(&ys.iter().collect::<Vec<_>>(), 0)?;
        let gate = qg.slice(3, d, 2 * d)?.reshape(&[n, hq * d])?.sigmoid()?;
        self.linear("self_attn.o_proj", &y.mul(&gate)?, g.hidden_size)
    }

    fn moe(
        &self,
        x: &Array,
        layer: usize,
        bank: Option<&ExpertBank>,
        mut capture: Option<&mut CaptureFile>,
    ) -> Result<Array> {
        let g = self.g;
        let n = x.shape()[0];
        let e = g.num_experts;
        let k = g.num_experts_per_tok;
        let probs = self
            .linear("mlp.gate", x, e)?
            .astype(Dtype::Float32)?
            .softmax_precise()?;
        let (ids, scores) = crate::router::topk(&probs, k as usize, g.norm_topk_prob)?;
        let ids = ids.to_u32()?;
        ensure!(
            scores.to_f32()?.iter().all(|v| v.is_finite()),
            "nonfinite Flash router scores"
        );
        let mut routes = vec![Vec::new(); e as usize];
        for (slot, &expert) in ids.iter().enumerate() {
            routes
                .get_mut(expert as usize)
                .context("invalid Flash routed expert")?
                .push((slot / k as usize, slot));
        }
        let mut restored = vec![0u32; ids.len()];
        let mut groups = Vec::new();
        let mut at = 0u32;
        for (expert, slots) in routes.into_iter().enumerate() {
            if slots.is_empty() {
                continue;
            }
            let indices = slots
                .iter()
                .map(|(row, slot)| {
                    restored[*slot] = at;
                    at += 1;
                    *row as u32
                })
                .collect::<Vec<_>>();
            let input = x.take(
                &Array::from_u32(&indices, &[i32::try_from(indices.len())?])?,
                0,
            )?;
            let project =
                |which: ExpertProjection, suffix: &str, a: &Array, out: i32| -> Result<Array> {
                    if let Some(bank) = bank {
                        let values = bank.read(expert, which)?;
                        let w = Array::from_f32(&values, &[out, a.shape()[1]])?;
                        let y = a.matmul(&w.transpose(&[1, 0])?)?;
                        y.eval()?;
                        Ok(y)
                    } else {
                        let key = self.name(&format!("mlp.experts.{expert}.{suffix}"));
                        let w = crate::linear::Exl3Linear::from_checkpoint(self.c, &key)?;
                        ensure!(
                            w.input_dims() == a.shape()[1] && w.output_dims() == out,
                            "invalid Flash EXL3 expert shape for {key}"
                        );
                        let y = w
                            .forward(&a.astype(Dtype::Float16)?)?
                            .astype(Dtype::Float32)?;
                        y.eval()?;
                        Ok(y)
                    }
                };
            let gate = project(
                ExpertProjection::Gate,
                "gate_proj",
                &input,
                g.moe_intermediate_size,
            )?;
            let up = project(
                ExpertProjection::Up,
                "up_proj",
                &input,
                g.moe_intermediate_size,
            )?;
            let down = gate.silu()?.mul(&up)?;
            if let Some(file) = capture.as_deref_mut() {
                file.record(
                    layer,
                    expert,
                    &input.astype(Dtype::Float16)?.to_bytes()?,
                    &down.astype(Dtype::Float16)?.to_bytes()?,
                )?;
            }
            groups.push(project(
                ExpertProjection::Down,
                "down_proj",
                &down,
                g.hidden_size,
            )?);
        }
        let grouped = Array::concatenate(&groups.iter().collect::<Vec<_>>(), 0)?;
        let restored = grouped
            .take(
                &Array::from_u32(&restored, &[i32::try_from(restored.len())?])?,
                0,
            )?
            .reshape(&[n, k, g.hidden_size])?;
        let routed = restored.mul(&scores.reshape(&[n, k, 1])?)?.sum(1, false)?;
        let sg = self
            .linear(
                "mlp.shared_expert.gate_proj",
                x,
                g.shared_expert_intermediate_size,
            )?
            .silu()?;
        let su = self.linear(
            "mlp.shared_expert.up_proj",
            x,
            g.shared_expert_intermediate_size,
        )?;
        let sd = self.linear("mlp.shared_expert.down_proj", &sg.mul(&su)?, g.hidden_size)?;
        routed.add(&sd.mul(&self.linear("mlp.shared_expert_gate", x, 1)?.sigmoid()?)?)
    }
}

/// Layer-at-a-time text execution for BF16 sources and native expert-only EXL3 exports.
/// Historical SSD bundles have a different dense/PLE layout and retain their FlashNext loader.
pub struct StreamingFlash {
    c: Checkpoint,
    g: Geometry,
    states: Vec<State>,
    offset: i32,
}
impl StreamingFlash {
    pub fn is_native_export(c: &Checkpoint) -> Result<bool> {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(c.path.join("config.json"))?)?;
        Ok(config["mlxl3_text_runtime"] == crate::convert_qwen_flash::TEXT_RUNTIME)
    }
    pub fn from_checkpoint(c: Checkpoint) -> Result<Self> {
        let g = Geometry::load(&c)?;
        let mut states = Vec::new();
        for i in 0..g.num_hidden_layers + g.mtp_num_hidden_layers {
            let lex = if g.ple_layer_ids.contains(&(i + 1)) {
                Some(PlainNgrams::load(
                    &c,
                    &format!("model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding"),
                    g.eos_token_id,
                    g.heads_per_ngram,
                    g.ple_embed_dim as usize,
                )?)
            } else {
                None
            };
            let bank = if c.modules.is_empty() {
                let prefix = if i < g.num_hidden_layers {
                    format!("model.language_model.layers.{i}.mlp.experts")
                } else {
                    "mtp.layers.0.mlp.experts".into()
                };
                Some(ExpertBank::from_tensors(
                    &c.tensors,
                    &prefix,
                    g.num_experts as usize,
                    g.hidden_size as usize,
                    g.moe_intermediate_size as usize,
                )?)
            } else {
                None
            };
            states.push(State {
                bank,
                lex,
                ..State::default()
            });
        }
        let embed = c
            .tensors
            .get("model.language_model.embed_tokens.weight")
            .context("missing Flash embeddings")?;
        ensure!(
            embed.dtype == "BF16" && embed.shape == [g.vocab_size as usize, g.hidden_size as usize],
            "invalid original Flash embedding"
        );
        crate::array::set_default_cache_limit(512 << 20)?;
        Ok(Self {
            c,
            g,
            states,
            offset: 0,
        })
    }
    pub fn reset(&mut self) {
        for state in &mut self.states {
            let mut lex = state.lex.take();
            if let Some(row) = &mut lex {
                row.reset()
            };
            *state = State {
                bank: state.bank.take(),
                lex,
                ..State::default()
            };
        }
        self.offset = 0;
    }
    pub fn context_limit(&self) -> i32 {
        self.g.max_position_embeddings
    }
    pub(crate) fn layout(&self) -> Layout {
        self.g.layout()
    }
    fn embedding(&self, tokens: &[u32]) -> Result<Array> {
        use std::os::unix::fs::FileExt;
        let info = &self.c.tensors["model.language_model.embed_tokens.weight"];
        let (file, base) = info.source()?;
        let width = self.g.hidden_size;
        let stride = u64::try_from(width)? * 2;
        let mut bytes = vec![
            0;
            tokens
                .len()
                .checked_mul(stride as usize)
                .context("Flash embedding size overflow")?
        ];
        for (&token, row) in tokens.iter().zip(bytes.chunks_exact_mut(stride as usize)) {
            let offset = crate::flash_support::row_offset(
                base,
                u64::from(token),
                self.g.vocab_size as u64,
                stride,
            )
            .context("Flash token outside embedding table")?;
            file.read_exact_at(row, offset)?;
        }
        Array::from_bytes(
            &bytes,
            &[i32::try_from(tokens.len())?, width],
            Dtype::BFloat16,
        )?
        .astype(Dtype::Float32)
    }
    fn block(
        &mut self,
        tokens: &[u32],
        next: &[u32],
        mut capture: Option<&mut CaptureFile>,
        head: bool,
    ) -> Result<Option<Array>> {
        let n = i32::try_from(tokens.len())?;
        let end = self
            .offset
            .checked_add(n)
            .context("Flash positions overflow")?;
        ensure!(
            n > 0 && end <= self.context_limit() && next.len() <= tokens.len(),
            "invalid Flash input length/context"
        );
        let g = &self.g;
        let mut streams = self
            .embedding(tokens)?
            .reshape(&[n, 1, g.hidden_size])?
            .broadcast_to(&[n, g.hc_count, g.hidden_size])?
            .reshape(&[n, g.width()])?;
        let root = LayerWeights {
            c: &self.c,
            prefix: String::new(),
            g,
        };
        for i in 0..g.num_hidden_layers {
            let w = LayerWeights {
                c: &self.c,
                prefix: format!("model.language_model.layers.{i}"),
                g,
            };
            let state = &mut self.states[i];
            if let Some(lex) = &mut state.lex {
                streams = w.ple(&streams, tokens, lex, &mut state.lex_history)?;
            }
            streams = w.layer(
                &streams,
                state,
                i,
                &g.layer_types[i],
                self.offset,
                capture.as_deref_mut(),
            )?;
        }
        if g.mtp_num_hidden_layers == 1 && capture.is_some() && !next.is_empty() {
            // The draft position t uses target streams at t and the actual token at t+1.
            let rows = i32::try_from(next.len())?;
            let embed = self.embedding(next)?;
            let tok = root.norm(
                "mtp.pre_fc_norm_embedding.weight",
                &embed,
                g.hidden_size,
                1,
                true,
            )?;
            let hidden = root
                .norm(
                    "mtp.pre_fc_norm_hidden.weight",
                    &streams.slice(0, 0, rows)?,
                    g.width(),
                    1,
                    true,
                )?
                .reshape(&[rows, g.hc_count, g.hidden_size])?;
            let blended = root
                .linear("mtp.fc_hidden", &hidden, g.hidden_size)?
                .add(
                    &root
                        .linear("mtp.fc_embedding", &tok, g.hidden_size)?
                        .reshape(&[rows, 1, g.hidden_size])?,
                )?
                .reshape(&[rows, g.width()])?;
            let w = LayerWeights {
                c: &self.c,
                prefix: "mtp.layers.0".to_owned(),
                g,
            };
            w.layer(
                &blended,
                &mut self.states[g.num_hidden_layers],
                g.num_hidden_layers,
                "full_attention",
                self.offset,
                capture,
            )?
            .eval()?;
        }
        self.offset = end;
        if !head {
            return Ok(None);
        }
        let (hidden, _) = root.hc(
            "model.language_model.hyper_connection_mixer",
            &streams,
            false,
        )?;
        Ok(Some(
            root.linear("lm_head", &hidden, g.vocab_size)?
                .astype(Dtype::Float32)?,
        ))
    }
    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<Array> {
        ensure!(!tokens.is_empty(), "empty Flash input");
        let result = (|| {
            let mut tail = None;
            for (i, chunk) in tokens.chunks(128).enumerate() {
                if let Some(y) = self.block(chunk, &[], None, (i + 1) * 128 >= tokens.len())? {
                    let n = y.shape()[0];
                    tail = Some(y.slice(0, n - 1, n)?);
                }
            }
            tail.context("missing Flash logits")
        })();
        if result.is_err() {
            self.reset();
        }
        result
    }
    pub(crate) fn logits(&mut self, tokens: &[u32]) -> Result<Array> {
        let mut outputs = Vec::new();
        for chunk in tokens.chunks(128) {
            outputs.push(
                self.block(chunk, &[], None, true)?
                    .context("missing Flash logits")?,
            );
        }
        Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)
    }
    pub(crate) fn capture(&mut self, tokens: &[u32], file: &mut CaptureFile) -> Result<()> {
        self.reset();
        for start in (0..tokens.len()).step_by(128) {
            let end = start.saturating_add(128).min(tokens.len());
            let next = crate::flash_calibration::next_token_range(start, end, tokens.len())
                .context("invalid Flash calibration sequence")?;
            self.block(&tokens[start..end], &tokens[next], Some(file), false)?;
        }
        Ok(())
    }
}
impl LayerWeights<'_> {
    fn layer(
        &self,
        streams: &Array,
        state: &mut State,
        index: usize,
        kind: &str,
        offset: i32,
        capture: Option<&mut CaptureFile>,
    ) -> Result<Array> {
        let (x, gate) = self.hc("attn_hyper_connection", streams, true)?;
        let branch = if kind == "linear_attention" {
            self.gdn(&x, state)?
        } else {
            self.qsa(&x, state, offset)?
        };
        let residual = self.write_hc(streams, &branch, gate)?;
        let (x, gate) = self.hc("mlp_hyper_connection", &residual, true)?;
        let y = self.write_hc(
            &residual,
            &self.moe(&x, index, state.bank.as_ref(), capture)?,
            gate,
        )?;
        y.eval()?;
        Ok(y)
    }
}
