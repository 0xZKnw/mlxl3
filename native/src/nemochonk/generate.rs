//! Short-context, single-sequence text path. The default prompt path uses
//! the decode step. Numeric block sizes keep a scalar-shape suffix.
//! Exact prefill finishes the whole prompt before the next decode step.
use super::{experts::relu2, tekken::Tekken, *};
use crate::{
    array::{self, Array, Dtype::Float32},
    checkpoint::{self, Checkpoint},
    linear::{Exl3Linear, checkpoint_array},
};
use std::{collections::HashMap, time::Instant};

include!("embeddings.rs");
include!("prefill_shard.rs");
include!("prefill.rs");
include!("prefill_exact.rs");
include!("prefill_suffix.rs");
include!("prefill_cache.rs");

struct Weights {
    checkpoint: Checkpoint,
    embeddings: NanoEmbeddings,
    nano_shards: Vec<std::cell::OnceCell<NanoShard>>,
    exact_expert_layout: bool,
    projections: HashMap<String, Exl3Linear>,
    tensors: HashMap<String, Array>,
}

impl Weights {
    fn load(checkpoint: Checkpoint) -> Result<Self> {
        ensure!(
            checkpoint.model_type == "mistral_large5",
            "expected Mistral Large 5"
        );
        let embeddings = NanoEmbeddings::load(&checkpoint)?;
        let mut projections = HashMap::new();
        let mut tensors = HashMap::new();
        for prefix in &checkpoint.modules {
            let marker = checkpoint
                .tensors
                .get(&format!("{prefix}.mcg"))
                .with_context(|| format!("missing MCG marker for {prefix}"))?;
            ensure!(
                marker.dtype == "I32"
                    && marker.shape.is_empty()
                    && marker.read_bytes()? == 0xcbac1fedu32.to_le_bytes()
                    && !checkpoint.tensors.contains_key(&format!("{prefix}.mul1")),
                "expected EXL3 MCG at {prefix}"
            );
            if !prefix.contains(".experts.") {
                projections.insert(
                    prefix.clone(),
                    Exl3Linear::from_checkpoint(&checkpoint, prefix)?,
                );
            }
        }
        let exact_expert_layout = nano_expert_banks(&checkpoint.tensors);
        for name in checkpoint.tensors.keys() {
            if name.contains(".experts.") {
                continue;
            }
            if name == NANO_EMBEDDINGS
                || name.contains(".indexer.")
                || [".trellis", ".suh", ".svh", ".mcg"]
                    .iter()
                    .any(|s| name.ends_with(s))
            {
                continue;
            }
            let a = checkpoint_array(&checkpoint, name)?.astype(Float32)?;
            a.eval()?;
            tensors.insert(name.clone(), a);
        }
        Ok(Self {
            checkpoint,
            embeddings,
            exact_expert_layout,
            nano_shards: (0..PATTERN.len())
                .map(|_| std::cell::OnceCell::new())
                .collect(),
            projections,
            tensors,
        })
    }

    fn tensor(&self, key: &str) -> Result<&Array> {
        self.tensors
            .get(key)
            .with_context(|| format!("missing {key}"))
    }

    fn project(&self, key: &str, x: &Array) -> Result<Array> {
        let p = self
            .projections
            .get(key)
            .with_context(|| format!("missing projection {key}"))?;
        project(p, x).with_context(|| format!("projection {key}"))
    }

    fn dense(&self, key: &str, x: &Array) -> Result<Array> {
        x.matmul(&self.tensor(key)?.transpose(&[1, 0])?)
    }

    fn read(&self, streams: &Array, reader: &str, norm: &str) -> Result<Array> {
        let mix = self
            .tensor(reader)?
            .sigmoid()?
            .reshape(&[1, 3])?
            .matmul(streams)?;
        mix.rms_norm(self.tensor(norm)?, 1e-5)
    }

    fn writer_coefficients(&self, p: &str) -> Result<(Array, Array)> {
        let write = self
            .tensor(&format!("{p}_connection.writer.write_logit"))?
            .sigmoid()?
            .scalar_mul(2.)?
            .reshape(&[3, 1])?;
        let keep = self
            .tensor(&format!("{p}_connection.writer.discount.retention_logit"))?
            .negative()?
            .sigmoid()?
            .scalar_mul(-0.1)?
            .scalar_add(1.)?
            .reshape(&[3, 1])?;
        Ok((keep, write))
    }

    fn write(&self, streams: &Array, p: &str, y: &Array) -> Result<Array> {
        let (keep, write) = self.writer_coefficients(p)?;
        streams.mul(&keep)?.add(&write.mul(y)?)
    }

    fn ffn(&self, p: &str, x: &Array) -> Result<Array> {
        let h = self.project(&format!("{p}.w1"), x)?;
        self.project(&format!("{p}.w2"), &relu2(&h, false)?)
    }

    fn routed(&self, p: &str, shortcut: &Array) -> Result<Array> {
        let scores = self
            .dense(&format!("{p}.gate.weight"), shortcut)?
            .sigmoid()?
            .to_f32()?;
        let bias = self.tensor(&format!("{p}.router_biases"))?.to_f32()?;
        let (ids, weights) = route(&scores, &bias).with_context(|| format!("route {p}"))?;
        let latent = self.project(&format!("{p}.routed_expert_down_proj"), shortcut)?;
        let mut outputs = Vec::with_capacity(TOP);
        for id in ids {
            // The individual trellises select K independently, including mixed
            // K1/K2 W2 within one layer. The eight tensors need not be adjacent.
            let expert = |w| {
                Exl3Linear::from_checkpoint(&self.checkpoint, &format!("{p}.experts.{id}.w{w}"))
            };
            let h = project(&expert(1)?, &latent)?;
            outputs.push(project(&expert(2)?, &relu2(&h, true)?)?);
        }
        let mixed = Array::from_f32(&weights, &[1, TOP as i32])?
            .matmul(&Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?)?
            .rms_norm(
                self.tensor(&format!("{p}.routed_expert_norm.weight"))?,
                1e-5,
            )?;
        self.project(&format!("{p}.routed_expert_up_proj"), &mixed)
    }
}

fn project(p: &Exl3Linear, x: &Array) -> Result<Array> {
    p.forward(&x.astype(crate::array::Dtype::Float16)?)?
        .astype(Float32)
}

#[derive(Default)]
struct Mixer {
    history: [Option<Array>; 3],
    state: Option<Array>,
    kv: Option<(Array, Array)>,
}

fn conv(history: &mut Option<Array>, x: &Array, weight: &Array, defer: bool) -> Result<Array> {
    let channels = x.shape()[1];
    let old = match history.take() {
        Some(old) => old,
        None => Array::zeros_dtype(&[3, channels], Float32)?,
    };
    let window = Array::concatenate(&[&old, x], 0)?;
    let next = window.slice(0, 1, 4)?;
    if !defer {
        next.eval()?;
    }
    *history = Some(next);
    window
        .mul(&weight.transpose(&[1, 0])?)?
        .sum(0, false)?
        .silu()
}

fn unit(x: &Array) -> Result<Array> {
    x.mul(&x.mul(x)?.sum(-1, true)?.scalar_add(1e-6)?.rsqrt()?)
}

// State layout [head, key, value]. Decay once per token, read after
// all three ordered Householder updates (Mistral gdp.py).
fn delta(
    mut state: Array,
    q: &Array,
    k: &Array,
    v: &Array,
    beta: &Array,
) -> Result<(Array, Array)> {
    for j in 0..3 {
        let key = k.slice(1, j, j + 1)?;
        let error = v.slice(1, j, j + 1)?.sub(&key.matmul(&state)?)?;
        let correction =
            key.transpose(&[0, 2, 1])?
                .matmul(&error.mul(&beta.slice(1, j, j + 1)?)?)?;
        state = state.add(&correction)?;
    }
    let y = q.matmul(&state)?.scalar_mul(1. / 128f32.sqrt())?;
    Ok((state, y))
}

struct GdpRow {
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    decay: Array,
}

impl Mixer {
    fn gdp_row(&mut self, w: &Weights, p: &str, x: &Array, defer: bool) -> Result<GdpRow> {
        let mut filtered = |i: usize, name: &str| {
            let a = w.project(&format!("{p}.w{name}"), x)?;
            conv(
                &mut self.history[i],
                &a,
                w.tensor(&format!("{p}.{name}_conv1d.weight"))?,
                defer,
            )
        };
        let q = unit(&filtered(0, "q")?.reshape(&[24, 1, 128])?)?;
        let k = unit(&filtered(1, "k")?.reshape(&[24, 3, 128])?)?;
        let v = filtered(2, "v")?.reshape(&[24, 3, 64])?;
        let beta = w
            .dense(&format!("{p}.w_beta.weight"), x)?
            .sigmoid()?
            .reshape(&[24, 3, 1])?;
        let d = w
            .dense(&format!("{p}.w_decay.weight"), x)?
            .add(w.tensor(&format!("{p}.decay.dt_bias"))?)?;
        // softplus(d) = max(d,0) + log(1 + exp(-abs(d)))
        let positive = d.maximum(&Array::from_f32(&[0.], &[1])?)?;
        let dt = positive.add(&d.minimum(&d.negative()?)?.exp()?.scalar_add(1.)?.log()?)?;
        let decay = w
            .tensor(&format!("{p}.decay.A_log"))?
            .exp()?
            .mul(&dt)?
            .negative()?
            .exp()?
            .reshape(&[24, 1, 1])?;
        Ok(GdpRow {
            q,
            k,
            v,
            beta,
            decay,
        })
    }

    fn gdp(&mut self, w: &Weights, p: &str, x: &Array, defer: bool) -> Result<Array> {
        let GdpRow {
            q,
            k,
            v,
            beta,
            decay,
        } = self.gdp_row(w, p, x, defer)?;
        let state = match self.state.take() {
            Some(s) => s.mul(&decay)?,
            None => Array::zeros_dtype(&[24, 128, 64], Float32)?,
        };
        let (state, y) = delta(state, &q, &k, &v, &beta)?;
        if !defer {
            state.eval()?;
        }
        self.state = Some(state);
        Self::gdp_output(w, p, x, &y)
    }

    fn gdp_output(w: &Weights, p: &str, x: &Array, y: &Array) -> Result<Array> {
        let gate = w.project(&format!("{p}.wo_gate"), x)?.silu()?;
        let gated = y
            .reshape(&[1, 1536])?
            .mul(&gate)?
            .reshape(&[24, 64])?
            .rms_norm_without_weight(1e-5)?
            .reshape(&[1, 1536])?
            .mul(w.tensor(&format!("{p}.o_norm.weight"))?)?;
        w.project(&format!("{p}.wo"), &gated)
    }

    fn mqa(&mut self, w: &Weights, p: &str, x: &Array) -> Result<Array> {
        let q = w.project(&format!("{p}.wq"), x)?.reshape(&[16, 256])?;
        let mut k = w.project(&format!("{p}.wk"), x)?;
        let mut v = w.project(&format!("{p}.wv"), x)?;
        if let Some((old_k, old_v)) = self.kv.take() {
            k = Array::concatenate(&[&old_k, &k], 0)?;
            v = Array::concatenate(&[&old_v, &v], 0)?;
        }
        let a = q
            .matmul(&k.transpose(&[1, 0])?)?
            .scalar_mul(1. / 16.)?
            .softmax_precise()?;
        let y = a.matmul(&v)?.reshape(&[1, 4096])?;
        self.kv = Some((k, v));
        w.project(&format!("{p}.wo"), &y)
    }
}

fn step(w: &Weights, mixers: &mut [Mixer], token: usize) -> Result<Array> {
    let mut streams = w.embeddings.rows(&[token])?.broadcast_to(&[3, 3072])?;
    for (i, symbol) in PATTERN.bytes().enumerate() {
        if symbol == b'E' {
            continue;
        }
        let p = format!("layers.{i}");
        let input = |part: &str, streams: &Array| {
            w.read(
                streams,
                &format!("{p}.{part}_connection.reader.read_logit"),
                &format!("{p}.{part}_norm.weight"),
            )
        };
        if symbol == b'-' {
            let y = w.ffn(&format!("{p}.ffn.ffn"), &input("ffn", &streams)?)?;
            streams = w.write(&streams, &format!("{p}.ffn"), &y)?;
        } else {
            let x = input("attention", &streams)?;
            let attn = format!("{p}.attention");
            let y = if symbol == b'M' {
                mixers[i].gdp(w, &attn, &x, false)?
            } else {
                mixers[i].mqa(w, &attn, &x)?
            };
            let updated = w.write(&streams, &attn, &y)?;
            streams = if PATTERN.as_bytes().get(i + 1) == Some(&b'E') {
                let shortcut = w.read(
                    &streams,
                    &format!("{p}.shortcut_moe_reader.read_logit"),
                    &format!("{p}.shortcut_moe_pre_norm.weight"),
                )?;
                let shared = w.ffn(&format!("{p}.shared_experts"), &input("ffn", &updated)?)?;
                let combined = shared.add(&w.routed(&p, &shortcut)?)?;
                w.write(&updated, &format!("{p}.ffn"), &combined)?
            } else {
                updated
            };
        }
        streams
            .eval()
            .with_context(|| format!("evaluating layer {i}"))?;
    }
    w.read(&streams, "wide_residual_readout.read_logit", "norm.weight")
}

fn greedy(logits: &[f32]) -> Result<usize> {
    ensure!(
        logits.len() == 262144 && logits.iter().all(|v| v.is_finite()),
        "invalid NemoChonk logits"
    );
    Ok((1..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best }))
}

pub fn generate(
    path: &Path,
    prompt: &str,
    max_tokens: usize,
    raw: bool,
    think: bool,
    emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<Value> {
    let start = Instant::now();
    ensure!(
        (1..2048).contains(&max_tokens),
        "invalid token budget: use 1..2047"
    );
    let model = TextModel::load(checkpoint::inspect(path)?)?;
    let mut ids = model.tokenizer.encode(prompt, raw)?;
    if !raw && !think {
        ids.extend([34, 35]);
    }
    let load_s = start.elapsed().as_secs_f64();
    let mut stats = model.decode(
        &ids,
        max_tokens,
        &std::sync::atomic::AtomicBool::new(false),
        |values| greedy(&values),
        emit,
    )?;
    stats["load_s"] = json!(load_s);
    Ok(stats)
}

pub struct TextModel {
    tokenizer: Tekken,
    weights: Weights,
    prefix: Option<std::cell::Cell<Option<NanoPrefix>>>,
}

impl TextModel {
    pub fn load(checkpoint: Checkpoint) -> Result<Self> {
        let path = &checkpoint.path;
        let params: Value = serde_json::from_slice(&fs::read(path.join("params.json"))?)?;
        check_params(&params)?;
        ensure!(
            params["dsa"]["topk"] == 2048
                && params["gdp"]["num_householder"] == 3
                && params["n_heads"] == 16,
            "unsupported attention configuration"
        );
        let tokenizer = Tekken::load(path)?;
        array::set_default_cache_limit(512 << 20)?;
        Ok(Self {
            tokenizer,
            weights: Weights::load(checkpoint)?,
            prefix: None,
        })
    }

    /// Allow a single local Desktop session to resume its last full input
    /// blocks. The CLI and standalone model users stay stateless by default.
    pub fn with_prefix_reuse(mut self) -> Self {
        self.prefix = Some(std::cell::Cell::new(None));
        self
    }

    pub fn conversation(&self, messages: &[Value]) -> Result<Vec<usize>> {
        self.tokenizer.conversation(messages)
    }

    pub fn decode(
        &self,
        ids: &[usize],
        max_tokens: usize,
        cancelled: &std::sync::atomic::AtomicBool,
        choose: impl FnMut(Vec<f32>) -> Result<usize>,
        emit: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<Value> {
        let setting = std::env::var("TRELLIS_NANO_BLOCK").unwrap_or_else(|_| "0".into());
        let block = NanoPrefill::parse(&setting)?;
        self.decode_with_block(ids, max_tokens, cancelled, block, choose, emit)
    }

    fn decode_with_block(
        &self,
        ids: &[usize],
        max_tokens: usize,
        cancelled: &std::sync::atomic::AtomicBool,
        mode: NanoPrefill,
        mut choose: impl FnMut(Vec<f32>) -> Result<usize>,
        mut emit: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<Value> {
        let check = || -> Result<()> {
            ensure!(
                !cancelled.load(std::sync::atomic::Ordering::Relaxed),
                "generation cancelled"
            );
            Ok(())
        };
        ensure!(
            short_context(ids.len(), max_tokens) && ids.iter().all(|&id| id < 262144),
            "prompt plus output must fit 2048 tokens"
        );
        let w = &self.weights;
        let loaded = Instant::now();
        let requested_exact = mode == NanoPrefill::Exact;
        let mode = match mode {
            NanoPrefill::Exact
                if ids.len() == 1
                    || !w.exact_expert_layout
                    || !w.exact_input_shapes()
                    || !array::is_m5_gpu()?
                    || !w.projections.iter().all(|(name, projection)| {
                        name == "output"
                            || name.contains(".indexer.")
                            || projection.supports_nano_exact()
                    })
                    || !Exl3Linear::nano_hybrid_available()
                    || !use_nano_gdp(true) =>
            {
                NanoPrefill::Blocks(0)
            }
            NanoPrefill::Blocks(n) if n > 0 && !array::supports_exl3_tensor_ops()? => {
                NanoPrefill::Blocks(0)
            }
            m => m,
        };

        let mut token = ids[0];
        // Exact and sequential requests never consume the approximate block cache.
        let size = match mode {
            NanoPrefill::Blocks(n) => n,
            NanoPrefill::Exact => 0,
        };
        // A short scalar suffix keeps the readout close to single-token decode.
        let tail = if ids.len() < 32 { 4 } else { 8 };
        let batched = nano_prefix(ids.len(), size, tail);
        // A failed or cancelled turn must never publish partially updated state.
        let boundary = if self.prefix.is_some() {
            nano_checkpoint_end(batched, size)
        } else {
            0
        };
        let saved = self
            .prefix
            .as_ref()
            .and_then(std::cell::Cell::take)
            .filter(|entry| entry.matches(&ids[..boundary]));
        let (offset, mut mixers) = match saved {
            Some(entry) => (entry.ids.len(), entry.mixers),
            None => (0, (0..PATTERN.len()).map(|_| Mixer::default()).collect()),
        };
        let mut pending = if boundary > 0 {
            check()?;
            Some(NanoPrefix::capture(&ids[..boundary], &mixers)?)
        } else {
            None
        };
        let mut prompt_output = if mode == NanoPrefill::Exact {
            let _staging = NanoStaging;
            Some(prefill_exact(w, &mut mixers, ids, &check)?)
        } else if batched > 0 {
            // Held states at offset are already the snapshot when the user
            // appended less than one full block. Otherwise update each layer
            // at its last complete block before advancing to the remainder.
            let fresh = &ids[offset..batched];
            {
                let _staging = NanoStaging;
                if size == 128 {
                    if !fresh.is_empty() {
                        prefill_span(w, &mut mixers, fresh, pending.as_mut(), &check)?;
                    }
                } else {
                    for part in fresh.chunks(size) {
                        prefill_span(w, &mut mixers, part, None, &check)?;
                    }
                }
            }
            Some(prefill_suffix(w, &mut mixers, &ids[batched..], &check)?)
        } else {
            for &next in &ids[1..] {
                check()?;
                step(w, &mut mixers, token)?.eval()?;
                token = next;
            }
            None
        };
        let mut output = Vec::new();
        let mut first = None;
        let mut last = None;
        for _ in 0..max_tokens {
            check()?;
            let hidden = match prompt_output.take() {
                Some(first) => first,
                None => step(w, &mut mixers, token)?,
            };
            let logits = w.project("output", &hidden)?.to_f32()?;
            ensure!(
                logits.len() == 262144 && logits.iter().all(|v| v.is_finite()),
                "invalid NemoChonk logits"
            );
            token = choose(logits)?;
            check()?;
            if token == 2 {
                break;
            }
            output.push(token);
            emit(self.tokenizer.bytes(token)?)?;
            let now = Instant::now();
            first.get_or_insert(now);
            last = Some(now);
        }
        let decode = first
            .zip(last)
            .map(|(start, end)| (end - start).as_secs_f64());
        let rate = decode
            .filter(|&s| s > 0. && output.len() > 1)
            .map(|s| (output.len() - 1) as f64 / s);
        if let Some(slot) = &self.prefix {
            check()?;
            slot.set(pending);
        }
        let mut stats = json!({"prompt_tokens":ids.len(),"tokens":output.len(),
        "first_token_s":first.map(|t|(t-loaded).as_secs_f64()),"decode_s":decode,
        "decode_tok_s":rate,"ids":output,"eos":token==2});
        if requested_exact {
            stats["prefill_mode"] = json!(if mode == NanoPrefill::Exact {
                "exact"
            } else {
                "sequential"
            });
        }
        Ok(stats)
    }
}

#[test]
fn logits_must_be_complete_and_finite() {
    let mut logits = vec![-1.; 262144];
    assert!(greedy(&logits[1..]).is_err());
    logits[13125] = 3.;
    logits[262143] = 3.;
    assert_eq!(greedy(&logits).unwrap(), 13125);
    logits[10] = f32::NAN;
    assert!(greedy(&logits).is_err());
}

#[test]
#[ignore = "requires a physical Apple GPU"]
fn ordered_updates_and_causal_conv() -> Result<()> {
    // Three writes to the same key: 0 -> 4 -> 6 -> 5. The second row
    // is orthogonal to that key and must survive the entire step.
    let a = Array::from_f32;
    let (state, y) = delta(
        a(&[0., 9.], &[1, 2, 1])?,
        &a(&[1., 1.], &[1, 1, 2])?,
        &a(&[1., 0., 1., 0., 1., 0.], &[1, 3, 2])?,
        &a(&[4., 8., 2.], &[1, 3, 1])?,
        &a(&[1., 0.5, 0.25], &[1, 3, 1])?,
    )?;
    assert_eq!(state.to_f32()?, [5., 9.]);
    assert!((y.to_f32()?[0] - 14. / 128f32.sqrt()).abs() < 1e-6);
    let mut history = None;
    let kernel = a(&[0., 0., 1., -1.], &[1, 4])?;
    for (x, expected) in [(1., -1f32), (3., -2.), (2., 1.)] {
        let y = conv(&mut history, &a(&[x], &[1, 1])?, &kernel, false)?.to_f32()?;
        assert_eq!(y.len(), 1);
        assert!((y[0] - expected / (1. + (-expected).exp())).abs() < 1e-5);
    }
    Ok(())
}
