//! Depth-one verification. Share fixed weights across the confirmed input and
//! the proposed input. Keep the two causal trajectories separate at each layer.
use super::*;

type Rows = [Array; 2];
pub(super) type Readout = (Vec<f32>, bool, Array);

fn join([a, b]: &Rows) -> Result<Array> {
    Array::concatenate(&[a, b], 0)
}

fn split(x: &Array) -> Result<Rows> {
    Ok([x.slice(0, 0, 1)?, x.slice(0, 1, 2)?])
}

fn two(mut f: impl FnMut(usize) -> Result<Array>) -> Result<Rows> {
    Ok([f(0)?, f(1)?])
}

impl Weights {
    fn pair(&self, key: &str, x: &Array) -> Result<Array> {
        self.window
            .get(key)
            .with_context(|| format!("missing paired projection {key}"))?
            .forward(x)
    }

    fn pair_ffn(&self, p: &str, x: &Rows) -> Result<Rows> {
        let h = self.pair(&format!("{p}.w1"), &join(x)?)?;
        split(&self.pair(&format!("{p}.w2"), &relu2(&h, false)?)?)
    }
}

impl Mixer {
    fn pair_attention(
        &mut self,
        w: &Weights,
        p: &str,
        x: &Rows,
        gdp: bool,
    ) -> Result<(Rows, Self)> {
        let both = join(x)?;
        let project = |key| split(&w.pair(&format!("{p}.w{key}"), &both)?);
        let [q0, q1] = project("q")?;
        let [k0, k1] = project("k")?;
        let [v0, v1] = project("v")?;
        let (y, tail) = if gdp {
            let [g0, g1] = project("o_gate")?;
            let a = self.gdp_row(w, p, &x[0], [q0, k0, v0, g0], false)?;
            let mut next = self.snapshot()?;
            let b = next.gdp_row(w, p, &x[1], [q1, k1, v1, g1], false)?;
            ([a, b], next)
        } else {
            let row = |m: &mut Self, q: Array, k: Array, v: Array| {
                m.mqa_row(
                    q.reshape(&[16, 256])?,
                    k.astype(Dtype::Float16)?,
                    v.astype(Dtype::Float16)?,
                )
            };
            let a = row(self, q0, k0, v0)?;
            let mut next = self.snapshot()?;
            let b = row(&mut next, q1, k1, v1)?;
            ([a, b], next)
        };
        Ok((split(&w.pair(&format!("{p}.wo"), &join(&y)?)?)?, tail))
    }
}

fn moe(
    w: &Weights,
    p: &str,
    cache: &mut Cache,
    shared: Rows,
    shortcut: Rows,
    scores: Rows,
) -> Result<(Rows, grouped::Pending)> {
    let latent = w.pair(&format!("{p}.routed_expert_down_proj"), &join(&shortcut)?)?;
    Array::async_eval_all(&[&shared[0], &shared[1], &latent])?;
    let bias = w.router_bias.get(p).context("missing router bias")?;
    let (a, wa) = route(&scores[0].to_f32()?, bias)?;
    let (b, wb) = route(&scores[1].to_f32()?, bias)?;
    cache.early_submissions += 1;
    let ([first, second], pending) = cache.window(w, p, &latent, a, b)?;
    let norm = w.tensor(&format!("{p}.routed_expert_norm.weight"))?;
    let mix = |weights: &[f32], outputs: &Array| {
        Array::from_f32(weights, &[1, TOP as i32])?
            .matmul(outputs)?
            .rms_norm(norm, 1e-5)
    };
    let mixed = join(&[mix(&wa, &first)?, mix(&wb, &second)?])?;
    let routed = split(&w.pair(&format!("{p}.routed_expert_up_proj"), &mixed)?)?;
    Ok((two(|i| shared[i].add(&routed[i]))?, pending))
}

pub(super) struct Window {
    pub(super) first: Readout,
    pub(super) bonus: Option<Readout>,
    pub(super) winner: usize,
}

struct Pair {
    streams: Rows,
    staged: Vec<(usize, Mixer, Option<grouped::Pending>)>,
}

impl Pair {
    fn commit(self, mixers: &mut [Mixer], limit: u64) -> Result<Rows> {
        for (i, mut tail, pending) in self.staged {
            std::mem::swap(&mut tail.cache, &mut mixers[i].cache);
            if let Some(pending) = pending {
                tail.cache.commit(pending, limit)?;
            }
            mixers[i] = tail;
        }
        Ok(self.streams)
    }
}

fn body(w: &Weights, mixers: &mut [Mixer], tokens: [usize; 2]) -> Result<Pair> {
    let mut streams = two(|i| w.embedding(tokens[i])?.broadcast_to(&[3, 3072]))?;
    let mut staged = Vec::new();
    for (i, symbol) in PATTERN.bytes().take(PATTERN.len() - 1).enumerate() {
        if symbol == b'E' {
            continue;
        }
        let p = format!("layers.{i}");
        let input = |part: &str, rows: &Rows| {
            let reader = format!("{p}.{part}_connection.reader.read_logit");
            let norm = format!("{p}.{part}_norm.weight");
            two(|r| w.read(&rows[r], &reader, &norm))
        };
        let ffn = format!("{p}.ffn");
        if symbol == b'-' {
            let y = w.pair_ffn(&format!("{ffn}.ffn"), &input("ffn", &streams)?)?;
            streams = two(|r| w.write(&streams[r], &ffn, &y[r]))?;
            continue;
        }
        let shortcut = if PATTERN.as_bytes()[i + 1] == b'E' {
            let x = two(|r| {
                w.read(
                    &streams[r],
                    &format!("{p}.shortcut_moe_reader.read_logit"),
                    &format!("{p}.shortcut_moe_pre_norm.weight"),
                )
            })?;
            let scores = two(|r| w.dense(&format!("{p}.gate.weight"), &x[r])?.sigmoid())?;
            Array::async_eval_all(&[&scores[0], &scores[1]])?;
            Some((x, scores))
        } else {
            None
        };
        let attn = format!("{p}.attention");
        let (y, tail) =
            mixers[i].pair_attention(w, &attn, &input("attention", &streams)?, symbol == b'M')?;
        streams = two(|r| w.write(&streams[r], &attn, &y[r]))?;
        let pending = if let Some((x, scores)) = shortcut {
            let shared = w.pair_ffn(&format!("{p}.shared_experts"), &input("ffn", &streams)?)?;
            let (combined, pending) = moe(w, &p, &mut mixers[i].cache, shared, x, scores)?;
            streams = two(|r| w.write(&streams[r], &ffn, &combined[r]))?;
            Some(pending)
        } else {
            None
        };
        staged.push((i, tail, pending));
    }
    Ok(Pair { streams, staged })
}

pub(super) fn prefill(w: &Weights, mixers: &mut [Mixer], tokens: [usize; 2]) -> Result<Rows> {
    body(w, mixers, tokens)?.commit(mixers, w.layer_limit)
}

pub(super) fn run(
    w: &Weights,
    mixers: &mut [Mixer],
    token: usize,
    proposal: usize,
    remaining: usize,
) -> Result<Window> {
    ensure!(remaining >= 2 && proposal != 2, "invalid MTP window");
    let pair = body(w, mixers, [token, proposal])?;
    let streams = &pair.streams;
    let hidden = two(|r| readout(w, &streams[r], false))?;
    let output = w.pair("output", &join(&hidden)?)?;
    ensure!(output.shape() == [2, 262144], "invalid paired logits");
    let mut values = output.to_f32()?;
    ensure!(values.len() == 524288, "incomplete paired logits");
    let second = values.split_off(262144);
    // A nonfinite row gets the same isolated FP32 retry as scalar decode.
    // Never consume or retry logits for a rejected speculative row.
    let resolve = |r: usize, row: Vec<f32>| -> Result<Readout> {
        if row.iter().all(|v| v.is_finite()) {
            Ok((row, false, hidden[r].try_clone()?))
        } else {
            logits(w, &streams[r])
        }
    };
    let first = resolve(0, values)?;
    let winner = verify_draft(&first.0, proposal).context("invalid MTP verification")?;
    let bonus = if keep_second(remaining, proposal, winner) {
        let bonus = resolve(1, second)?;
        pair.commit(mixers, w.layer_limit)?;
        Some(bonus)
    } else {
        None
    };
    Ok(Window {
        first,
        bonus,
        winner,
    })
}
