// SPDX-License-Identifier: GPL-3.0-or-later
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NanoPrefill {
    Blocks(usize),
    Exact,
}

impl NanoPrefill {
    fn parse(value: &str) -> Result<Self> {
        if value == "exact" {
            return Ok(Self::Exact);
        }
        let size = value
            .parse::<usize>()
            .context("invalid TRELLIS_NANO_BLOCK")?;
        ensure!(
            size <= 128,
            "TRELLIS_NANO_BLOCK must be exact or in 0..=128"
        );
        Ok(Self::Blocks(size))
    }
}

include!("prefill_exact_ops.rs");
include!("prefill_transition.rs");
include!("transition_tests.rs");

impl Weights {
    // A broadcast across the three residual streams in a scalar step
    // must not silently become a broadcast across prompt positions.
    fn exact_input_shapes(&self) -> bool {
        for (i, symbol) in PATTERN.bytes().enumerate() {
            if symbol == b'E' {
                continue;
            }
            let key = format!("layers.{i}");
            let has = |part: &str, shape: &[i32]| {
                self.tensors
                    .get(&format!("{key}.{part}"))
                    .is_some_and(|a| a.shape() == shape)
            };
            let routed = PATTERN.as_bytes().get(i + 1) == Some(&b'E');
            if symbol == b'M'
                && !(has("attention.o_norm.weight", &[1536])
                    && has("attention.decay.A_log", &[24])
                    && has("attention.decay.dt_bias", &[24])
                    && has("attention.q_conv1d.weight", &[3072, 4])
                    && has("attention.k_conv1d.weight", &[9216, 4])
                    && has("attention.v_conv1d.weight", &[4608, 4])
                    && has("attention.w_beta.weight", &[72, 3072])
                    && has("attention.w_decay.weight", &[24, 3072]))
            {
                return false;
            }
            if symbol != b'-' && !has("attention_norm.weight", &[3072]) {
                return false;
            }
            if (symbol == b'-' || routed) && !has("ffn_norm.weight", &[3072]) {
                return false;
            }
            if routed
                && !(has("shortcut_moe_pre_norm.weight", &[3072])
                    && has("gate.weight", &[512, 3072])
                    && has("router_biases", &[512])
                    && has("routed_expert_norm.weight", &[768]))
            {
                return false;
            }
        }
        true
    }

    fn exact_dense(&self, key: &str, x: &Array) -> Result<Array> {
        nano_dense(x, self.tensor(key)?).with_context(|| format!("projection {key}"))
    }

    fn exact_project(&self, key: &str, x: &Array) -> Result<Array> {
        let p = self
            .projections
            .get(key)
            .with_context(|| format!("missing projection {key}"))?;
        p.forward_nano_exact(x)?.astype(Float32)
    }
}

include!("prefill_exact_mqa.rs");

impl Weights {
    fn exact_ffn(&self, p: &str, x: &Array) -> Result<Array> {
        let up = self
            .projections
            .get(&format!("{p}.w1"))
            .with_context(|| format!("missing {p}.w1"))?;
        let down = self
            .projections
            .get(&format!("{p}.w2"))
            .with_context(|| format!("missing {p}.w2"))?;
        if let Some(output) = up.forward_nano_ffn(down, x)? {
            return Ok(output);
        }
        let hidden = up.forward_nano_exact(x)?;
        down.forward_nano_exact(&relu2(&hidden, false)?)
    }

    fn exact_reader(&self, p: &str, part: &str) -> Result<(&Array, &Array)> {
        Ok((
            self.tensor(&format!("{p}.{part}_connection.reader.read_logit"))?,
            self.tensor(&format!("{p}.{part}_norm.weight"))?,
        ))
    }

    fn exact_routes(&self, p: &str, x: &Array) -> Result<PrefillRoute> {
        let probabilities = self
            .exact_dense(&format!("{p}.gate.weight"), x)?
            .sigmoid()?;
        let latent = self
            .exact_project(&format!("{p}.routed_expert_down_proj"), x)?
            .astype(array::Dtype::Float16)?;
        Array::async_eval_all(&[&probabilities, &latent])?;
        Ok(PrefillRoute {
            probabilities,
            latent,
        })
    }

    fn exact_experts(&self, i: usize, p: &str, route: PrefillRoute) -> Result<Array> {
        let [n @ 1..=2048, 512] = *route.probabilities.shape() else {
            anyhow::bail!("invalid exact router shape at {p}");
        };
        ensure!(
            route.latent.shape() == [n, 768],
            "invalid exact latent shape at {p}"
        );
        let bias = self.tensor(&format!("{p}.router_biases"))?.to_f32()?;
        let (ids, scores) = exact_route_rows(n as usize, &route.probabilities.to_f32()?, &bias)
            .with_context(|| format!("exact router at {p}"))?;
        let x = route.latent.to_f16_bits()?;
        let mixed = nano_products(self, i, &x, &ids, &scores, true)?;
        let normed = mixed.rms_norm(
            self.tensor(&format!("{p}.routed_expert_norm.weight"))?,
            1e-5,
        )?;
        self.exact_project(&format!("{p}.routed_expert_up_proj"), &normed)
    }
}

impl Mixer {
    fn exact_mqa(&mut self, w: &Weights, p: &str, x: &Array) -> Result<Array> {
        let [n @ 1..=2048, 3072] = *x.shape() else {
            anyhow::bail!("invalid exact MQA input");
        };
        let q = w
            .exact_project(&format!("{p}.wq"), x)?
            .reshape(&[n * 16, 256])?;
        let mut k = w.exact_project(&format!("{p}.wk"), x)?;
        let mut v = w.exact_project(&format!("{p}.wv"), x)?;
        if let Some((old_k, old_v)) = self.kv.take() {
            k = Array::concatenate(&[&old_k, &k], 0)?;
            v = Array::concatenate(&[&old_v, &v], 0)?;
        }
        let y = exact_attention(&q, &k, &v)?;
        self.kv = Some((k, v));
        w.exact_project(&format!("{p}.wo"), &y)
    }
}

// One layer at a time. Route the shortcut first, so that loading its
// experts overlaps the independent mixer and shared FFN on the GPU.
fn prefill_exact(
    w: &Weights,
    mixers: &mut [Mixer],
    ids: &[usize],
    check: &impl Fn() -> Result<()>,
) -> Result<Array> {
    ensure!(
        valid_nano_exact_rows(ids.len()) && mixers.len() == PATTERN.len(),
        "invalid exact prompt"
    );
    check()?;
    let embeddings = ids
        .chunks(128)
        .map(|part| w.embeddings.rows(part))
        .collect::<Result<Vec<_>>>()?;
    let n = ids.len() as i32;
    let streams = Array::concatenate(&embeddings.iter().collect::<Vec<_>>(), 0)?
        .reshape(&[n, 1, 3072])?
        .broadcast_to(&[n, 3, 3072])?;
    let input = w
        .read(
            &streams,
            "layers.0.attention_connection.reader.read_logit",
            "layers.0.attention_norm.weight",
        )?
        .reshape(&[n, 3072])?;
    let mut state = NanoTransition {
        streams,
        input,
        shortcut: None,
    };
    // Each E is the FFN branch of the mixer immediately before it. Its
    // shortcut reads the pre-attention streams, in parallel with attention.
    let mut layers = PATTERN
        .bytes()
        .enumerate()
        .filter(|&(_, kind)| kind != b'E')
        .peekable();
    while let Some((i, symbol)) = layers.next() {
        check()?;
        let p = format!("layers.{i}");
        let NanoTransition {
            mut streams,
            input,
            shortcut,
        } = state;
        let (writer, mut y, extra) = if symbol == b'-' {
            ("ffn", w.exact_ffn(&format!("{p}.ffn.ffn"), &input)?, None)
        } else {
            let route = shortcut
                .as_ref()
                .map(|x| w.exact_routes(&p, x))
                .transpose()?;
            let attn = format!("{p}.attention");
            let y = if symbol == b'M' {
                let mode = if i == 0 {
                    GdpMode::First(ids)
                } else {
                    GdpMode::Exact
                };
                mixers[i].gdp_rows(w, &attn, &input, mode)?
            } else {
                mixers[i].exact_mqa(w, &attn, &input)?
            };
            if let Some(route) = route {
                let (keep, write) = w.writer_coefficients(&attn)?;
                let updated = nano_write_read(
                    &streams,
                    &y,
                    None,
                    &keep,
                    &write,
                    w.exact_reader(&p, "ffn")?,
                    None,
                )?;
                streams = updated.streams;
                let shared = w.exact_ffn(&format!("{p}.shared_experts"), &updated.input)?;
                shared.async_eval()?;
                check()?;
                let experts = w.exact_experts(i, &p, route)?;
                ("ffn", shared, Some(experts))
            } else {
                ("attention", y, None)
            }
        };
        let (keep, write) = w.writer_coefficients(&format!("{p}.{writer}"))?;
        let Some(&(j, next)) = layers.peek() else {
            ensure!(
                i + 1 == PATTERN.len() && symbol == b'-' && extra.is_none(),
                "invalid Nano readout"
            );
            let last = nano_write(&streams, &y.reshape(&[1, 1, 3072])?, &keep, &write)?;
            return w.read(
                &last.reshape(&[3, 3072])?,
                "wide_residual_readout.read_logit",
                "norm.weight",
            );
        };
        // The last FFN has no temporal state. Only the last row feeds the head.
        if j + 1 == PATTERN.len() {
            ensure!(next == b'-' && extra.is_none(), "invalid Nano final layer");
            streams = streams.slice(0, n - 1, n)?;
            y = y.slice(0, n - 1, n)?;
        }
        let to = format!("layers.{j}");
        let reader = w.exact_reader(&to, if next == b'-' { "ffn" } else { "attention" })?;
        let second = if PATTERN.as_bytes().get(j + 1) == Some(&b'E') {
            Some((
                w.tensor(&format!("{to}.shortcut_moe_reader.read_logit"))?,
                w.tensor(&format!("{to}.shortcut_moe_pre_norm.weight"))?,
            ))
        } else {
            None
        };
        state = nano_write_read(&streams, &y, extra.as_ref(), &keep, &write, reader, second)?;
        state
            .streams
            .eval()
            .with_context(|| format!("exact prefill layer {i}"))?;
    }
    anyhow::bail!("missing Nano readout")
}

#[cfg(test)]
include!("prefill_exact_tests.rs");
