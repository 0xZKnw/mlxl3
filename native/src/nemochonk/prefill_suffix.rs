// SPDX-License-Identifier: GPL-3.0-or-later

// Keep the single-row projection, activation and reduction order of Weights::routed.
// Only the selected expert pairs for this layer live across suffix rows.
fn suffix_experts(
    w: &Weights,
    p: &str,
    latent: &Array,
    scores: &Array,
    bias: &[f32],
    cache: &mut HashMap<u32, (Exl3Linear, Exl3Linear)>,
) -> Result<Array> {
    use std::collections::hash_map::Entry;
    let (selected, weights) = route(&scores.to_f32()?, bias)?;
    let mut outputs = Vec::with_capacity(TOP);
    for id in selected {
        let (up, down) = match cache.entry(id) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let load = |j| {
                    Exl3Linear::from_checkpoint(&w.checkpoint, &format!("{p}.experts.{id}.w{j}"))
                };
                entry.insert((load(1)?, load(2)?))
            }
        };
        let h = project(up, latent)?;
        outputs.push(project(down, &relu2(&h, true)?)?);
    }
    let mixed = Array::from_f32(&weights, &[1, TOP as i32])?
        .matmul(&Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?)?
        .rms_norm(w.tensor(&format!("{p}.routed_expert_norm.weight"))?, 1e-5)?;
    w.project(&format!("{p}.routed_expert_up_proj"), &mixed)
}

// Run the last prompt positions one layer at a time. Every projection keeps
// its single-token shape and every mixer visits the tokens chronologically.
fn prefill_suffix(
    w: &Weights,
    mixers: &mut [Mixer],
    ids: &[usize],
    check: &impl Fn() -> Result<()>,
) -> Result<Array> {
    // At most eight reserved positions plus three leftover prefix positions.
    ensure!(
        (1..=11).contains(&ids.len())
            && ids.iter().all(|&id| id < 262144)
            && mixers.len() == PATTERN.len(),
        "invalid NemoChonk suffix"
    );
    check()?;
    let embeddings = w.tensor("tok_embeddings.weight")?;
    let mut streams = ids
        .iter()
        .map(|&id| {
            embeddings
                .slice(0, id as i32, id as i32 + 1)?
                .astype(Float32)?
                .broadcast_to(&[3, 3072])
        })
        .collect::<Result<Vec<_>>>()?;

    for (i, symbol) in PATTERN.bytes().enumerate() {
        if symbol == b'E' {
            continue;
        }
        check()?;
        let p = format!("layers.{i}");
        let attn = format!("{p}.attention");
        let ffn = format!("{p}.ffn");
        let input = |part: &str, s: &Array| {
            w.read(
                s,
                &format!("{part}_connection.reader.read_logit"),
                &format!("{part}_norm.weight"),
            )
        };
        let mixer = &mut mixers[i];
        let routed = symbol != b'-' && PATTERN.as_bytes().get(i + 1) == Some(&b'E');
        let mut scores = Vec::new();
        let mut latents = Vec::new();
        let mut shared = Vec::new();
        if routed {
            // Routing uses the pre-attention shortcut, so submit it first.
            for s in &streams {
                let shortcut = w.read(
                    s,
                    &format!("{p}.shortcut_moe_reader.read_logit"),
                    &format!("{p}.shortcut_moe_pre_norm.weight"),
                )?;
                scores.push(w.dense(&format!("{p}.gate.weight"), &shortcut)?.sigmoid()?);
                latents.push(w.project(&format!("{p}.routed_expert_down_proj"), &shortcut)?);
            }
            Array::async_eval_all(&scores.iter().collect::<Vec<_>>())?;
        }
        for s in &mut streams {
            if symbol == b'-' {
                let y = w.ffn(&format!("{ffn}.ffn"), &input(&ffn, s)?)?;
                *s = w.write(s, &ffn, &y)?;
                continue;
            }
            let x = input(&attn, s)?;
            let y = if symbol == b'M' {
                mixer.gdp(w, &attn, &x, true)?
            } else {
                mixer.mqa(w, &attn, &x)?
            };
            *s = w.write(s, &attn, &y)?;
            if routed {
                shared.push(w.ffn(&format!("{p}.shared_experts"), &input(&ffn, s)?)?);
            }
        }
        if routed {
            // Let the GPU work on the independent branches during expert I/O.
            Array::async_eval_all(&shared.iter().chain(&latents).collect::<Vec<_>>())?;
            let bias = w.tensor(&format!("{p}.router_biases"))?.to_f32()?;
            let mut cache = HashMap::with_capacity(ids.len() * TOP);
            for (row, s) in streams.iter_mut().enumerate() {
                check()?;
                let y = suffix_experts(w, &p, &latents[row], &scores[row], &bias, &mut cache)
                    .with_context(|| format!("routing suffix row {row} at {p}"))?;
                *s = w.write(s, &ffn, &shared[row].add(&y)?)?;
            }
        }
        // The last history slices are siblings of the convolution outputs.
        // Materialize them explicitly and bound the lazy graph to one layer.
        let mut pending = streams.iter().collect::<Vec<_>>();
        pending.extend(mixer.history.iter().flatten());
        pending.extend(&mixer.state);
        Array::eval_many(&pending).with_context(|| format!("evaluating suffix layer {i}"))?;
    }
    w.read(
        streams.last().context("missing suffix output")?,
        "wide_residual_readout.read_logit",
        "norm.weight",
    )
}
