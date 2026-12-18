// SPDX-License-Identifier: GPL-3.0-or-later

type SuffixExperts = HashMap<u32, (Exl3Linear, Exl3Linear)>;

// Deduplicate requests for I/O only. Every row still consumes its own ordered slots.
fn suffix_unique(selected: &[u32]) -> Result<Vec<u32>> {
    ensure!(
        (TOP..=11 * TOP).contains(&selected.len()) && selected.len().is_multiple_of(TOP),
        "invalid suffix route count"
    );
    let mut seen = [false; EXPERTS];
    let mut unique = Vec::with_capacity(selected.len());
    for &id in selected {
        let used = seen.get_mut(id as usize).context("invalid suffix expert")?;
        if !*used {
            *used = true;
            unique.push(id);
        }
    }
    Ok(unique)
}

// Weights::load checks MCG multipliers. Keep the general loader for legacy scale
// names, bias or other shapes. Never assume that the six tensors are contiguous.
fn suffix_keys(
    tensors: &BTreeMap<String, TensorInfo>,
    p: &str,
    unique: &[u32],
) -> Option<Vec<String>> {
    let mut keys = Vec::with_capacity(unique.len() * 6);
    for id in unique {
        for (j, input, output) in [(1, LATENT, INNER), (2, INNER, LATENT)] {
            let name = format!("{p}.experts.{id}.w{j}");
            let trellis = format!("{name}.trellis");
            let suh = format!("{name}.suh");
            let svh = format!("{name}.svh");
            let words = tensors.get(&trellis)?;
            let left = tensors.get(&suh)?;
            let right = tensors.get(&svh)?;
            let marker = tensors.get(&format!("{name}.mcg"))?;
            if marker.dtype != "I32"
                || !marker.shape.is_empty()
                || tensors.contains_key(&format!("{name}.mul1"))
                || tensors.contains_key(&format!("{name}.bias"))
                || !matches!(words.dtype.as_str(), "I16" | "U16")
                || !(words.shape == [input / 16, output / 16, 32]
                    || (j == 2 && words.shape == [input / 16, output / 16, 16]))
                || left.dtype != "F16"
                || right.dtype != "F16"
                || left.shape != [input]
                || right.shape != [output]
            {
                return None;
            }
            keys.extend([trellis, suh, svh]);
        }
    }
    Some(keys)
}

fn load_suffix_experts(
    cp: &Checkpoint,
    p: &str,
    selected: &[u32],
    check: &impl Fn() -> Result<()>,
) -> Result<SuffixExperts> {
    use crate::codec::Codebook;

    let unique = suffix_unique(selected)?;
    let mut pairs = HashMap::with_capacity(unique.len());
    let Some(keys) = suffix_keys(&cp.tensors, p, &unique) else {
        for id in unique {
            check()?;
            let load = |j| Exl3Linear::from_checkpoint(cp, &format!("{p}.experts.{id}.w{j}"));
            pairs.insert(id, (load(1)?, load(2)?));
        }
        return Ok(pairs);
    };

    // The existing reader allocates on this thread, issues parallel preads into
    // disjoint MLX buffers and joins every worker before returning in key order.
    check()?;
    let arrays = crate::linear::checkpoint_arrays(cp, &keys, 4)?;
    ensure!(arrays.len() == keys.len(), "incomplete suffix tensor batch");
    let mut arrays = arrays.into_iter();
    let mut next = || arrays.next().context("missing suffix projection tensor");
    let mut projection = || -> Result<Exl3Linear> {
        let words = next()?;
        let width = *words.shape().last().context("missing trellis width")?;
        let (k, _) = crate::codec::tile_rate(width as usize, Codebook::Mcg)
            .context("invalid suffix trellis width")?;
        Exl3Linear::new(words, next()?, next()?, None, k, Codebook::Mcg)
    };
    for id in unique {
        check()?;
        pairs.insert(id, (projection()?, projection()?));
    }
    Ok(pairs)
}

fn suffix_experts(
    w: &Weights,
    p: &str,
    latent: &Array,
    selected: &[u32; TOP],
    weights: &[f32; TOP],
    cache: &SuffixExperts,
) -> Result<Array> {
    let mut outputs = Vec::with_capacity(TOP);
    for id in selected {
        let (up, down) = cache.get(id).context("missing selected suffix expert")?;
        // The shared latent already has project()'s FP16 input rounding.
        // Preserve the FP32 conversion before the routed activation.
        let h = up.forward(latent)?.astype(Float32)?;
        outputs.push(project(down, &relu2(&h, true)?)?);
    }
    let mixed = Array::from_f32(weights, &[1, TOP as i32])?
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
    ensure!(
        valid_nano_suffix(ids.len())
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
        let mut latents = Vec::new();
        let mut shared = Vec::new();
        let scores = if routed {
            // Routing uses the pre-attention shortcut, so submit it first.
            let mut rows = Vec::with_capacity(ids.len());
            for s in &streams {
                let shortcut = w.read(
                    s,
                    &format!("{p}.shortcut_moe_reader.read_logit"),
                    &format!("{p}.shortcut_moe_pre_norm.weight"),
                )?;
                let score = w.dense(&format!("{p}.gate.weight"), &shortcut)?.sigmoid()?;
                ensure!(
                    score.shape() == [1, EXPERTS as i32],
                    "invalid suffix router shape"
                );
                rows.push(score);
                let latent = w.project(&format!("{p}.routed_expert_down_proj"), &shortcut)?;
                ensure!(
                    latent.shape() == [1, LATENT as i32],
                    "invalid suffix latent shape"
                );
                latents.push(latent.astype(crate::array::Dtype::Float16)?);
            }
            let scores = Array::concatenate(&rows.iter().collect::<Vec<_>>(), 0)?;
            scores.async_eval()?;
            Some(scores)
        } else {
            None
        };
        // The final dense FFN has no history. Only the last row feeds readout.
        let first = if symbol == b'-' && i + 1 == PATTERN.len() {
            streams.len() - 1
        } else {
            0
        };
        let mut grouped = if symbol == b'M' && use_nano_gdp() {
            let inputs = streams
                .iter()
                .map(|s| input(&attn, s))
                .collect::<Result<Vec<_>>>()?;
            Some(mixer.suffix_gdp(w, &attn, &inputs)?.into_iter())
        } else {
            None
        };
        for s in &mut streams[first..] {
            if symbol == b'-' {
                let y = w.ffn(&format!("{ffn}.ffn"), &input(&ffn, s)?)?;
                *s = w.write(s, &ffn, &y)?;
                continue;
            }
            let y = if let Some(outputs) = &mut grouped {
                outputs.next().context("missing suffix GDP row")?
            } else if symbol == b'M' {
                mixer.gdp(w, &attn, &input(&attn, s)?, true)?
            } else {
                mixer.mqa(w, &attn, &input(&attn, s)?)?
            };
            *s = w.write(s, &attn, &y)?;
            if routed {
                shared.push(w.ffn(&format!("{p}.shared_experts"), &input(&ffn, s)?)?);
            }
        }
        if let Some(scores) = scores {
            // Let the GPU work on the independent branches during expert I/O.
            Array::async_eval_all(&shared.iter().chain(&latents).collect::<Vec<_>>())?;
            let bias = w.tensor(&format!("{p}.router_biases"))?.to_f32()?;
            let (selected, weights) = prefill_route_rows(ids.len(), &scores.to_f32()?, &bias)
                .with_context(|| format!("routing suffix at {p}"))?;
            let cache = load_suffix_experts(&w.checkpoint, &p, &selected, check)
                .with_context(|| format!("reading suffix experts at {p}"))?;
            let selected = selected.as_chunks::<TOP>().0;
            let weights = weights.as_chunks::<TOP>().0;
            for (row, s) in streams.iter_mut().enumerate() {
                check()?;
                let y = suffix_experts(w, &p, &latents[row], &selected[row], &weights[row], &cache)
                    .with_context(|| format!("routing suffix row {row} at {p}"))?;
                *s = w.write(s, &ffn, &shared[row].add(&y)?)?;
            }
        }
        // The last history slices are siblings of the convolution outputs.
        // Materialize them explicitly and bound the lazy graph to one layer.
        let mut pending = streams[first..].iter().collect::<Vec<_>>();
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

#[test]
fn suffix_reads_each_selected_pair_once_and_checks_bounds() -> Result<()> {
    let rows = [
        511, 2, 1, 0, 7, 3, 5, 6, 4, 8, 2, 511, 7, 3, 6, 4, 0, 8, 1, 9,
    ];
    assert_eq!(suffix_unique(&rows)?, [511, 2, 1, 0, 7, 3, 5, 6, 4, 8, 9]);
    let distinct = (0..110).collect::<Vec<u32>>();
    assert_eq!(suffix_unique(&distinct)?, distinct);
    assert!(suffix_unique(&[]).is_err());
    assert!(suffix_unique(&rows[..19]).is_err());
    assert!(suffix_unique(&[1; 120]).is_err());
    assert!(suffix_unique(&[512; TOP]).is_err());
    Ok(())
}

#[test]
fn suffix_batch_requires_the_expected_mixed_mcg_layout() -> Result<()> {
    let mut tensors = BTreeMap::new();
    for (id, width) in [(7, 16), (2, 32)] {
        for (j, r, c, tiles) in [(1, 768, 4096, 32), (2, 4096, 768, width)] {
            for (key, dtype, shape) in [
                ("trellis", "I16", vec![r / 16, c / 16, tiles]),
                ("suh", "F16", vec![r]),
                ("svh", "F16", vec![c]),
                ("mcg", "I32", vec![]),
            ] {
                let info: TensorInfo = serde_json::from_value(
                    json!({"dtype":dtype,"shape":shape,"data_offsets":[0,0]}),
                )?;
                tensors.insert(format!("layers.5.experts.{id}.w{j}.{key}"), info);
            }
        }
    }
    let keys = |map: &BTreeMap<String, TensorInfo>| suffix_keys(map, "layers.5", &[7, 2]);
    let names = keys(&tensors).context("expected a batch for K1/K2")?;
    assert_eq!(names.len(), 12);
    assert_eq!(names[0], "layers.5.experts.7.w1.trellis");
    assert_eq!(names[3], "layers.5.experts.7.w2.trellis");
    assert_eq!(names[11], "layers.5.experts.2.w2.svh");
    let bias = "layers.5.experts.7.w1.bias";
    tensors.insert(bias.into(), tensors[&names[2]].clone());
    assert!(keys(&tensors).is_none());
    tensors.remove(bias);
    tensors.get_mut(&names[0]).unwrap().shape[2] = 16;
    assert!(keys(&tensors).is_none());
    tensors.get_mut(&names[0]).unwrap().shape[2] = 32;
    tensors.remove(&names[11]);
    assert!(keys(&tensors).is_none());
    Ok(())
}
