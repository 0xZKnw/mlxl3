// SPDX-License-Identifier: GPL-3.0-or-later
// Included next to the stock scalar path. The default engine path is unchanged.
include!("prefill_mixer.rs");
include!("prefill_routed.rs");
unsafe extern "C" {
    fn nano_release_staging() -> u64;
    fn nano_batch(
        source: *const std::ffi::c_char,
        fd: i32,
        layer: i32,
        rows: u32,
        bytes: u32,
        experts: *const u32,
        x: *const u16,
        ids: *const u32,
        scores: *const f32,
        output: *mut f32,
    ) -> i32;
    fn nano_batch_exact(
        source: *const std::ffi::c_char,
        fd: i32,
        layer: i32,
        rows: u32,
        bytes: u32,
        experts: *const u32,
        x: *const u16,
        ids: *const u32,
        scores: *const f32,
        output: *mut f32,
    ) -> i32;
}

// Scope the reusable shard to the synchronous prefix, including cancellation
// and error exits. No pointer to it survives the return from nano_batch.
struct NanoStaging;

impl Drop for NanoStaging {
    fn drop(&mut self) {
        // SAFETY: this only releases the calling thread's idle staging buffer.
        unsafe { nano_release_staging() };
    }
}

fn nano_experts(
    w: &Weights,
    layer: usize,
    x: &[u16],
    ids: &[u32],
    scores: &[f32],
) -> Result<Array> {
    nano_products(w, layer, x, ids, scores, false)
}

fn nano_products(
    w: &Weights,
    layer: usize,
    x: &[u16],
    ids: &[u32],
    scores: &[f32],
    exact: bool,
) -> Result<Array> {
    use std::os::fd::AsRawFd;
    let n = ids.len() / TOP;
    ensure!(
        valid_nano_span(n, ids.len(), scores.len(), x.len()),
        "invalid Nano layer {layer} input"
    );
    ensure!(
        ids.iter().all(|&x| x < 512) && scores.iter().all(|x| x.is_finite()),
        "invalid expert metadata"
    );
    let shard = w.nano_shard(layer)?;
    ensure!(
        shard.experts.len() == EXPERTS,
        "incomplete Nano expert table"
    );
    let run = if exact { nano_batch_exact } else { nano_batch };
    let source = if exact {
        concat!(include_str!("nano_exact.metal"), "\0")
    } else {
        concat!(include_str!("nano.metal"), "\0")
    };
    ensure!(
        x.iter().all(|v| v & 0x7c00 != 0x7c00),
        "invalid expert input {layer}"
    );
    let mut y = vec![f32::NAN; n * 768];
    // SAFETY: n is bounded above, all slices have checked lengths and remain
    // alive until the synchronous call returns. The source string is terminated.
    // The inspected file stays open. Its 512 records of eight u32 values
    // are contiguous and reference fully validated disjoint byte ranges.
    let ok = unsafe {
        run(
            source.as_ptr().cast(),
            shard.file.as_raw_fd(),
            i32::try_from(layer)?,
            n as u32,
            shard.bytes,
            shard.experts.as_ptr().cast(),
            x.as_ptr(),
            ids.as_ptr(),
            scores.as_ptr(),
            y.as_mut_ptr(),
        )
    };
    ensure!(
        ok == 0 && y.iter().all(|v| v.is_finite()),
        "invalid Nano expert output at {layer}"
    );
    Array::from_f32(&y, &[n as i32, 768])
}

fn prompt_streams(w: &Weights, ids: &[usize]) -> Result<Array> {
    let n = ids.len() as i32;
    w.embeddings
        .rows(ids)?
        .reshape(&[n, 1, 3072])?
        .broadcast_to(&[n, 3, 3072])
}

// Move the layer loop outside the block loop. Read experts and submit
// their Metal work once per layer. All projections, attention masks and reductions retain their
// original shapes, and each mixer's state advances in chronological order.
fn prefill_span(
    w: &Weights,
    mixers: &mut [Mixer],
    ids: &[usize],
    mut snapshot: Option<&mut NanoPrefix>,
    check: &impl Fn() -> Result<()>,
) -> Result<()> {
    ensure!(
        (1..=2048).contains(&ids.len())
            && ids.iter().all(|&id| id < 262144)
            && mixers.len() == PATTERN.len(),
        "invalid Nano prefix"
    );
    let mut streams = ids
        .chunks(128)
        .map(|part| prompt_streams(w, part))
        .collect::<Result<Vec<_>>>()?;
    let full = ids.len() / 128;
    for (i, symbol) in PATTERN.bytes().enumerate() {
        // The last stateless FFN feeds only the discarded prefix readout.
        if symbol == b'E' || (symbol == b'-' && i + 1 == PATTERN.len()) {
            continue;
        }
        check()?;
        let p = format!("layers.{i}");
        let input = |part: &str, s: &Array| {
            w.read(
                s,
                &format!("{p}.{part}_connection.reader.read_logit"),
                &format!("{p}.{part}_norm.weight"),
            )?
            .reshape(&[s.shape()[0], 3072])
        };
        let write = |s: &Array, name: &str, y: &Array| {
            w.write(
                s,
                &format!("{p}.{name}"),
                &y.reshape(&[s.shape()[0], 1, 3072])?,
            )
        };
        let routed = symbol != b'-' && PATTERN.as_bytes().get(i + 1) == Some(&b'E');
        let mut routes = Vec::new();
        if routed {
            // The input shortcut is independent of this layer's recurrent state.
            for s in &streams {
                check()?;
                let shortcut = w
                    .read(
                        s,
                        &format!("{p}.shortcut_moe_reader.read_logit"),
                        &format!("{p}.shortcut_moe_pre_norm.weight"),
                    )?
                    .reshape(&[s.shape()[0], 3072])?;
                routes.push(prepare_route(w, &p, &shortcut)?);
            }
        }
        let mut shared = Vec::new();
        // Bound the number of pending blocks without a CPU barrier per block.
        const WINDOW: usize = 4;
        let flush = |blocks: &[Array]| {
            Array::eval_many(&blocks.iter().collect::<Vec<_>>())
                .with_context(|| format!("batch layer {i}"))
        };
        for (window, blocks) in streams.chunks_mut(WINDOW).enumerate() {
            for (index, s) in blocks.iter_mut().enumerate() {
                check()?;
                if symbol == b'-' {
                    let ff = w.ffn(&format!("{p}.ffn.ffn"), &input("ffn", s)?)?;
                    *s = write(s, "ffn", &ff)?;
                } else {
                    let x = input("attention", s)?;
                    let name = format!("{p}.attention");
                    let attn = if symbol == b'M' {
                        mixers[i].prefill_gdp(w, &name, &x)?
                    } else {
                        mixers[i].prefill_mqa(w, &name, &x)?
                    };
                    if window * WINDOW + index + 1 == full
                        && let Some(prefix) = snapshot.as_deref_mut()
                    {
                        // Capture before the partial block advances this mixer.
                        prefix.mixers[i] = mixers[i].snapshot()?;
                    }
                    *s = write(s, "attention", &attn)?;
                }
                if routed {
                    let ff = w.ffn(&format!("{p}.shared_experts"), &input("ffn", s)?)?;
                    Array::async_eval_all(&[&ff])?;
                    shared.push(ff);
                }
            }
            if !routed {
                flush(blocks)?;
            }
        }
        if routed {
            check()?;
            let mixed =
                prefill_routed(w, &p, routes, i).with_context(|| format!("batch route {i}"))?;
            let mut start = 0;
            let mut shared = shared.into_iter();
            for blocks in streams.chunks_mut(WINDOW) {
                for (s, ff) in blocks.iter_mut().zip(shared.by_ref()) {
                    check()?;
                    let end = start + s.shape()[0];
                    let output = mixed.slice(0, start, end)?;
                    let normed = output
                        .rms_norm(w.tensor(&format!("{p}.routed_expert_norm.weight"))?, 1e-5)?;
                    let y = w.project(&format!("{p}.routed_expert_up_proj"), &normed)?;
                    *s = write(s, "ffn", &ff.add(&y)?)?;
                    start = end;
                }
                flush(blocks)?;
            }
            ensure!(start == ids.len() as i32, "incomplete Nano block coverage");
        }
    }
    Ok(())
}

#[test]
#[ignore = "physical M5 GPU and local Henk0o 2.045 bpw snapshot required"]
fn blocked_first_logits_match_sequential_decode() -> Result<()> {
    use std::sync::atomic::AtomicBool;
    ensure!(
        array::supports_exl3_tensor_ops()?,
        "requires cooperative tensor support"
    );
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    let cancelled = AtomicBool::new(false);
    for prompt in [
        "Quelle est la capitale de la France ?",
        "What is 17 plus 25? Reply with the number only.",
        "Mémorise le code CEDAR-42. Le code est confidentiel. Répète ce code, sans autre texte.",
        concat!(
            "Je rédige un guide sur les capitales européennes. L'Italie a pour capitale Rome, ",
            "l'Allemagne a pour capitale Berlin et l'Espagne a pour capitale Madrid. ",
            "Un lecteur qui vient de France veut compléter le tableau. ",
            "Quelle est la capitale de la France ? Réponds uniquement par le nom de la ville."
        ),
    ] {
        let ids = model.conversation(&[json!({"role":"user","content":prompt})])?;
        let evaluate = |block| -> Result<_> {
            let mut first = None;
            let stats = model.decode_with_block(
                &ids,
                12,
                &cancelled,
                NanoPrefill::Blocks(block),
                |values| {
                    let top = greedy(&values)?;
                    first.get_or_insert(values);
                    Ok(top)
                },
                |_| Ok(()),
            )?;
            Ok((first.context("missing first logits")?, stats))
        };
        let (reference, seq) = evaluate(0)?;
        let (candidate, fast) = evaluate(128)?;
        assert_eq!(reference.len(), 262144);
        assert_eq!(candidate.len(), reference.len());
        assert!(!seq["ids"].as_array().unwrap().is_empty());
        assert_eq!(seq["ids"], fast["ids"]);
        let error = reference
            .iter()
            .zip(&candidate)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>();
        let norm = reference.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        let rel = (error / norm).sqrt();
        eprintln!(
            "prompt_tokens={} relative_l2={rel:.6} ids={}",
            ids.len(),
            fast["ids"]
        );
        assert!(rel <= 0.02);
    }
    Ok(())
}

#[test]
#[ignore = "physical M5 GPU and local Henk0o 2.045 bpw snapshot required"]
fn short_expert_groups_preserve_individual_products() -> Result<()> {
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    let w = &model.weights;
    let shard = w.nano_shard(5)?;
    let mut experts = Vec::new();
    for rate in [1, 2] {
        let id = shard
            .experts
            .iter()
            .position(|e| e[6] == rate)
            .context("missing W2 rate")?;
        experts.push(id as u32);
    }
    for id in 0..EXPERTS as u32 {
        if experts.len() == TOP {
            break;
        }
        if !experts.contains(&id) {
            experts.push(id);
        }
    }

    // Reorder the same ten experts in each row, so every group sees
    // different inputs and the reduction must restore the original slots.
    let mut seed = 0x7d84_6f31u32;
    let x = (0..64 * LATENT)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            half::f16::from_f32((seed >> 8) as f32 / 8388608. - 1.).to_bits()
        })
        .collect::<Vec<_>>();
    let ids = (0..64 * TOP)
        .map(|i| experts[(i + i / TOP) % TOP])
        .collect::<Vec<_>>();
    let scores = (0..64 * TOP)
        .map(|i| (1 + i % TOP) as f32 / 16.)
        .collect::<Vec<_>>();
    let run = |x: &[u16], ids: &[u32], scores: &[f32]| -> Result<Vec<u32>> {
        let y = nano_experts(w, 5, x, ids, scores)?;
        assert_eq!(y.shape(), &[(ids.len() / TOP) as i32, LATENT as i32]);
        let values = y.to_f32()?;
        assert_eq!(values.len(), x.len());
        assert!(values.iter().all(|v| v.is_finite()));
        assert!(values.iter().any(|&v| v != 0.));
        Ok(values.into_iter().map(f32::to_bits).collect())
    };
    assert!(nano_experts(w, 5, &x, &ids[..ids.len() - 1], &scores).is_err());
    let mut single = Vec::new();
    for i in 0..63 {
        let slots = i * TOP..(i + 1) * TOP;
        single.extend(run(
            &x[i * LATENT..(i + 1) * LATENT],
            &ids[slots.clone()],
            &scores[slots],
        )?);
        let n = i + 1;
        if matches!(n, 2 | 3 | 4 | 5 | 63) {
            let grouped = run(&x[..n * LATENT], &ids[..n * TOP], &scores[..n * TOP])?;
            assert!(grouped == single, "direct mismatch at {n} rows");
        }
    }
    // Both sides use full 32-row cooperative tiles above the direct cutoff.
    let adaptive = run(&x, &ids, &scores)?;
    let doubled = run(&x.repeat(2), &ids.repeat(2), &scores.repeat(2))?;
    assert!(doubled == adaptive.repeat(2));

    // Vary all three bindings independently between blocks. A stale input
    // offset, a shifted score or an overwritten output must be detectable.
    let mut x = x.repeat(32);
    let mut ids = ids.repeat(32);
    let mut scores = scores.repeat(32);
    for block in 1..16 {
        x[block * 128 * LATENT..(block + 1) * 128 * LATENT].rotate_left(block * LATENT);
        for row in ids[block * 128 * TOP..(block + 1) * 128 * TOP]
            .as_chunks_mut::<TOP>()
            .0
        {
            row.rotate_left(block % TOP);
        }
        for score in &mut scores[block * 128 * TOP..(block + 1) * 128 * TOP] {
            *score /= (block + 1) as f32;
        }
    }
    for n in [129, 191, 192, 256, 2048] {
        let together = run(&x[..n * LATENT], &ids[..n * TOP], &scores[..n * TOP])?;
        for start in (0..n).step_by(128) {
            let end = (start + 128).min(n);
            let one = run(
                &x[start * LATENT..end * LATENT],
                &ids[start * TOP..end * TOP],
                &scores[start * TOP..end * TOP],
            )?;
            assert!(
                together[start * LATENT..end * LATENT] == one,
                "block {start} of {n}"
            );
        }
    }
    // SAFETY: no pending batch on this thread. Test idempotence and Drop.
    assert!(unsafe { nano_release_staging() } >= u64::from(shard.bytes));
    let interrupted = || -> Result<()> {
        let _staging = NanoStaging;
        run(&x[..LATENT], &ids[..TOP], &scores[..TOP])?;
        anyhow::bail!("cancelled")
    };
    assert_eq!(interrupted().unwrap_err().to_string(), "cancelled");
    assert_eq!(unsafe { nano_release_staging() }, 0);
    Ok(())
}

#[cfg(test)]
include!("exact_expert_tests.rs");
