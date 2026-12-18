// SPDX-License-Identifier: GPL-3.0-or-later
#[test]
fn nano_exact_is_explicit() -> Result<()> {
    for n in 0..=128 {
        assert_eq!(NanoPrefill::parse(&n.to_string())?, NanoPrefill::Blocks(n));
    }
    assert_eq!(NanoPrefill::parse("exact")?, NanoPrefill::Exact);
    for invalid in ["", "129", "-1", "exact ", "128x", "18446744073709551616"] {
        assert!(NanoPrefill::parse(invalid).is_err());
    }
    Ok(())
}

fn same_nano_values(label: &str, a: &Array, b: &Array) -> Result<()> {
    ensure!(
        a.shape() == b.shape() && a.dtype() == b.dtype() && a.dtype() == Float32,
        "{label}: incompatible results"
    );
    let want = a.to_f32()?;
    let got = b.to_f32()?;
    ensure!(
        !want.is_empty()
            && want.len() == a.shape().iter().product::<i32>() as usize
            && got.len() == want.len()
    );
    ensure!(
        want.iter().chain(&got).all(|x| x.is_finite()),
        "{label}: non-finite result"
    );
    if let Some(i) = want
        .iter()
        .zip(&got)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        let n = want
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        anyhow::bail!(
            "{label}: {n}/{} mismatches, first {i} {} != {}",
            want.len(),
            want[i],
            got[i]
        );
    }
    Ok(())
}

fn same_nano_mixers(reference: &[Mixer], candidate: &[Mixer]) -> Result<()> {
    assert_eq!(reference.len(), PATTERN.len());
    assert_eq!(candidate.len(), PATTERN.len());
    let (mut gdp, mut kv) = (0, 0);
    for (i, (a, b)) in reference.iter().zip(candidate).enumerate() {
        let compare = |x: &Array, y: &Array| same_nano_values(&format!("layer {i}"), x, y);
        match PATTERN.as_bytes()[i] {
            b'M' => {
                compare(a.state.as_ref().unwrap(), b.state.as_ref().unwrap())?;
                for j in 0..3 {
                    compare(
                        a.history[j].as_ref().unwrap(),
                        b.history[j].as_ref().unwrap(),
                    )?;
                }
                gdp += 1;
            }
            b'*' => {
                let (ak, av) = a.kv.as_ref().unwrap();
                let (bk, bv) = b.kv.as_ref().unwrap();
                compare(ak, bk)?;
                compare(av, bv)?;
                kv += 1;
            }
            _ => {}
        }
    }
    assert_eq!((gdp, kv), (32, 8));
    Ok(())
}

#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn exact_gemv_and_gdp_match_single_steps() -> Result<()> {
    assert!(use_nano_gdp(true));
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    let w = &model.weights;
    let mut seed = 0x1430efcd_u32;
    let data: Vec<f32> = (0..1924 * 3072)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 * (2. / 16777216.) - 1.
        })
        .collect();
    let x = Array::from_f32(&data, &[1924, 3072])?;
    for key in [
        "layers.0.attention.w_beta.weight",
        "layers.0.attention.w_decay.weight",
        "layers.5.gate.weight",
    ] {
        let mut differs = false;
        for t in [1, 2, 13, 66, 128, 129, 1924] {
            let input = x.slice(0, 0, t)?;
            let batch = w.exact_dense(key, &input)?;
            let legacy = w.dense(key, &input)?;
            let mut rows = vec![0, t / 2, t - 1];
            rows.sort_unstable();
            rows.dedup();
            for i in rows {
                let single = w.dense(key, &input.slice(0, i, i + 1)?)?;
                same_nano_values(
                    &format!("gemv {key} {t} row {i}"),
                    &single,
                    &batch.slice(0, i, i + 1)?,
                )?;
                differs |= single.to_bytes()? != legacy.slice(0, i, i + 1)?.to_bytes()?;
            }
        }
        assert!(
            differs,
            "expected GEMM to be observably different for {key}"
        );
    }
    let streams = x.slice(0, 0, 66 * 3)?.reshape(&[66, 3, 3072])?;
    let read = |s: &Array| {
        w.read(
            s,
            "layers.5.shortcut_moe_reader.read_logit",
            "layers.5.shortcut_moe_pre_norm.weight",
        )
    };
    let batched = read(&streams)?;
    for i in 0..66 {
        same_nano_values(
            "reader",
            &read(&streams.slice(0, i, i + 1)?.reshape(&[3, 3072])?)?,
            &batched.slice(0, i, i + 1)?.reshape(&[1, 3072])?,
        )?;
    }
    let p = "layers.0.attention";
    let mut serial = Mixer::default();
    let mut batch = Mixer::default();
    let mut offset = 0;
    for t in [1, 2, 13, 66, 128, 129] {
        let input = x.slice(0, offset, offset + t)?;
        let actual = batch.gdp_rows(w, p, &input, GdpMode::Exact)?;
        let mut rows = Vec::new();
        for i in 0..t {
            let y = serial.gdp(w, p, &input.slice(0, i, i + 1)?, false)?;
            y.eval()?;
            rows.push(y);
        }
        for i in 0..3 {
            same_nano_values(
                &format!("history {i} t={t}"),
                serial.history[i].as_ref().unwrap(),
                batch.history[i].as_ref().unwrap(),
            )?;
        }
        same_nano_values(
            &format!("state t={t}"),
            serial.state.as_ref().unwrap(),
            batch.state.as_ref().unwrap(),
        )?;
        same_nano_values(
            &format!("output t={t}"),
            &Array::concatenate(&rows.iter().collect::<Vec<_>>(), 0)?,
            &actual,
        )?;
        offset += t;
    }
    Ok(())
}

#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn exact_prompt_preserves_mixers_logits_and_continuation() -> Result<()> {
    use std::sync::atomic::AtomicBool;
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?.with_prefix_reuse();
    let w = &model.weights;
    let ids = model.conversation(&[
        json!({"role":"user","content":"Quelle est la capitale de la France ?"}),
    ])?;
    assert_eq!(ids.len(), 13);
    assert!(use_nano_gdp(true));
    let fresh = || {
        (0..PATTERN.len())
            .map(|_| Mixer::default())
            .collect::<Vec<_>>()
    };
    let mut reference = fresh();
    let mut candidate = fresh();
    assert!(prefill_exact(w, &mut candidate, &[], &|| Ok(())).is_err());
    assert!(prefill_exact(w, &mut candidate, &[262144], &|| Ok(())).is_err());
    assert!(prefill_exact(w, &mut candidate[..1], &ids, &|| Ok(())).is_err());
    // Interrupt a live request after its first layer. No later state
    // should be evaluated or retained.
    let checks = std::cell::Cell::new(0);
    let mut interrupted = fresh();
    let result = prefill_exact(w, &mut interrupted, &ids, &|| {
        checks.set(checks.get() + 1);
        ensure!(checks.get() < 3, "interrupted");
        Ok(())
    });
    let Err(err) = result else {
        anyhow::bail!("ignored cancellation")
    };
    assert_eq!(err.to_string(), "interrupted");
    assert_eq!(checks.get(), 3);
    assert!(interrupted[0].state.is_some());
    assert!(
        interrupted[1..]
            .iter()
            .all(|m| m.state.is_none() && m.kv.is_none())
    );
    let mut hidden = None;
    for &token in &ids {
        hidden = Some(step(w, &mut reference, token)?);
    }
    let from_serial = hidden.unwrap();
    let from_batch = {
        let _staging = NanoStaging;
        prefill_exact(w, &mut candidate, &ids, &|| Ok(()))?
    };
    same_nano_mixers(&reference, &candidate)?;
    same_nano_values("last hidden", &from_serial, &from_batch)?;
    let logits = |x: &Array| w.project("output", x);
    let a = logits(&from_serial)?;
    let b = logits(&from_batch)?;
    assert_eq!(a.shape(), &[1, 262144]);
    same_nano_values("first logits", &a, &b)?;
    let token = greedy(&a.to_f32()?)?;
    let a = logits(&step(w, &mut reference, token)?)?;
    let b = logits(&step(w, &mut candidate, token)?)?;
    same_nano_values("next logits", &a, &b)?;

    let slot = model.prefix.as_ref().unwrap();
    // A cached approximate prefix must not be used by the exact path.
    let longer: Vec<_> = ids.iter().copied().cycle().take(144).collect();
    slot.set(Some(NanoPrefix {
        ids: longer[..128].to_vec(),
        mixers: Vec::new(),
    }));
    let cancelled = AtomicBool::new(true);
    let err = model
        .decode_with_block(
            &longer,
            1,
            &cancelled,
            NanoPrefill::Exact,
            |_| unreachable!(),
            |_| unreachable!(),
        )
        .unwrap_err();
    assert!(err.to_string().contains("cancelled") && slot.take().is_none());
    Ok(())
}

#[test]
fn exact_route_rows_validate_long_batches() -> Result<()> {
    let bias = [0.; EXPERTS];
    let mut probs = vec![0.25; 2048 * EXPERTS];
    for i in 0..2048 {
        probs[i * EXPERTS + i % EXPERTS] = 0.5;
    }
    let (selected, scores) = exact_route_rows(2048, &probs, &bias)?;
    assert_eq!((selected.len(), scores.len()), (20480, 20480));
    for i in 0..2048 {
        assert_eq!(selected[i * TOP], (i % EXPERTS) as u32);
        assert_eq!(scores[i * TOP], 0.5 / 2.75 * 3.16);
    }
    assert!(exact_route_rows(0, &[], &bias).is_err());
    assert!(exact_route_rows(2049, &vec![0.25; 2049 * EXPERTS], &bias).is_err());
    assert!(exact_route_rows(usize::MAX, &[], &bias).is_err());
    assert!(exact_route_rows(2048, &probs[1..], &bias).is_err());
    *probs.last_mut().unwrap() = f32::NAN;
    assert!(exact_route_rows(2048, &probs, &bias).is_err());
    Ok(())
}

// Complete little-endian FP32 vectors from the unmodified d4648483
// sequential decoder on M5, MLX 0.32.2, Henk0o revision 9ae5d759.
#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn exact_long_prompt_matches_sequential_logits_including_eos() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::sync::atomic::AtomicBool;
    const EXPECTED: [&str; 5] = [
        "b76fe8b119736ef0f50262b716ade4a654d00235b3d7bebe54914bcd86dad84b",
        "1325211aa36767f2b76287560e0de13cc0ecd0711a625ad19c0ec79dfbc07465",
        "2ee626f992fb60fe1eb6be0b27b75fd9255d64e98ca71b84e57b725252540ed6",
        "066d8af9917f93d9aeed7d7018699c29822d253ddb1eb495cfd580572b291d7f",
        "d4a8fa3bf76e7b300f39dc0c94cbf2eebac63f4ebb61eabe189c1742152cc62a",
    ];
    ensure!(
        array::is_m5_gpu()? && use_nano_gdp(true),
        "requires verified M5 GDP"
    );
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?.with_prefix_reuse();
    let prompt = format!(
        "Remember the key CEDAR-42. Here is a list of colors. {}What was the key at the beginning? Reply with only the key.",
        "Blue green red orange purple. ".repeat(315)
    );
    let ids = model.conversation(&[json!({"role":"user","content":prompt})])?;
    assert_eq!(ids.len(), 1924);
    let slot = model.prefix.as_ref().unwrap();
    // A poisoned block prefix with matching IDs must be discarded.
    slot.set(Some(NanoPrefix {
        ids: ids[..128].to_vec(),
        mixers: Vec::new(),
    }));
    let mut steps = 0;
    let mut output = Vec::new();
    let stats = model.decode_with_block(
        &ids,
        12,
        &AtomicBool::new(false),
        NanoPrefill::Exact,
        |logits| {
            ensure!(logits.len() == 262144 && logits.iter().all(|v| v.is_finite()));
            let mut h = Sha256::new();
            for v in &logits {
                h.update(v.to_le_bytes());
            }
            let want = EXPECTED
                .get(steps)
                .context("unexpected extra decode step")?;
            ensure!(
                &format!("{:x}", h.finalize()) == want,
                "logits differ at step {steps}"
            );
            steps += 1;
            greedy(&logits)
        },
        |delta| {
            output.extend_from_slice(delta);
            Ok(())
        },
    )?;
    assert_eq!(steps, EXPECTED.len());
    assert_eq!(stats["prompt_tokens"], 1924);
    assert_eq!(stats["prefill_mode"], "exact");
    assert_eq!(stats["tokens"], 4);
    assert_eq!(stats["eos"], true);
    assert_eq!(output, b"CEDAR-42");
    assert!(slot.take().is_none());
    Ok(())
}

// Preserve complete histories, including prompt positions that repeat an
// earlier token. A per-row, position-dependent input must not use this plan.
#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn initial_gdp_repetition_matches_all_rows() -> Result<()> {
    assert!(use_nano_gdp(true));
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    let w = &model.weights;
    let prompt = format!(
        "Remember the key CEDAR-42. Here is a list of colors. {}What was the key at the beginning? Reply with only the key.",
        "Blue green red orange purple. ".repeat(315)
    );
    let long = model.conversation(&[json!({"role":"user","content":prompt})])?;
    assert_eq!(long.len(), 1924);
    assert_eq!(nano_first_rows(&long).unwrap().0.len(), 32);
    let cases = vec![
        vec![long[0]; 64],
        [long[0], long[1]].repeat(33),
        (0..129).collect(),
        long,
    ];
    for ids in cases {
        let n = ids.len() as i32;
        let emb = ids
            .chunks(128)
            .map(|p| w.embeddings.rows(p))
            .collect::<Result<Vec<_>>>()?;
        let streams = Array::concatenate(&emb.iter().collect::<Vec<_>>(), 0)?
            .reshape(&[n, 1, 3072])?
            .broadcast_to(&[n, 3, 3072])?;
        let input = w
            .read(
                &streams,
                "layers.0.attention_connection.reader.read_logit",
                "layers.0.attention_norm.weight",
            )?
            .reshape(&[n, 3072])?;
        input.eval()?;
        let run = |mode| -> Result<_> {
            let mut mixer = Mixer::default();
            let start = Instant::now();
            let out = mixer.gdp_rows(w, "layers.0.attention", &input, mode)?;
            out.eval()?;
            Ok((out, mixer, start.elapsed()))
        };
        let (want, mixer, _) = run(GdpMode::Exact)?;
        let check = |out: &Array, alt: &Mixer| -> Result<()> {
            assert_eq!(out.shape(), [n, 3072]);
            same_nano_values("initial outputs", &want, out)?;
            same_nano_values(
                "initial state",
                mixer.state.as_ref().unwrap(),
                alt.state.as_ref().unwrap(),
            )?;
            for j in 0..3 {
                same_nano_values(
                    "initial history",
                    mixer.history[j].as_ref().unwrap(),
                    alt.history[j].as_ref().unwrap(),
                )?;
            }
            Ok(())
        };
        let (out, alt, _) = run(GdpMode::First(&ids))?;
        check(&out, &alt)?;
        assert!(run(GdpMode::First(&[0; 71])).is_err());
        if n == 1924 && std::env::var_os("NANO_FIRST_BENCH").is_some() {
            for j in 0..8 {
                for compact in [j % 2 == 0, j % 2 == 1] {
                    let mode = if compact {
                        GdpMode::First(&ids)
                    } else {
                        GdpMode::Exact
                    };
                    let (out, alt, t) = run(mode)?;
                    check(&out, &alt)?;
                    eprintln!("U1 {j} {compact} {:.8}", t.as_secs_f64());
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn exact_short_inputs_and_fallback_keep_decoder_logits() -> Result<()> {
    use std::sync::atomic::AtomicBool;
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let mut model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    assert!(model.weights.exact_expert_layout);
    let ids = model.conversation(&[
        json!({"role":"user","content":"Quelle est la capitale de la France ?"}),
    ])?;
    assert_eq!(ids.len(), 13);
    let run = |model: &TextModel, n, mode| -> Result<_> {
        let mut logits = None;
        let stats = model.decode_with_block(
            &ids[..n],
            1,
            &AtomicBool::new(false),
            mode,
            |values| {
                ensure!(values.len() == 262144 && values.iter().all(|v| v.is_finite()));
                let token = greedy(&values)?;
                ensure!(logits.is_none());
                logits = Some(values.into_iter().map(f32::to_bits).collect::<Vec<_>>());
                Ok(token)
            },
            |_| Ok(()),
        )?;
        Ok((stats, logits.context("no Nano logits")?))
    };
    let disabled = std::env::var_os("MLXL3_DISABLE_TENSOR_OPS").is_some();
    for n in [1, 2, 3, 4, 4] {
        let (reference, a) = run(&model, n, NanoPrefill::Blocks(0))?;
        let (observed, b) = run(&model, n, NanoPrefill::Exact)?;
        let exact = n > 1
            && !disabled
            && model.weights.exact_expert_layout
            && array::supports_exl3_tensor_ops()?
            && Exl3Linear::nano_hybrid_available()
            && use_nano_gdp(true);
        if n == 2 {
            let (fallback, c) =
                array::with_metal_os_for_test(0, || run(&model, n, NanoPrefill::Exact))?;
            assert_eq!(fallback["prefill_mode"], "sequential");
            assert_eq!(fallback["ids"], reference["ids"]);
            assert!(a == c, "different logits with OS capabilities disabled");
        }
        assert!(reference.get("prefill_mode").is_none());
        assert_eq!(
            observed["prefill_mode"],
            if exact { "exact" } else { "sequential" }
        );
        assert_eq!(observed["ids"], reference["ids"]);
        assert!(a == b, "different logits at length {n}, exact={exact}");
        if n == 4 {
            model.weights.exact_expert_layout = false;
        }
    }
    Ok(())
}

// This second input first fails in the scalar router on the 53rd token.
// Keep the preceding finite states as a regression case too.
#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required; slow"]
fn exact_parcels_reject_first_nonfinite_expert() -> Result<()> {
    use std::fmt::Write;
    assert!(array::is_m5_gpu()? && use_nano_gdp(true));
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    let w = &model.weights;
    let mut text = "Remember the key CEDAR-42. Here is a list of colors. ".to_owned();
    for i in 0..84 {
        let from = ["Lyon", "Paris", "Rome", "Nice"][i % 4];
        let to = ["Dublin", "Berlin", "Madrid"][i % 3];
        writeln!(
            &mut text,
            "Parcel {i} went from {from} to {to} on day {}.",
            i % 29 + 1
        )?;
    }
    text.push_str("What was the key at the beginning? Reply with only the key.");
    let ids = model.conversation(&[json!({"role":"user","content":text})])?;
    assert_eq!(ids.len(), 1126);
    let fresh = || {
        (0..PATTERN.len())
            .map(|_| Mixer::default())
            .collect::<Vec<_>>()
    };
    let mut reference = fresh();
    for &token in &ids[..51] {
        step(w, &mut reference, token)?;
    }
    let want = step(w, &mut reference, ids[51])?;
    let mut candidate = fresh();
    let _staging = NanoStaging;
    let got = prefill_exact(w, &mut candidate, &ids[..52], &|| Ok(()))?;
    same_nano_mixers(&reference, &candidate)?;
    same_nano_values("last finite hidden", &want, &got)?;
    same_nano_values(
        "last finite logits",
        &w.project("output", &want)?,
        &w.project("output", &got)?,
    )?;
    let scalar = step(w, &mut reference, ids[52])
        .err()
        .context("scalar accepted invalid row")?;
    assert_eq!(
        format!("{scalar:#}"),
        "route layers.12: invalid router score"
    );
    let exact = prefill_exact(w, &mut fresh(), &ids[..53], &|| Ok(()))
        .err()
        .context("exact accepted invalid row")?;
    assert_eq!(exact.to_string(), "invalid Nano expert output at 9");
    Ok(())
}

// The oracle advances one token at a time. Every exact prefix starts
// with empty state, including the final query at the context limit.
#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required; slow"]
fn exact_prompt_transition_matrix() -> Result<()> {
    assert!(array::is_m5_gpu()? && use_nano_gdp(true));
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    let w = &model.weights;
    let mut text = "Remember the key CEDAR-42. Here is a list of colors. ".to_owned();
    for i in 0..335 {
        let mut words = ["blue", "green", "red", "orange", "purple"];
        words.rotate_left((i * 17 + i / 7) % 5);
        let mut sentence = words.join(" ");
        sentence[..1].make_ascii_uppercase();
        text.push_str(&sentence);
        text.push_str(". ");
    }
    text.push_str("Blue green red What was the key at the beginning? Reply with only the key.");
    let ids = model.conversation(&[json!({"role":"user","content":text})])?;
    assert_eq!(ids.len(), 2047);
    let fresh = || {
        (0..PATTERN.len())
            .map(|_| Mixer::default())
            .collect::<Vec<_>>()
    };
    let mut reference = fresh();
    let mut start = 0;
    for n in [
        7, 8, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024,
        1025, 1126, 2047,
    ] {
        eprintln!("checking prefix {n}");
        for &token in &ids[start..n - 1] {
            step(w, &mut reference, token)?;
        }
        let want = step(w, &mut reference, ids[n - 1])?;
        start = n;
        let mut candidate = fresh();
        let got = {
            let _staging = NanoStaging;
            prefill_exact(w, &mut candidate, &ids[..n], &|| Ok(()))?
        };
        same_nano_mixers(&reference, &candidate)?;
        same_nano_values("last hidden", &want, &got)?;
        let logits = w.project("output", &want)?;
        assert_eq!(logits.shape(), &[1, 262144]);
        same_nano_values("logits", &logits, &w.project("output", &got)?)?;
        eprintln!("verified prefix {n}");
    }
    assert_eq!(start, ids.len());
    Ok(())
}

// The scalar decoder rejects this turn at its next router. At the 194th
// position, W1 of layer 9, expert 428, has one non-finite value. Treating
// it as zero silently allows a complete, plausible-looking response.
#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn exact_expert_failure_publishes_nothing_and_recovers() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::sync::atomic::AtomicBool;
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?.with_prefix_reuse();
    let text = format!(
        "Remember the key CEDAR-42. Here is a list of colors. {}What was the key at the beginning? Reply with only the key.",
        "Red green blue orange purple. ".repeat(25)
    );
    let ids = model.conversation(&[
        json!({"role":"user","content":text}),
        json!({"role":"assistant","content":"CEDAR-42"}),
        json!({"role":"user","content":"Repeat just that key, please."}),
    ])?;
    assert_eq!(ids.len(), 198);
    let slot = model.prefix.as_ref().unwrap();
    slot.set(Some(NanoPrefix {
        ids: ids[..128].to_vec(),
        mixers: Vec::new(),
    }));
    let cancelled = AtomicBool::new(false);
    let error = model
        .decode_with_block(
            &ids,
            12,
            &cancelled,
            NanoPrefill::Exact,
            |_| panic!("invalid expert result reached the sampler"),
            |_| panic!("unexpected text after invalid expert result"),
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("invalid Nano expert output at 9"),
        "{error:#}"
    );
    assert!(slot.take().is_none());

    let guide = concat!(
        "Je rédige un guide sur les capitales européennes. L'Italie a pour capitale Rome, ",
        "l'Allemagne a pour capitale Berlin et l'Espagne a pour capitale Madrid. ",
        "Un lecteur qui vient de France veut compléter le tableau. ",
        "Quelle est la capitale de la France ? Réponds uniquement par le nom de la ville."
    );
    let ids = model.conversation(&[json!({"role":"user","content":guide})])?;
    assert_eq!(ids.len(), 66);
    let expected = [
        "14bc430e672dcd0bf1b28be9e64c6bbeb467b0288e901fc41caaf470aab3f376",
        "09484f886aac014ad9dc363ec0d6a77d75476fabe4d84e9ed1aea176d302df38",
    ];
    let mut steps = 0;
    let mut output = Vec::new();
    let stats = model.decode_with_block(
        &ids,
        8,
        &cancelled,
        NanoPrefill::Exact,
        |logits| {
            ensure!(logits.len() == 262144 && logits.iter().all(|v| v.is_finite()));
            let mut h = Sha256::new();
            for v in &logits {
                h.update(v.to_le_bytes());
            }
            assert_eq!(format!("{:x}", h.finalize()), expected[steps]);
            steps += 1;
            greedy(&logits)
        },
        |delta| {
            output.extend_from_slice(delta);
            Ok(())
        },
    )?;
    assert_eq!(steps, expected.len());
    assert_eq!(stats["prefill_mode"], "exact");
    assert_eq!(stats["eos"], true);
    assert_eq!(output, b"Paris");
    assert!(slot.take().is_none());
    Ok(())
}

#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn both_exact_ffns_match_decoder_and_separate_projections() -> Result<()> {
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    let w = &model.weights;
    let mut seed = 0xfd14_0527u32;
    let mut values = (0..1924 * 3072)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 * (0.25 / 16777216.) - 0.125
        })
        .collect::<Vec<_>>();
    values[..3072].fill(0.);
    let data = Array::from_f32(&values, &[1924, 3072])?;
    for p in ["layers.1.ffn.ffn", "layers.5.shared_experts"] {
        let w1 = format!("{p}.w1");
        let w2 = format!("{p}.w2");
        let up = &w.projections[&w1];
        let down = &w.projections[&w2];
        let one = data.slice(0, 1, 2)?;
        ensure!(up.forward_nano_ffn(down, &one)?.is_none());
        same_nano_values("single FFN", &w.ffn(p, &one)?, &w.exact_ffn(p, &one)?)?;
        ensure!(up.forward_nano_ffn(up, &one).is_err());
        ensure!(up.forward_nano_ffn(down, &one.reshape(&[3072])?).is_err());
        ensure!(
            up.forward_nano_ffn(down, &one.astype(array::Dtype::Float16)?)
                .is_err()
        );
        for rows in [2, 15, 16, 17, 63, 1924] {
            let input = data.slice(0, 0, rows)?;
            let fused = up
                .forward_nano_ffn(down, &input)?
                .context("FFN unexpectedly fell back")?;
            ensure!(fused.shape() == [rows, 3072]);
            let hidden = w.exact_project(&w1, &input)?;
            let separate = w.exact_project(&w2, &relu2(&hidden, false)?)?;
            same_nano_values(&format!("FFN {p} {rows}"), &separate, &fused)?;
            let single = |r: i32| -> Result<()> {
                let reference = w.ffn(p, &input.slice(0, r, r + 1)?)?;
                same_nano_values(
                    &format!("{p} {rows} row {r}"),
                    &reference,
                    &fused.slice(0, r, r + 1)?,
                )
            };
            if rows <= 17 {
                for r in 0..rows {
                    single(r)?;
                }
            } else {
                for r in [0, 15, 16, rows / 2, rows - 1] {
                    single(r)?;
                }
            }
        }
    }
    Ok(())
}

// A broadcastable matrix is not a vector. It can index the three residual
// streams in the decoder and the prompt positions in a batched projection.
#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn noncanonical_gdp_broadcast_uses_decoder_semantics() -> Result<()> {
    use std::sync::atomic::AtomicBool;
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let mut model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    ensure!(Exl3Linear::nano_hybrid_available() && use_nano_gdp(true));
    let ids = model.conversation(&[
        json!({"role":"user","content":"Quelle est la capitale de la France ?"}),
    ])?;
    let run = |model: &TextModel, rows: usize, mode: NanoPrefill| -> Result<_> {
        let mut scores = None;
        let stats = model.decode_with_block(
            &ids[..rows],
            1,
            &AtomicBool::new(false),
            mode,
            |logits| {
                ensure!(
                    logits.len() == 262144
                        && logits.iter().all(|v| v.is_finite())
                        && scores.is_none()
                );
                let token = greedy(&logits)?;
                scores = Some(logits.into_iter().map(f32::to_bits).collect::<Vec<_>>());
                Ok(token)
            },
            |_| Ok(()),
        )?;
        Ok((stats, scores.context("missing Nano logits")?))
    };
    let mut results = Vec::new();
    for (name, rows, width) in [
        ("o_norm.weight", 3, 1536),
        ("decay.dt_bias", 2, 24),
        ("decay.A_log", 2, 24),
    ] {
        let key = format!("layers.0.attention.{name}");
        let a = model.weights.tensor(&key)?.reshape(&[1, width])?;
        let b = a.scalar_mul(0.9)?;
        let expanded = if rows == 3 {
            Array::concatenate(&[&a, &b, &a], 0)?
        } else {
            Array::concatenate(&[&a, &b], 0)?
        };
        let original = model
            .weights
            .tensors
            .insert(key.clone(), expanded)
            .context("missing GDP weight")?;
        let reference = run(&model, rows, NanoPrefill::Blocks(0));
        let candidate = run(&model, rows, NanoPrefill::Exact);
        model.weights.tensors.insert(key, original);
        if rows == 3 {
            let (_, a) = reference?;
            let (stats, b) = candidate?;
            let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            eprintln!(
                "{name} mismatches {diff}/{} {:?}",
                a.len(),
                stats["prefill_mode"]
            );
            results.push(stats["prefill_mode"] == "sequential" && a == b);
        } else {
            let err = reference.expect_err("the decoder must reject an oversized decay vector");
            let result = candidate.err();
            eprintln!(
                "{name} decoder {err} exact {:?}",
                result.as_ref().map(ToString::to_string)
            );
            results.push(result.is_some_and(|e| e.to_string() == err.to_string()));
        }
    }
    assert_eq!(results, [true; 3]);
    Ok(())
}
