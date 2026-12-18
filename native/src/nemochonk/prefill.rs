// SPDX-License-Identifier: GPL-3.0-or-later
// Included next to the stock scalar path. The default engine path is unchanged.
include!("prefill_mixer.rs");
include!("prefill_routed.rs");
unsafe extern "C" {
    fn nano_batch(
        source: *const std::ffi::c_char,
        fd: i32,
        layer: i32,
        rows: u32,
        x: *const u16,
        ids: *const u32,
        scores: *const f32,
        output: *mut f32,
    ) -> i32;
}

fn nano_experts(
    w: &Weights,
    layer: usize,
    latent: &Array,
    ids: &[u32],
    scores: &[f32],
) -> Result<Array> {
    use std::os::fd::AsRawFd;
    let n = ids.len() / TOP;
    ensure!(
        valid_nano_batch(n, ids.len(), scores.len()) && latent.shape() == [n as i32, 768],
        "invalid Nano layer {layer} input"
    );
    ensure!(
        ids.iter().all(|&x| x < 512) && scores.iter().all(|x| x.is_finite()),
        "invalid expert metadata"
    );
    let (file, _) = w
        .checkpoint
        .tensors
        .get(&format!("layers.{layer}.experts.0.w1.trellis"))
        .context("missing Nano shard")?
        .source()?;
    const MSL: &str = concat!(include_str!("nano.metal"), "\0");
    let x = latent.to_f16_bits()?;
    ensure!(
        x.len() == n * 768 && x.iter().all(|v| v & 0x7c00 != 0x7c00),
        "invalid expert input {layer}"
    );
    let mut y = vec![f32::NAN; n * 768];
    // SAFETY: n is bounded above, all slices have checked lengths and remain
    // alive until the synchronous call returns. The source string is terminated.
    // The inspected file stays open and the native side borrows its descriptor.
    let ok = unsafe {
        nano_batch(
            MSL.as_ptr().cast(),
            file.as_raw_fd(),
            i32::try_from(layer)?,
            n as u32,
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

fn prefill_chunk(
    w: &Weights,
    mixers: &mut [Mixer],
    ids: &[usize],
    check: &impl Fn() -> Result<()>,
) -> Result<Array> {
    ensure!(
        (1..=128).contains(&ids.len()) && ids.iter().all(|&id| id < 262144),
        "invalid Nano chunk"
    );
    let n = ids.len() as i32;
    let idx = Array::from_u32(&ids.iter().map(|&v| v as u32).collect::<Vec<_>>(), &[n])?;
    let mut streams = w
        .tensor("tok_embeddings.weight")?
        .take(&idx, 0)?
        .astype(Float32)?
        .reshape(&[n, 1, 3072])?
        .broadcast_to(&[n, 3, 3072])?;
    for (i, symbol) in PATTERN.bytes().enumerate() {
        if symbol == b'E' {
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
            .reshape(&[n, 3072])
        };
        let write = |s: &Array, name: &str, y: &Array| {
            w.write(s, &format!("{p}.{name}"), &y.reshape(&[n, 1, 3072])?)
        };
        if symbol == b'-' {
            let ff = w.ffn(&format!("{p}.ffn.ffn"), &input("ffn", &streams)?)?;
            streams = write(&streams, "ffn", &ff)?;
        } else {
            let prepared = if PATTERN.as_bytes().get(i + 1) == Some(&b'E') {
                let shortcut = w
                    .read(
                        &streams,
                        &format!("{p}.shortcut_moe_reader.read_logit"),
                        &format!("{p}.shortcut_moe_pre_norm.weight"),
                    )?
                    .reshape(&[n, 3072])?;
                Some(prepare_route(w, &p, &shortcut)?)
            } else {
                None
            };
            let x = input("attention", &streams)?;
            let name = format!("{p}.attention");
            let attn = if symbol == b'M' {
                mixers[i].prefill_gdp(w, &name, &x)?
            } else {
                mixers[i].prefill_mqa(w, &name, &x)?
            };
            let updated = write(&streams, "attention", &attn)?;
            streams = if let Some(prepared) = prepared {
                let shared = w.ffn(&format!("{p}.shared_experts"), &input("ffn", &updated)?)?;
                // Run the independent shared branch during expert I/O.
                Array::async_eval_all(&[&shared])?;
                let routed = prefill_routed(w, &p, prepared, i)
                    .with_context(|| format!("batch route {i}"))?;
                write(&updated, "ffn", &shared.add(&routed)?)?
            } else {
                updated
            };
        }
        streams.eval().with_context(|| format!("batch layer {i}"))?;
    }
    w.read(
        &streams.slice(0, n - 1, n)?.reshape(&[3, 3072])?,
        "wide_residual_readout.read_logit",
        "norm.weight",
    )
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
                block,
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
