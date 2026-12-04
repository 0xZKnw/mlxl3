use super::*;

/// Deterministic pseudo-random sequence (xorshift64*), no external crate.
fn noise(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.max(1);
    (0..count)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
            (bits as f32 / (1u64 << 24) as f32) * 2. - 1.
        })
        .collect()
}

fn test_dims(index_blocks: i32) -> Dims {
    Dims {
        hidden: 64,
        lowrank: 8,
        heads: 4,
        kv_heads: 2,
        head_dim: 32,
        rope_dims: 8,
        index_heads: 4,
        index_dim: 16,
        index_rope_dims: 4,
        index_blocks,
        ratio: 4,
        vocab: 16,
        context: 1024,
        eps: 1e-6,
        theta: 10_000.,
        eos: 0,
    }
}

/// A QSA with only the state the score and mask kernels read.
fn bare_qsa(d: Dims, blocks: &Array, offset: i32) -> Qsa {
    let zero = |o: i32, i: i32| -> Projection {
        Projection::tied("test", Array::zeros_dtype(&[o, i], Dtype::Float16).unwrap()).unwrap()
    };
    let norm = |w: i32| Norm {
        gain: Array::zeros(&[w]).unwrap(),
        width: w,
        groups: 1,
        eps: d.eps,
        zero_centered: true,
    };
    Qsa {
        q: zero(d.heads * d.head_dim * 2, d.hidden),
        k: zero(d.kv_heads * d.head_dim, d.hidden),
        v: zero(d.kv_heads * d.head_dim, d.hidden),
        out: zero(d.hidden, d.heads * d.head_dim),
        index: zero((d.index_heads + 1) * d.index_dim, d.hidden),
        q_norm: norm(d.head_dim),
        k_norm: norm(d.head_dim),
        iq_norm: norm(d.index_dim),
        ik_norm: norm(d.index_dim),
        index_inv_freq: vec![1.; (d.index_rope_dims / 2) as usize],
        keys: Cache::default(),
        values: Cache::default(),
        index_tail: None,
        blocks: Some(blocks.try_clone().unwrap()),
        offset,
        d,
    }
}

/// The score kernel against a host reduction: relu-sum over heads, scaled, `-inf` past the
/// blocks each row can see.
#[test]
fn qsa_block_scores_match_host_reduction() -> Result<()> {
    let d = test_dims(3);
    let (rows, blocks, start) = (5, 9, 31);
    let block_values = noise(7, (blocks * d.index_dim) as usize);
    let query_values = noise(11, (d.index_heads * rows * d.index_dim) as usize);
    let block_array =
        Array::from_f32(&block_values, &[blocks, d.index_dim])?.astype(Dtype::Float16)?;
    let iq = Array::from_f32(&query_values, &[d.index_heads, rows, d.index_dim])?
        .astype(Dtype::Float16)?;
    let qsa = bare_qsa(d, &block_array, start + rows);
    let got = qsa.block_scores(&iq, rows, start)?.to_f32()?;
    assert_eq!(got.len(), (rows * blocks) as usize);
    let half = |v: f32| half::f16::from_f32(v).to_f32();
    for r in 0..rows {
        let visible = (start + r + 1) / d.ratio;
        for b in 0..blocks {
            let value = got[(r * blocks + b) as usize];
            if b >= visible {
                assert!(
                    value == f32::NEG_INFINITY,
                    "row {r} block {b} must be hidden"
                );
                continue;
            }
            let mut expected = 0f32;
            for h in 0..d.index_heads {
                let mut dot = 0f32;
                for i in 0..d.index_dim {
                    dot += half(query_values[((h * rows + r) * d.index_dim + i) as usize])
                        * half(block_values[(b * d.index_dim + i) as usize]);
                }
                expected += dot.max(0.);
            }
            expected /= (d.index_dim as f32).sqrt();
            assert!(
                (value - expected).abs() <= 1e-4 * expected.abs().max(1.),
                "row {r} block {b}: {value} vs {expected}"
            );
        }
    }
    Ok(())
}

/// The mask kernel against a host construction from the same scores: causal, plus the top
/// `KEEP` visible blocks and the uncompressed tail on rows that see more than `KEEP` blocks.
#[test]
fn qsa_sparse_mask_matches_host_selection() -> Result<()> {
    let keep = 3;
    let d = test_dims(keep);
    let (rows, start) = (7, 13);
    let end = start + rows;
    let blocks = end / d.ratio;
    // Distinct scores so the selection has no ties.
    let mut scores = noise(23, (rows * blocks) as usize);
    for r in 0..rows {
        let visible = (start + r + 1) / d.ratio;
        for b in visible..blocks {
            scores[(r * blocks + b) as usize] = f32::NEG_INFINITY;
        }
    }
    let reduced = Array::from_f32(&scores, &[rows, blocks])?;
    let qsa = bare_qsa(
        d,
        &Array::zeros_dtype(&[blocks, d.index_dim], Dtype::Float16)?,
        end,
    );
    let mask = qsa.sparse_mask(&reduced, rows, start, end)?;
    assert_eq!(mask.shape(), [1, 1, rows, end]);
    let got = mask.astype(Dtype::Float32)?.to_f32()?;
    let mut sparse_rows = 0;
    for r in 0..rows {
        let position = start + r;
        let visible = (position + 1) / d.ratio;
        let row = &scores[(r * blocks) as usize..((r + 1) * blocks) as usize];
        let mut order: Vec<usize> = (0..blocks as usize).collect();
        order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
        let chosen: std::collections::BTreeSet<i32> =
            order[..keep as usize].iter().map(|&b| b as i32).collect();
        if visible > keep {
            sparse_rows += 1;
        }
        for j in 0..end {
            let allowed = j <= position
                && (visible <= keep || j >= visible * d.ratio || chosen.contains(&(j / d.ratio)));
            let value = got[(r * end + j) as usize];
            assert_eq!(
                value == 0.,
                allowed,
                "row {r} key {j}: mask {value}, expected allowed={allowed}"
            );
            if !allowed {
                assert!(value == f32::NEG_INFINITY);
            }
        }
    }
    assert!(
        sparse_rows > 0 && sparse_rows < rows,
        "both row kinds must be covered"
    );
    Ok(())
}

/// The decode gather (top blocks + tail, then SDPA over the gathered keys) against masked SDPA
/// over the whole cache with the prompt mask for the same row.
#[test]
fn qsa_sparse_gather_matches_masked_attention() -> Result<()> {
    let keep = 3;
    let d = test_dims(keep);
    let end = 38; // 9 full blocks and a 2-token tail
    let blocks = end / d.ratio;
    let mut qsa = bare_qsa(
        d,
        &Array::zeros_dtype(&[blocks, d.index_dim], Dtype::Float16)?,
        end,
    );
    let cache_values = |seed| -> Result<Array> {
        Array::from_f32(
            &noise(seed, (d.kv_heads * end * d.head_dim) as usize),
            &[1, d.kv_heads, end, d.head_dim],
        )?
        .astype(Dtype::Float16)
    };
    qsa.keys.append(&cache_values(31)?)?;
    qsa.values.append(&cache_values(37)?)?;
    let query = Array::from_f32(
        &noise(41, (d.heads * d.head_dim) as usize),
        &[1, d.heads, 1, d.head_dim],
    )?
    .astype(Dtype::Float16)?;
    let reduced = Array::from_f32(&noise(43, blocks as usize), &[1, blocks])?;
    let gathered = qsa
        .sparse_gather(&query, &reduced, end)?
        .astype(Dtype::Float32)?
        .to_f32()?;
    let mask = qsa.sparse_mask(&reduced, 1, end - 1, end)?;
    let scale = 1. / (d.head_dim as f32).sqrt();
    let masked = Array::sdpa_mask(&query, qsa.keys.view()?, qsa.values.view()?, scale, &mask)?
        .astype(Dtype::Float32)?
        .to_f32()?;
    let dense = Array::sdpa(&query, qsa.keys.view()?, qsa.values.view()?, scale, false)?
        .astype(Dtype::Float32)?
        .to_f32()?;
    assert_eq!(gathered.len(), (d.heads * d.head_dim) as usize);
    let max = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    };
    assert!(
        max(&gathered, &masked) < 2e-3,
        "gather vs mask {}",
        max(&gathered, &masked)
    );
    assert!(
        max(&gathered, &dense) > 1e-2,
        "the selection must matter for this case"
    );
    Ok(())
}

fn test_model() -> Option<Qwen4Moe> {
    let path = std::env::var_os("MLXL3_QWEN4_TEST_MODEL")?;
    Some(Qwen4Moe::load(Path::new(&path)).expect("load Qwen4-MoE test model"))
}

fn prompt_tokens(count: usize) -> Vec<u32> {
    // Ordinary vocabulary ids; repeated phrases exercise the n-gram hashes.
    let base = [
        785u32, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13, 576, 3974, 13876, 38835,
        34208, 916, 279, 15678, 5562, 1549, 323, 1549, 13, 8829, 11, 330, 4086, 1052,
    ];
    (0..count)
        .map(|i| base[i % base.len()] + (i / base.len()) as u32)
        .collect()
}

fn last_row(logits: &Array) -> Result<Vec<f32>> {
    let rows = logits.shape()[1];
    let vocab = logits.shape()[2];
    let values = logits
        .slice(1, rows - 1, rows)?
        .astype(Dtype::Float32)?
        .to_f32()?;
    assert_eq!(values.len(), vocab as usize);
    assert!(values.iter().all(|v| v.is_finite()), "non-finite logits");
    Ok(values)
}

/// All-position logits of `tokens` fed as `chunks` (sizes), from a reset model.
fn all_positions(model: &mut Qwen4Moe, tokens: &[u32], chunks: &[usize]) -> Result<Vec<f32>> {
    model.reset();
    let mut out = Vec::new();
    let mut at = 0;
    for &size in chunks {
        out.extend(
            model
                .forward_all_positions(&tokens[at..at + size])?
                .astype(Dtype::Float32)?
                .to_f32()?,
        );
        at += size;
    }
    assert_eq!(at, tokens.len());
    assert_eq!(out.len(), tokens.len() * model.dims.vocab as usize);
    assert!(out.iter().all(|v| v.is_finite()), "non-finite logits");
    Ok(out)
}

/// The serial (decode) path against one batched pass. The EXL3 projections run TensorOps QMM
/// from 24 rows and the qmv kernels below, so the two are not bit-identical: compared by KL and
/// top-1 on the last position.
fn serial_matches(
    model: &mut Qwen4Moe,
    tokens: &[u32],
    batched: &[f32],
    label: &str,
) -> Result<()> {
    model.reset();
    let mut serial = None;
    for &token in tokens {
        serial = Some(model.forward(token)?);
    }
    let serial = last_row(&serial.unwrap())?;
    let vocab = model.dims.vocab as usize;
    let reference = &batched[batched.len() - vocab..];
    let (max, kl, same) = row_stats(reference, &serial);
    eprintln!(
        "{label}: serial vs batched last row: max |diff| {max:.3}, KL {kl:.2e}, same top-1 {same}"
    );
    assert!(
        same && kl < 0.05,
        "{label}: serial decode diverges (KL {kl}, max {max})"
    );
    Ok(())
}

/// Exact causal checks. The EXL3 kernels pick their algorithm from the row count (TensorOps
/// from 24 rows, segmented experts from 64), so a whole pass is compared bit for bit only with
/// chunkings that stay in the same buckets ([24, 24] against 48 rows: cached prefix, PLE history,
/// indexer blocks across the boundary), and causality is checked by changing a suffix at the
/// same width: earlier rows must not move by a bit.
fn exact_chunks_and_causality(model: &mut Qwen4Moe, label: &str) -> Result<Vec<f32>> {
    let vocab = model.dims.vocab as usize;
    let tokens = prompt_tokens(98);
    let batched = all_positions(model, &tokens[..48], &[48])?;
    let chunked = all_positions(model, &tokens[..48], &[24, 24])?;
    let differing = batched
        .iter()
        .zip(&chunked)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        differing, 0,
        "{label}: [24, 24] departs from one 48-row pass in {differing} logits"
    );
    for (width, cut) in [(45usize, 30usize), (98, 64)] {
        let reference = all_positions(model, &tokens[..width], &[width])?;
        let mut altered = tokens[..width].to_vec();
        for (i, t) in altered[cut..].iter_mut().enumerate() {
            *t = 1000 + 37 * i as u32;
        }
        let other = all_positions(model, &altered, &[width])?;
        let prefix = cut * vocab;
        let moved = reference[..prefix]
            .iter()
            .zip(&other[..prefix])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            moved, 0,
            "{label}: rows before {cut} depend on later tokens ({moved} logits)"
        );
        let later = reference[prefix..]
            .iter()
            .zip(&other[prefix..])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(
            later > 0,
            "{label}: the altered suffix must change its own rows"
        );
    }
    Ok(batched)
}

/// Needs `MLXL3_QWEN4_TEST_MODEL` (physical GPU, ~13 GB).
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn batched_chunked_and_serial_prefill_agree() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    exact_chunks_and_causality(&mut model, "dense")?;
    let tokens = prompt_tokens(45);
    let reference = all_positions(&mut model, &tokens, &[45])?;
    serial_matches(&mut model, &tokens, &reference, "dense")
}

/// The same with a QSA budget of 4 blocks (16 tokens): the sparse mask (prompt rows) must be
/// bit-identical across chunkings, the sparse gather (decode rows) close to it, and the budget
/// must change the logits.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn sparse_attention_prompt_and_decode_agree() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(98);
    let dense = all_positions(&mut model, &tokens, &[98])?;
    for layer in &mut model.layers {
        if let Mixer::Qsa(qsa) = &mut layer.mixer {
            qsa.d.index_blocks = 4;
        }
    }
    exact_chunks_and_causality(&mut model, "sparse")?;
    let batched = all_positions(&mut model, &tokens, &[98])?;
    let vocab = model.dims.vocab as usize;
    // Positions below 16 see at most 4 blocks: only the attention kernel differs (causal SDPA
    // against the masked one), so dense and sparse agree closely there.
    let early_diff = dense[..16 * vocab]
        .iter()
        .zip(&batched[..16 * vocab])
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!("dense vs sparse, first 16 positions: max |diff| {early_diff:.4}");
    assert!(
        early_diff < 0.1,
        "early positions must not depend on the budget ({early_diff})"
    );
    let late_diff = dense[97 * vocab..]
        .iter()
        .zip(&batched[97 * vocab..])
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        late_diff > 1e-2,
        "a 4-block QSA budget must change the last logits ({late_diff})"
    );
    let reference = all_positions(&mut model, &tokens[..61], &[61])?;
    serial_matches(&mut model, &tokens[..61], &reference, "sparse")
}

fn row_stats(reference: &[f32], other: &[f32]) -> (f32, f64, bool) {
    let log_z = |v: &[f32]| {
        let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        max + v
            .iter()
            .map(|x| (f64::from(*x) - max).exp())
            .sum::<f64>()
            .ln()
    };
    let (zr, zo) = (log_z(reference), log_z(other));
    let kl = reference
        .iter()
        .zip(other)
        .map(|(r, o)| (f64::from(*r) - zr).exp() * (f64::from(*r) - zr - f64::from(*o) + zo))
        .sum::<f64>();
    let max = reference
        .iter()
        .zip(other)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
    };
    (max, kl, argmax(reference) == argmax(other))
}

/// Profiling aid (no assertion on speed): host graph construction against GPU evaluation for
/// decode steps after a short prompt.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL"]
fn profile_decode_step() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(64);
    for mixed in [false, true] {
        model.reset();
        model.forward_tokens(&tokens)?;
        let (mut build, mut eval, mut head) = (0f64, 0f64, 0f64);
        let steps = 24;
        let mut step_once = |model: &mut Qwen4Moe, step: usize| -> Result<()> {
            let token = tokens[step % tokens.len()];
            let t0 = std::time::Instant::now();
            let streams = model.run_rows(&[token])?;
            let t1 = std::time::Instant::now();
            streams.eval()?;
            let t2 = std::time::Instant::now();
            model.logits(&streams)?;
            let t3 = std::time::Instant::now();
            if step >= 4 {
                build += (t1 - t0).as_secs_f64();
                eval += (t2 - t1).as_secs_f64();
                head += (t3 - t2).as_secs_f64();
            }
            Ok(())
        };
        for step in 0..steps + 4 {
            if mixed {
                crate::lfm2::with_mixed_gemv(|| step_once(&mut model, step))?;
            } else {
                step_once(&mut model, step)?;
            }
        }
        let ms = |s: f64| 1e3 * s / steps as f64;
        eprintln!(
            "PROFILE mixed={mixed} per step: build {:.2} ms, eval {:.2} ms, head {:.2} ms",
            ms(build),
            ms(eval),
            ms(head)
        );
    }
    Ok(())
}

/// SPEED-2026-12-04-QWEN4-D1: the decode GEMV table reproduces MLX's promoted F32 matmul bit
/// for bit on every listed shape, through the production `Projection::forward` gate, and stays
/// off outside the scope and for several rows.
#[test]
#[ignore = "physical Apple GPU"]
fn mixed_gemv_matches_mlx_bit_for_bit() -> Result<()> {
    let shapes = [
        (8192, 256),
        (256, 8192),
        (8192, 4),
        (2048, 8192),
        (2048, 512),
        (2048, 640),
        (4096, 2048),
        (512, 2048),
        (2048, 256),
        (2048, 2048),
        (2048, 1024),
    ];
    for (k, n) in shapes {
        assert!(
            crate::lfm2::mixed_gemv_table(k, n).is_some(),
            "{k}x{n} missing from the table"
        );
        let weight = Array::from_f32(&noise(k as u64 * 31 + n as u64, (k * n) as usize), &[n, k])?
            .astype(Dtype::Float16)?;
        let projection = Projection::tied("test", weight.try_clone()?)?;
        for seed in [3u64, 5, 9, 17] {
            let x = Array::from_f32(&noise(seed, k as usize), &[1, k])?;
            let expected = x.matmul(&weight.transpose(&[1, 0])?)?;
            let mixed = crate::lfm2::with_mixed_gemv(|| projection.forward(&x))?;
            assert_eq!(mixed.shape(), expected.shape());
            assert_eq!(mixed.dtype(), Dtype::Float32);
            let values = mixed.to_f32()?;
            assert!(values.len() == n as usize && values.iter().all(|v| v.is_finite()));
            assert_eq!(
                mixed.to_bytes()?,
                expected.to_bytes()?,
                "{k}x{n} seed {seed}"
            );
            // A wrong geometry is detected by the same comparison (non-vacuous oracle).
            let (bm, bn) = crate::lfm2::mixed_gemv_table(k, n).unwrap();
            let wrong = if bn == 8 { (1, 1) } else { (1, 8) };
            if (bm, bn) != wrong && n % (wrong.0 * 4) == 0 {
                let other = crate::lfm2::mixed_gemv(&x, &weight, k, n, wrong.0, wrong.1)?;
                assert_ne!(
                    other.to_bytes()?,
                    expected.to_bytes()?,
                    "{k}x{n}: geometry must matter"
                );
            }
        }
        // Two rows and F16 rows keep MLX's matmul, inside the scope too.
        let rows = Array::from_f32(&noise(21, (2 * k) as usize), &[2, k])?;
        let scoped = crate::lfm2::with_mixed_gemv(|| projection.forward(&rows))?;
        assert_eq!(
            scoped.to_bytes()?,
            rows.matmul(&weight.transpose(&[1, 0])?)?.to_bytes()?
        );
    }
    Ok(())
}

/// SPEED-2026-12-04-QWEN4-D1 end to end: decode steps through `forward` (mixed GEMV scope)
/// give the same logit bytes as the same steps on MLX's promoted matmul, prompt included.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn decode_mixed_gemv_is_bit_identical() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(40);
    let mut reference = Vec::new();
    for &token in &tokens {
        let streams = model.run_rows(&[token])?;
        reference.push(model.logits(&streams)?.to_bytes()?);
    }
    model.reset();
    for (step, &token) in tokens.iter().enumerate() {
        let logits = model.forward(token)?;
        assert_eq!(
            logits.to_bytes()?,
            reference[step],
            "decode step {step} differs"
        );
    }
    Ok(())
}

/// Profiling aid: per-stage GPU time of decode steps (each stage evaluated on its own, so the
/// sum exceeds an unprofiled step by the synchronisation cost).
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL"]
fn profile_decode_stages() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(64);
    model.forward_tokens(&tokens)?;
    let steps = 16;
    let mut totals = std::collections::BTreeMap::<&str, f64>::new();
    for (step, &token) in tokens.iter().enumerate().take(steps + 2) {
        super::profile::TIMES
            .with(|t| *t.borrow_mut() = Some((std::time::Instant::now(), Vec::new())));
        crate::lfm2::with_mixed_gemv(|| -> Result<()> {
            let streams = model.run_rows(&[token])?;
            streams.eval()?;
            model.logits(&streams)?;
            Ok(())
        })?;
        let times = super::profile::TIMES
            .with(|t| t.borrow_mut().take())
            .unwrap()
            .1;
        if step >= 2 {
            for (label, seconds) in times {
                *totals.entry(label).or_default() += seconds;
            }
        }
    }
    for (label, seconds) in totals {
        eprintln!("STAGE {label}: {:.2} ms/step", 1e3 * seconds / steps as f64);
    }
    Ok(())
}

/// Profiling aid: GPU cost of the 80 HC writes of one decode step, alone in a graph.
#[test]
#[ignore = "profiling; physical Apple GPU"]
fn profile_hc_writes_alone() -> Result<()> {
    let hidden = 2048;
    let streams0 = Array::from_f32(&noise(1, 4 * hidden as usize), &[1, 4 * hidden])?;
    let branch =
        Array::from_f32(&noise(2, hidden as usize), &[1, hidden])?.astype(Dtype::Float16)?;
    let gate = Array::from_f32(&noise(3, 4), &[1, 4])?;
    for (label, count) in [("80 writes", 80), ("1 write", 1)] {
        let mut best = f64::MAX;
        for _ in 0..20 {
            let mut streams = streams0.try_clone()?;
            let t0 = std::time::Instant::now();
            for _ in 0..count {
                streams = Hc::write(&streams, &branch, &gate, hidden)?;
            }
            streams.eval()?;
            best = best.min(t0.elapsed().as_secs_f64());
        }
        eprintln!("HCW {label}: {:.3} ms", best * 1e3);
    }
    Ok(())
}

/// SPEED-2026-12-04-QWEN4-D3: decode with one evaluation per step and sliced async starts gives
/// the same logit bytes as evaluating the streams then the head; then the time of each.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn decode_pipeline_is_bit_identical() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(40);
    let run = |model: &mut Qwen4Moe, pipeline: bool| -> Result<(Vec<Vec<u8>>, f64)> {
        super::with_decode_pipeline(pipeline, || {
            model.reset();
            model.forward_tokens(&tokens[..8])?;
            let mut out = Vec::new();
            let mut times = Vec::new();
            for &token in &tokens[8..] {
                let t0 = std::time::Instant::now();
                let logits = model.forward(token)?;
                times.push(t0.elapsed().as_secs_f64());
                out.push(logits.to_bytes()?);
            }
            times.sort_by(f64::total_cmp);
            Ok((out, times[times.len() / 2]))
        })
    };
    let (reference, _) = run(&mut model, false)?;
    for pipeline in [true, false, true, true, false] {
        let (logits, median) = run(&mut model, pipeline)?;
        assert_eq!(logits.len(), reference.len());
        for (step, (a, b)) in logits.iter().zip(&reference).enumerate() {
            assert_eq!(a, b, "pipeline={pipeline}: step {step} differs");
        }
        eprintln!("D3 pipeline={pipeline}: median step {:.2} ms", median * 1e3);
    }
    Ok(())
}

/// Profiling aid: decode step time per asynchronous slice width (bits checked against stride 10).
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL"]
fn profile_pipeline_stride() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(40);
    let mut reference: Option<Vec<Vec<u8>>> = None;
    model.early_pipeline = None; // the stride applies to the schedule without an early start
    for stride in [10usize, 4, 5, 8, 13, 20, 10, 5, 4] {
        super::PIPELINE_STRIDE_TEST.with(|s| s.set(stride));
        model.reset();
        model.forward_tokens(&tokens[..8])?;
        let mut out = Vec::new();
        let mut times = Vec::new();
        for &token in &tokens[8..] {
            let t0 = std::time::Instant::now();
            let logits = model.forward(token)?;
            times.push(t0.elapsed().as_secs_f64());
            out.push(logits.to_bytes()?);
        }
        times.sort_by(f64::total_cmp);
        match &reference {
            Some(r) => assert!(r == &out, "stride {stride} changed the logits"),
            None => reference = Some(out),
        }
        eprintln!(
            "STRIDE {stride}: median step {:.2} ms",
            times[times.len() / 2] * 1e3
        );
    }
    super::PIPELINE_STRIDE_TEST.with(|s| s.set(0));
    Ok(())
}

/// Profiling aid: per-stage GPU time of one 512-row prompt chunk after `MLXL3_QWEN4_PROFILE_CONTEXT`
/// tokens (default 1536), each stage evaluated on its own.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL"]
fn profile_prefill_stages() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let context: usize = std::env::var("MLXL3_QWEN4_PROFILE_CONTEXT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1536);
    let tokens = prompt_tokens(context + 512);
    for repeat in 0..2 {
        model.reset();
        if context > 0 {
            model.forward_tokens(&tokens[..context])?;
        }
        super::profile::TIMES
            .with(|t| *t.borrow_mut() = Some((std::time::Instant::now(), Vec::new())));
        let t0 = std::time::Instant::now();
        crate::lfm2::with_mixed_gemv(|| -> Result<()> {
            let streams = model.run_rows(&tokens[context..])?;
            streams.eval()?;
            Ok(())
        })?;
        let total = t0.elapsed().as_secs_f64();
        let times = super::profile::TIMES
            .with(|t| t.borrow_mut().take())
            .unwrap()
            .1;
        let mut totals = std::collections::BTreeMap::<&str, f64>::new();
        for (label, seconds) in times {
            *totals.entry(label).or_default() += seconds;
        }
        if repeat == 1 {
            for (label, seconds) in totals {
                eprintln!("PSTAGE ctx {context} {label}: {:.1} ms", seconds * 1e3);
            }
            eprintln!(
                "PSTAGE ctx {context} total (synced stages): {:.1} ms = {:.0} tok/s",
                total * 1e3,
                512. / total
            );
        }
    }
    Ok(())
}

/// SPEED-2026-12-04-QWEN4-P1 on the real table: parallel chunk reads give the words of serial
/// per-token reads, across two chained chunks.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL"]
fn ple_parallel_reads_match_serial() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let Some(ple) = model.layers.iter_mut().find_map(|layer| layer.ple.as_mut()) else {
        panic!("the model must have a PLE layer");
    };
    let tokens: Vec<u32> = (0..700u32).map(|i| (i * 7919 + 13) % 248_000).collect();
    ple.rows.reset();
    let mut serial = Vec::new();
    for &t in &tokens {
        serial.extend(ple.rows.read(t)?);
    }
    ple.rows.reset();
    let mut parallel = ple.rows.read_many(&tokens[..512], 16)?;
    parallel.extend(ple.rows.read_many(&tokens[512..], 16)?);
    assert_eq!(parallel.len(), tokens.len() * model.dims.hidden as usize);
    assert!(
        parallel == serial,
        "parallel PLE rows differ from serial reads"
    );
    Ok(())
}

/// SPEED-2026-12-04-QWEN4-PIPE: the start points of a decode row, against explicit lists.
#[test]
fn pipeline_points_follow_both_schedules() {
    let points = |layers, early, stride| {
        (0..layers)
            .filter(|&index| pipeline_point(index, layers, early, stride))
            .collect::<Vec<_>>()
    };
    // D3: every ten layers, the head evaluates the last slice
    assert_eq!(points(40, None, 10), [9, 19, 29]);
    assert_eq!(points(40, None, 40), [] as [usize; 0]);
    assert_eq!(points(40, None, 1), (0..39).collect::<Vec<_>>());
    // the Qwen3.6 schedule: after the first layer, then every `early` layers
    assert_eq!(
        points(40, Some(4), 10),
        [0, 3, 7, 11, 15, 19, 23, 27, 31, 35]
    );
    assert_eq!(points(40, Some(1), 10), (0..39).collect::<Vec<_>>());
    assert_eq!(points(40, Some(64), 10), [0]);
    for layers in 1..=48 {
        for width in 1..=64 {
            for early in [None, Some(width)] {
                let found = points(layers, early, width);
                assert!(
                    found.iter().all(|&index| index + 1 < layers),
                    "a start after the last layer: {layers} layers, {early:?}, stride {width}"
                );
                let expected = match early {
                    // layer 0, then one start per whole `width` layers before the last one
                    Some(_) if layers > 1 => 1 + (layers - 1) / width - usize::from(width == 1),
                    Some(_) => 0,
                    None => (layers - 1) / width,
                };
                assert_eq!(found.len(), expected, "{layers} layers, {early:?}, {width}");
            }
        }
    }
}

#[test]
fn qwen4_pipeline_setting_is_strict() {
    for invalid in [
        "",
        "-1",
        "1.0",
        " 2",
        "2 ",
        "x",
        "0x2",
        "18446744073709551616",
    ] {
        assert_eq!(pipeline_stride_setting(invalid), None, "{invalid:?}");
    }
    // `0` is the earlier schedule (every ten layers), the others start after layer 0
    assert_eq!(pipeline_stride_setting("0"), Some(None));
    assert_eq!(pipeline_stride_setting("1"), Some(Some(1)));
    assert_eq!(pipeline_stride_setting("9"), Some(Some(9)));
    assert_eq!(pipeline_stride_setting("64"), Some(Some(64)));
    assert_eq!(pipeline_stride_setting("65"), None);
    assert!((1..=64).contains(&EARLY_PIPELINE_DEFAULT));
}

/// SPEED-2026-12-04-QWEN4-PCACHE: a rewound cache is the cache that never went further.
#[test]
fn cache_rewind_matches_a_cache_that_stopped_there() -> Result<()> {
    let rows = |seed, time: i32| -> Result<Array> {
        Array::from_f32(&noise(seed, (2 * time * 8) as usize), &[1, 2, time, 8])?
            .astype(Dtype::Float16)
    };
    // 1 100 rows cross a buffer growth (capacity 1 024 -> 2 048)
    let (first, second, third) = (rows(3, 600)?, rows(5, 500)?, rows(7, 70)?);
    let mut live = Cache::default();
    live.append(&first)?;
    live.append(&second)?;
    assert!(live.rewind(0).is_err() && live.rewind(1101).is_err());
    assert_eq!(live.len, 1100, "a refused rewind changes nothing");
    live.rewind(600)?;
    assert_eq!(live.len, 600);
    assert_eq!(live.view()?.shape(), [1, 2, 600, 8]);
    assert_eq!(live.view()?.to_bytes()?, first.to_bytes()?);
    live.append(&third)?;
    let mut cold = Cache::default();
    cold.append(&first)?;
    cold.append(&third)?;
    assert_eq!(live.len, cold.len);
    assert_eq!(live.view()?.to_bytes()?, cold.view()?.to_bytes()?);
    let expected = Array::concatenate(&[&first, &third], 2)?;
    assert_eq!(live.view()?.to_bytes()?, expected.to_bytes()?);
    Ok(())
}

#[test]
fn qsa_rewind_goes_back_to_a_block_boundary() -> Result<()> {
    let d = test_dims(3);
    let end = 38; // 9 full blocks and a 2-token tail
    let blocks = Array::from_f32(&noise(11, (9 * d.index_dim) as usize), &[9, d.index_dim])?
        .astype(Dtype::Float16)?;
    let mut qsa = bare_qsa(d, &blocks, end);
    let cache_rows = |seed| -> Result<Array> {
        Array::from_f32(
            &noise(seed, (d.kv_heads * end * d.head_dim) as usize),
            &[1, d.kv_heads, end, d.head_dim],
        )?
        .astype(Dtype::Float16)
    };
    let (keys, values) = (cache_rows(13)?, cache_rows(17)?);
    qsa.keys.append(&keys)?;
    qsa.values.append(&values)?;
    qsa.index_tail = Some(Array::zeros_dtype(&[2, d.index_dim], Dtype::Float16)?);
    for invalid in [0, -4, 26, 37, 40] {
        assert!(qsa.rewind(invalid).is_err(), "rewind to {invalid}");
        assert_eq!(
            (qsa.offset, qsa.keys.len),
            (end, end),
            "refusal changed the state"
        );
        assert!(qsa.index_tail.is_some());
    }
    qsa.rewind(24)?;
    assert_eq!((qsa.offset, qsa.keys.len, qsa.values.len), (24, 24, 24));
    assert!(qsa.index_tail.is_none());
    let kept = qsa.blocks.as_ref().context("blocks")?;
    assert_eq!(kept.shape(), [6, d.index_dim]);
    assert_eq!(kept.to_bytes()?, blocks.slice(0, 0, 6)?.to_bytes()?);
    assert_eq!(
        qsa.keys.view()?.to_bytes()?,
        keys.slice(2, 0, 24)?.to_bytes()?
    );
    assert_eq!(
        qsa.values.view()?.to_bytes()?,
        values.slice(2, 0, 24)?.to_bytes()?
    );
    // the whole context is a valid position too
    let mut whole = bare_qsa(d, &blocks, 36);
    whole.keys.append(&keys.slice(2, 0, 36)?)?;
    whole.values.append(&values.slice(2, 0, 36)?)?;
    whole.rewind(36)?;
    assert_eq!(
        whole.blocks.as_ref().context("blocks")?.shape(),
        [9, d.index_dim]
    );
    Ok(())
}

/// Every array of the live state, as bytes: GDN states, PLE histories, QSA rows and block keys.
fn state_bytes(model: &Qwen4Moe) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    for layer in &model.layers {
        match &layer.mixer {
            Mixer::Gdn(gdn) => {
                let (conv, recurrent) = gdn.states()?;
                out.push(conv.to_bytes()?);
                out.push(recurrent.to_bytes()?);
            }
            Mixer::Qsa(qsa) => {
                out.push(qsa.keys.view()?.to_bytes()?);
                out.push(qsa.values.view()?.to_bytes()?);
                out.push(qsa.blocks.as_ref().context("QSA blocks")?.to_bytes()?);
                out.push(i64::from(qsa.offset).to_le_bytes().to_vec());
                assert!(qsa.index_tail.is_none() || qsa.offset % qsa.d.ratio != 0);
            }
        }
        if let Some(ple) = &layer.ple {
            out.push(ple.history.as_ref().context("PLE history")?.to_bytes()?);
            out.extend(ple.rows.previous.map(|token| token.to_le_bytes().to_vec()));
        }
    }
    assert!(
        out.iter().all(|bytes| !bytes.is_empty()),
        "an empty state array"
    );
    Ok(out)
}

/// Index of the first array that differs (a failed `assert_eq!` would print megabytes).
fn first_difference(left: &[Vec<u8>], right: &[Vec<u8>]) -> Option<usize> {
    assert_eq!(left.len(), right.len(), "different numbers of arrays");
    left.iter().zip(right).position(|(a, b)| a != b)
}

/// Logits of `tail` then of the fixed `decode` tokens, one row at a time, as bytes.
fn continue_bytes(model: &mut Qwen4Moe, tail: &[u32], decode: &[u32]) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    if !tail.is_empty() {
        let logits = model.forward_tokens(tail)?;
        last_row(&logits)?;
        out.push(logits.to_bytes()?);
    }
    for &token in decode {
        let logits = model.forward(token)?;
        last_row(&logits)?;
        out.push(logits.to_bytes()?);
    }
    Ok(out)
}

/// SPEED-2026-12-04-QWEN4-PCACHE: a resumed prefix gives the bits of a cold prefill, state and
/// logits, below and above the sparse-attention threshold; a stale prefix is refused.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn prefix_resume_matches_cold_prefill() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(4096);
    let decode = [279u32, 3974, 13, 576, 916, 11];
    // (boundary, tail of the first turn, tail of the next turn)
    for (boundary, first_tail, next_tail) in [
        (512usize, 40usize, 300usize),
        (1024, 0, 77),
        (1024, 20, 1100), // two whole chunks and a tail after the resume, into sparse rows
        (2560, 130, 511), // 640 blocks: sparse rows on both sides of the boundary
        (3072, 3, 0),
    ] {
        let prefix_tokens = &tokens[..boundary];
        let next = tokens[boundary..]
            .iter()
            .rev()
            .take(next_tail)
            .copied()
            .collect::<Vec<_>>();
        // cold reference of the next turn
        model.reset();
        model.forward_tokens(prefix_tokens)?;
        let cold_boundary = state_bytes(&model)?;
        let cold = continue_bytes(&mut model, &next, &decode)?;
        let cold_state = state_bytes(&model)?;
        assert!(!cold.is_empty());
        // first turn: prefill, snapshot at the boundary, tail and a decode that goes further
        model.reset();
        let boundary_logits = model.forward_tokens(prefix_tokens)?;
        last_row(&boundary_logits)?;
        let prefix = model.prefix_snapshot()?;
        assert_eq!(prefix.offset() as usize, boundary);
        assert!(prefix.retained_bytes()? > 0);
        continue_bytes(
            &mut model,
            &tokens[boundary..boundary + first_tail],
            &[13, 8829, 11, 330, 4086, 1052, 785, 13876],
        )?;
        assert!(model.position() as usize > boundary);
        // next turn
        assert!(
            model.resume_prefix(&prefix)?,
            "boundary {boundary}: refused"
        );
        assert_eq!(model.position() as usize, boundary);
        assert_eq!(
            first_difference(&state_bytes(&model)?, &cold_boundary),
            None,
            "boundary {boundary}: state after the resume"
        );
        let again = model.prefix_snapshot()?;
        let warm = continue_bytes(&mut model, &next, &decode)?;
        assert_eq!(
            first_difference(&warm, &cold),
            None,
            "boundary {boundary}: logits after the resume"
        );
        assert_eq!(
            first_difference(&state_bytes(&model)?, &cold_state),
            None,
            "boundary {boundary}: final state"
        );
        // the prefix of before the resume is stale, the one taken after it is not
        let position = model.position();
        assert!(
            !model.resume_prefix(&prefix)?,
            "a stale prefix was accepted"
        );
        assert_eq!(model.position(), position, "a refusal moved the model");
        assert!(model.resume_prefix(&again)?);
        assert_eq!(
            first_difference(&continue_bytes(&mut model, &next, &decode)?, &cold),
            None,
            "boundary {boundary}: second resume"
        );
        model.reset();
        assert!(!model.resume_prefix(&again)?, "a prefix survived a reset");
        assert_eq!(model.position(), 0);
    }
    Ok(())
}

/// SPEED-2026-12-04-QWEN4-PIPE: the Qwen3.6 start schedule gives the bits of an unpipelined row.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn early_pipeline_is_bit_identical() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(72);
    let run = |model: &mut Qwen4Moe,
               pipeline: bool,
               early: Option<usize>|
     -> Result<(Vec<Vec<u8>>, f64)> {
        model.early_pipeline = early;
        super::with_decode_pipeline(pipeline, || {
            model.reset();
            model.forward_tokens(&tokens[..8])?;
            let mut out = Vec::new();
            let mut times = Vec::new();
            for &token in &tokens[8..] {
                let started = std::time::Instant::now();
                let logits = model.forward(token)?;
                times.push(started.elapsed().as_secs_f64());
                out.push(logits.to_bytes()?);
            }
            times.sort_by(f64::total_cmp);
            Ok((out, times[times.len() / 2]))
        })
    };
    let (reference, _) = run(&mut model, false, None)?;
    assert_eq!(reference.len(), 64);
    for early in [
        None,
        Some(4),
        Some(1),
        Some(2),
        Some(3),
        Some(8),
        None,
        Some(4),
    ] {
        let (logits, median) = run(&mut model, true, early)?;
        assert_eq!(
            first_difference(&logits, &reference),
            None,
            "schedule {early:?}"
        );
        eprintln!(
            "PIPE schedule {early:?}: median step {:.2} ms",
            median * 1e3
        );
    }
    model.early_pipeline = Some(EARLY_PIPELINE_DEFAULT);
    Ok(())
}
