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
        positions: Default::default(),
        keys: Cache::default(),
        values: Cache::default(),
        index_tail: None,
        blocks: Some(blocks.try_clone().unwrap()),
        offset,
        slice_budget: 0,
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

/// SPEED-2026-12-04-QWEN4-EMBED-LAZY: rows on demand unless `MLXL3_QWEN4_EMBED_LAZY=0`; anything
/// else than `0` and `1` is refused.
#[test]
fn qwen4_embed_lazy_setting_is_strict() {
    assert_eq!(embed_lazy_setting(None), Some(true));
    assert_eq!(embed_lazy_setting(Some("1")), Some(true));
    assert_eq!(embed_lazy_setting(Some("0")), Some(false));
    for invalid in [
        "", " 0", "0 ", "00", "2", "-1", "true", "false", "on", "off",
    ] {
        assert_eq!(embed_lazy_setting(Some(invalid)), None, "{invalid:?}");
    }
}

/// SPEED-2026-12-04-QWEN4-EMBED-LAZY, the exactness contract: with rows read on demand, the
/// embedding rows (boundary, repeated, random and spaced ids, alone and in threaded batches),
/// the logits of a two-chunk prompt and of the decode steps after it, the live state, and a
/// verification with its commit all have the bytes the resident table gives. Ids past the
/// vocabulary are refused in both modes.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn lazy_embeddings_match_resident() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let vocab = model.dims.vocab as u32;
    let hidden = model.dims.hidden as usize;
    let mut ids = vec![0, 1, vocab - 1, vocab - 1, 0];
    let mut seed = 0x2026_1204_e3be_d000_u64;
    ids.extend((0..256).map(|_| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % u64::from(vocab)) as u32
    }));
    ids.extend((0..64).map(|i| i * (vocab / 64)));
    let prompt = prompt_tokens(PREFILL_CHUNK + 188);
    let decode = [
        279u32, 3974, 13, 576, 916, 11, 330, 8829, 1052, 785, 13876, 38835, 34208, 15678, 5562,
        1549,
    ];
    let drafts = [323u32, 1549, 13];

    type Run = (
        Vec<u8>,
        Vec<Vec<u8>>,
        Vec<Vec<u8>>,
        Vec<Vec<u8>>,
        Vec<Vec<u8>>,
    );
    let run = |model: &mut Qwen4Moe, lazy: bool| -> Result<Run> {
        model.set_lazy_embeddings(lazy)?;
        ensure!(matches!(model.embeddings, Embeddings::Lazy { .. }) == lazy);
        model.reset();
        let rows = model.embedding_rows(&ids)?;
        ensure!(rows.shape() == [ids.len() as i32, hidden as i32]);
        let rows = rows.to_bytes()?;
        ensure!(rows.len() == ids.len() * hidden * 2);
        let single = ids
            .iter()
            .take(8)
            .map(|&id| model.embedding_rows(&[id])?.to_bytes())
            .collect::<Result<Vec<_>>>()?;
        for (i, row) in single.iter().enumerate() {
            ensure!(
                row[..] == rows[i * hidden * 2..(i + 1) * hidden * 2],
                "row {i}"
            );
        }
        ensure!(model.embedding_rows(&[vocab]).is_err());
        let logits = continue_bytes(model, &prompt, &decode)?;
        ensure!(logits.len() == 1 + decode.len());
        let state = state_bytes(model)?;
        let verified = model.verify_rows(&drafts)?.to_bytes()?;
        model.commit_verified(2)?;
        let mut after = state_bytes(model)?;
        after.push(verified);
        after.push(model.forward(785)?.to_bytes()?);
        Ok((rows, single, logits, state, after))
    };
    let resident = run(&mut model, false)?;
    let lazy = run(&mut model, true)?;
    let back = run(&mut model, false)?;
    ensure!(resident.0 == lazy.0, "embedding rows differ");
    ensure!(
        first_difference(&resident.1, &lazy.1).is_none(),
        "single rows differ"
    );
    ensure!(
        first_difference(&resident.2, &lazy.2).is_none(),
        "logits differ at step {:?}",
        first_difference(&resident.2, &lazy.2)
    );
    ensure!(
        first_difference(&resident.3, &lazy.3).is_none(),
        "state differs at array {:?}",
        first_difference(&resident.3, &lazy.3)
    );
    ensure!(
        first_difference(&resident.4, &lazy.4).is_none(),
        "verification differs at array {:?}",
        first_difference(&resident.4, &lazy.4)
    );
    // the comparison is not vacuous: rows hold distinct finite values and the runs repeat
    ensure!(resident.0[..hidden * 2] != resident.0[hidden * 2..hidden * 4]);
    ensure!(resident.0 == back.0 && first_difference(&resident.2, &back.2).is_none());
    // a row shifted by one id is seen
    let shifted = ids.iter().map(|&id| (id + 1) % vocab).collect::<Vec<_>>();
    ensure!(model.embedding_rows(&shifted)?.to_bytes()? != resident.0);
    println!(
        "EMBED_LAZY ids={} values={} logits={} states={} verified={}",
        ids.len(),
        resident.0.len() / 2,
        resident.2.len(),
        resident.3.len(),
        resident.4.len()
    );
    Ok(())
}

/// SPEED-2026-12-05-QWEN4-QSA-SLICES: the slices cover the rows in order; a pass that fits the
/// budget (or a zero budget) is not cut; a cut pass uses the largest slice width that fits (64
/// when none does), every slice but the last has that width, and the last one holds between
/// half a slice and a slice and a half, so no slice is short enough for MLX's few-row kernel.
#[test]
fn qsa_row_slices_cover_the_rows_within_the_budget() {
    let fits = |heads: i32, keys: i32, rows: i32, budget: u64| {
        2 * heads as u128 * keys as u128 * rows as u128 <= u128::from(budget)
    };
    let mut cut = 0usize;
    for heads in [4, 16] {
        for keys in [
            1, 2048, 4096, 16_383, 16_384, 16_385, 32_768, 32_769, 69_632, 262_144,
        ] {
            for budget in [0u64, 1, 1 << 20, 64 << 20, 256 << 20, 4096 << 20] {
                for rows in 0..=1100 {
                    let slices = qsa_row_slices(rows, keys, heads, budget);
                    let label = format!("heads {heads} keys {keys} budget {budget} rows {rows}");
                    assert_eq!(slices.first().map(|s| s.0), Some(0), "{label}");
                    assert_eq!(slices.last().map(|s| s.1), Some(rows), "{label}");
                    assert!(slices.windows(2).all(|w| w[0].1 == w[1].0), "{label}");
                    if budget == 0 || rows == 0 || fits(heads, keys, rows, budget) {
                        assert_eq!(slices.len(), 1, "{label}");
                        continue;
                    }
                    let width = [256, 128, 64]
                        .into_iter()
                        .find(|&w| fits(heads, keys, w, budget))
                        .unwrap_or(64);
                    if slices.len() == 1 {
                        assert!(rows < width + width / 2, "{label}");
                        continue;
                    }
                    cut += 1;
                    let (last, full) = slices.split_last().unwrap();
                    assert!(full.iter().all(|s| s.1 - s.0 == width), "{label}");
                    let tail = last.1 - last.0;
                    assert!(tail >= width / 2 && tail < width + width / 2, "{label}");
                    assert!(slices.iter().all(|s| s.1 - s.0 > 8), "{label}");
                }
            }
        }
    }
    assert!(cut > 10_000, "only {cut} cut passes");
    // a 512-row chunk with 16 heads: one pass up to 16 384 keys, then 256, 128 and 64 rows
    let chunk = |keys| qsa_row_slices(512, keys, 16, QSA_SLICE_BUDGET_DEFAULT);
    assert_eq!(chunk(16_384), [(0, 512)]);
    assert_eq!(chunk(16_385), [(0, 256), (256, 512)]);
    assert_eq!(chunk(32_768).len(), 2);
    assert_eq!(chunk(32_769).len(), 4);
    assert_eq!(chunk(65_536).len(), 4);
    assert_eq!(chunk(69_632).len(), 8);
    assert_eq!(chunk(262_144).len(), 8);
    assert_eq!(
        qsa_row_slices(188, 69_632, 16, QSA_SLICE_BUDGET_DEFAULT),
        [(0, 64), (64, 128), (128, 188)]
    );
    assert_eq!(
        qsa_row_slices(121, 69_632, 16, QSA_SLICE_BUDGET_DEFAULT),
        [(0, 64), (64, 121)]
    );
    assert_eq!(
        qsa_row_slices(120, 69_632, 16, QSA_SLICE_BUDGET_DEFAULT),
        [(0, 120)]
    );
    // degenerate shapes do not panic
    assert_eq!(qsa_row_slices(-3, 10, 16, 1), [(0, 0)]);
    assert_eq!(qsa_row_slices(512, i32::MAX, i32::MAX, 1).len(), 8);
}

/// SPEED-2026-12-05-QWEN4-QSA-SLICES / CACHE-TRIM: strict settings.
#[test]
fn qwen4_memory_settings_are_strict() {
    assert_eq!(qsa_slice_setting("0"), Some(0));
    assert_eq!(qsa_slice_setting("1"), Some(1 << 20));
    assert_eq!(qsa_slice_setting("256"), Some(QSA_SLICE_BUDGET_DEFAULT));
    assert_eq!(qsa_slice_setting("4096"), Some(4096 << 20));
    for invalid in [
        "",
        "-1",
        "+1",
        "1.0",
        " 2",
        "2 ",
        "x",
        "0x2",
        "4097",
        "18446744073709551616",
    ] {
        assert_eq!(qsa_slice_setting(invalid), None, "{invalid:?}");
    }
    assert_eq!(cache_trim_setting(None), Some(true));
    assert_eq!(cache_trim_setting(Some("1")), Some(true));
    assert_eq!(cache_trim_setting(Some("0")), Some(false));
    for invalid in ["", " 0", "0 ", "00", "2", "-1", "true", "off"] {
        assert_eq!(cache_trim_setting(Some(invalid)), None, "{invalid:?}");
    }
    // a trim follows a prompt or a grown cache, and nothing when it is off
    for rows in [0usize, 1, 2, 512] {
        for grew in [false, true] {
            assert_eq!(
                trim_after(true, rows, grew),
                rows > 1 || grew,
                "{rows} {grew}"
            );
            assert!(!trim_after(false, rows, grew));
        }
    }
}

/// SPEED-2026-12-05-QWEN4-QSA-SLICES, component oracle at the real attention shape (16 heads
/// over 2 key heads of 256, no model): the masked attention of prompt rows cut in slices of
/// 256, 128 and 64 rows has the bytes of the one-pass attention, for whole chunks and for
/// chunks with a remainder.
#[test]
#[ignore = "physical Apple GPU"]
fn qsa_sliced_attention_matches_one_pass() -> Result<()> {
    let d = Dims {
        heads: 16,
        kv_heads: 2,
        head_dim: 256,
        index_blocks: 512,
        ..test_dims(512)
    };
    let end = 12_000;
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
    qsa.keys.append(&cache_values(131)?)?;
    qsa.values.append(&cache_values(137)?)?;
    let scale = 1. / (d.head_dim as f32).sqrt();
    let per_row = 2 * d.heads as u64 * end as u64;
    for (case, rows) in [512, 300, 188].into_iter().enumerate() {
        let start = end - rows;
        let query = Array::from_f32(
            &noise(141 + case as u64, (d.heads * rows * d.head_dim) as usize),
            &[1, d.heads, rows, d.head_dim],
        )?
        .astype(Dtype::Float16)?;
        let reduced = Array::from_f32(
            &noise(151 + case as u64, (rows * blocks) as usize),
            &[rows, blocks],
        )?;
        let mask = qsa.sparse_mask(&reduced, rows, start, end)?;
        qsa.slice_budget = 0;
        let whole = qsa
            .masked_attention(&query, qsa.keys.view()?, qsa.values.view()?, scale, &mask)?
            .to_bytes()?;
        ensure!(whole.len() == (d.heads * rows * d.head_dim) as usize * 2);
        let values = Array::from_bytes(&whole, &[d.heads * rows * d.head_dim], Dtype::Float16)?
            .astype(Dtype::Float32)?
            .to_f32()?;
        ensure!(values.iter().all(|v| v.is_finite()), "non-finite attention");
        // the selection matters: the causal attention without it gives other bytes
        let causal =
            Array::sdpa(&query, qsa.keys.view()?, qsa.values.view()?, scale, true)?.to_bytes()?;
        ensure!(causal != whole, "rows {rows}: the mask selects nothing");
        let mut cut = 0;
        for width in QSA_SLICE_ROWS {
            qsa.slice_budget = per_row * width as u64;
            let slices = qsa_row_slices(rows, end, d.heads, qsa.slice_budget);
            if slices.len() == 1 {
                continue;
            }
            ensure!(slices[0] == (0, width), "rows {rows}: slices of {width}");
            cut += 1;
            let sliced = qsa
                .masked_attention(&query, qsa.keys.view()?, qsa.values.view()?, scale, &mask)?
                .to_bytes()?;
            let differing = whole
                .as_chunks::<2>()
                .0
                .iter()
                .zip(sliced.as_chunks::<2>().0)
                .filter(|(a, b)| a != b)
                .count();
            ensure!(
                sliced.len() == whole.len() && differing == 0,
                "rows {rows}, slices of {width}: {differing} of {} values differ",
                whole.len() / 2
            );
        }
        ensure!(cut >= 2, "rows {rows}: only {cut} slice widths were cut");
        println!(
            "QSA_SLICES rows={rows} keys={end} widths_cut={cut} values={}",
            whole.len() / 2
        );
    }
    Ok(())
}

/// Sets the score budget of every QSA layer of the trunk.
fn set_slice_budget(model: &mut Qwen4Moe, budget: u64) {
    for layer in &mut model.layers {
        if let Mixer::Qsa(qsa) = &mut layer.mixer {
            qsa.slice_budget = budget;
        }
    }
}

/// SPEED-2026-12-05-QWEN4-QSA-SLICES on the real model: a prompt past the sparse-attention
/// threshold read with sliced prompt attention (64-row slices) has the logits and the live
/// state of the one-pass attention, as have the decode steps after it.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn sliced_prompt_attention_is_bit_identical() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let prompt = prompt_tokens(4096 + PREFILL_CHUNK + 188);
    let decode = [279u32, 3974, 13, 576, 916, 11, 330, 8829];
    let budget = 1u64 << 20;
    ensure!(
        qsa_row_slices(PREFILL_CHUNK as i32, 4096, model.dims.heads, budget).len() == 8,
        "the budget does not cut a chunk in 64-row slices"
    );
    type Run = (Vec<Vec<u8>>, Vec<Vec<u8>>);
    let run = |model: &mut Qwen4Moe, budget: u64| -> Result<Run> {
        set_slice_budget(model, budget);
        model.reset();
        let logits = continue_bytes(model, &prompt, &decode)?;
        Ok((logits, state_bytes(model)?))
    };
    let whole = run(&mut model, 0)?;
    let sliced = run(&mut model, budget)?;
    ensure!(whole.0.len() == 1 + decode.len());
    ensure!(
        first_difference(&whole.0, &sliced.0).is_none(),
        "logits differ at step {:?}",
        first_difference(&whole.0, &sliced.0)
    );
    ensure!(
        first_difference(&whole.1, &sliced.1).is_none(),
        "state differs at array {:?}",
        first_difference(&whole.1, &sliced.1)
    );
    println!(
        "QSA_SLICES model logits={} states={}",
        whole.0.len(),
        whole.1.len()
    );
    Ok(())
}

/// SPEED-2026-12-05-QWEN4-CACHE-TRIM on the real model: with the trim, logits and state keep
/// their bytes, and the allocator holds fewer free bytes after a prompt and after the decode
/// step that grows the QSA caches past 1 024 rows.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn cache_trim_keeps_values_and_returns_free_buffers() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let prompt = prompt_tokens(1020);
    let decode = [279u32, 3974, 13, 576, 916, 11, 330, 8829];
    type Run = (Vec<Vec<u8>>, Vec<Vec<u8>>, u64, u64);
    let run = |model: &mut Qwen4Moe, trim: bool| -> Result<Run> {
        model.trim_cache = trim;
        model.reset();
        crate::array::clear_cache()?;
        let mut logits = vec![model.forward_tokens(&prompt)?.to_bytes()?];
        let after_prompt = crate::array::memory_stats(false)?.mlx_cache_bytes;
        for &token in &decode {
            logits.push(model.forward(token)?.to_bytes()?);
        }
        ensure!(model.position() > 1024, "the caches did not grow");
        let after_growth = crate::array::memory_stats(false)?.mlx_cache_bytes;
        Ok((logits, state_bytes(model)?, after_prompt, after_growth))
    };
    let kept = run(&mut model, false)?;
    let trimmed = run(&mut model, true)?;
    ensure!(
        first_difference(&kept.0, &trimmed.0).is_none(),
        "logits differ"
    );
    ensure!(
        first_difference(&kept.1, &trimmed.1).is_none(),
        "state differs"
    );
    println!(
        "CACHE_TRIM free bytes after prompt {} -> {}, after growth {} -> {}",
        kept.2, trimmed.2, kept.3, trimmed.3
    );
    ensure!(trimmed.2 < kept.2, "the prompt trim returned nothing");
    ensure!(trimmed.3 <= kept.3, "the growth trim kept more");
    Ok(())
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

/// ENGINE-2026-12-04-QWEN4-MTP: the marks a cache can go back to are exactly the positions it
/// went through, each with its own block count and indexer tail.
#[test]
fn qsa_marks_name_only_positions_the_cache_holds() {
    assert!(qsa_mark_valid(0, 0, 0, 0, 0, 4));
    assert!(qsa_mark_valid(511, 127, 3, 600, 150, 4));
    assert!(qsa_mark_valid(512, 128, 0, 512, 128, 4));
    // ahead of the cache
    assert!(!qsa_mark_valid(513, 128, 1, 512, 128, 4));
    // a tail or a block count of another position
    assert!(!qsa_mark_valid(511, 127, 2, 600, 150, 4));
    assert!(!qsa_mark_valid(511, 128, 3, 600, 150, 4));
    assert!(!qsa_mark_valid(512, 127, 4, 600, 150, 4));
    // a cache that lost block keys it should have
    assert!(!qsa_mark_valid(512, 128, 0, 600, 127, 4));
    assert!(!qsa_mark_valid(-4, -1, 0, 600, 150, 4));
    assert!(!qsa_mark_valid(0, 0, 0, 0, 0, 0));
    assert!(!qsa_mark_valid(4, 0, 0, 8, 2, -4));
    for ratio in 1..=5 {
        for live in 0..=23 {
            let live_blocks = live / ratio;
            let mut valid = 0;
            for offset in -2..=26 {
                for blocks in -1..=27 {
                    for tail in -1..=5 {
                        if qsa_mark_valid(offset, blocks, tail, live, live_blocks, ratio) {
                            valid += 1;
                            assert!((0..=live).contains(&offset));
                            assert_eq!(blocks * ratio + tail, offset);
                            assert!((0..ratio).contains(&tail));
                        }
                    }
                }
            }
            assert_eq!(valid, live + 1, "ratio {ratio}, {live} rows");
        }
    }
}

/// ENGINE-2026-12-04-QWEN4-MTP: a commit keeps 1..=total rows of the verification the cache
/// is still at the end of.
#[test]
fn verified_offsets_keep_a_prefix_of_the_pending_rows() {
    assert_eq!(verified_offset(100, 4, 1, 104), Some(101));
    assert_eq!(verified_offset(100, 4, 3, 104), Some(103));
    assert_eq!(verified_offset(100, 4, 4, 104), Some(104));
    assert_eq!(verified_offset(1, 2, 2, 3), Some(3));
    // nothing kept, more than was verified
    assert_eq!(verified_offset(100, 4, 0, 104), None);
    assert_eq!(verified_offset(100, 4, 5, 104), None);
    // the cache is not where the verification left it
    assert_eq!(verified_offset(100, 4, 2, 103), None);
    assert_eq!(verified_offset(100, 4, 2, 105), None);
    // no verification from an empty cache, no overflow
    assert_eq!(verified_offset(0, 2, 1, 2), None);
    assert_eq!(verified_offset(i32::MAX - 1, 4, 1, i32::MAX), None);
    assert_eq!(verified_offset(100, usize::MAX, 1, 104), None);
    assert_eq!(verified_offset(100, 4, usize::MAX, 104), None);
    for base in 1..40 {
        for total in 0..=MAX_VERIFY_ROWS + 1 {
            for retained in 0..=MAX_VERIFY_ROWS + 2 {
                let kept = verified_offset(base, total, retained, base + total as i32);
                assert_eq!(kept.is_some(), (1..=total).contains(&retained));
                if let Some(offset) = kept {
                    assert!(offset > base && offset <= base + total as i32);
                    assert_eq!((offset - base) as usize, retained);
                }
            }
        }
    }
}

/// ENGINE-2026-12-04-QWEN4-MTP, hypothesis B: 2 to 4 F32 rows through the multi-row GEMV give
/// the bytes of each row through the single-row kernel, on every shape of the table, through
/// the production `Projection::forward_rows` gate; a wrong geometry is detected.
#[test]
#[ignore = "physical Apple GPU"]
fn mixed_gemv_rows_match_single_rows_bit_for_bit() -> Result<()> {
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
        let (bm, bn) = crate::lfm2::mixed_gemv_table(k, n).context("table shape")?;
        let weight = Array::from_f32(&noise(k as u64 * 37 + n as u64, (k * n) as usize), &[n, k])?
            .astype(Dtype::Float16)?;
        let projection = Projection::tied("test", weight.try_clone()?)?;
        for count in 2..=crate::lfm2::MIXED_GEMV_MAX_ROWS {
            let rows = (0..count)
                .map(|row| Array::from_f32(&noise(41 + row as u64 * 7, k as usize), &[1, k]))
                .collect::<Result<Vec<_>>>()?;
            let (single, shared, serial) = crate::lfm2::with_mixed_gemv(|| -> Result<_> {
                let single = rows
                    .iter()
                    .map(|row| projection.forward(row))
                    .collect::<Result<Vec<_>>>()?;
                let shared = projection.forward_rows(&rows)?;
                let serial = crate::lfm2::with_rows_gemv(false, || projection.forward_rows(&rows))?;
                Ok((single, shared, serial))
            })?;
            assert_eq!(shared.len(), rows.len());
            for (row, ((single, shared), serial)) in
                single.iter().zip(&shared).zip(&serial).enumerate()
            {
                assert_eq!(shared.shape(), [1, n]);
                assert_eq!(shared.dtype(), Dtype::Float32);
                let values = shared.to_f32()?;
                assert!(values.len() == n as usize && values.iter().all(|v| v.is_finite()));
                assert!(values.iter().any(|&v| v != 0.), "{k}x{n}: empty row {row}");
                assert_eq!(
                    shared.to_bytes()?,
                    single.to_bytes()?,
                    "{k}x{n} rows {count} row {row}"
                );
                assert_eq!(serial.to_bytes()?, single.to_bytes()?);
            }
            // rows differ from each other: a kernel that mixed them up would be seen
            assert_ne!(shared[0].to_bytes()?, shared[1].to_bytes()?);
            // a wrong geometry changes the rounding (non-vacuous oracle)
            let wrong = if bn == 8 { (1, 1) } else { (1, 8) };
            if (bm, bn) != wrong && n % (wrong.0 * 4) == 0 {
                let batch = Array::concatenate(&rows.iter().collect::<Vec<_>>(), 0)?;
                let other = crate::lfm2::mixed_gemv_rows(&batch, &weight, k, n, wrong.0, wrong.1)?;
                assert_ne!(
                    other.slice(0, 0, 1)?.to_bytes()?,
                    single[0].to_bytes()?,
                    "{k}x{n}: geometry must matter"
                );
            }
        }
        // outside the scope, and for F16 rows, every row keeps `forward`
        let rows = (0..2)
            .map(|row| Array::from_f32(&noise(53 + row, k as usize), &[1, k]))
            .collect::<Result<Vec<_>>>()?;
        for (row, output) in rows.iter().zip(projection.forward_rows(&rows)?) {
            assert_eq!(output.to_bytes()?, projection.forward(row)?.to_bytes()?);
        }
    }
    Ok(())
}

/// One row of a serial reference: logit bytes, live state and hidden row after it.
struct SerialRow {
    logits: Vec<u8>,
    state: Vec<Vec<u8>>,
    hidden: Vec<u8>,
}

/// Serial reference of a verification: each of `rows` decoded alone.
fn serial_rows(model: &mut Qwen4Moe, rows: &[u32]) -> Result<Vec<SerialRow>> {
    rows.iter()
        .map(|&token| {
            let logits = model.forward(token)?;
            last_row(&logits)?;
            Ok(SerialRow {
                logits: logits.to_bytes()?,
                state: state_bytes(model)?,
                hidden: model.mtp_hidden()?.to_bytes()?,
            })
        })
        .collect()
}

/// The enabled production dispatcher must execute both fused projections in every HC.
/// Compare the verified rows with independent, single-row autoregressive steps.
#[test]
#[ignore = "set MLXL3_MIA_V2_HC=1 and MLXL3_QWEN4_TEST_MODEL to Mia v2 12GB on M5"]
fn mia_hc_pair_matches_serial_decode() -> Result<()> {
    let mut model = test_model().context("MLXL3_QWEN4_TEST_MODEL must be set")?;
    assert_eq!(std::env::var("MLXL3_MIA_V2_HC").as_deref(), Ok("1"));
    crate::lfm2::with_mixed_gemv(|| -> Result<()> {
        let hc = &model.layers[0].attn_hc;
        let rows = [4u64, 73].map(|seed| Array::from_f32(&noise(seed, 8192), &[1, 8192]));
        let [a, b] = rows;
        let rows = [a?, b?];
        let before = HC_PAIR_CALLS.with(std::cell::Cell::get);
        let actual = hc.read_rows(&rows)?;
        assert_eq!(HC_PAIR_CALLS.with(std::cell::Cell::get) - before, 1);
        assert_eq!(actual.len(), 2);
        for (i, (mixed, gate)) in actual.into_iter().enumerate() {
            let (expected, expected_gate) = hc.read(&rows[i])?;
            let values = mixed.to_f32()?;
            assert_eq!(mixed.shape(), [1, 2048]);
            assert_eq!(values.len(), 2048);
            assert!(values.iter().all(|v| v.is_finite()) && values.iter().any(|&v| v != 0.0));
            assert!(mixed.to_bytes()? == expected.to_bytes()?, "HC mix row {i}");
            assert!(
                gate.context("gate")?.to_bytes()?
                    == expected_gate.context("serial gate")?.to_bytes()?
            );
        }
        Ok(())
    })?;
    let tokens = prompt_tokens(516);
    let drafts = &tokens[512..514];
    model.forward_tokens(&tokens[..512])?.eval()?;
    let prefix = model.prefix_snapshot()?;
    let serial = serial_rows(&mut model, drafts)?;
    assert!(model.resume_prefix(&prefix)?);
    let before = HC_PAIR_CALLS.with(std::cell::Cell::get);
    let logits = model.verify_rows(drafts)?;
    assert_eq!(logits.shape(), [1, 2, 248320]);
    // Each layer reads the attention and MLP HC. The output mixer reads the final hidden rows.
    let hc_reads = 2 * model.layers.len() as u64 + 1;
    assert_eq!(HC_PAIR_CALLS.with(std::cell::Cell::get) - before, hc_reads);
    for (i, expected) in serial.iter().enumerate() {
        let got = logits.slice(1, i as i32, i as i32 + 1)?;
        last_row(&got)?;
        assert!(
            got.to_bytes()? == expected.logits,
            "HC-pair logits at row {i}"
        );
    }
    let kept = model.commit_verified(2)?;
    assert_eq!(kept.len(), 2);
    for (i, row) in kept.iter().enumerate() {
        assert!(
            row.to_bytes()? == serial[i].hidden,
            "HC-pair hidden row {i}"
        );
    }
    let state = state_bytes(&model)?;
    assert!(!state.is_empty() && state.iter().all(|v| !v.is_empty()));
    assert_eq!(first_difference(&state, &serial[1].state), None);
    Ok(())
}

/// ENGINE-2026-12-04-QWEN4-MTP, the exactness contract of the verification: every row of
/// `verify_rows` has the logit bytes of the same row decoded alone, and after keeping any
/// prefix of the rows the live state (GDN, QSA rows and blocks, PLE) and the hidden row are
/// the bytes of a model that decoded only those rows, as are the next decode steps. Checked
/// below and above the sparse-attention threshold and at every alignment of the QSA blocks.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn verify_rows_match_serial_decode() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(4096);
    let drafts = [279u32, 3974, 13, 576, 916, 11, 330, 8829];
    let after = [1052u32, 785];
    // back to the boundary (`prefix_resume_matches_cold_prefill` is the oracle of that), then
    // `lead` decoded rows
    fn rewind(model: &mut Qwen4Moe, prefix: &mut Qwen4Prefix, lead: &[u32]) -> Result<()> {
        ensure!(model.resume_prefix(prefix)?, "prefix refused");
        *prefix = model.prefix_snapshot()?;
        continue_bytes(model, &[], lead)?;
        Ok(())
    }
    let mut checked = 0;
    for boundary in [512usize, 2560] {
        model.reset();
        model.forward_tokens(&tokens[..boundary])?;
        let mut prefix = model.prefix_snapshot()?;
        // 0 to 3 decoded rows first: the verification starts anywhere inside a QSA block
        for shift in 0..4usize {
            let lead = &tokens[boundary..boundary + shift];
            for count in 2..=MAX_VERIFY_ROWS {
                let rows = &drafts[shift..shift + count];
                rewind(&mut model, &mut prefix, lead)?;
                let serial = serial_rows(&mut model, rows)?;
                for retained in 1..=count {
                    let label =
                        format!("boundary {boundary} shift {shift} rows {count} kept {retained}");
                    // serial continuation after `retained` rows
                    rewind(&mut model, &mut prefix, lead)?;
                    serial_rows(&mut model, &rows[..retained])?;
                    let expected_next = continue_bytes(&mut model, &[], &after)?;
                    // the verification
                    rewind(&mut model, &mut prefix, lead)?;
                    let base = model.position();
                    let logits = model.verify_rows(rows)?;
                    assert_eq!(logits.shape(), [1, count as i32, model.dims.vocab]);
                    assert_eq!(model.position(), base + count as i32);
                    for (row, expected) in serial.iter().enumerate() {
                        let got = logits.slice(1, row as i32, row as i32 + 1)?;
                        last_row(&got)?;
                        assert_eq!(
                            got.to_bytes()?,
                            expected.logits,
                            "{label}: logits of row {row}"
                        );
                    }
                    let hidden = model.commit_verified(retained)?;
                    assert_eq!(hidden.len(), retained);
                    assert_eq!(model.position(), base + retained as i32);
                    for (row, kept) in hidden.iter().enumerate() {
                        assert_eq!(
                            kept.to_bytes()?,
                            serial[row].hidden,
                            "{label}: hidden {row}"
                        );
                    }
                    assert_eq!(
                        model.mtp_hidden()?.to_bytes()?,
                        serial[retained - 1].hidden,
                        "{label}: last hidden"
                    );
                    assert_eq!(
                        first_difference(&state_bytes(&model)?, &serial[retained - 1].state),
                        None,
                        "{label}: state"
                    );
                    assert_eq!(
                        first_difference(&continue_bytes(&mut model, &[], &after)?, &expected_next),
                        None,
                        "{label}: next decode steps"
                    );
                    checked += 1;
                }
            }
        }
        // pending rows refuse everything but their commit, and an error resets the caches
        rewind(&mut model, &mut prefix, &[])?;
        model.verify_rows(&drafts[..2])?;
        assert!(
            model.mtp_hidden().is_err(),
            "pending rows have no hidden row yet"
        );
        assert!(model.prefix_snapshot().is_err());
        let position = model.position();
        assert!(!model.resume_prefix(&prefix)?, "resumed over pending rows");
        assert_eq!(model.position(), position, "a refusal moved the model");
        assert!(model.forward(13).is_err(), "decoded over pending rows");
        assert_eq!(model.position(), 0);
    }
    assert_eq!(checked, 2 * 4 * (2 + 3 + 4));
    assert!(model.commit_verified(1).is_err(), "nothing to commit");
    assert!(
        model.verify_rows(&[13, 11]).is_err(),
        "verification of an empty cache"
    );
    for retained in [0usize, 3] {
        model.forward_tokens(&tokens[..8])?;
        model.verify_rows(&[13, 11])?;
        assert!(
            model.commit_verified(retained).is_err(),
            "kept {retained} of 2"
        );
        assert_eq!(model.position(), 0, "a refused commit resets");
    }
    for invalid in [&[13u32][..], &[13, 11, 13, 11, 13], &[13, u32::MAX]] {
        model.forward_tokens(&tokens[..8])?;
        assert!(model.verify_rows(invalid).is_err());
        assert_eq!(model.position(), 0, "a refused verification resets");
    }
    Ok(())
}

/// The head of the test model, with the prompt read by both.
fn mtp_prefill(model: &mut Qwen4Moe, head: &mut Qwen4MtpHead, tokens: &[u32]) -> Result<Array> {
    let mut logits = None;
    let mut start = usize::try_from(model.position())?;
    while start < tokens.len() {
        let end = (start + PREFILL_CHUNK).min(tokens.len());
        logits = Some(head.prefill_chunk(model, tokens, start, end)?);
        start = end;
    }
    logits.context("empty prompt")
}

fn greedy(logits: &Array) -> Result<u32> {
    logits
        .chat_greedy_ids()?
        .last()
        .copied()
        .context("no greedy token")
}

/// A greedy MTP decode of `steps` tokens after `tokens` from reset caches, with the prompt
/// logits' bytes and the session's counters.
fn mtp_greedy_tokens(
    model: &mut Qwen4Moe,
    head: &mut Qwen4MtpHead,
    tokens: &[u32],
    depth: usize,
    steps: usize,
    lookup: bool,
) -> Result<(Vec<u8>, Vec<u32>, Qwen4MtpSession)> {
    model.reset();
    head.reset();
    let logits = mtp_prefill(model, head, tokens)?;
    assert_eq!(head.position(), model.position() - 1);
    let mut session = Qwen4MtpSession::new(depth)?;
    if lookup {
        session.enable_prompt_lookup(tokens);
    }
    let limit = model.context_limit() as usize;
    let mut emitted = vec![greedy(&logits)?];
    while emitted.len() <= steps {
        let anchor = *emitted.last().context("anchor")?;
        let next = session.advance_sampled(
            model,
            head,
            anchor,
            limit,
            steps + 1 - emitted.len(),
            |_| true,
            None,
        )?;
        emitted.push(next);
    }
    assert_eq!(
        head.position(),
        model.position() - 1,
        "head follows the trunk"
    );
    Ok((logits.to_bytes()?, emitted, session))
}

/// ENGINE-2026-12-04-QWEN4-MTP end to end: at depths 1, 2 and 3 the greedy MTP session emits
/// the tokens of the plain greedy decode, the head's prefill leaves the trunk logits
/// untouched, and the head does draft (accepted and rejected cycles both counted).
///
/// ENGINE-2026-12-04-QWEN4-MTP-BOOSTS: the same holds for every draft variant: device chain
/// with the compact projection (default), with EVICT, with prompt lookup (on a prompt that
/// repeats itself, where lookup must draft), and with the full head.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn mtp_greedy_session_matches_greedy_decode() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    assert!(model.has_mtp_head(), "the test checkpoint must carry mtp.*");
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    assert!(
        head.compact(),
        "the compact projection must be prepared for this checkpoint"
    );
    assert!(head.evict(), "EVICT is on by default");
    const STEPS: usize = 96;
    let repeated = {
        let mut tokens = prompt_tokens(700);
        tokens.extend_from_within(..300);
        tokens
    };
    let prompts = [prompt_tokens(600), prompt_tokens(2600), repeated];
    let mut references = Vec::new();
    for tokens in &prompts {
        model.reset();
        let plain = model.forward_tokens(tokens)?;
        let mut reference = vec![greedy(&plain)?];
        while reference.len() <= STEPS {
            let logits = model.forward(*reference.last().context("anchor")?)?;
            reference.push(greedy(&logits)?);
        }
        references.push((plain.to_bytes()?, reference));
    }
    for variant in ["compact", "compact+evict", "compact+lookup", "full"] {
        head.set_evict(variant.contains("evict"));
        if variant == "full" {
            head.use_full_head();
        }
        let lookup = variant.contains("lookup");
        for (tokens, (plain, reference)) in prompts.iter().zip(&references) {
            for depth in 1..=3 {
                let (logits, emitted, session) =
                    mtp_greedy_tokens(&mut model, &mut head, tokens, depth, STEPS, lookup)?;
                let label = format!("{variant} prompt {} depth {depth}", tokens.len());
                assert_eq!(&logits, plain, "{label}: prefill logits with the head");
                assert_eq!(&emitted, reference, "{label}");
                assert!(session.blocks > 0 && session.proposed >= session.blocks);
                assert!(session.accepted <= session.proposed);
                if lookup && tokens.len() == 1000 {
                    assert!(session.lookup_blocks > 0, "{label}: lookup never drafted");
                }
                if !lookup {
                    assert_eq!(session.lookup_blocks, 0, "{label}");
                }
                eprintln!(
                    "qwen4 mtp {label}: {} cycles ({} lookup), {}/{} drafts accepted",
                    session.blocks, session.lookup_blocks, session.accepted, session.proposed
                );
            }
        }
    }
    Ok(())
}

/// Serial one-token steps are an independent oracle for both committed states.
#[test]
#[ignore = "needs MLXL3_QWEN4_MTP_COPY=1, MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn widened_copy_rejects_and_rejoins_serial_decode() -> Result<()> {
    let mut model = test_model().context("missing Qwen4 test checkpoint")?;
    let mut head = Qwen4MtpHead::load(model.checkpoint_path(), &model)?;
    assert!(head.compact() && !model.embeddings_resident());
    let tokens = prompt_tokens(128);
    let initial = mtp_prefill(&mut model, &mut head, &tokens)?;
    let mut emitted = vec![greedy(&initial)?];
    let steps = 41;
    for i in 0..steps {
        let anchor = emitted[i];
        head.extend_cache(&model, model.mtp_hidden()?, &[anchor])?;
        let logits = model.forward(anchor)?;
        assert_eq!(last_row(&logits)?.len(), model.dims.vocab as usize);
        emitted.push(greedy(&logits)?);
    }
    let trunk = state_bytes(&model)?;
    let cache = head.cache_bytes()?;
    assert!(!trunk.is_empty() && cache.iter().skip(1).any(|b| !b.is_empty()));
    let hidden = model.mtp_hidden()?.to_bytes()?;
    let after = model.forward(emitted[steps])?;
    last_row(&after)?;
    let expected = after.to_bytes()?;
    model.reset();
    head.reset();
    let mut anchor = greedy(&mtp_prefill(&mut model, &mut head, &tokens)?)?;
    assert_eq!(anchor, emitted[0]);
    // Seed only the lookup index. Unique markers keep the first three sites
    // unambiguous even if the serial continuation is itself periodic.
    let markers: Vec<_> = (0..model.dims.vocab as u32)
        .filter(|id| !emitted.contains(id))
        .take(7)
        .collect();
    assert_eq!(markers.len(), 7);
    let mut history = emitted.clone();
    history.extend_from_slice(&markers);
    history.extend_from_slice(&emitted[..6]);
    // The first two windows consume 2 + 3 tokens including their bonuses.
    // Reject the very first proposal of the third window, then rejoin.
    let wrong = (emitted[6] + 1) % model.dims.vocab as u32;
    history.extend_from_slice(&[wrong, emitted[7], emitted[8]]);
    history.extend_from_slice(&markers);
    let mut session = Qwen4MtpSession::new(1)?;
    session.enable_prompt_lookup(&history);
    for (i, &expected_id) in emitted.iter().enumerate().skip(1) {
        if i == 6 {
            assert_eq!(session.lookup_blocks, 2);
            assert_eq!(model.position() as usize, tokens.len() + 5);
        }
        anchor = session.advance_sampled(
            &mut model,
            &mut head,
            anchor,
            tokens.len() + steps,
            steps + 1 - i,
            |_| true,
            None,
        )?;
        assert_eq!(anchor, expected_id, "output {i}");
        if i == 6 {
            assert_ne!(anchor, wrong);
            assert_eq!(session.lookup_accept_histogram.counts()[3][0], 1);
            assert_eq!(model.position() as usize, tokens.len() + 6);
        }
        assert_eq!(head.position(), model.position() - 1);
    }
    let counts = session.lookup_accept_histogram.counts();
    assert!(
        counts[1][1] > 0 && counts[2][2] > 0 && counts[3][3] > 0,
        "{counts:?}"
    );
    assert!(counts[3][0] > 0, "missing rejection: {counts:?}");
    assert!(
        session.lookup_blocks > 4,
        "copy must resume after the rejection"
    );
    assert_eq!(model.position() as usize, tokens.len() + steps);
    assert_eq!(first_difference(&state_bytes(&model)?, &trunk), None);
    assert_eq!(first_difference(&head.cache_bytes()?, &cache), None);
    assert!(model.mtp_hidden()?.to_bytes()? == hidden);
    let next = model.forward(anchor)?;
    last_row(&next)?;
    assert!(next.to_bytes()? == expected);
    eprintln!(
        "copy windows {counts:?}, {} cycles, {} IDs",
        session.blocks,
        emitted.len()
    );
    Ok(())
}

/// ENGINE-2026-12-04-QWEN4-MTP with the prompt cache: a trunk prefix that carries the head's
/// position brings both back, and the next turn then drafts and decodes as after a cold
/// prefill; a prefix without the head, or of a head that was reset, is refused by the head.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn mtp_prefix_resume_matches_cold_prefill() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    let tokens = prompt_tokens(1400);
    let boundary = 1024;
    let turn = |model: &mut Qwen4Moe, head: &mut Qwen4MtpHead| -> Result<(Vec<u8>, Vec<u32>)> {
        let logits = mtp_prefill(model, head, &tokens)?;
        let mut session = Qwen4MtpSession::new(2)?;
        let mut emitted = vec![greedy(&logits)?];
        while emitted.len() <= 40 {
            let anchor = *emitted.last().context("anchor")?;
            let limit = model.context_limit() as usize;
            emitted.push(session.advance_sampled(
                model,
                head,
                anchor,
                limit,
                41 - emitted.len(),
                |_| true,
                None,
            )?);
        }
        Ok((logits.to_bytes()?, emitted))
    };
    // cold reference
    model.reset();
    head.reset();
    let cold = turn(&mut model, &mut head)?;
    // first turn up to the boundary, prefix with the head, then further
    model.reset();
    head.reset();
    mtp_prefill(&mut model, &mut head, &tokens[..boundary])?;
    let bare = model.prefix_snapshot()?;
    assert!(bare.head().is_none());
    let mut prefix = model.prefix_snapshot()?;
    prefix.set_head(head.prefix()?);
    assert!(
        prefix.retained_bytes()? > bare.retained_bytes()?,
        "the head tail is counted"
    );
    turn(&mut model, &mut head)?;
    assert!(model.position() as usize > tokens.len());
    // next turn: both go back
    let position = prefix.head().context("head position")?;
    assert!(
        !head.can_resume(position, prefix.offset() + 1),
        "another trunk position"
    );
    assert!(head.can_resume(position, prefix.offset()));
    assert!(model.resume_prefix(&prefix)?);
    assert!(head.resume(position, prefix.offset())?);
    assert_eq!(
        (model.position() as usize, head.position() as usize),
        (boundary, boundary - 1)
    );
    assert_eq!(turn(&mut model, &mut head)?, cold, "turn after the resume");
    // the head's epoch moved on: the same position is stale now, as after a reset
    assert!(!head.can_resume(position, prefix.offset()));
    assert!(!head.resume(position, prefix.offset())?);
    let fresh = head.prefix()?;
    head.reset();
    assert!(!head.can_resume(&fresh, model.position()));
    Ok(())
}

/// ENGINE-2026-12-04-QWEN4-MTP-BOOSTS (Q4M-CHAIN): the head's cache after one grouped
/// extension of 2 to 4 rows holds the bytes of one extension per row, from the same prefix.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn mtp_batched_extend_matches_row_extend() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    let mut checked = 0;
    // prompts whose head cache ends inside an indexer block and right before its end
    for prompt in [600usize, 2600, 1023] {
        let tokens = prompt_tokens(prompt + 4);
        model.reset();
        head.reset();
        mtp_prefill(&mut model, &mut head, &tokens[..prompt])?;
        // the trunk rows of the next tokens, as a commit would return them
        let mut rows = Vec::new();
        let mut hidden = model.mtp_hidden()?.try_clone()?;
        for &token in &tokens[prompt..] {
            rows.push(hidden.try_clone()?);
            model.forward(token)?;
            hidden = model.mtp_hidden()?.try_clone()?;
        }
        let pairs = &tokens[prompt..];
        // a resumed prefix renews the head's epoch: take the base again after each resume
        let offset = head.position() + 1;
        for count in 2..=4 {
            let base = head.prefix()?;
            for (row, &token) in rows.iter().zip(pairs).take(count) {
                head.extend_cache(&model, row, &[token])?;
            }
            head.eval_cache()?;
            let serial = head.cache_bytes()?;
            assert!(head.resume(&base, offset)?, "back to the prefix");
            let base = head.prefix()?;
            head.extend_cache_rows(&model, &rows[..count], &pairs[..count])?;
            head.eval_cache()?;
            assert_eq!(
                head.cache_bytes()?,
                serial,
                "prompt {prompt}: {count} grouped rows"
            );
            assert!(head.resume(&base, offset)?, "back to the prefix");
            checked += 1;
        }
    }
    assert_eq!(checked, 9);
    // mismatched rows and tokens are refused
    assert!(head.extend_cache_rows(&model, &[], &[]).is_err());
    let row = model.mtp_hidden()?.try_clone()?;
    assert!(
        head.extend_cache_rows(&model, &[row.try_clone()?, row], &[13])
            .is_err()
    );
    Ok(())
}

/// ENGINE-2026-12-04-QWEN4-MTP-BOOSTS (Q4M-CHAIN, diagnostic): the device chain proposes the
/// host chain's tokens. Its argmax reads the scores rather than their log-probabilities, so a
/// tie broken differently is reported, not failed; anything else fails.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn mtp_device_chain_matches_host_chain() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    let mut compared = 0;
    let mut different = 0;
    for full in [false, true] {
        if full {
            head.use_full_head();
        }
        for evict in [false, true] {
            head.set_evict(evict);
            let tokens = prompt_tokens(640);
            model.reset();
            head.reset();
            mtp_prefill(&mut model, &mut head, &tokens[..600])?;
            for &anchor in &tokens[600..] {
                let hidden = model.mtp_hidden()?.try_clone()?;
                let (device, host) = head.both_chains(&model, &hidden, anchor, 3)?;
                assert_eq!(device.len(), 3);
                compared += 1;
                if device != host {
                    different += 1;
                    eprintln!(
                        "chain difference (full {full}, evict {evict}): {device:?} vs {host:?}"
                    );
                }
                // the chain left the anchor's pair in the head: the trunk reads the anchor
                model.forward(anchor)?;
                assert_eq!(head.position(), model.position() - 1);
            }
        }
    }
    eprintln!("qwen4 mtp device chain: {different} of {compared} chains differ");
    assert!(
        different * 20 <= compared,
        "{different} of {compared} chains differ: more than argmax ties"
    );
    Ok(())
}

/// ENGINE-2026-12-04-QWEN4-MTP-BOOSTS (Q4M-HEAD): the compact projection's scores follow the
/// full EXL3 head on its rows (relative error of the score vector below 0.2, the Q4 bound of
/// the 3.6 head) and its argmax agreement is reported.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn mtp_compact_scores_follow_the_full_head() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    assert!(head.compact(), "no compact projection for this checkpoint");
    let tokens = prompt_tokens(632);
    model.reset();
    head.reset();
    mtp_prefill(&mut model, &mut head, &tokens[..600])?;
    let (mut agreed, mut worst) = (0usize, 0f64);
    for &anchor in &tokens[600..] {
        let hidden = model.mtp_hidden()?.try_clone()?;
        let (compact, full, ids) = head.compact_and_full_scores(&model, &hidden, anchor)?;
        assert_eq!(compact.len(), 79_616);
        assert_eq!((full.len(), ids.len()), (compact.len(), compact.len()));
        assert!(compact.iter().chain(&full).all(|v| v.is_finite()));
        let error = compact
            .iter()
            .zip(&full)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            .sqrt()
            / full
                .iter()
                .map(|b| f64::from(*b).powi(2))
                .sum::<f64>()
                .sqrt();
        worst = worst.max(error);
        let top = |values: &[f32]| {
            values
                .iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
                    if v > best.1 { (i, v) } else { best }
                })
                .0
        };
        agreed += usize::from(top(&compact) == top(&full));
        // the scores left the head unchanged: both read the anchor
        model.forward(anchor)?;
        head.extend_cache(&model, &hidden, &[anchor])?;
        assert_eq!(head.position(), model.position() - 1);
    }
    eprintln!("qwen4 compact head: worst relative error {worst:.4}, argmax agreement {agreed}/32");
    assert!(worst < 0.2, "compact scores drift: {worst}");
    Ok(())
}

/// ENGINE-2026-12-04-QWEN4-MTP-BOOSTS (Q4M-DIAG): median wall time of a target-only step
/// and of the MTP cycle phases (draft, verification + acceptance, commit + extension) per
/// depth and variant, from the test-only cycle markers. Warmup first, then alternating
/// order. A measurement, not a check: it prints `qwen4 mtp profile` lines.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn mtp_cycle_profile() -> Result<()> {
    use super::mtp::cycle_trace;
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    const STEPS: usize = 64;
    let tokens = prompt_tokens(600);
    let median = |mut values: Vec<f64>| -> f64 {
        if values.is_empty() {
            return f64::NAN;
        }
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let millis = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
    // target-only steps
    let mut ar = Vec::new();
    for _ in 0..2 {
        model.reset();
        let mut token = greedy(&model.forward_tokens(&tokens)?)?;
        for _ in 0..STEPS {
            let started = std::time::Instant::now();
            let logits = model.forward(token)?;
            token = greedy(&logits)?;
            ar.push(started.elapsed().as_secs_f64() * 1e3);
        }
    }
    eprintln!(
        "qwen4 mtp profile ar step: median {:.2} ms over {}",
        median(ar),
        STEPS * 2
    );
    let variants = ["compact", "full"];
    let mut order = Vec::new();
    for repeat in 0..3 {
        for depth in 1..=3 {
            for index in 0..variants.len() {
                order.push((repeat, depth, variants[(index + repeat) % variants.len()]));
            }
        }
    }
    let compact = head.compact();
    let mut full_head = Qwen4MtpHead::load(&path, &model)?;
    full_head.use_full_head();
    // warmup of both heads
    mtp_greedy_tokens(&mut model, &mut head, &tokens, 3, 8, false)?;
    mtp_greedy_tokens(&mut model, &mut full_head, &tokens, 3, 8, false)?;
    let mut phases: std::collections::BTreeMap<(usize, &str), [Vec<f64>; 4]> = Default::default();
    for (_, depth, variant) in order {
        let head = if variant == "compact" {
            &mut head
        } else {
            &mut full_head
        };
        if variant == "compact" && !compact {
            continue;
        }
        cycle_trace::start();
        mtp_greedy_tokens(&mut model, head, &tokens, depth, STEPS, false)?;
        let trace = cycle_trace::take();
        let entry = phases.entry((depth, variant)).or_default();
        let mut start = None;
        let mut marks = std::collections::HashMap::new();
        for &(label, at) in &trace.marks {
            match label {
                "cycle_start" => {
                    start = Some(at);
                    marks.clear();
                }
                "cycle_end" => {
                    if let (Some(s), Some(&d), Some(&a)) =
                        (start, marks.get("draft_ready"), marks.get("accept_ready"))
                    {
                        entry[0].push(millis(s, d));
                        entry[1].push(millis(d, a));
                        entry[2].push(millis(a, at));
                        entry[3].push(millis(s, at));
                    }
                    start = None;
                }
                other => {
                    marks.insert(other, at);
                }
            }
        }
    }
    for ((depth, variant), [draft, verify, commit, cycle]) in phases {
        eprintln!(
            "qwen4 mtp profile depth {depth} {variant}: cycles {} draft {:.2} verify+accept {:.2} commit+extend-graph {:.2} cycle {:.2} ms (medians)",
            cycle.len(),
            median(draft),
            median(verify),
            median(commit),
            median(cycle)
        );
    }
    Ok(())
}

/// ENGINE-2026-12-04-QWEN4-MTP: digests of the plain AR path (prompt logits, greedy decode
/// logits, final layer states) to compare between two builds of the engine. The same test
/// body is appended to a checkout of the base commit; equal lines mean equal bytes.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn ar_digest_for_cross_build_comparison() -> Result<()> {
    use std::hash::{Hash, Hasher};
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    for prompt in [37usize, 600, 2600] {
        let tokens = prompt_tokens(prompt);
        model.reset();
        let mut digest = std::collections::hash_map::DefaultHasher::new();
        let mut logits = model.forward_tokens(&tokens)?;
        let mut bytes = 0usize;
        let mut emitted = Vec::new();
        for _ in 0..24 {
            last_row(&logits)?;
            let raw = logits.to_bytes()?;
            bytes += raw.len();
            raw.hash(&mut digest);
            let next = *logits.chat_greedy_ids()?.last().context("greedy token")?;
            emitted.push(next);
            logits = model.forward(next)?;
        }
        let mut state = Vec::new();
        for layer in &model.layers {
            match &layer.mixer {
                Mixer::Gdn(gdn) => {
                    let (conv, recurrent) = gdn.states()?;
                    state.push(conv.to_bytes()?);
                    state.push(recurrent.to_bytes()?);
                }
                Mixer::Qsa(qsa) => {
                    state.push(qsa.keys.view()?.to_bytes()?);
                    state.push(qsa.values.view()?.to_bytes()?);
                    state.push(qsa.blocks.as_ref().context("QSA blocks")?.to_bytes()?);
                    state.push(i64::from(qsa.offset).to_le_bytes().to_vec());
                }
            }
            if let Some(ple) = &layer.ple {
                state.push(ple.history.as_ref().context("PLE history")?.to_bytes()?);
            }
        }
        state.hash(&mut digest);
        let state_len = state.iter().map(Vec::len).sum::<usize>();
        assert!(bytes > 0 && state_len > 0);
        eprintln!(
            "AR-DIGEST prompt={prompt} logits_bytes={bytes} arrays={} state_bytes={state_len} digest={:016x} tokens={emitted:?}",
            state.len(),
            digest.finish()
        );
    }
    Ok(())
}

/// ENGINE-2026-12-05-QWEN4-INDEX-ROPE: with the checkpoint's own text config, the indexer rotates
/// as the attention does (transformers `qwen4_exp`, ExLlamaV3): 256 * 0.25 = 64 dims, not
/// 128 * 0.25 = 32; an indexer narrower than the attention's rope is refused.
#[test]
fn the_indexer_takes_the_attention_rope_width() {
    let layer_types: Vec<&str> = (0..40)
        .map(|i| {
            if i % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let mut config = serde_json::json!({
        "hidden_size": 2048, "hc_count": 4, "hc_lowrank": 256, "num_hidden_layers": 40,
        "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_experts": 256,
        "num_experts_per_tok": 8, "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512, "indexer_n_heads": 4, "indexer_kv_heads": 1,
        "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
        "output_gate_type": "sigmoid", "ple_layer_ids": [2], "ple_embed_dim": 2048,
        "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8,
        "eos_token_id": 248044, "vocab_size": 248320, "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-6, "tie_word_embeddings": false, "layer_types": layer_types,
        "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}
    });
    let parse = |config: &serde_json::Value| -> Result<Dims> {
        serde_json::from_value::<TextConfig>(config.clone())?.dims()
    };
    let d = parse(&config).unwrap();
    assert_eq!((d.rope_dims, d.index_rope_dims, d.index_dim), (64, 64, 128));
    // the M-RoPE sections cover exactly the indexer's frequencies too
    assert_eq!(11 + 11 + 10, d.index_rope_dims / 2);
    config["indexer_head_dim"] = 32.into();
    assert!(parse(&config).is_err());
}

/// The same resident checkpoint, routes and positions for both input preparations.
#[test]
#[ignore = "profiling; needs Mia 2.0bpw on M5, MLXL3_MIA_DECODE=prep; run alone"]
fn mia_common_input_paired_steps() -> Result<()> {
    fn step(model: &mut Qwen4Moe, tokens: &[u32]) -> Result<Array> {
        if let [token] = *tokens {
            let logits = model.forward(token)?;
            logits.eval()?;
            return Ok(logits);
        }
        let logits = model.verify_rows(tokens)?;
        logits.eval()?;
        let hidden = model.commit_verified(tokens.len())?;
        Array::eval_many(&hidden.iter().collect::<Vec<_>>())?;
        Ok(logits)
    }

    let mut model = test_model().context("missing Mia checkpoint")?;
    assert_eq!(model.layers.len(), 40);
    let mut saved: Vec<Option<Array>> = model.layers.iter().map(|_| None).collect();
    let mut active = true;
    let mut select = |model: &mut Qwen4Moe, common| {
        if active != common {
            for (layer, slot) in model.layers.iter_mut().zip(&mut saved) {
                layer.moe.swap_mia_input_for_profile(slot);
                assert_eq!(slot.is_none(), common, "missing common scales in a layer");
            }
            active = common;
        }
    };
    let tokens = prompt_tokens(120);
    for rows in [1, 2] {
        // Check all logits and the live states at this prefix before timing either mode.
        let mut reference = Vec::new();
        for common in [false, true] {
            select(&mut model, common);
            model.reset();
            model.forward_tokens(&tokens[..64])?.eval()?;
            let mut bytes = Vec::new();
            for ids in tokens[64..64 + rows * 4].chunks_exact(rows) {
                let logits = step(&mut model, ids)?;
                assert_eq!(logits.shape(), [1, rows as i32, model.dims.vocab]);
                let vals = logits.astype(Dtype::Float32)?.to_f32()?;
                assert!(!vals.is_empty() && vals.iter().all(|v| v.is_finite()));
                bytes.push(logits.to_bytes()?);
            }
            bytes.extend(state_bytes(&model)?);
            if common {
                assert_eq!(first_difference(&bytes, &reference), None);
            } else {
                reference = bytes;
            }
        }
        for (block, common) in [false, true, true, false, true, false, false, true]
            .into_iter()
            .enumerate()
        {
            select(&mut model, common);
            model.reset();
            model.forward_tokens(&tokens[..64])?.eval()?;
            for ids in tokens[64..64 + rows * 4].chunks_exact(rows) {
                step(&mut model, ids)?;
            }
            let start = std::time::Instant::now();
            for ids in tokens[64 + rows * 4..64 + rows * 24].chunks_exact(rows) {
                step(&mut model, ids)?;
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0 / 20.0;
            eprintln!("MIA-PAIRED rows={rows} block={block} common={common} ms={ms:.4}");
        }
    }
    Ok(())
}

/// MEASURE-2026-12-05-QWEN4-MOE-PARTS: GPU time of each part of the decode MoE over the 40
/// real layers, one graph per part (independent layers, each with its own `[1, hidden]` F32
/// row), inside the decode GEMV scope. Checks first that `full` = `routed + shared` bit for
/// bit, so the timed parts are those of the real path. A measurement: prints `MOEPART` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_moe_decode_parts() -> Result<()> {
    let Some(model) = test_model() else {
        return Ok(());
    };
    let hidden = model.dims.hidden;
    let inputs = (0..model.layers.len())
        .map(|i| Array::from_f32(&noise(1000 + i as u64, hidden as usize), &[1, hidden]))
        .collect::<Result<Vec<_>>>()?;
    Array::eval_many(&inputs.iter().collect::<Vec<_>>())?;
    crate::lfm2::with_mixed_gemv(|| -> Result<()> {
        // routes fixed ahead for the experts-only part
        let routes = model
            .layers
            .iter()
            .zip(&inputs)
            .map(|(layer, x)| layer.moe.profile_routes(x))
            .collect::<Result<Vec<_>>>()?;
        for (selected, scores) in &routes {
            Array::eval_many(&[selected, scores])?;
        }
        // correctness of the decomposition, per layer
        for (index, (layer, x)) in model.layers.iter().zip(&inputs).enumerate() {
            let full = layer.moe.profile_part("full", x, None)?.remove(0);
            let routed = layer.moe.profile_part("routed", x, None)?.remove(0);
            let shared = layer.moe.profile_part("shared", x, None)?.remove(0);
            let experts = layer
                .moe
                .profile_part("experts", x, Some(&routes[index]))?
                .remove(0);
            let sum = routed.add(&shared)?;
            Array::eval_many(&[&full, &sum, &experts, &routed])?;
            assert_eq!(full.shape(), [1, hidden]);
            let values = full.to_f32()?;
            assert!(values.len() == hidden as usize && values.iter().all(|v| v.is_finite()));
            assert_eq!(
                full.to_bytes()?,
                sum.to_bytes()?,
                "layer {index}: full != routed + shared"
            );
            assert_eq!(
                experts.to_bytes()?,
                routed.to_bytes()?,
                "layer {index}: experts with fixed routes != routed"
            );
        }
        let parts = [
            "full",
            "router_proj",
            "router",
            "experts",
            "routed",
            "shared",
            "shared_proj",
            "shared_gate",
        ];
        let mut times = std::collections::BTreeMap::<&str, Vec<f64>>::new();
        let run = |part: &'static str| -> Result<f64> {
            let mut outs = Vec::new();
            let t0 = std::time::Instant::now();
            for (index, (layer, x)) in model.layers.iter().zip(&inputs).enumerate() {
                outs.extend(layer.moe.profile_part(part, x, Some(&routes[index]))?);
            }
            Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
            Ok(t0.elapsed().as_secs_f64() * 1e3)
        };
        for part in parts {
            for _ in 0..3 {
                run(part)?; // warmup
            }
        }
        for round in 0..3 {
            for offset in 0..parts.len() {
                let part = parts[(offset + round * 3) % parts.len()];
                for _ in 0..12 {
                    let ms = run(part)?;
                    times.entry(part).or_default().push(ms);
                }
            }
        }
        for part in parts {
            let mut values = times.remove(part).unwrap_or_default();
            values.sort_by(f64::total_cmp);
            eprintln!(
                "MOEPART {part}: 40 layers median {:.2} ms, best {:.2} ms ({} runs)",
                values[values.len() / 2],
                values[0],
                values.len()
            );
        }
        Ok(())
    })
}

/// SPEED-2026-12-05-QWEN4-EXPERTS-K25 (step 1): GPU time of each stage of the decode routed experts (half-integer
/// K) over the 40 real layers, one graph per stage from precomputed inputs; then `forward` with NT forced to
/// 1/2/4/8, each required to give the production bytes. A measurement: prints `EXPSTAGE` / `EXPNT` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_expert_half_stages() -> Result<()> {
    let Some(model) = test_model() else {
        return Ok(());
    };
    let hidden = model.dims.hidden;
    let inputs = (0..model.layers.len())
        .map(|i| Array::from_f32(&noise(2000 + i as u64, hidden as usize), &[1, hidden]))
        .collect::<Result<Vec<_>>>()?;
    Array::eval_many(&inputs.iter().collect::<Vec<_>>())?;
    let median_best = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        (values[values.len() / 2], values[0], values.len())
    };
    crate::lfm2::with_mixed_gemv(|| -> Result<()> {
        let routes = model
            .layers
            .iter()
            .zip(&inputs)
            .map(|(layer, x)| layer.moe.profile_routes(x))
            .collect::<Result<Vec<_>>>()?;
        for (selected, scores) in &routes {
            Array::eval_many(&[selected, scores])?;
        }
        // stage outputs per layer, and the chain against `forward`
        let mut chains = Vec::new();
        let mut reference = Vec::new();
        for ((layer, x), (selected, scores)) in model.layers.iter().zip(&inputs).zip(&routes) {
            let experts = layer.moe.profile_experts();
            let mut prev: Vec<Array> = Vec::new();
            for stage in 0..5 {
                let out = experts.half_stage(stage, x, selected, scores, &prev)?;
                out.eval()?;
                prev.push(out);
            }
            let full = experts.forward(x, selected, scores)?;
            full.eval()?;
            assert_eq!(full.shape(), [1, hidden]);
            assert!(full.to_f32()?.iter().all(|v| v.is_finite()));
            assert_eq!(
                prev[4].to_bytes()?,
                full.to_bytes()?,
                "stage chain != forward"
            );
            reference.push(full.to_bytes()?);
            chains.push(prev);
        }
        let stage = |index: usize| -> Result<f64> {
            let mut outs = Vec::new();
            let t0 = std::time::Instant::now();
            for (((layer, x), (selected, scores)), prev) in
                model.layers.iter().zip(&inputs).zip(&routes).zip(&chains)
            {
                outs.push(
                    layer
                        .moe
                        .profile_experts()
                        .half_stage(index, x, selected, scores, prev)?,
                );
            }
            Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
            Ok(t0.elapsed().as_secs_f64() * 1e3)
        };
        let forward = |nt: Option<i32>, check: bool| -> Result<f64> {
            crate::linear::with_expert_nt(nt, || -> Result<f64> {
                let mut outs = Vec::new();
                let t0 = std::time::Instant::now();
                for ((layer, x), (selected, scores)) in
                    model.layers.iter().zip(&inputs).zip(&routes)
                {
                    outs.push(layer.moe.profile_experts().forward(x, selected, scores)?);
                }
                Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if check {
                    for (index, out) in outs.iter().enumerate() {
                        assert_eq!(
                            out.to_bytes()?,
                            reference[index],
                            "NT {nt:?}: layer {index} differs"
                        );
                    }
                }
                Ok(ms)
            })
        };
        // NT variants: bytes first
        let nts = [None, Some(1), Some(2), Some(4), Some(8)];
        for nt in nts {
            forward(nt, true)?;
        }
        let labels = ["inputs", "gate_up", "glu_down_input", "down", "finish"];
        for index in 0..5 {
            for _ in 0..3 {
                stage(index)?;
            }
        }
        let mut stage_times: Vec<Vec<f64>> = vec![Vec::new(); 5];
        let mut nt_times: Vec<Vec<f64>> = vec![Vec::new(); nts.len()];
        for round in 0..3 {
            for offset in 0..5 {
                let index = (offset + round * 2) % 5;
                for _ in 0..12 {
                    stage_times[index].push(stage(index)?);
                }
            }
            for offset in 0..nts.len() {
                let index = (offset + round * 2) % nts.len();
                for _ in 0..12 {
                    nt_times[index].push(forward(nts[index], false)?);
                }
            }
        }
        for (index, times) in stage_times.into_iter().enumerate() {
            let (median, best, n) = median_best(times);
            eprintln!(
                "EXPSTAGE {}: 40 layers median {median:.3} ms, best {best:.3} ms ({n} runs)",
                labels[index]
            );
        }
        for (index, times) in nt_times.into_iter().enumerate() {
            let (median, best, n) = median_best(times);
            eprintln!(
                "EXPNT {:?}: forward 40 layers median {median:.3} ms, best {best:.3} ms ({n} runs, bytes = production)",
                nts[index]
            );
        }
        Ok(())
    })
}

/// SPEED-2026-12-05-QWEN4-EXPERTS-K25 (step 1b): speed of the per-route expert trellis kernel on random banks at the
/// decode shapes of Qwen4 (8 routes of 256 experts; gate/up 16 x 2048 -> 512, down 8 x 512 -> 2048), for K2 mul1,
/// K2 mcg and K2.5 mul1: is the mul1 decode ALU the limit? Speed only (codebooks give other values by design).
#[test]
#[ignore = "profiling; physical Apple GPU; run alone"]
fn profile_expert_codebook_cost() -> Result<()> {
    use crate::codec::Codebook;
    let experts = 256i32;
    let routes: Vec<u32> = (0..8u32).map(|i| (i * 37 + 11) % 256).collect();
    let selected = Array::from_u32(&routes, &[8])?;
    let words_of = |k: usize, half: bool| 16 * k as i32 + if half { 8 } else { 0 };
    let bank = |tiles_k: i32, tiles_n: i32, words: i32, seed: u32| -> Result<Array> {
        let count = (tiles_k * tiles_n * words) as usize;
        let mut state = seed.wrapping_mul(2_654_435_761).max(1);
        let data: Vec<u16> = (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u16
            })
            .collect();
        let array = Array::from_u16(&data, &[tiles_k, tiles_n, words])?;
        array.eval()?;
        Ok(array)
    };
    let x_gu = Array::from_f32(&noise(5, 16 * 2048), &[16, 2048])?.astype(Dtype::Float16)?;
    let x_down = Array::from_f32(&noise(6, 8 * 512), &[8, 512])?.astype(Dtype::Float16)?;
    Array::eval_many(&[&x_gu, &x_down])?;
    let variants = [
        ("K2 mul1", 2usize, false, Codebook::Mul1),
        ("K2 mcg", 2, false, Codebook::Mcg),
        ("K2.5 mul1", 2, true, Codebook::Mul1),
    ];
    let mut banks = Vec::new();
    for (index, &(_, k, half, _)) in variants.iter().enumerate() {
        let w = words_of(k, half);
        // 4 distinct banks per variant so 40 calls do not all hit the same cache lines
        let gu = (0..4)
            .map(|s| bank(128, experts * 512 * 2 / 16, w, 10 * index as u32 + s))
            .collect::<Result<Vec<_>>>()?;
        let down = (0..4)
            .map(|s| bank(32, experts * 2048 / 16, w, 100 + 10 * index as u32 + s))
            .collect::<Result<Vec<_>>>()?;
        banks.push((gu, down));
    }
    let call = |variant: usize, gate_up: bool| -> Result<f64> {
        let (_, k, half, cb) = variants[variant];
        let (gu, down) = &banks[variant];
        let mut outs = Vec::new();
        for i in 0..40 {
            let (x, b, width, projections, stride) = if gate_up {
                (&x_gu, &gu[i % 4], 512, 2, experts * 512 / 16)
            } else {
                (&x_down, &down[i % 4], 2048, 1, 0)
            };
            outs.push(if half {
                crate::linear::prepared_expert_raw_half(
                    x,
                    b,
                    &selected,
                    width,
                    projections,
                    stride,
                    k,
                    cb,
                )?
            } else {
                crate::linear::prepared_expert_raw(
                    x,
                    b,
                    &selected,
                    width,
                    projections,
                    stride,
                    k,
                    cb,
                    false,
                )?
            });
        }
        let t0 = std::time::Instant::now();
        Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        for out in &outs {
            assert!(
                out.to_f32()?.iter().all(|v| v.is_finite()),
                "non-finite output"
            );
        }
        Ok(ms)
    };
    for variant in 0..variants.len() {
        for gate_up in [true, false] {
            for _ in 0..3 {
                call(variant, gate_up)?;
            }
        }
    }
    let mut times: Vec<[Vec<f64>; 2]> = vec![[Vec::new(), Vec::new()]; variants.len()];
    for round in 0..3 {
        for offset in 0..variants.len() {
            let variant = (offset + round) % variants.len();
            for (slot, gate_up) in [true, false].into_iter().enumerate() {
                for _ in 0..12 {
                    times[variant][slot].push(call(variant, gate_up)?);
                }
            }
        }
    }
    for (variant, [gu, down]) in times.into_iter().enumerate() {
        let med = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let (name, k, half, _) = variants[variant];
        let bits = k as f64 + if half { 0.5 } else { 0. };
        let gu_bytes = 40. * 16. * 2048. * 512. * bits / 8.;
        let down_bytes = 40. * 8. * 512. * 2048. * bits / 8.;
        let (gu, down) = (med(gu), med(down));
        eprintln!(
            "EXPCB {name}: gate_up 40 calls {gu:.3} ms ({:.0} GB/s, {:.0} Gweights/s), down {down:.3} ms ({:.0} GB/s)",
            gu_bytes / gu / 1e6,
            40. * 16. * 2048. * 512. / gu / 1e6,
            down_bytes / down / 1e6
        );
    }
    Ok(())
}

/// SPEED-2026-12-05-QWEN4-SHARED-GLUE: the opt-in fused QMV glue (`linear::with_qmv_fused_glue`)
/// on the Qwen4 decode. Bits first (40 real MoE layers: `shared`, `shared_proj`, `full`; then
/// prompt + 16 real decode steps, logits), then component and real-step times in alternated
/// order. A measurement: prints `GLUE` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_shared_glue_decode() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let hidden = model.dims.hidden;
    let inputs = (0..model.layers.len())
        .map(|i| Array::from_f32(&noise(3000 + i as u64, hidden as usize), &[1, hidden]))
        .collect::<Result<Vec<_>>>()?;
    Array::eval_many(&inputs.iter().collect::<Vec<_>>())?;
    let parts = ["shared", "shared_proj", "full"];
    // (a) bits, component level
    let component = |model: &Qwen4Moe, fused: bool, part: &str| -> Result<Vec<Vec<u8>>> {
        crate::linear::with_qmv_fused_glue(fused, || {
            crate::lfm2::with_mixed_gemv(|| {
                let mut outs = Vec::new();
                for (layer, x) in model.layers.iter().zip(&inputs) {
                    let out = layer.moe.profile_part(part, x, None)?.remove(0);
                    out.eval()?;
                    assert_eq!(out.shape(), [1, hidden]);
                    let values = out.to_f32()?;
                    assert!(
                        values.len() == hidden as usize && values.iter().all(|v| v.is_finite())
                    );
                    outs.push(out.to_bytes()?);
                }
                Ok(outs)
            })
        })
    };
    for part in parts {
        let reference = component(&model, false, part)?;
        let fused = component(&model, true, part)?;
        assert_eq!(reference.len(), fused.len());
        for (index, (a, b)) in reference.iter().zip(&fused).enumerate() {
            assert_eq!(a, b, "{part}: layer {index} differs with the fused glue");
        }
        eprintln!("GLUE bits {part}: 40 layers identical");
    }
    // (a) bits, real decode
    let tokens = prompt_tokens(80);
    let decode = |model: &mut Qwen4Moe, fused: bool| -> Result<Vec<Vec<u8>>> {
        crate::linear::with_qmv_fused_glue(fused, || {
            model.reset();
            let mut out = vec![model.forward_tokens(&tokens[..64])?.to_bytes()?];
            for &token in &tokens[64..] {
                out.push(model.forward(token)?.to_bytes()?);
            }
            Ok(out)
        })
    };
    let reference = decode(&mut model, false)?;
    let fused = decode(&mut model, true)?;
    assert_eq!(reference.len(), 17);
    assert_eq!(reference.len(), fused.len());
    for (step, (a, b)) in reference.iter().zip(&fused).enumerate() {
        assert!(!a.is_empty());
        assert_eq!(
            a, b,
            "decode step {step} (0 = prompt) differs with the fused glue"
        );
    }
    eprintln!("GLUE bits decode: prompt + 16 steps identical");
    // (b) component times
    let timed = |model: &Qwen4Moe, fused: bool, part: &str| -> Result<f64> {
        crate::linear::with_qmv_fused_glue(fused, || {
            crate::lfm2::with_mixed_gemv(|| {
                let mut outs = Vec::new();
                let t0 = std::time::Instant::now();
                for (layer, x) in model.layers.iter().zip(&inputs) {
                    outs.extend(layer.moe.profile_part(part, x, None)?);
                }
                Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
                Ok(t0.elapsed().as_secs_f64() * 1e3)
            })
        })
    };
    for part in parts {
        let mut times = [Vec::new(), Vec::new()];
        for fused in [false, true] {
            for _ in 0..3 {
                timed(&model, fused, part)?;
            }
        }
        for _ in 0..3 {
            for fused in [false, true, true, false] {
                for _ in 0..12 {
                    times[usize::from(fused)].push(timed(&model, fused, part)?);
                }
            }
        }
        let [mut mlx, mut glue] = times;
        mlx.sort_by(f64::total_cmp);
        glue.sort_by(f64::total_cmp);
        eprintln!(
            "GLUE part {part}: mlx median {:.3} ms (best {:.3}), fused median {:.3} ms (best {:.3}), {} runs each",
            mlx[mlx.len() / 2],
            mlx[0],
            glue[glue.len() / 2],
            glue[0],
            mlx.len()
        );
    }
    // (c) real decode step, blocks A B B A x 2
    let block = |model: &mut Qwen4Moe, fused: bool| -> Result<Vec<f64>> {
        crate::linear::with_qmv_fused_glue(fused, || {
            model.reset();
            model.forward_tokens(&tokens[..64])?.eval()?;
            let mut times = Vec::new();
            for step in 0..28 {
                let token = tokens[step % tokens.len()];
                let t0 = std::time::Instant::now();
                let logits = model.forward(token)?;
                logits.eval()?;
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if step >= 4 {
                    times.push(ms);
                }
            }
            Ok(times)
        })
    };
    block(&mut model, false)?;
    block(&mut model, true)?;
    let mut steps = [Vec::new(), Vec::new()];
    for (index, fused) in [false, true, true, false, false, true, true, false]
        .into_iter()
        .enumerate()
    {
        let mut times = block(&mut model, fused)?;
        let mut sorted = times.clone();
        sorted.sort_by(f64::total_cmp);
        eprintln!(
            "GLUE block {index} fused={fused}: median step {:.3} ms",
            sorted[sorted.len() / 2]
        );
        steps[usize::from(fused)].append(&mut times);
    }
    let [mut mlx, mut glue] = steps;
    mlx.sort_by(f64::total_cmp);
    glue.sort_by(f64::total_cmp);
    eprintln!(
        "GLUE step: mlx median {:.3} ms, fused median {:.3} ms ({} steps each)",
        mlx[mlx.len() / 2],
        glue[glue.len() / 2],
        mlx.len()
    );
    Ok(())
}

/// MEASURE-2026-12-05-QWEN4-TRACE: decode windows separated by idle gaps, to be recorded under
/// a Metal System Trace: W1 AR steps, W2/W3/W4 verifications of 2/3/4 rows, W5 MTP depth-1
/// cycles. Prints `TRACEWIN` lines (wall medians and window bounds since the process start).
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn trace_decode_windows() -> Result<()> {
    let origin = std::time::Instant::now();
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    let tokens = prompt_tokens(600);
    let drafts = [279u32, 3974, 13, 576];
    let median = |values: &[f64]| -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 2]
    };
    let gap = |seconds: f64| std::thread::sleep(std::time::Duration::from_secs_f64(seconds));
    let since = |at: std::time::Instant| (at - origin).as_secs_f64() * 1e3;
    let unix = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    };
    // warmup of every shape (kernels compiled before the windows)
    model.reset();
    let mut token = greedy(&model.forward_tokens(&tokens)?)?;
    for _ in 0..8 {
        token = greedy(&model.forward(token)?)?;
    }
    for rows in 2..=4usize {
        for _ in 0..2 {
            model.verify_rows(&drafts[..rows])?;
            model.commit_verified(rows)?;
        }
    }
    mtp_greedy_tokens(&mut model, &mut head, &tokens, 1, 8, false)?;
    // W1: AR
    model.reset();
    let mut token = greedy(&model.forward_tokens(&tokens)?)?;
    for _ in 0..4 {
        token = greedy(&model.forward(token)?)?;
    }
    gap(3.0);
    let start = std::time::Instant::now();
    eprintln!(
        "TRACEWIN unix_ms_at_w1 {} origin_ms {:.1}",
        unix(),
        since(start)
    );
    let mut times = Vec::new();
    for _ in 0..32 {
        let t0 = std::time::Instant::now();
        token = greedy(&model.forward(token)?)?;
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    eprintln!(
        "TRACEWIN W1 ar: 32 steps, median {:.2} ms, window {:.1}..{:.1} ms",
        median(&times),
        since(start),
        since(std::time::Instant::now())
    );
    // W2..W4: verification of 2, 3, 4 rows, all kept
    for rows in 2..=4usize {
        gap(1.5);
        let start = std::time::Instant::now();
        let mut times = Vec::new();
        for _ in 0..24 {
            let t0 = std::time::Instant::now();
            let logits = model.verify_rows(&drafts[..rows])?;
            logits.eval()?;
            model.commit_verified(rows)?;
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        eprintln!(
            "TRACEWIN W{rows} verify {rows} rows: 24 verifications, median {:.2} ms, window {:.1}..{:.1} ms",
            median(&times),
            since(start),
            since(std::time::Instant::now())
        );
    }
    // W5: MTP depth 1 (prefill inside the window start, then cycles)
    gap(1.5);
    let start = std::time::Instant::now();
    super::mtp::cycle_trace::start();
    mtp_greedy_tokens(&mut model, &mut head, &tokens, 1, 48, false)?;
    let trace = super::mtp::cycle_trace::take();
    let mut cycles = Vec::new();
    let mut first_cycle = None;
    let mut cycle_start = None;
    for &(label, at) in &trace.marks {
        match label {
            "cycle_start" => {
                cycle_start = Some(at);
                first_cycle.get_or_insert(at);
            }
            "cycle_end" => {
                if let Some(s) = cycle_start.take() {
                    cycles.push((at - s).as_secs_f64() * 1e3);
                }
            }
            _ => {}
        }
    }
    eprintln!(
        "TRACEWIN W5 mtp1: {} cycles, median {:.2} ms, window {:.1}..{:.1} ms (first cycle at {:.1} ms)",
        cycles.len(),
        median(&cycles),
        since(start),
        since(std::time::Instant::now()),
        first_cycle.map(since).unwrap_or(f64::NAN)
    );
    gap(1.5);
    Ok(())
}

/// MEASURE-2026-12-05-QWEN4-VERIFY-ROWS: per-stage time of a verification of 2, 3 and 4 rows
/// against the decode step (1 row), every stage evaluated alone (so the sum exceeds a real
/// verification by one synchronisation per stage call). Prints `VSTAGE` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_verify_rows_stages() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(600);
    let drafts = [279u32, 3974, 13, 576];
    type Sums = std::collections::BTreeMap<&'static str, Vec<f64>>;
    let report = |name: &str, sums: Sums, calls: usize, totals: &mut [f64]| {
        totals.sort_by(f64::total_cmp);
        eprintln!(
            "VSTAGE {name}: total median {:.2} ms, {calls} stage calls per iteration",
            totals[totals.len() / 2]
        );
        for (label, mut values) in sums {
            values.sort_by(f64::total_cmp);
            eprintln!("VSTAGE {name} {label}: {:.2} ms", values[values.len() / 2]);
        }
    };
    let start_profile = || {
        super::profile::TIMES
            .with(|t| *t.borrow_mut() = Some((std::time::Instant::now(), Vec::new())));
    };
    let take_profile = || {
        super::profile::TIMES
            .with(|t| t.borrow_mut().take())
            .map(|(_, times)| times)
            .unwrap_or_default()
    };
    let fold = |times: Vec<(&'static str, f64)>, sums: &mut Sums| -> usize {
        let mut one = std::collections::BTreeMap::<&'static str, f64>::new();
        let calls = times.len();
        for (label, seconds) in times {
            *one.entry(label).or_default() += seconds * 1e3;
        }
        for (label, ms) in one {
            sums.entry(label).or_default().push(ms);
        }
        calls
    };
    model.reset();
    model.forward_tokens(&tokens)?.eval()?;
    // one row: the decode step
    let (mut sums, mut totals, mut calls) = (Sums::new(), Vec::new(), 0);
    for (step, &token) in tokens.iter().enumerate().take(14) {
        start_profile();
        let t0 = std::time::Instant::now();
        crate::lfm2::with_mixed_gemv(|| -> Result<()> {
            let streams = model.run_rows(&[token])?;
            streams.eval()?;
            model.logits(&streams)?.eval()?;
            Ok(())
        })?;
        let total = t0.elapsed().as_secs_f64() * 1e3;
        let times = take_profile();
        if step >= 2 {
            let staged: f64 = times.iter().map(|(_, s)| s * 1e3).sum();
            calls = fold(times, &mut sums);
            sums.entry("rest (writes, head)")
                .or_default()
                .push(total - staged);
            totals.push(total);
        }
    }
    report("rows=1", sums, calls, &mut totals);
    for rows in 2..=4usize {
        let (mut sums, mut totals, mut calls) = (Sums::new(), Vec::new(), 0);
        for step in 0..14usize {
            start_profile();
            let t0 = std::time::Instant::now();
            let logits = model.verify_rows(&drafts[..rows])?;
            logits.eval()?;
            let total = t0.elapsed().as_secs_f64() * 1e3;
            let times = take_profile();
            model.commit_verified(rows)?;
            if step >= 2 {
                let staged: f64 = times.iter().map(|(_, s)| s * 1e3).sum();
                calls = fold(times, &mut sums);
                sums.entry("rest").or_default().push(total - staged);
                totals.push(total);
            }
        }
        let name: &'static str = ["", "", "rows=2", "rows=3", "rows=4"][rows];
        report(name, sums, calls, &mut totals);
    }
    Ok(())
}

/// SPEED-2026-12-06-QWEN4-VERIFY-MB: greedy decode throughput at MTP depth 0 (plain AR) to 3 on
/// real text (`MLXL3_KL_TEXT`), three prompts of 400 tokens, 128 emitted tokens each, prefill
/// excluded. Every depth must emit the AR tokens. Prints `MTPTP` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL, MLXL3_KL_TEXT and a physical Apple GPU"]
fn mtp_depth_throughput() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    let text = std::fs::read_to_string(std::env::var("MLXL3_KL_TEXT")?)?;
    let all = crate::tokenizer::ChatTokenizer::load(&path)?.encode(&text)?;
    assert!(all.len() >= 2000, "text has only {} tokens", all.len());
    let steps = 128usize;
    let limit = model.context_limit() as usize;
    for round in 0..2 {
        for (index, start) in [0usize, 700, 1400].into_iter().enumerate() {
            let prompt = &all[start..start + 400];
            let mut reference: Option<Vec<u32>> = None;
            for depth in 0..=3usize {
                model.reset();
                head.reset();
                let mut emitted;
                let seconds = if depth == 0 {
                    emitted = vec![greedy(&model.forward_tokens(prompt)?)?];
                    let t0 = std::time::Instant::now();
                    while emitted.len() <= steps {
                        let next = greedy(&model.forward(*emitted.last().unwrap())?)?;
                        emitted.push(next);
                    }
                    t0.elapsed().as_secs_f64()
                } else {
                    let logits = mtp_prefill(&mut model, &mut head, prompt)?;
                    let mut session = Qwen4MtpSession::new(depth)?;
                    emitted = vec![greedy(&logits)?];
                    let t0 = std::time::Instant::now();
                    while emitted.len() <= steps {
                        let anchor = *emitted.last().context("anchor")?;
                        let next = session.advance_sampled(
                            &mut model,
                            &mut head,
                            anchor,
                            limit,
                            steps + 1 - emitted.len(),
                            |_| true,
                            None,
                        )?;
                        emitted.push(next);
                    }
                    t0.elapsed().as_secs_f64()
                };
                match &reference {
                    None => reference = Some(emitted.clone()),
                    Some(ar) => assert_eq!(&emitted, ar, "depth {depth} left the AR tokens"),
                }
                eprintln!(
                    "MTPTP round {round} prompt {index} depth {depth}: {:.2} tok/s ({:.2} ms/token)",
                    steps as f64 / seconds,
                    seconds * 1e3 / steps as f64
                );
            }
        }
    }
    Ok(())
}

/// SPEED-2026-12-06-QWEN4-MIA-HC-NT: the 80 real hyper-connection reads of one decode row with NT of the single-row
/// tile kernel forced; every NT must give the production bytes. A measurement: prints `HCNT` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_hc_nt() -> Result<()> {
    let Some(model) = test_model() else {
        return Ok(());
    };
    let width = model.dims.hidden * STREAMS;
    let x = Array::from_f32(&noise(77, width as usize), &[1, width])?;
    x.eval()?;
    let hcs = model
        .layers
        .iter()
        .flat_map(|layer| [&layer.attn_hc, &layer.mlp_hc])
        .collect::<Vec<_>>();
    crate::lfm2::with_mixed_gemv(|| -> Result<()> {
        let mids = hcs
            .iter()
            .map(|hc| hc.down.forward(&x)?.qwen4_hc_activate())
            .collect::<Result<Vec<_>>>()?;
        Array::eval_many(&mids.iter().collect::<Vec<_>>())?;
        let build = |part: &str, nt: Option<i32>| -> Result<Vec<Array>> {
            crate::linear::with_qmv_nt(nt, || {
                hcs.iter()
                    .zip(&mids)
                    .map(|(hc, mid)| match part {
                        "down" => hc.down.forward(&x),
                        "up" => hc.up.forward(mid),
                        _ => hc.read(&x).map(|(mixed, _)| mixed),
                    })
                    .collect()
            })
        };
        let bytes = |outs: &[Array]| -> Result<Vec<Vec<u8>>> {
            Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
            outs.iter().map(Array::to_bytes).collect()
        };
        let variants = [None, Some(1), Some(2), Some(4), Some(8), Some(16)];
        for part in ["down", "up", "read"] {
            let reference = bytes(&build(part, None)?)?;
            assert!(reference.len() == 80 && reference.iter().all(|b| !b.is_empty()));
            let mut kept = Vec::new();
            for nt in variants {
                let same = bytes(&build(part, nt)?)? == reference;
                eprintln!("HCNT {part} nt {nt:?}: bit-identical {same}");
                if same {
                    kept.push(nt);
                }
            }
            let run = |nt: Option<i32>| -> Result<f64> {
                let t0 = std::time::Instant::now();
                let outs = build(part, nt)?;
                Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
                Ok(t0.elapsed().as_secs_f64() * 1e3)
            };
            let mut times = vec![Vec::new(); kept.len()];
            for &nt in &kept {
                for _ in 0..3 {
                    run(nt)?;
                }
            }
            for round in 0..3 {
                for offset in 0..kept.len() {
                    let index = (offset + round * 2) % kept.len();
                    for _ in 0..12 {
                        times[index].push(run(kept[index])?);
                    }
                }
            }
            for (nt, mut values) in kept.iter().zip(times) {
                values.sort_by(f64::total_cmp);
                eprintln!(
                    "HCNT {part} nt {nt:?}: 80 HC median {:.3} ms, best {:.3} ms ({} runs)",
                    values[values.len() / 2],
                    values[0],
                    values.len()
                );
            }
        }
        Ok(())
    })
}

/// SPEED-2026-12-06-QWEN4-MIA-HC-GLUE (component): for the 80 real hyper-connections and 1 to 512
/// rows, the fused norm, mix, write and whole read give the bytes of the MLX chains; a mix with
/// another stream association must differ (the comparison is not vacuous).
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn hc_glue_matches_mlx() -> Result<()> {
    let Some(model) = test_model() else {
        return Ok(());
    };
    let hidden = model.dims.hidden;
    let width = hidden * STREAMS;
    let hcs = model
        .layers
        .iter()
        .flat_map(|layer| [&layer.attn_hc, &layer.mlp_hc])
        .collect::<Vec<_>>();
    let bytes = |values: &[Array]| -> Result<Vec<Vec<u8>>> {
        Array::eval_many(&values.iter().collect::<Vec<_>>())?;
        values.iter().map(Array::to_bytes).collect()
    };
    let mut wrong_differs = 0usize;
    for (case, rows) in [1i32, 2, 3, 45, 512].into_iter().enumerate() {
        // signed values over several magnitudes, per stream
        let raw = noise(300 + case as u64, (rows * width) as usize);
        let scaled = raw
            .iter()
            .enumerate()
            .map(|(i, v)| v * [0.01f32, 1.0, 30.0, 400.0][(i / hidden as usize) % 4])
            .collect::<Vec<_>>();
        let x = Array::from_f32(&scaled, &[rows, width])?;
        for dtype in [Dtype::Float16, Dtype::Float32] {
            let branch = Array::from_f32(
                &noise(400 + case as u64, (rows * hidden) as usize),
                &[rows, hidden],
            )?
            .astype(dtype)?;
            Array::eval_many(&[&x, &branch])?;
            let build = |part: &str| -> Result<Vec<Array>> {
                hcs.iter()
                    .map(|hc| -> Result<Array> {
                        // inputs of every part come from the MLX chains, so parts are compared alone
                        let (normalized, weights, gate) = hc_glue::with(false, || -> Result<_> {
                            let normalized = hc.norm.forward(&x)?;
                            let weights = hc
                                .up
                                .forward(&hc.down.forward(&normalized)?.qwen4_hc_activate()?)?;
                            let gate = hc
                                .inject
                                .as_ref()
                                .context("inject")?
                                .forward(&normalized)?
                                .qwen4_hc_gate()?
                                .reshape(&[rows, STREAMS])?;
                            Ok((normalized, weights, gate))
                        })?;
                        match part {
                            "norm" => hc.norm.forward(&x),
                            "mix" => Hc::mix(&weights, &normalized, rows, hidden),
                            "write" => Hc::write(&x, &branch, &gate, hidden),
                            _ => hc.read(&x).map(|(mixed, _)| mixed),
                        }
                    })
                    .collect()
            };
            for part in ["norm", "mix", "write", "read"] {
                if dtype == Dtype::Float32 && part != "write" {
                    continue;
                }
                let reference = bytes(&hc_glue::with(false, || build(part))?)?;
                let fused = bytes(&hc_glue::with(true, || build(part))?)?;
                assert!(reference.len() == 80 && reference.iter().all(|b| !b.is_empty()));
                let different = reference.iter().zip(&fused).filter(|(a, b)| a != b).count();
                eprintln!("HCGLUE rows {rows} {dtype:?} {part}: {different} of 80 differ");
                assert_eq!(different, 0, "rows {rows} {part}");
                if part == "mix" {
                    let wrong = bytes(&hc_glue::with(true, || {
                        hc_glue::with_wrong_mix_order(|| build(part))
                    })?)?;
                    wrong_differs += reference.iter().zip(&wrong).filter(|(a, b)| a != b).count();
                }
            }
        }
    }
    eprintln!("HCGLUE wrong association differs on {wrong_differs} arrays");
    assert!(wrong_differs > 0, "the mix comparison is vacuous");
    Ok(())
}

/// SPEED-2026-12-06-QWEN4-MIA-HC-GLUE (model): prefill, prompt logits, multi-row verification and
/// decode steps with the fused glue give the bits of the MLX chains, trunk and MTP prefill.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn hc_glue_prefill_matches() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let decode = [279u32, 3974, 13, 576];
    for len in [2 * PREFILL_CHUNK + 45, 8 * PREFILL_CHUNK + 45, 37] {
        let tokens = group_tokens(&model, len)?;
        let mut run = |glue: bool| -> Result<GroupedRun> {
            model.reset();
            hc_glue::with(glue, || {
                let t0 = std::time::Instant::now();
                let logits = model.forward_tokens(&tokens)?;
                let values = last_row(&logits)?;
                let seconds = t0.elapsed().as_secs_f64();
                assert!(values.iter().all(|v| v.is_finite()));
                let mut state = state_bytes(&model)?;
                let verified = model.verify_rows(&[279, 3974, 13])?;
                state.push(verified.to_bytes()?);
                model.commit_verified(2)?;
                state.extend(state_bytes(&model)?);
                let next = continue_bytes(&mut model, &[], &decode)?;
                assert_eq!(next.len(), decode.len());
                Ok((logits.to_bytes()?, state, next, seconds))
            })
        };
        let (logits, state, next, seconds) = run(false)?;
        eprintln!(
            "HCGLUEMODEL len {len} mlx: {:.0} tok/s",
            len as f64 / seconds
        );
        for _ in 0..2 {
            let (fused_logits, fused_state, fused_next, seconds) = run(true)?;
            eprintln!(
                "HCGLUEMODEL len {len} fused: {:.0} tok/s",
                len as f64 / seconds
            );
            assert_eq!(
                first_difference(&state, &fused_state),
                None,
                "len {len}: state"
            );
            assert!(logits == fused_logits, "len {len}: prompt logits");
            assert_eq!(
                first_difference(&next, &fused_next),
                None,
                "len {len}: decode"
            );
        }
    }
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    let len = 3 * PREFILL_CHUNK + 45;
    let tokens = group_tokens(&model, len)?;
    let mut run = |glue: bool| -> Result<(Vec<u8>, Vec<Vec<u8>>)> {
        model.reset();
        head.reset();
        hc_glue::with(glue, || {
            let group = model.moe_group();
            let mut logits = None;
            let mut start = 0;
            while let Some(end) =
                crate::contracts::prefill_span_end(start, tokens.len(), PREFILL_CHUNK, group)
            {
                logits = Some(head.prefill_span(&mut model, &tokens, start, end)?);
                start = end;
            }
            let mut state = state_bytes(&model)?;
            state.extend(head.cache_bytes()?);
            Ok((logits.context("empty prompt")?.to_bytes()?, state))
        })
    };
    let (logits, state) = run(false)?;
    let (fused_logits, fused_state) = run(true)?;
    assert!(logits == fused_logits, "MTP prefill logits");
    assert_eq!(
        first_difference(&state, &fused_state),
        None,
        "MTP prefill state"
    );
    Ok(())
}

/// SPEED-2026-12-06-QWEN4-MIA-HC-GLUE: prefill time of `MLXL3_QWEN4_PROFILE_CONTEXT` tokens (default
/// 4096) with the MLX chains (A) and the fused glue (B), ordered A B B A. A measurement: prints
/// `HCGLUETP` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_hc_glue_prefill() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let len: usize = std::env::var("MLXL3_QWEN4_PROFILE_CONTEXT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4096);
    let tokens = group_tokens(&model, len)?;
    let mut run = |glue: bool| -> Result<f64> {
        model.reset();
        hc_glue::with(glue, || {
            let t0 = std::time::Instant::now();
            last_row(&model.forward_tokens(&tokens)?)?;
            Ok(len as f64 / t0.elapsed().as_secs_f64())
        })
    };
    run(false)?;
    run(true)?;
    let mut rates = [Vec::new(), Vec::new()];
    for _ in 0..3 {
        for glue in [false, true, true, false] {
            let rate = run(glue)?;
            eprintln!("HCGLUETP len {len} fused {glue}: {rate:.1} tok/s");
            rates[usize::from(glue)].push(rate);
        }
    }
    for (glue, mut values) in [false, true].into_iter().zip(rates) {
        values.sort_by(f64::total_cmp);
        eprintln!(
            "HCGLUETP len {len} fused {glue}: median {:.1} tok/s, range {:.1}..{:.1} ({} runs)",
            (values[values.len() / 2 - 1] + values[values.len() / 2]) / 2.0,
            values[0],
            values[values.len() - 1],
            values.len()
        );
    }
    Ok(())
}

/// SPEED-2026-12-06-QWEN4-MIA-HC-GLUE: `MLXL3_QWEN4_HC_GLUE` is `0` or `1`, on when unset.
#[test]
fn qwen4_hc_glue_setting_is_strict() {
    assert_eq!(hc_glue::setting(None), Some(true));
    assert_eq!(hc_glue::setting(Some("1")), Some(true));
    assert_eq!(hc_glue::setting(Some("0")), Some(false));
    for invalid in ["", "true", "2", " 1", "01"] {
        assert_eq!(hc_glue::setting(Some(invalid)), None, "{invalid:?}");
    }
}

/// SPEED-2026-12-06-QWEN4-MIA-HC-GLUE: the `1 / 2048` of `mean` as MLX prints it into a compiled kernel
/// (seven significant digits) is not the exact power of two; `1 / 4` stays exact.
#[test]
fn qwen4_hc_glue_constants_follow_mlx_printing() -> Result<()> {
    let printed = hc_glue::compiled_constant(1.0 / 2048.0)?;
    assert_eq!(printed.to_bits(), 0.000_488_281_2f32.to_bits());
    assert_ne!(printed.to_bits(), (1.0f32 / 2048.0).to_bits());
    assert_eq!(
        hc_glue::compiled_constant(0.25)?.to_bits(),
        0.25f32.to_bits()
    );
    Ok(())
}

/// MEASURE-2026-12-06-QWEN4-MIA-HC-PREFILL-PARTS: the 80 real hyper-connection reads over one 512-row prompt
/// chunk, part by part (each part's inputs evaluated ahead). A measurement: prints `HCPARTS` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_hc_prefill_parts() -> Result<()> {
    let Some(model) = test_model() else {
        return Ok(());
    };
    let hidden = model.dims.hidden;
    let width = hidden * STREAMS;
    let rows = 512;
    let x = Array::from_f32(&noise(91, (rows * width) as usize), &[rows, width])?;
    let branch = Array::from_f32(&noise(92, (rows * hidden) as usize), &[rows, hidden])?
        .astype(Dtype::Float16)?;
    Array::eval_many(&[&x, &branch])?;
    let hcs = model
        .layers
        .iter()
        .flat_map(|layer| [&layer.attn_hc, &layer.mlp_hc])
        .collect::<Vec<_>>();
    let eval = |values: Vec<Array>| -> Result<Vec<Array>> {
        Array::eval_many(&values.iter().collect::<Vec<_>>())?;
        Ok(values)
    };
    let normalized = eval(
        hcs.iter()
            .map(|hc| hc.norm.forward(&x))
            .collect::<Result<_>>()?,
    )?;
    let lows = eval(
        hcs.iter()
            .zip(&normalized)
            .map(|(hc, n)| hc.down.forward(n))
            .collect::<Result<_>>()?,
    )?;
    let mids = eval(
        lows.iter()
            .map(Array::qwen4_hc_activate)
            .collect::<Result<_>>()?,
    )?;
    let weights = eval(
        hcs.iter()
            .zip(&mids)
            .map(|(hc, mid)| hc.up.forward(mid))
            .collect::<Result<_>>()?,
    )?;
    let gates = eval(
        hcs.iter()
            .zip(&normalized)
            .map(|(hc, n)| {
                hc.inject
                    .as_ref()
                    .context("inject")?
                    .forward(n)?
                    .qwen4_hc_gate()?
                    .reshape(&[rows, STREAMS])
            })
            .collect::<Result<_>>()?,
    )?;
    eprintln!(
        "HCPARTS dtypes: x {:?} normalized {:?} low {:?} {:?} mid {:?} weights {:?} {:?} gate {:?} {:?}",
        x.dtype(),
        normalized[0].dtype(),
        lows[0].dtype(),
        lows[0].shape(),
        mids[0].dtype(),
        weights[0].dtype(),
        weights[0].shape(),
        gates[0].dtype(),
        gates[0].shape()
    );
    let build = |part: &str| -> Result<Vec<Array>> {
        hcs.iter()
            .enumerate()
            .map(|(i, hc)| match part {
                "norm" => hc.norm.forward(&x),
                "down" => hc.down.forward(&normalized[i]),
                "activate" => lows[i].qwen4_hc_activate(),
                "up" => hc.up.forward(&mids[i]),
                "mix" => weights[i]
                    .qwen4_hc_mix(&normalized[i])?
                    .reshape(&[rows, hidden]),
                "inject" => hc
                    .inject
                    .as_ref()
                    .context("inject")?
                    .forward(&normalized[i])?
                    .qwen4_hc_gate()?
                    .reshape(&[rows, STREAMS]),
                "write" => Hc::write(&x, &branch, &gates[i], hidden),
                _ => hc.read(&x).map(|(mixed, _)| mixed),
            })
            .collect()
    };
    let parts = [
        "norm", "down", "activate", "up", "mix", "inject", "read", "write",
    ];
    let run = |part: &str| -> Result<f64> {
        let t0 = std::time::Instant::now();
        let outs = build(part)?;
        Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    for part in parts {
        let outs = eval(build(part)?)?;
        assert_eq!(outs.len(), 80);
        for out in &outs {
            let values = out.astype(Dtype::Float32)?.to_f32()?;
            assert!(!values.is_empty() && values.iter().all(|v| v.is_finite()));
        }
        eprintln!(
            "HCPARTS {part}: shape {:?} {:?}",
            outs[0].shape(),
            outs[0].dtype()
        );
        run(part)?;
    }
    let mut times = vec![Vec::new(); parts.len()];
    for round in 0..3 {
        for offset in 0..parts.len() {
            let index = (offset + round * 3) % parts.len();
            for _ in 0..5 {
                times[index].push(run(parts[index])?);
            }
        }
    }
    for (part, mut values) in parts.iter().zip(times) {
        values.sort_by(f64::total_cmp);
        eprintln!(
            "HCPARTS {part}: 80 HC x 512 rows median {:.2} ms, best {:.2} ms ({} runs)",
            values[values.len() / 2],
            values[0],
            values.len()
        );
    }
    Ok(())
}

/// SPEED-2026-12-06-QWEN4-MIA-MOE-GROUP (step 1): the 40 real MoE over 2048 prompt rows, four 512-row calls against
/// one grouped call (router and shared gate per slice); the grouped output must be the calls' bytes. A measurement:
/// prints `MOEGROUP` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_moe_group_prefill() -> Result<()> {
    let Some(model) = test_model() else {
        return Ok(());
    };
    let hidden = model.dims.hidden;
    let (rows, width) = (2048, 512);
    let x = Array::from_f32(&noise(91, (rows * hidden) as usize), &[rows, hidden])?;
    x.eval()?;
    let chunked = |moe: &crate::qwen35::Moe| -> Result<Array> {
        let parts = (0..rows)
            .step_by(width as usize)
            .map(|start| moe.forward(&x.slice(0, start, start + width)?))
            .collect::<Result<Vec<_>>>()?;
        Array::concatenate(&parts.iter().collect::<Vec<_>>(), 0)
    };
    for (index, layer) in model.layers.iter().enumerate() {
        let a = chunked(&layer.moe)?;
        let b = layer.moe.forward_slices(&x, width)?;
        Array::eval_many(&[&a, &b])?;
        assert_eq!(b.shape(), [rows, hidden]);
        let values = b.to_f32()?;
        assert!(values.len() == (rows * hidden) as usize && values.iter().all(|v| v.is_finite()));
        assert_eq!(
            a.to_bytes()?,
            b.to_bytes()?,
            "layer {index}: grouped != chunks"
        );
    }
    eprintln!("MOEGROUP 40 layers bit-identical");
    let run = |grouped: bool| -> Result<f64> {
        let t0 = std::time::Instant::now();
        let outs = model
            .layers
            .iter()
            .map(|layer| {
                if grouped {
                    layer.moe.forward_slices(&x, width)
                } else {
                    chunked(&layer.moe)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    run(false)?;
    run(true)?;
    let mut times = [Vec::new(), Vec::new()];
    for _ in 0..3 {
        for grouped in [false, true, true, false] {
            times[usize::from(grouped)].push(run(grouped)?);
        }
    }
    for (name, mut values) in ["chunks", "grouped"].into_iter().zip(times) {
        values.sort_by(f64::total_cmp);
        eprintln!(
            "MOEGROUP {name}: 40 layers x 2048 rows median {:.1} ms, best {:.1} ms ({:?})",
            values[values.len() / 2],
            values[0],
            values
        );
    }
    Ok(())
}

#[test]
fn qwen4_moe_group_setting_is_strict() {
    assert_eq!(moe_group_setting(None), Some(MOE_GROUP_DEFAULT));
    for group in 1..=MOE_GROUP_MAX {
        assert_eq!(moe_group_setting(Some(&group.to_string())), Some(group));
    }
    for text in [
        "",
        "0",
        "9",
        "-1",
        "+4",
        "04",
        " 4",
        "4 ",
        "4.0",
        "four",
        "18446744073709551616",
    ] {
        assert_eq!(moe_group_setting(Some(text)), None, "{text:?}");
    }
}

/// Prompt tokens for the grouped-prefill checks: the real text of `MLXL3_KL_TEXT` repeated to
/// `count` tokens when set, the synthetic prompt otherwise.
fn group_tokens(model: &Qwen4Moe, count: usize) -> Result<Vec<u32>> {
    let Ok(path) = std::env::var("MLXL3_KL_TEXT") else {
        return Ok(prompt_tokens(count));
    };
    let text = std::fs::read_to_string(path)?;
    let all = crate::tokenizer::ChatTokenizer::load(model.checkpoint_path())?.encode(&text)?;
    assert!(all.len() >= 1000, "text has only {} tokens", all.len());
    Ok(all.iter().copied().cycle().take(count).collect())
}

/// Prompt logits, state arrays, decode logits and seconds of one prefill.
type GroupedRun = (Vec<u8>, Vec<Vec<u8>>, Vec<Vec<u8>>, f64);

/// SPEED-2026-12-06-QWEN4-MIA-MOE-GROUP (step 2): a prefill whose MoE runs once per group of
/// whole chunks gives the bits of the per-chunk prefill: every state array, the logits of the
/// prompt and of four decode steps, with a tail and across the sparse-attention threshold.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn grouped_prefill_matches_chunks() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let decode = [279u32, 3974, 13, 576];
    for len in [
        8 * PREFILL_CHUNK + 45,
        3 * PREFILL_CHUNK,
        2 * PREFILL_CHUNK + 511,
    ] {
        let tokens = group_tokens(&model, len)?;
        let mut run = |group: usize| -> Result<GroupedRun> {
            model.reset();
            with_moe_group(group, || {
                let t0 = std::time::Instant::now();
                let logits = model.forward_tokens(&tokens)?;
                let values = last_row(&logits)?;
                let seconds = t0.elapsed().as_secs_f64();
                assert!(values.iter().all(|v| v.is_finite()));
                assert_eq!(model.position() as usize, tokens.len());
                let state = state_bytes(&model)?;
                let next = continue_bytes(&mut model, &[], &decode)?;
                assert_eq!(next.len(), decode.len());
                Ok((logits.to_bytes()?, state, next, seconds))
            })
        };
        let (logits, state, next, seconds) = run(1)?;
        eprintln!(
            "GROUPED len {len} group 1: {:.0} tok/s",
            len as f64 / seconds
        );
        for group in [2usize, 3, 4, 8] {
            let (grouped_logits, grouped_state, grouped_next, seconds) = run(group)?;
            eprintln!(
                "GROUPED len {len} group {group}: {:.0} tok/s",
                len as f64 / seconds
            );
            assert_eq!(
                first_difference(&state, &grouped_state),
                None,
                "len {len} group {group}: state"
            );
            assert!(
                logits == grouped_logits,
                "len {len} group {group}: prompt logits"
            );
            assert_eq!(
                first_difference(&next, &grouped_next),
                None,
                "len {len} group {group}: decode logits"
            );
        }
    }
    Ok(())
}

/// SPEED-2026-12-06-QWEN4-MIA-MOE-GROUP (step 2): prefill time of `MLXL3_QWEN4_PROFILE_CONTEXT`
/// tokens (default 4096) by group, per-chunk and grouped runs alternated. A measurement: prints
/// `GROUPTP` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_grouped_prefill() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let len: usize = std::env::var("MLXL3_QWEN4_PROFILE_CONTEXT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4096);
    let tokens = group_tokens(&model, len)?;
    let mut run = |group: usize| -> Result<f64> {
        model.reset();
        with_moe_group(group, || {
            let t0 = std::time::Instant::now();
            last_row(&model.forward_tokens(&tokens)?)?;
            Ok(len as f64 / t0.elapsed().as_secs_f64())
        })
    };
    run(1)?;
    run(4)?;
    let mut rates = std::collections::BTreeMap::<usize, Vec<f64>>::new();
    for _ in 0..2 {
        for group in [1usize, 4, 4, 1, 2, 8, 8, 2] {
            rates.entry(group).or_default().push(run(group)?);
        }
    }
    for (group, values) in rates {
        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);
        eprintln!(
            "GROUPTP len {len} group {group}: median {:.0} tok/s, runs {:?}",
            (sorted[1] + sorted[2]) / 2.0,
            values.iter().map(|v| v.round()).collect::<Vec<_>>()
        );
    }
    Ok(())
}

/// SPEED-2026-12-06-QWEN4-MIA-MOE-GROUP (step 2): the MTP prefill by spans of grouped chunks
/// leaves the trunk state, the head cache and the logits of the per-chunk MTP prefill, and the
/// same logits of three decode steps afterwards.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn mtp_grouped_prefill_matches_chunks() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    for len in [
        5 * PREFILL_CHUNK + 45,
        2 * PREFILL_CHUNK,
        3 * PREFILL_CHUNK + 1,
    ] {
        let tokens = group_tokens(&model, len)?;
        let mut run = |group: usize| -> Result<GroupedRun> {
            model.reset();
            head.reset();
            let t0 = std::time::Instant::now();
            let mut logits = None;
            let mut start = 0;
            while let Some(end) =
                crate::contracts::prefill_span_end(start, tokens.len(), PREFILL_CHUNK, group)
            {
                logits = Some(head.prefill_span(&mut model, &tokens, start, end)?);
                start = end;
            }
            let logits = logits.context("empty prompt")?;
            last_row(&logits)?;
            let seconds = t0.elapsed().as_secs_f64();
            assert_eq!(model.position() as usize, tokens.len());
            let mut state = state_bytes(&model)?;
            state.extend(head.cache_bytes()?);
            assert_eq!(head.position(), model.position() - 1);
            let next = continue_bytes(&mut model, &[], &[279, 3974, 13])?;
            Ok((logits.to_bytes()?, state, next, seconds))
        };
        let (logits, state, next, seconds) = run(1)?;
        eprintln!(
            "MTPGROUPED len {len} group 1: {:.0} tok/s",
            len as f64 / seconds
        );
        for group in [2usize, 4] {
            let (grouped_logits, grouped_state, grouped_next, seconds) = run(group)?;
            eprintln!(
                "MTPGROUPED len {len} group {group}: {:.0} tok/s",
                len as f64 / seconds
            );
            assert_eq!(
                first_difference(&state, &grouped_state),
                None,
                "len {len} group {group}: state"
            );
            assert!(
                logits == grouped_logits,
                "len {len} group {group}: prompt logits"
            );
            assert_eq!(
                first_difference(&next, &grouped_next),
                None,
                "len {len} group {group}: decode"
            );
        }
    }
    Ok(())
}

/// SPEED-2026-12-06-QWEN4-MIA-EVICT: greedy tokens per second on real text (`MLXL3_KL_TEXT`) of
/// MTP depth 1 against depths 2 and 3 with and without the EVICT truncation, modes rotated per
/// round; every mode must emit the AR tokens. A measurement: prints `EVICTTP` lines.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL, MLXL3_KL_TEXT and a physical Apple GPU"]
fn mtp_evict_throughput() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    let text = std::fs::read_to_string(std::env::var("MLXL3_KL_TEXT")?)?;
    let all = crate::tokenizer::ChatTokenizer::load(&path)?.encode(&text)?;
    assert!(all.len() >= 2000, "text has only {} tokens", all.len());
    let steps = 128usize;
    let limit = model.context_limit() as usize;
    let modes = [
        (1usize, false),
        (2, false),
        (2, true),
        (3, true),
        (3, false),
    ];
    let starts = [0usize, 350, 700, 1050, 1400];
    let mut rates = vec![Vec::new(); modes.len()];
    let mut references = vec![None::<Vec<u32>>; starts.len()];
    for round in 0..3 {
        for (index, start) in starts.into_iter().enumerate() {
            let prompt = &all[start..start + 400];
            if references[index].is_none() {
                model.reset();
                let mut emitted = vec![greedy(&model.forward_tokens(prompt)?)?];
                while emitted.len() <= steps {
                    let next = greedy(&model.forward(*emitted.last().context("anchor")?)?)?;
                    emitted.push(next);
                }
                references[index] = Some(emitted);
            }
            for offset in 0..modes.len() {
                let mode = (offset + round + index) % modes.len();
                let (depth, evict) = modes[mode];
                model.reset();
                head.reset();
                head.set_evict(evict);
                let logits = mtp_prefill(&mut model, &mut head, prompt)?;
                let mut session = Qwen4MtpSession::new(depth)?;
                let mut emitted = vec![greedy(&logits)?];
                let t0 = std::time::Instant::now();
                while emitted.len() <= steps {
                    let anchor = *emitted.last().context("anchor")?;
                    let next = session.advance_sampled(
                        &mut model,
                        &mut head,
                        anchor,
                        limit,
                        steps + 1 - emitted.len(),
                        |_| true,
                        None,
                    )?;
                    emitted.push(next);
                }
                let rate = steps as f64 / t0.elapsed().as_secs_f64();
                assert_eq!(
                    Some(&emitted),
                    references[index].as_ref(),
                    "depth {depth} evict {evict} left the AR tokens"
                );
                if round > 0 {
                    rates[mode].push(rate);
                }
                eprintln!(
                    "EVICTTP round {round} prompt {index} depth {depth} evict {evict}: {rate:.2} tok/s"
                );
            }
        }
    }
    head.set_evict(false);
    for ((depth, evict), mut values) in modes.into_iter().zip(rates) {
        values.sort_by(f64::total_cmp);
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        eprintln!(
            "EVICTTP depth {depth} evict {evict}: mean {mean:.2} median {:.2} tok/s over {} runs (rounds 1-2)",
            values[values.len() / 2],
            values.len()
        );
    }
    Ok(())
}

/// MEASURE-2026-12-06-QWEN4-MIA-GDN-DECODE-PARTS and -GDN-PREFILL-PARTS: the parts of the 30
/// real GDN mixers over `rows` rows from an empty state, each built for every layer in one graph
/// from evaluated inputs. A measurement: prints `GDNPARTS` lines.
fn gdn_parts(rows: i32, warmups: usize, runs: usize) -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let hidden = model.dims.hidden;
    let x = Array::from_f32(&noise(93, (rows * hidden) as usize), &[1, rows, hidden])?
        .astype(Dtype::Float16)?;
    x.eval()?;
    let inputs = model
        .layers
        .iter()
        .filter_map(|layer| match &layer.mixer {
            Mixer::Gdn(gdn) => Some(gdn.decode_parts_inputs(&x)),
            Mixer::Qsa(_) => None,
        })
        .collect::<Result<Vec<_>>>()?;
    let count = inputs.len();
    assert!(count > 0);
    let names = [
        "x",
        "qkv",
        "z",
        "a",
        "b",
        "q",
        "k",
        "v",
        "state",
        "out",
        "normalized",
        "gated",
    ];
    for (name, value) in names.iter().zip(&inputs[0]) {
        eprintln!("GDNPARTS {name}: {:?} {:?}", value.shape(), value.dtype());
    }
    let parts = [
        ("inputs", 1),
        ("a", 3),
        ("b", 4),
        ("prepare", 5),
        ("step", 9),
        ("norm", 10),
        ("gate", 11),
        ("out", 12),
        ("full", 0),
    ];
    let mut run = |index: usize| -> Result<f64> {
        let t0 = std::time::Instant::now();
        let mut outs = Vec::new();
        let mut at = 0;
        for layer in &mut model.layers {
            let Mixer::Gdn(gdn) = &mut layer.mixer else {
                continue;
            };
            if index == 0 {
                gdn.reset();
                outs.push(gdn.forward(&x)?);
            } else {
                outs.extend(gdn.decode_part(index, &inputs[at])?);
            }
            at += 1;
        }
        Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
        let elapsed = t0.elapsed().as_secs_f64() * 1e3;
        for out in outs.iter().take(2) {
            let values = out.astype(Dtype::Float32)?.to_f32()?;
            assert!(!values.is_empty() && values.iter().all(|v| v.is_finite()));
        }
        Ok(elapsed)
    };
    for (_, index) in parts {
        for _ in 0..warmups {
            run(index)?;
        }
    }
    let mut times = vec![Vec::new(); parts.len()];
    for round in 0..3 {
        for offset in 0..parts.len() {
            let at = (offset + round * 4) % parts.len();
            for _ in 0..runs {
                times[at].push(run(parts[at].1)?);
            }
        }
    }
    for ((part, _), mut values) in parts.iter().zip(times) {
        values.sort_by(f64::total_cmp);
        eprintln!(
            "GDNPARTS {part}: {count} GDN x {rows} rows median {:.3} ms, best {:.3} ms ({} runs)",
            values[values.len() / 2],
            values[0],
            values.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_gdn_decode_parts() -> Result<()> {
    gdn_parts(1, 3, 12)
}

#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU; run alone"]
fn profile_gdn_prefill_parts() -> Result<()> {
    gdn_parts(512, 2, 5)
}

/// SPEED-2026-12-06-QWEN4-MIA-GDN-PREFILL-GLUE: `MLXL3_QWEN4_GDN_GLUE` is `0` or `1`, on when
/// unset.
#[test]
fn qwen4_gdn_glue_setting_is_strict() {
    assert_eq!(gdn_glue_setting(None), Some(true));
    assert_eq!(gdn_glue_setting(Some("1")), Some(true));
    assert_eq!(gdn_glue_setting(Some("0")), Some(false));
    for invalid in ["", "true", "2", " 1", "01"] {
        assert_eq!(gdn_glue_setting(Some(invalid)), None, "{invalid:?}");
    }
}

/// SPEED-2026-12-06-QWEN4-MIA-GDN-PREFILL-GLUE: over two consecutive whole prompt chunks (the
/// second one from non-zero states) and a tail, every real GDN gives the bytes of the MLX
/// chains with the fused preparation and output gate: output, convolution state and recurrent
/// state. Prints `GDNGLUE` lines.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn gdn_glue_matches_mlx() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let hidden = model.dims.hidden;
    let chunk = PREFILL_CHUNK as i32;
    let inputs = [(94, chunk), (95, chunk), (96, 45)]
        .into_iter()
        .map(|(seed, rows)| {
            let x = Array::from_f32(&noise(seed, (rows * hidden) as usize), &[1, rows, hidden])?
                .astype(Dtype::Float16)?;
            x.eval()?;
            Ok(x)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut layers = 0;
    let mut different = 0;
    for layer in &mut model.layers {
        let Mixer::Gdn(gdn) = &mut layer.mixer else {
            continue;
        };
        layers += 1;
        let mut run = |glue: Option<i32>| -> Result<Vec<Vec<u8>>> {
            gdn.set_prompt_glue(glue);
            gdn.reset();
            let mut bytes = Vec::new();
            for x in &inputs {
                let out = gdn.forward(x)?;
                let (conv, recurrent) = gdn.states()?;
                Array::eval_many(&[&out, conv, recurrent])?;
                assert_eq!(out.shape(), x.shape());
                let values = out.astype(Dtype::Float32)?.to_f32()?;
                assert!(!values.is_empty() && values.iter().all(|v| v.is_finite()));
                bytes.extend([out.to_bytes()?, conv.to_bytes()?, recurrent.to_bytes()?]);
            }
            Ok(bytes)
        };
        let reference = run(None)?;
        let fused = run(Some(chunk))?;
        gdn.set_prompt_glue(None);
        gdn.reset();
        assert_eq!(reference.len(), 9);
        assert_eq!(fused.len(), reference.len());
        different += reference.iter().zip(&fused).filter(|(a, b)| a != b).count();
    }
    eprintln!("GDNGLUE {layers} GDN x 3 inputs x 3 arrays: {different} differ");
    assert_eq!(layers, 30);
    assert_eq!(different, 0, "the fused GDN prompt glue changes bytes");
    Ok(())
}

/// Writes `tensors` as an entry of a throwaway folder and reads it back.
fn through_a_file(
    tokens: &[u32],
    head: bool,
    tensors: &[crate::prefix_store::Tensor],
) -> Result<crate::prefix_store::Entry> {
    let dir = tempfile::tempdir()?;
    let (path, written) = crate::prefix_store::write(dir.path(), "test", tokens, head, tensors)?;
    assert!(written > 0);
    let listed = crate::prefix_store::list(dir.path(), "test");
    let chosen = crate::prefix_store::select(&listed, tokens, PREFILL_CHUNK, head)
        .context("the entry is not selected for its own tokens")?;
    assert_eq!(chosen.path, path);
    println!(
        "prefix entry: {} tokens, {:.1} MiB",
        tokens.len(),
        written as f64 / 1048576.
    );
    crate::prefix_store::read(&path, "test")
}

/// SPEED-2026-12-06-QWEN4-PREFIX-STORE: a prefix written to a file and read back into reset
/// caches gives the bits of a cold prefill: state at the boundary, logits of the next turn,
/// final state; below and above the sparse-attention threshold. A shifted cache row is seen;
/// a malformed entry is refused and leaves reset caches.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn prefix_store_matches_cold_prefill() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let tokens = prompt_tokens(4096);
    let decode = [279u32, 3974, 13, 576];
    for (boundary, first_tail, next_tail) in [
        (512usize, 40usize, 300usize),
        (2048, 0, 77),    // exactly the dense budget
        (2560, 130, 600), // sparse rows on both sides, a whole chunk after the restore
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
        let cold_logits = model.forward_tokens(prefix_tokens)?.to_bytes()?;
        let cold_boundary = state_bytes(&model)?;
        let cold = continue_bytes(&mut model, &next, &decode)?;
        let cold_state = state_bytes(&model)?;
        // first turn: prefill, snapshot at the boundary, then further
        model.reset();
        let logits = model.forward_tokens(prefix_tokens)?;
        let prefix = model.prefix_snapshot()?;
        continue_bytes(
            &mut model,
            &tokens[boundary..boundary + first_tail],
            &[13, 8829, 11, 330, 4086],
        )?;
        assert!(model.position() as usize > boundary);
        let exported = model
            .export_prefix(&prefix, &logits)?
            .context("the live caches hold the prefix")?;
        let entry = through_a_file(prefix_tokens, false, &exported)?;
        assert_eq!(entry.tensors, exported, "boundary {boundary}: file bytes");
        // the conversation is gone from memory
        model.reset();
        assert!(
            model.export_prefix(&prefix, &logits)?.is_none(),
            "a prefix of reset caches was exported"
        );
        let (restored, restored_logits) = model.import_prefix(boundary as i32, &entry.tensors)?;
        assert_eq!(model.position() as usize, boundary);
        assert_eq!(restored.offset() as usize, boundary);
        assert_eq!(
            restored_logits.to_bytes()?,
            cold_logits,
            "boundary {boundary}: logits"
        );
        assert_eq!(
            first_difference(&state_bytes(&model)?, &cold_boundary),
            None,
            "boundary {boundary}: restored state"
        );
        // what the bridge then does with the prompt cache it was given
        assert!(model.resume_prefix(&restored)?, "restored prefix refused");
        assert_eq!(
            first_difference(&continue_bytes(&mut model, &next, &decode)?, &cold),
            None,
            "boundary {boundary}: logits after the restore"
        );
        assert_eq!(
            first_difference(&state_bytes(&model)?, &cold_state),
            None,
            "boundary {boundary}: final state"
        );
        // an export of the restored caches is the entry again
        let again = model.prefix_snapshot()?;
        drop(again);
        // mutation: the keys of one attention layer moved by one row must change the logits
        let mut shifted = entry.tensors.clone();
        let keys = shifted
            .iter_mut()
            .find(|tensor| tensor.name.ends_with(".k"))
            .context("no attention keys in the entry")?;
        let row = keys.data.len() / keys.shape[1] as usize / boundary;
        keys.data.rotate_left(row);
        model.import_prefix(boundary as i32, &shifted)?;
        assert!(
            first_difference(&continue_bytes(&mut model, &next, &decode)?, &cold).is_some(),
            "boundary {boundary}: shifted keys were not seen"
        );
        // malformed entries: nothing is restored
        let mut short = entry.tensors.clone();
        short.retain(|tensor| !tensor.name.ends_with(".blocks"));
        let mut extra = entry.tensors.clone();
        extra.push(crate::prefix_store::Tensor {
            name: "L0.unknown".into(),
            ..extra[0].clone()
        });
        let mut reshaped = entry.tensors.clone();
        let values = reshaped
            .iter_mut()
            .find(|tensor| tensor.name.ends_with(".v"))
            .context("no attention values in the entry")?;
        values.shape.swap(1, 2);
        for (label, bad) in [("missing", &short), ("extra", &extra), ("shape", &reshaped)] {
            assert!(
                model.import_prefix(boundary as i32, bad).is_err(),
                "boundary {boundary}: {label} tensor accepted"
            );
            assert_eq!(model.position(), 0, "{label}: caches not reset");
        }
        assert!(
            model
                .import_prefix(boundary as i32 + 4, &entry.tensors)
                .is_err(),
            "another position accepted"
        );
        assert_eq!(model.position(), 0);
    }
    Ok(())
}

/// Every array of the MTP head's cache, as bytes.
fn head_bytes(head: &Qwen4MtpHead) -> Result<Vec<Vec<u8>>> {
    let qsa = head.qsa()?;
    let mut out = vec![
        qsa.keys.view()?.to_bytes()?,
        qsa.values.view()?.to_bytes()?,
        i64::from(qsa.offset).to_le_bytes().to_vec(),
    ];
    for array in [&qsa.blocks, &qsa.index_tail] {
        out.push(match array {
            Some(array) => array.to_bytes()?,
            None => Vec::new(),
        });
    }
    Ok(out)
}

/// SPEED-2026-12-06-QWEN4-PREFIX-STORE: the same with the MTP head: the trunk and the head
/// restored from one file give the prompt logits and the greedy MTP tokens of a cold turn.
#[test]
#[ignore = "needs MLXL3_QWEN4_TEST_MODEL and a physical Apple GPU"]
fn mtp_prefix_store_matches_cold_prefill() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    for (length, boundary) in [(1400usize, 1024usize), (2700, 2560)] {
        let tokens = prompt_tokens(length);
        let turn = |model: &mut Qwen4Moe, head: &mut Qwen4MtpHead| -> Result<(Vec<u8>, Vec<u32>)> {
            let logits = mtp_prefill(model, head, &tokens)?;
            let mut session = Qwen4MtpSession::new(2)?;
            let mut emitted = vec![greedy(&logits)?];
            while emitted.len() <= 40 {
                let anchor = *emitted.last().context("anchor")?;
                let limit = model.context_limit() as usize;
                emitted.push(session.advance_sampled(
                    model,
                    head,
                    anchor,
                    limit,
                    41 - emitted.len(),
                    |_| true,
                    None,
                )?);
            }
            Ok((logits.to_bytes()?, emitted))
        };
        model.reset();
        head.reset();
        let cold = turn(&mut model, &mut head)?;
        // first turn up to the boundary, prefix with the head, then further
        model.reset();
        head.reset();
        let logits = mtp_prefill(&mut model, &mut head, &tokens[..boundary])?;
        let head_boundary = head_bytes(&head)?;
        assert!(
            head_boundary[4].len() == (boundary - 1) % 4 * 128 * 2,
            "the head's incomplete block is part of the oracle"
        );
        let mut prefix = model.prefix_snapshot()?;
        prefix.set_head(head.prefix()?);
        turn(&mut model, &mut head)?;
        let position = prefix.head().context("head position")?;
        let mut exported = model
            .export_prefix(&prefix, &logits)?
            .context("the live caches hold the prefix")?;
        let trunk_only = exported.len();
        exported.extend(
            head.export_prefix(position, prefix.offset())?
                .context("the head holds its rows")?,
        );
        assert!(exported.len() > trunk_only);
        assert!(
            head.export_prefix(position, prefix.offset() + 1)?.is_none(),
            "another trunk position"
        );
        let entry = through_a_file(&tokens[..boundary], true, &exported)?;
        assert!(entry.head);
        model.reset();
        head.reset();
        assert!(head.export_prefix(position, prefix.offset())?.is_none());
        let (mut restored, restored_logits) =
            model.import_prefix(boundary as i32, &entry.tensors)?;
        restored.set_head(head.import_prefix(boundary as i32, &entry.tensors)?);
        assert_eq!(restored_logits.to_bytes()?, logits.to_bytes()?);
        assert_eq!(
            (model.position() as usize, head.position() as usize),
            (boundary, boundary - 1)
        );
        assert_eq!(
            first_difference(&head_bytes(&head)?, &head_boundary),
            None,
            "{length} tokens: restored head cache"
        );
        // what the bridge then does with the prompt cache it was given
        let position = restored.head().context("restored head position")?;
        assert!(head.can_resume(position, restored.offset()));
        assert!(model.resume_prefix(&restored)?);
        assert!(head.resume(position, restored.offset())?);
        assert_eq!(
            turn(&mut model, &mut head)?,
            cold,
            "{length} tokens: turn after the restore"
        );
        // mutation: a head whose rows moved by one must change the turn
        let mut shifted = entry.tensors.clone();
        let keys = shifted
            .iter_mut()
            .find(|tensor| tensor.name == "head.k")
            .context("no head keys in the entry")?;
        let row = keys.data.len() / keys.shape[1] as usize / (boundary - 1);
        keys.data.rotate_left(row);
        head.import_prefix(boundary as i32, &shifted)?;
        assert_eq!(
            first_difference(&head_bytes(&head)?, &head_boundary),
            Some(0),
            "{length} tokens: shifted head keys were not seen"
        );
        // a head entry without its rows is refused and leaves a reset head
        let trunk = &entry.tensors[..trunk_only];
        assert!(head.import_prefix(boundary as i32, trunk).is_err());
        assert_eq!(head.position(), 0);
    }
    Ok(())
}

/// Rows a segment of `rows` rows pays in the expert kernel: whole 32-row sub-blocks today,
/// or the smallest of 8, 16 and 32 per sub-block with `tiers`.
fn paid_rows(rows: u32, tiers: bool) -> u32 {
    let (full, rest) = (rows / 32, rows % 32);
    let last = match rest {
        0 => 0,
        1..=8 if tiers => 8,
        9..=16 if tiers => 16,
        _ => 32,
    };
    full * 32 + last
}

#[test]
fn paid_rows_follow_the_kernel_sub_blocks() {
    for (rows, now, tiers) in [
        (1, 32, 8),
        (8, 32, 8),
        (9, 32, 16),
        (16, 32, 16),
        (17, 32, 32),
        (32, 32, 32),
        (33, 64, 40),
        (48, 64, 48),
        (49, 64, 64),
        (64, 64, 64),
    ] {
        assert_eq!(
            (paid_rows(rows, false), paid_rows(rows, true)),
            (now, tiers),
            "{rows}"
        );
    }
}

/// RESEARCH-2026-12-06-QWEN4-PREFILL-PROJECTS, step 0 of P1 to P4 (no assertion on speed, no
/// change of behavior): on a real prompt of `MLXL3_QWEN4_PROFILE_CONTEXT` tokens (default
/// 16384, a multiple of 2048) followed by one group of 2048 tokens, prints
///   P1/P2: useful and paid rows of the expert kernel, with and without 8/16/32 tiers, and
///          the trellis decodes (segments) for 64- and 128-row segments;
///   P4:    the union of the blocks the rows of one prompt chunk keep, over the visible blocks;
///   P3:    hyper-connection reads and writes of 4 x 512 rows against 1 x 2048 rows, with a
///          byte comparison.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL, MLXL3_KL_TEXT and a physical Apple GPU; run alone"]
fn profile_prefill_candidates() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let context: usize = std::env::var("MLXL3_QWEN4_PROFILE_CONTEXT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16384);
    assert!(context.is_multiple_of(2048), "context is whole groups");
    let tokens = group_tokens(&model, context + 2048)?;
    model.reset();
    for group in tokens[..context].chunks(2048) {
        model.forward_group_hidden(group)?;
    }
    crate::moe::ROUTE_TAPE.with(|tape| *tape.borrow_mut() = Some(Vec::new()));
    super::QSA_TAPE.with(|tape| *tape.borrow_mut() = Some(Vec::new()));
    let (_, streams) = model.forward_group_hidden(&tokens[context..])?;
    let routes = crate::moe::ROUTE_TAPE
        .with(|tape| tape.borrow_mut().take())
        .context("no route tape")?;
    let scores = super::QSA_TAPE
        .with(|tape| tape.borrow_mut().take())
        .context("no QSA tape")?;

    // P1 / P2
    let (mut useful, mut now, mut tiers, mut decodes, mut decodes128) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut worst = 0f64;
    for (selected, rows) in &routes {
        let ids = selected.to_u32()?;
        assert_eq!(ids.len(), *rows as usize * 8, "top-8 routes");
        let mut counts = [0u32; 256];
        for id in ids {
            counts[id as usize] += 1;
        }
        let (mut layer_useful, mut layer_now) = (0u64, 0u64);
        for count in counts {
            let mut left = count;
            while left > 0 {
                let segment = left.min(64);
                layer_useful += u64::from(segment);
                layer_now += u64::from(paid_rows(segment, false));
                tiers += u64::from(paid_rows(segment, true));
                decodes += 1;
                left -= segment;
            }
            decodes128 += u64::from(count.div_ceil(128));
        }
        useful += layer_useful;
        now += layer_now;
        worst = worst.max(layer_now as f64 / layer_useful as f64);
    }
    eprintln!(
        "CAND routes: {} plans, rows per plan {:?}",
        routes.len(),
        routes
            .iter()
            .map(|(_, rows)| *rows)
            .collect::<std::collections::BTreeSet<_>>()
    );
    eprintln!(
        "CAND P1 rows: useful {useful}, paid now {now} (+{:.1} %, worst plan +{:.1} %), paid with tiers {tiers} (+{:.1} %): tiers save {:.1} % of the paid rows",
        (now as f64 / useful as f64 - 1.) * 100.,
        (worst - 1.) * 100.,
        (tiers as f64 / useful as f64 - 1.) * 100.,
        (1. - tiers as f64 / now as f64) * 100.
    );
    eprintln!(
        "CAND P2 decodes: {decodes} segments of 64 rows, {decodes128} of 128 rows: {:.1} % fewer decodes",
        (1. - decodes128 as f64 / decodes as f64) * 100.
    );

    // P4
    let d = model.dims;
    let (keep, ratio) = (d.index_blocks as usize, d.ratio as usize);
    let mut fractions = Vec::new();
    for (reduced, start, end) in &scores {
        let [rows, count]: [i32; 2] = reduced.shape().try_into().ok().context("score shape")?;
        let (rows, count) = (rows as usize, count as usize);
        let values = reduced.astype(Dtype::Float32)?.to_f32()?;
        assert_eq!(values.len(), rows * count);
        let mut kept = vec![false; count];
        for row in 0..rows {
            let visible = (*start as usize + row + 1) / ratio;
            if visible <= keep {
                kept[..visible.min(count)]
                    .iter_mut()
                    .for_each(|k| *k = true);
                continue;
            }
            let line = &values[row * count..(row + 1) * count];
            let mut order = (0..count).collect::<Vec<_>>();
            order.sort_by(|&a, &b| line[b].total_cmp(&line[a]));
            for &block in &order[..keep] {
                if block < visible {
                    kept[block] = true;
                }
            }
        }
        let visible_last = *end as usize / ratio;
        fractions.push(kept.iter().filter(|&&k| k).count() as f64 / visible_last as f64);
    }
    fractions.sort_by(f64::total_cmp);
    if fractions.is_empty() {
        eprintln!("CAND P4: no sparse attention pass at this context");
    } else {
        eprintln!(
            "CAND P4 union of kept blocks / visible blocks over {} passes (ctx {context}, keep {keep} blocks): min {:.3}, median {:.3}, max {:.3}; a per-row selection keeps {:.3}",
            fractions.len(),
            fractions[0],
            fractions[fractions.len() / 2],
            fractions[fractions.len() - 1],
            keep as f64 / ((context + 2048) / ratio) as f64
        );
    }

    // P3
    let hidden = d.hidden;
    Array::eval_many(&streams.iter().collect::<Vec<_>>())?;
    let whole = Array::concatenate(&streams.iter().collect::<Vec<_>>(), 0)?;
    whole.eval()?;
    let pass = |hc: &Hc, rows: &Array| -> Result<Array> {
        let (mixed, gate) = hc.read(rows)?;
        Hc::write(rows, &mixed, &gate.context("no injection gate")?, hidden)
    };
    let run = |grouped: bool| -> Result<(f64, Vec<Array>)> {
        let t0 = std::time::Instant::now();
        let mut outs = Vec::new();
        for layer in &model.layers {
            for hc in [&layer.attn_hc, &layer.mlp_hc] {
                if grouped {
                    outs.push(pass(hc, &whole)?);
                } else {
                    let parts = streams
                        .iter()
                        .map(|rows| pass(hc, rows))
                        .collect::<Result<Vec<_>>>()?;
                    outs.push(Array::concatenate(&parts.iter().collect::<Vec<_>>(), 0)?);
                }
            }
        }
        Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
        Ok((t0.elapsed().as_secs_f64() * 1e3, outs))
    };
    let (_, chunks) = run(false)?;
    let (_, grouped) = run(true)?;
    let different = chunks
        .iter()
        .zip(&grouped)
        .map(|(a, b)| Ok(a.to_bytes()? != b.to_bytes()?))
        .collect::<Result<Vec<bool>>>()?
        .into_iter()
        .filter(|&d| d)
        .count();
    drop((chunks, grouped));
    let mut times = [Vec::new(), Vec::new()];
    for _ in 0..3 {
        for grouped in [false, true, true, false] {
            times[usize::from(grouped)].push(run(grouped)?.0);
        }
    }
    for (name, mut values) in ["4 x 512", "1 x 2048"].into_iter().zip(times) {
        values.sort_by(f64::total_cmp);
        eprintln!(
            "CAND P3 HC read+write {name}: 80 passes median {:.1} ms, best {:.1} ms",
            values[values.len() / 2],
            values[0]
        );
    }
    eprintln!("CAND P3 HC outputs: {different} of 80 differ between 4 x 512 and 1 x 2048 rows");
    Ok(())
}

/// DIAG-2026-12-06-QWEN4-MOE-STAGES: where the time of a grouped prefill MoE goes, stage by
/// stage, on the 40 real layers and the real MoE inputs of one group of 2048 tokens. Each
/// stage is evaluated before the next one starts (so their sum is more than the unsynced
/// pass, which is timed too); the staged output must be the bytes of the normal pass.
#[test]
#[ignore = "profiling; needs MLXL3_QWEN4_TEST_MODEL, MLXL3_KL_TEXT and a physical Apple GPU; run alone"]
fn profile_moe_prefill_stages() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let hidden = model.dims.hidden;
    let (rows, width) = (2048, 512);
    let tokens = group_tokens(&model, 2048)?;
    model.reset();
    let (_, streams) = model.forward_group_hidden(&tokens)?;
    let whole = Array::concatenate(&streams.iter().collect::<Vec<_>>(), 0)?;
    let inputs = model
        .layers
        .iter()
        .map(|layer| Ok(layer.mlp_hc.read(&whole)?.0))
        .collect::<Result<Vec<_>>>()?;
    Array::eval_many(&inputs.iter().collect::<Vec<_>>())?;
    assert_eq!(inputs[0].shape(), [rows, hidden]);
    let plain = || -> Result<(f64, Vec<Array>)> {
        let t0 = std::time::Instant::now();
        let outs = model
            .layers
            .iter()
            .zip(&inputs)
            .map(|(layer, x)| layer.moe.forward_slices(x, width))
            .collect::<Result<Vec<_>>>()?;
        Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
        Ok((t0.elapsed().as_secs_f64() * 1e3, outs))
    };
    // one layer at a time, evaluated, without stage points: what the syncs between layers cost
    let layered = || -> Result<f64> {
        let t0 = std::time::Instant::now();
        for (layer, x) in model.layers.iter().zip(&inputs) {
            layer.moe.forward_slices(x, width)?.eval()?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    type Stages = Vec<(&'static str, f64)>;
    let staged = || -> Result<(f64, Stages, Vec<Array>)> {
        crate::moe::STAGE_TAPE
            .with(|tape| *tape.borrow_mut() = Some((std::time::Instant::now(), Vec::new())));
        let t0 = std::time::Instant::now();
        let outs = model
            .layers
            .iter()
            .zip(&inputs)
            .map(|(layer, x)| layer.moe.forward_slices(x, width))
            .collect::<Result<Vec<_>>>();
        let total = t0.elapsed().as_secs_f64() * 1e3;
        let stages = crate::moe::STAGE_TAPE
            .with(|tape| tape.borrow_mut().take())
            .context("no stage tape")?
            .1;
        Ok((total, stages, outs?))
    };
    let (_, reference) = plain()?;
    let (_, stages, outs) = staged()?;
    assert_eq!(stages.len() % 40, 0, "every layer records the same stages");
    for (index, (a, b)) in reference.iter().zip(&outs).enumerate() {
        assert_eq!(
            a.to_bytes()?,
            b.to_bytes()?,
            "layer {index}: staged != plain"
        );
    }
    drop((reference, outs));
    let per_layer = stages.len() / 40;
    let labels = stages[..per_layer]
        .iter()
        .map(|(label, _)| *label)
        .collect::<Vec<_>>();
    let mut plain_ms = Vec::new();
    let mut layered_ms = Vec::new();
    let mut staged_ms = Vec::new();
    let mut by_stage = vec![Vec::new(); per_layer];
    for _ in 0..6 {
        plain_ms.push(plain()?.0);
        layered_ms.push(layered()?);
        let (total, stages, _) = staged()?;
        staged_ms.push(total);
        assert_eq!(stages.len(), per_layer * 40);
        for (index, times) in by_stage.iter_mut().enumerate() {
            let sum: f64 = stages
                .iter()
                .skip(index)
                .step_by(per_layer)
                .map(|(label, seconds)| {
                    assert_eq!(*label, labels[index], "stage order");
                    seconds * 1e3
                })
                .sum();
            times.push(sum);
        }
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let (plain_ms, layered_ms, staged_ms) = (
        median(&mut plain_ms),
        median(&mut layered_ms),
        median(&mut staged_ms),
    );
    eprintln!(
        "MOESTAGE 40 layers x 2048 rows: one graph {plain_ms:.1} ms, one evaluation per layer {layered_ms:.1} ms, staged {staged_ms:.1} ms (staged output bit-identical)"
    );
    for (label, times) in labels.iter().zip(&mut by_stage) {
        let ms = median(times);
        eprintln!(
            "MOESTAGE {label:24} {ms:7.1} ms  {:5.1} % of staged",
            ms / staged_ms * 100.
        );
    }
    Ok(())
}

/// Restores the direct-glue switch and its mutation when a test leaves, even on a panic.
struct DirectGlueGuard;

impl Drop for DirectGlueGuard {
    fn drop(&mut self) {
        crate::moe::set_expert_direct_glue(None);
        crate::moe::DIRECT_GLUE_MUTATION.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The MoE inputs of the 40 layers for one group of 2048 real rows, and the group's tokens.
fn moe_group_inputs(model: &mut Qwen4Moe) -> Result<(Vec<u32>, Vec<Array>)> {
    let tokens = group_tokens(model, 2048)?;
    model.reset();
    let (_, streams) = model.forward_group_hidden(&tokens)?;
    let whole = Array::concatenate(&streams.iter().collect::<Vec<_>>(), 0)?;
    let inputs = model
        .layers
        .iter()
        .map(|layer| Ok(layer.mlp_hc.read(&whole)?.0))
        .collect::<Result<Vec<_>>>()?;
    Array::eval_many(&inputs.iter().collect::<Vec<_>>())?;
    Ok((tokens, inputs))
}

/// SPEED-2026-12-06-QWEN4-MOE-DIRECT-GLUE: the segmented MoE without its three copies gives the
/// bytes of the path with them, on 2048 rows and on a partial group, layer by layer and for the
/// whole group; each temporary defect of the new path is counted.
#[test]
#[ignore = "requires the Qwen4-MoE EXL3 checkpoint and a Metal GPU"]
fn direct_glue_matches_copies() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let _guard = DirectGlueGuard;
    let width = 512;
    let (tokens, inputs) = moe_group_inputs(&mut model)?;
    let partial = inputs
        .iter()
        .map(|x| x.slice(0, 0, 700))
        .collect::<Result<Vec<_>>>()?;
    let run = |model: &Qwen4Moe, direct: bool| -> Result<Vec<Array>> {
        crate::moe::set_expert_direct_glue(Some(direct));
        let outs = model
            .layers
            .iter()
            .zip(&inputs)
            .chain(model.layers.iter().zip(&partial))
            .map(|(layer, x)| layer.moe.forward_slices(x, width))
            .collect::<Result<Vec<_>>>()?;
        Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
        Ok(outs)
    };
    let bytes = |outs: &[Array]| outs.iter().map(Array::to_bytes).collect::<Result<Vec<_>>>();
    // the reference stays alive, and freed buffers of the output size hold NaN: a row the new
    // path leaves unwritten cannot show the reference's values
    let reference = run(&model, false)?;
    let want = bytes(&reference)?;
    assert_eq!(want.len(), 80);
    assert!(want.iter().all(|b| !b.is_empty()));
    let poison = |model: &Qwen4Moe| -> Result<()> {
        let hidden = model.dims.hidden;
        let buffers = (0..8)
            .map(|_| Array::from_f32(&vec![f32::NAN; (2048 * hidden) as usize], &[2048, hidden]))
            .collect::<Result<Vec<_>>>()?;
        Array::eval_many(&buffers.iter().collect::<Vec<_>>())
    };
    // the two paths really differ: the copies are stages of the old one only
    let stages = |model: &Qwen4Moe, direct: bool| -> Result<Vec<&'static str>> {
        crate::moe::set_expert_direct_glue(Some(direct));
        crate::moe::STAGE_TAPE
            .with(|tape| *tape.borrow_mut() = Some((std::time::Instant::now(), Vec::new())));
        let out = model.layers[0].moe.forward_slices(&inputs[0], width);
        let tape = crate::moe::STAGE_TAPE
            .with(|tape| tape.borrow_mut().take())
            .context("no stage tape")?;
        out?;
        Ok(tape.1.into_iter().map(|(label, _)| label).collect())
    };
    let (old, new) = (stages(&model, false)?, stages(&model, true)?);
    for copy in ["gate/up interleave", "down input padding"] {
        assert!(old.contains(&copy) && !new.contains(&copy), "{copy}");
    }
    poison(&model)?;
    let got = bytes(&run(&model, true)?)?;
    let mut values = 0;
    for (index, (a, b)) in want.iter().zip(&got).enumerate() {
        assert_eq!(a.len(), b.len(), "output {index}: size");
        assert!(a == b, "output {index}: direct glue != copies");
        values += a.len() / 4;
        assert!(
            a.as_chunks::<4>()
                .0
                .iter()
                .all(|v| f32::from_le_bytes(*v).is_finite()),
            "output {index}: not finite"
        );
    }
    let mut detected = [0usize; 4];
    for mutation in 1u8..=3 {
        crate::moe::DIRECT_GLUE_MUTATION.store(mutation, std::sync::atomic::Ordering::Relaxed);
        poison(&model)?;
        let mutant = bytes(&run(&model, true)?)?;
        detected[mutation as usize] = want.iter().zip(&mutant).filter(|(a, b)| a != b).count();
    }
    crate::moe::DIRECT_GLUE_MUTATION.store(0, std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "DIRECTGLUE outputs changed out of 80: gate/up swapped {}, padding of ones {}, addend dropped {}",
        detected[1], detected[2], detected[3]
    );
    assert_eq!(detected[1], 80, "swapped gate/up not detected everywhere");
    assert_eq!(detected[3], 80, "dropped addend not detected everywhere");
    poison(&model)?;
    assert!(
        bytes(&run(&model, true)?)? == want,
        "restored path != copies"
    );
    // the whole group through the engine entry
    let mut group = |direct: bool| -> Result<Vec<Vec<u8>>> {
        crate::moe::set_expert_direct_glue(Some(direct));
        model.reset();
        let (logits, streams) = model.forward_group_hidden(&tokens)?;
        std::iter::once(&logits)
            .chain(&streams)
            .map(Array::to_bytes)
            .collect()
    };
    let (old, new) = (group(false)?, group(true)?);
    assert!(old.len() >= 2 && old.iter().all(|b| !b.is_empty()));
    assert!(old == new, "group: direct glue != copies");
    eprintln!(
        "DIRECTGLUE 80 MoE outputs ({values} values) and the group ({} arrays) bit-identical",
        old.len()
    );
    Ok(())
}

/// SPEED-2026-12-06-QWEN4-MOE-DIRECT-GLUE: alternating timings of the MoE alone (40 layers, one
/// graph) and of a whole 2048-token group, copies against direct glue.
#[test]
#[ignore = "profiling: requires the Qwen4-MoE EXL3 checkpoint and a Metal GPU"]
fn profile_direct_glue() -> Result<()> {
    let Some(mut model) = test_model() else {
        return Ok(());
    };
    let _guard = DirectGlueGuard;
    let width = 512;
    let (tokens, inputs) = moe_group_inputs(&mut model)?;
    let moe = |model: &Qwen4Moe, direct: bool| -> Result<f64> {
        crate::moe::set_expert_direct_glue(Some(direct));
        let t0 = std::time::Instant::now();
        let outs = model
            .layers
            .iter()
            .zip(&inputs)
            .map(|(layer, x)| layer.moe.forward_slices(x, width))
            .collect::<Result<Vec<_>>>()?;
        Array::eval_many(&outs.iter().collect::<Vec<_>>())?;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    let group = |model: &mut Qwen4Moe, direct: bool| -> Result<f64> {
        crate::moe::set_expert_direct_glue(Some(direct));
        model.reset();
        let t0 = std::time::Instant::now();
        let (logits, streams) = model.forward_group_hidden(&tokens)?;
        let mut all = vec![&logits];
        all.extend(&streams);
        Array::eval_many(&all)?;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    for direct in [false, true, false, true] {
        moe(&model, direct)?;
        group(&mut model, direct)?;
    }
    let mut times = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut wins = [0, 0];
    for round in 0..8 {
        // the order flips every round
        let order = if round % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        let mut pair = [[0.0; 2]; 2];
        for direct in order {
            pair[0][usize::from(direct)] = moe(&model, direct)?;
        }
        for direct in order {
            pair[1][usize::from(direct)] = group(&mut model, direct)?;
        }
        for (kind, pair) in pair.iter().enumerate() {
            times[kind * 2].push(pair[0]);
            times[kind * 2 + 1].push(pair[1]);
            wins[kind] += usize::from(pair[1] < pair[0]);
        }
        eprintln!(
            "DIRECTGLUE round {round}: MoE copies {:.1} direct {:.1} ms, group copies {:.1} direct {:.1} ms",
            pair[0][0], pair[0][1], pair[1][0], pair[1][1]
        );
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        (values[values.len() / 2 - 1] + values[values.len() / 2]) / 2.
    };
    let [moe_old, moe_new, group_old, group_new] = times.each_mut().map(median);
    eprintln!(
        "DIRECTGLUE MoE 40 layers x 2048 rows: copies {moe_old:.1} ms, direct {moe_new:.1} ms ({:+.2} %), direct faster in {}/8 rounds",
        (moe_new / moe_old - 1.) * 100.,
        wins[0]
    );
    eprintln!(
        "DIRECTGLUE group of 2048 tokens: copies {group_old:.1} ms, direct {group_new:.1} ms ({:+.2} %), direct faster in {}/8 rounds",
        (group_new / group_old - 1.) * 100.,
        wins[1]
    );
    Ok(())
}

/// Compare every F16 bit with the former inverse permutation, including ties at the cutoff.
/// Independently check the allowed block count and the score threshold on the host. A tie
/// can straddle the threshold; the inverse-permutation oracle fixes the exact same winners.
#[test]
#[ignore = "physical Apple GPU"]
fn qsa_sparse_mask_matches_inverse_permutation_at_budget_and_tail() -> Result<()> {
    for (ratio, keep, end) in [
        (4, 512, 2047),
        (4, 512, 2048),
        (4, 512, 2051),
        (4, 512, 2052),
        (4, 512, 2053),
        (4, 512, 2054),
        (4, 512, 8195),
        (1, 3, 17),
        (3, 4, 21),
        (3, 4, 23),
    ] {
        let d = Dims {
            ratio,
            ..test_dims(keep)
        };
        let rows = 9;
        let start = end - rows;
        let blocks = end / ratio;
        let qsa = bare_qsa(d, &Array::zeros(&[blocks, d.index_dim])?, end);
        let mut scores = Vec::new();
        for row in 0..rows {
            let visible = (start + row + 1) / ratio;
            for block in 0..blocks {
                scores.push(if block >= visible {
                    f32::NEG_INFINITY
                } else {
                    match row % 3 {
                        0 => 0.,
                        1 if block % 7 == 0 => f32::INFINITY,
                        1 => (block % 5) as f32,
                        _ => (blocks - block) as f32,
                    }
                });
            }
        }
        let reduced = Array::from_f32(&scores, &[rows, blocks])?;
        let ranks = reduced.argsort()?.argsort()?.to_u32()?;
        let mask = qsa.sparse_mask(&reduced, rows, start, end)?;
        assert_eq!(mask.shape(), [1, 1, rows, end]);
        assert_eq!(mask.dtype(), Dtype::Float16);
        let bits = mask.to_f16_bits()?;
        assert_eq!(bits.len(), (rows * end) as usize);
        assert_eq!(ranks.len(), (rows * blocks) as usize);
        for row in 0..rows {
            let position = start + row;
            let visible = (position + 1) / ratio;
            let first = (row * blocks) as usize;
            let row_scores = &scores[first..first + visible as usize];
            let mut sorted = row_scores.to_vec();
            sorted.sort_by(f32::total_cmp);
            let cutoff = sorted[(visible - keep).max(0) as usize];
            let mut selected = 0;
            for key in 0..end {
                let block = key / ratio;
                let visible_block = block < visible;
                let allowed = key <= position
                    && (visible <= keep
                        || !visible_block
                        || ranks[first + block as usize] as i32 >= blocks - keep);
                let actual = bits[(row * end + key) as usize];
                let expected = if allowed {
                    0
                } else {
                    half::f16::NEG_INFINITY.to_bits()
                };
                assert_eq!(
                    actual, expected,
                    "ratio {ratio} end {end} row {row} key {key}"
                );
                if visible_block && key % ratio == 0 {
                    let chosen = actual == 0;
                    selected += i32::from(chosen);
                    if chosen {
                        assert!(row_scores[block as usize] >= cutoff);
                    } else {
                        assert!(row_scores[block as usize] <= cutoff);
                    }
                }
            }
            assert_eq!(selected, visible.min(keep));
        }
    }

    let d = test_dims(3);
    let qsa = bare_qsa(d, &Array::zeros(&[5, d.index_dim])?, 20);
    for invalid in [
        Array::zeros(&[25])?,
        Array::zeros(&[5, 4])?,
        Array::zeros(&[4, 5])?,
        Array::zeros_dtype(&[5, 5], Dtype::Float16)?,
    ] {
        assert!(qsa.sparse_mask(&invalid, 5, 15, 20).is_err());
    }
    Ok(())
}
