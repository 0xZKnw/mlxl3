// SPDX-License-Identifier: GPL-3.0-or-later
#[test]
#[ignore = "physical M5 GPU and local Henk0o 2.045 bpw snapshot required"]
fn exact_expert_groups_match_scalar_projections() -> Result<()> {
    use std::os::fd::AsRawFd;
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    let w = &model.weights;
    let shard = w.nano_shard(5)?;
    let _staging = NanoStaging;
    let mut experts = Vec::new();
    for rate in [1, 2] {
        let id = shard
            .experts
            .iter()
            .position(|e| e[6] == rate)
            .context("missing W2 rate")?;
        experts.push(id as u32);
    }
    for id in (0..EXPERTS as u32).rev() {
        if experts.len() == 17 {
            break;
        }
        if !experts.contains(&id) {
            experts.push(id);
        }
    }

    // Repeat independently computed rows over several scratch boundaries.
    // Vary the rotations, FP32 scores, expert count and input magnitude.
    let mut seed = 0x7d84_6f31u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16_777_216.
    };
    let mut ids = Vec::new();
    let mut x = Vec::new();
    let mut scores = Vec::new();
    let mut reference = Vec::new();
    for r in 0..17 {
        let values = (0..LATENT)
            .map(|_| half::f16::from_f32((sample() - 0.5) * (r + 1) as f32 / 8.).to_bits())
            .collect::<Vec<_>>();
        let row = Array::from_f16_bits(&values, &[1, LATENT as i32])?;
        x.extend(values);
        let mut outputs = Vec::new();
        for j in 0..TOP {
            let id = experts[(j + r) % experts.len()];
            let load = |i| {
                Exl3Linear::from_checkpoint(&w.checkpoint, &format!("layers.5.experts.{id}.w{i}"))
            };
            let h = project(&load(1)?, &row)?;
            outputs.push(project(&load(2)?, &relu2(&h, true)?)?);
            ids.push(id);
            scores.push(0.1 + 0.4 * sample());
        }
        let mixed = Array::from_f32(&scores[r * TOP..], &[1, TOP as i32])?
            .matmul(&Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?)?;
        assert_eq!(mixed.shape(), &[1, LATENT as i32]);
        let result = mixed.to_f32()?;
        assert_eq!(result.len(), LATENT);
        assert!(result.iter().all(|v| v.is_finite()));
        assert!(result.iter().any(|v| *v != 0.));
        reference.extend(result.into_iter().map(f32::to_bits));
    }
    let x = x.repeat(121);
    let mut ids = ids.repeat(121);
    let scores = scores.repeat(121);
    let reference = reference.repeat(121);
    let mut y = vec![f32::NAN; 2048 * LATENT];
    let call = |n: u32, ids: &[u32], y: &mut [f32]| {
        const MSL: &str = concat!(include_str!("nano_exact.metal"), "\0");
        // SAFETY: slices cover all 2048 legal rows, including malformed ID tests.
        // The extra row count must be rejected before reading the inputs.
        unsafe {
            nano_batch_exact(
                MSL.as_ptr().cast(),
                shard.file.as_raw_fd(),
                5,
                n,
                shard.bytes,
                shard.experts.as_ptr().cast(),
                x.as_ptr(),
                ids.as_ptr(),
                scores.as_ptr(),
                y.as_mut_ptr(),
            )
        }
    };
    assert_ne!(call(0, &ids, &mut y), 0);
    assert_ne!(call(2049, &ids, &mut y), 0);
    let saved = std::mem::replace(&mut ids[TOP - 1], 512);
    assert_ne!(call(1, &ids, &mut y), 0);
    ids[TOP - 1] = saved;
    for n in [1, 3, 4, 17, 128, 129, 1924, 2048] {
        y.fill(f32::NAN);
        assert_eq!(call(n as u32, &ids, &mut y), 0);
        let values = &y[..n * LATENT];
        assert!(values.iter().all(|v| v.is_finite()));
        assert!(y[n * LATENT..].iter().all(|v| v.is_nan()));
        let mut count = 0;
        for (index, (&v, &expected)) in values.iter().zip(&reference).enumerate() {
            if v.to_bits() != expected {
                if count < 3 {
                    eprintln!("first {index} {v:?} vs {:?}", f32::from_bits(expected));
                }
                count += 1;
            }
        }
        eprintln!("exact experts n={n} mismatches={count}/{}", values.len());
        assert_eq!(count, 0);
    }
    Ok(())
}
