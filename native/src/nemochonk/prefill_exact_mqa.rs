// SPDX-License-Identifier: GPL-3.0-or-later
// Q is the new query span with its 16 heads flattened. K and V include
// any previous prefix. Keep MLX's one-position reduction order on M5.
fn exact_attention(q: &Array, k: &Array, v: &Array) -> Result<Array> {
    let (&[heads, 256], &[total, 256]) = (q.shape(), k.shape()) else {
        anyhow::bail!("invalid Nano MQA dimensions");
    };
    ensure!(
        v.shape() == k.shape() && [q, k, v].iter().all(|x| x.dtype() == Float32),
        "invalid Nano MQA inputs"
    );
    let old = nano_mqa_prefix(heads, total).context("invalid Nano MQA lengths")?;
    let mut done = old;
    let mut chunks = Vec::new();
    while done < total {
        let end = nano_mqa_window(done, total).context("invalid Nano MQA window")?;
        let n = end - done;
        let scores = q
            .slice(0, (done - old) * 16, (end - old) * 16)?
            .matmul(&k.slice(0, 0, end)?.transpose(&[1, 0])?)?
            .scalar_mul(1. / 16.)?;
        // MLX softmax reads four adjacent keys per lane and reduces the
        // padded lanes as zeros. Masking at the right edge preserves that tree.
        let scores = if n == 1 {
            scores
        } else {
            let mut mask = vec![0f32; (n * end) as usize];
            for (i, row) in mask.chunks_exact_mut(end as usize).enumerate() {
                row[done as usize + i + 1..].fill(f32::NEG_INFINITY);
            }
            scores
                .reshape(&[n, 16, end])?
                .add(&Array::from_f32(&mask, &[n, 1, end])?)?
                .reshape(&[n * 16, end])?
        };
        let a = scores.softmax_precise()?;
        if (513..=1024).contains(&end) && n > 1 {
            // In this band, AV's split point depends on the exact key count.
            // Retain each causal row's original K, including odd lengths.
            for i in 0..n {
                let keys = done + i + 1;
                let row = a.slice(0, i * 16, (i + 1) * 16)?.slice(1, 0, keys)?;
                chunks.push(row.matmul(&v.slice(0, 0, keys)?)?);
            }
        } else {
            chunks.push(a.matmul(&v.slice(0, 0, end)?)?);
        }
        done = end;
    }
    Array::concatenate(&chunks.iter().collect::<Vec<_>>(), 0)?.reshape(&[heads / 16, 4096])
}

#[cfg(test)]
mod exact_mqa_tests {
    use super::*;

    fn fixture(total: i32, mut seed: u32) -> Result<(Array, Array, Array)> {
        let mut sample = |rows| {
            let data = (0..rows * 256)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) as f32 / 4_194_304. - 2.
                })
                .collect::<Vec<_>>();
            Array::from_f32(&data, &[rows, 256])
        };
        Ok((sample(total * 16)?, sample(total)?, sample(total)?))
    }

    // One matmul pair per token, as in Mixer::mqa, with no future KV
    // positions in either product. No causal padding or planner is shared.
    fn scalar(q: &Array, k: &Array, v: &Array) -> Result<Array> {
        let total = k.shape()[0];
        let mut rows = Vec::new();
        for i in 0..total {
            let scores = q
                .slice(0, i * 16, (i + 1) * 16)?
                .matmul(&k.slice(0, 0, i + 1)?.transpose(&[1, 0])?)?
                .scalar_mul(1. / 16.)?
                .softmax_precise()?;
            rows.push(scores.matmul(&v.slice(0, 0, i + 1)?)?);
        }
        Array::concatenate(&rows.iter().collect::<Vec<_>>(), 0)?.reshape(&[total, 4096])
    }

    fn exact(reference: &[f32], actual: &Array, old: i32, total: i32) -> Result<()> {
        assert_eq!(actual.shape(), &[total - old, 4096]);
        assert_eq!(actual.dtype(), Float32);
        let got = actual.to_f32()?;
        let expected = &reference[(old * 4096) as usize..(total * 4096) as usize];
        assert!(!expected.is_empty() && expected.len() == got.len());
        assert!(expected.iter().chain(&got).all(|x| x.is_finite()));
        let mut bad = 0;
        for (i, (a, b)) in expected
            .as_chunks::<4096>()
            .0
            .iter()
            .zip(got.as_chunks::<4096>().0.iter())
            .enumerate()
        {
            if let Some(j) = a
                .iter()
                .zip(b)
                .position(|(x, y)| x.to_bits() != y.to_bits())
            {
                if bad < 8 {
                    eprintln!(
                        "MQA mismatch keys={} col={j}: {} != {}",
                        old + i as i32 + 1,
                        a[j],
                        b[j]
                    );
                }
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "MQA rows differing at old={old}, total={total}");
        Ok(())
    }

    #[test]
    #[ignore = "physical Apple M5, MLX 0.32.2 with TF32 required"]
    fn all_contexts_match_scalar_attention() -> Result<()> {
        let (q, k, v) = fixture(2048, 0x7d84_6f31)?;
        let reference = scalar(&q, &k, &v)?.to_f32()?;
        assert_eq!(reference.len(), 2048 * 4096);
        assert!(reference.iter().any(|&value| value != 0.));
        for (old, total) in [
            (0, 2048),
            (0, 1),
            (6, 8),
            (120, 130),
            (128, 256),
            (508, 518),
            (512, 640),
            (989, 1026),
            (1024, 1924),
            (2047, 2048),
        ] {
            let y = exact_attention(
                &q.slice(0, old * 16, total * 16)?,
                &k.slice(0, 0, total)?,
                &v.slice(0, 0, total)?,
            )?;
            exact(&reference, &y, old, total)?;
        }
        assert!(exact_attention(&q.slice(0, 0, 17)?, &k, &v).is_err());
        assert!(exact_attention(&q, &k.slice(0, 0, 2047)?, &v.slice(0, 0, 2047)?).is_err());
        assert!(exact_attention(&q, &k, &v.slice(0, 0, 2047)?).is_err());
        assert!(exact_attention(&q, &k.slice(1, 0, 255)?, &v).is_err());
        assert!(exact_attention(&q, &k, &v.astype(array::Dtype::Float16)?).is_err());
        let oversized = Array::zeros_dtype(&[2049, 256], Float32)?;
        assert!(exact_attention(&q, &oversized, &oversized).is_err());
        Ok(())
    }
}
