// SPDX-License-Identifier: GPL-3.0-or-later
#[cfg(test)]
mod transition_tests {
    use super::*;

    fn sample(shape: &[i32], seed: &mut u32) -> Result<Array> {
        let data = (0..shape.iter().product::<i32>())
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (*seed >> 8) as f32 / 4_194_304. - 2.
            })
            .collect::<Vec<_>>();
        Array::from_f32(&data, shape)
    }

    fn reference_read(streams: &Array, (logits, norm): (&Array, &Array)) -> Result<Array> {
        logits
            .sigmoid()?
            .reshape(&[1, 3])?
            .matmul(streams)?
            .rms_norm(norm, 1e-5)?
            .reshape(&[streams.shape()[0], 3072])
    }

    #[test]
    #[ignore = "physical Apple M5, MLX 0.32.2 required"]
    fn write_and_read_match_separate_operations() -> Result<()> {
        let mut seed = 0x7d84_6f31;
        let keep = sample(&[3, 1], &mut seed)?
            .negative()?
            .sigmoid()?
            .scalar_mul(-0.1)?
            .scalar_add(1.)?;
        let write = sample(&[3, 1], &mut seed)?.sigmoid()?.scalar_mul(2.)?;
        let first = (&sample(&[3], &mut seed)?, &sample(&[3072], &mut seed)?);
        let other = (&sample(&[1, 3], &mut seed)?, &sample(&[3072], &mut seed)?);
        for n in [1, 2, 13, 66, 128, 1924, 2048] {
            let y = sample(&[n, 3072], &mut seed)?;
            let routed = sample(&[n, 3072], &mut seed)?;
            let streams = sample(&[n, 3, 3072], &mut seed)?;
            let broadcast = sample(&[n, 1, 3072], &mut seed)?.broadcast_to(&[n, 3, 3072])?;
            for s in [&streams, &broadcast] {
                for extra in [None, Some(&routed)] {
                    let v = match extra {
                        Some(a) => y.add(a)?,
                        None => y.try_clone()?,
                    };
                    let reference = s.mul(&keep)?.add(&write.mul(&v.reshape(&[n, 1, 3072])?)?)?;
                    let expected = reference_read(&reference, first)?;
                    let shortcut = reference_read(&reference, other)?;
                    assert_eq!(reference.shape(), &[n, 3, 3072]);
                    assert_eq!(expected.shape(), &[n, 3072]);
                    assert_eq!(shortcut.shape(), &[n, 3072]);
                    for second in [None, Some(other)] {
                        let got = nano_write_read(s, &y, extra, &keep, &write, first, second)?;
                        same_nano_values("transition streams", &reference, &got.streams)?;
                        same_nano_values("transition input", &expected, &got.input)?;
                        assert_eq!(got.shortcut.is_some(), second.is_some());
                        if let Some(output) = got.shortcut {
                            same_nano_values("transition shortcut", &shortcut, &output)?;
                        }
                    }
                }
            }
        }
        let x = sample(&[2, 3, 3072], &mut seed)?;
        let y = sample(&[2, 3072], &mut seed)?;
        let half = y.astype(array::Dtype::Float16)?;
        let invalid = |s, b, e, k, w, r, r2| nano_write_read(s, b, e, k, w, r, r2).is_err();
        assert!(invalid(&y, &y, None, &keep, &write, first, None));
        assert!(invalid(&x, &half, None, &keep, &write, first, None));
        assert!(invalid(&x, &y, Some(&half), &keep, &write, first, None));
        assert!(invalid(&x, &y, Some(&x), &keep, &write, first, None));
        assert!(invalid(&x, &x, None, &keep, &write, first, None));
        assert!(invalid(&x, &y, None, other.0, &write, first, None));
        assert!(invalid(&x, &y, None, &keep, first.0, first, None));
        assert!(invalid(
            &x,
            &y,
            None,
            &keep,
            &write,
            (first.0, first.0),
            None
        ));
        assert!(invalid(&x, &y, None, &keep, &write, (&x, first.1), None));
        assert!(invalid(
            &x,
            &y,
            None,
            &keep,
            &write,
            first,
            Some((&half, other.1))
        ));
        assert!(invalid(
            &x,
            &y,
            None,
            &keep,
            &write,
            first,
            Some((other.0, &x))
        ));
        Ok(())
    }
}
