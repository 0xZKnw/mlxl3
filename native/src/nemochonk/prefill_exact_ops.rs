// SPDX-License-Identifier: GPL-3.0-or-later
fn nano_dense(x: &Array, weight: &Array) -> Result<Array> {
    let (&[t, 3072], &[n, 3072]) = (x.shape(), weight.shape()) else {
        anyhow::bail!("invalid Nano GEMV shape");
    };
    ensure!(
        x.dtype() == Float32 && weight.dtype() == Float32,
        "invalid Nano GEMV type"
    );
    let rows = nano_dense_prefix(t, n).context("invalid Nano GEMV dimensions")?;
    // Vectors on the right keep N=1 and prevent MLX from using a GEMM.
    let columns = |a: &Array| {
        let count = a.shape()[0];
        weight
            .matmul(&a.reshape(&[count, 3072, 1])?)?
            .reshape(&[count, n])
    };
    if rows == 0 {
        return columns(x);
    }

    // MLX 0.32.2 matmul.cpp chooses BM=4 and BN=1 for 3072 -> 512.
    // Reuse the four-row FMA chain, loading the original FP32 weights.
    // The y dispatch dimension selects each independent group of rows.
    const SOURCE: &str = concat!(
        "uint first = threadgroup_position_in_grid.y * ROWS;\n",
        "auto x = inputs + first * K;\n",
        "auto out = scores + first * N;\n",
        include_str!("../../shaders/flash_hc_gemv_rows.metal"),
    );
    let scores = array::metal_kernel(
        "mlxl3_rs_nano_gemv_512",
        &["inputs", "weight"],
        &["scores"],
        "#define ROWS 4\n#define K 3072\n#define N 512\n#define BM 4\n#define BN 1\n",
        SOURCE,
        &[x, weight],
        &[vec![rows, 512]],
        &[Float32],
        [32 * 128, rows / 4, 1],
        [128, 1, 1],
    )?
    .pop()
    .context("missing Nano GEMV output")?;
    if rows == t {
        Ok(scores)
    } else {
        let rest = columns(&x.slice(0, rows, t)?)?;
        Array::concatenate(&[&scores, &rest], 0)
    }
}

fn nano_write(streams: &Array, y: &Array, keep: &Array, write: &Array) -> Result<Array> {
    let &[rows, 3, 3072] = streams.shape() else {
        anyhow::bail!("invalid Nano residual stream shape");
    };
    let grid = nano_write_grid(rows).context("invalid Nano residual length")?;
    ensure!(
        y.shape() == [rows, 1, 3072]
            && keep.shape() == [3, 1]
            && write.shape() == [3, 1]
            && [streams, y, keep, write]
                .iter()
                .all(|v| v.dtype() == Float32),
        "invalid Nano residual input"
    );
    // MLX rounds both products before the sum. One lane updates the
    // three streams at the same four neighboring channels.
    array::metal_kernel(
        "mlxl3_rs_nano_write",
        &["streams", "y", "keep", "write"],
        &["out"],
        "",
        r#"
        #pragma clang fp contract(off)
        uint t = thread_position_in_grid.y;
        uint c = thread_position_in_grid.x * 4;
        for (uint j = 0; j < 4; ++j) {
            float v = y[t * 3072 + c + j];
            for (uint s = 0; s < 3; ++s) {
                uint i = (t * 3 + s) * 3072 + c + j;
                out[i] = streams[i] * keep[s] + write[s] * v;
            }
        }
        "#,
        &[streams, y, keep, write],
        &[streams.shape().to_vec()],
        &[Float32],
        grid,
        [128, 1, 1],
    )?
    .pop()
    .context("missing Nano residual output")
}

#[cfg(test)]
mod exact_gemv_tests {
    use super::*;

    fn fixture(rows: i32, seed: &mut u32) -> Result<Array> {
        let data = (0..rows * 3072)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (*seed >> 8) as f32 / 4_194_304. - 2.
            })
            .collect::<Vec<_>>();
        Array::from_f32(&data, &[rows, 3072])
    }

    fn columns(x: &Array, w: &Array) -> Result<Array> {
        let t = x.shape()[0];
        let n = w.shape()[0];
        w.matmul(&x.reshape(&[t, 3072, 1])?)?.reshape(&[t, n])
    }

    #[test]
    #[ignore = "physical Apple M5, MLX 0.32.2 required"]
    fn grouped_gemv_matches_single_rows() -> Result<()> {
        let mut seed = 0x9b7ac981;
        let x = fixture(2048, &mut seed)?;
        for n in [24, 72, 512] {
            let w = fixture(n, &mut seed)?;
            for t in [1, 2, 3, 4, 6, 8, 13, 128, 1923, 1924, 2048] {
                let x = x.slice(0, 0, t)?;
                let reference = columns(&x, &w)?;
                let got = nano_dense(&x, &w)?;
                assert_eq!(got.shape(), &[t, n]);
                same_nano_values(&format!("gemv t={t} n={n}"), &reference, &got)?;
                let indices = if t <= 13 {
                    (0..t).collect::<Vec<_>>()
                } else {
                    vec![0, t / 2, t - 1]
                };
                for i in indices {
                    let one = x.slice(0, i, i + 1)?.matmul(&w.transpose(&[1, 0])?)?;
                    same_nano_values("gemv scalar", &one, &got.slice(0, i, i + 1)?)?;
                }
                if t == 128 {
                    let legacy = x.matmul(&w.transpose(&[1, 0])?)?;
                    assert_ne!(legacy.to_bytes()?, got.to_bytes()?);
                }
            }
            assert!(nano_dense(&x, &w.transpose(&[1, 0])?).is_err());
            assert!(nano_dense(&x, &w.slice(0, 0, n - 1)?).is_err());
            assert!(nano_dense(&x.slice(1, 0, 3071)?, &w).is_err());
            assert!(nano_dense(&x, &w.astype(array::Dtype::Float16)?).is_err());
        }
        Ok(())
    }
}

#[cfg(test)]
mod exact_writer_tests {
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

    fn legacy(streams: &Array, y: &Array, keep: &Array, write: &Array) -> Result<Array> {
        streams.mul(keep)?.add(&write.mul(y)?)
    }

    #[test]
    #[ignore = "physical Apple M5, MLX 0.32.2 required"]
    fn writer_matches_scalar_operations() -> Result<()> {
        let mut seed = 0x7d84_6f31;
        let keep = sample(&[3, 1], &mut seed)?
            .negative()?
            .sigmoid()?
            .scalar_mul(-0.1)?
            .scalar_add(1.)?;
        let write = sample(&[3, 1], &mut seed)?.sigmoid()?.scalar_mul(2.)?;
        for t in [1, 2, 13, 66, 128, 1924, 2048] {
            let y = sample(&[t, 1, 3072], &mut seed)?;
            for streams in [
                sample(&[t, 1, 3072], &mut seed)?.broadcast_to(&[t, 3, 3072])?,
                sample(&[t, 3, 3072], &mut seed)?,
            ] {
                let reference = legacy(&streams, &y, &keep, &write)?;
                let got = nano_write(&streams, &y, &keep, &write)?;
                assert_eq!(got.shape(), &[t, 3, 3072]);
                same_nano_values(&format!("writer t={t}"), &reference, &got)?;
            }
        }
        let y = sample(&[2, 1, 3072], &mut seed)?;
        let streams = sample(&[2, 3, 3072], &mut seed)?;
        assert!(nano_write(&y, &y, &keep, &write).is_err());
        assert!(nano_write(&streams, &y.slice(0, 0, 1)?, &keep, &write).is_err());
        assert!(nano_write(&streams, &y, &keep.slice(0, 0, 2)?, &write).is_err());
        assert!(nano_write(&streams, &y, &keep, &write.astype(array::Dtype::Float16)?).is_err());
        Ok(())
    }
}
