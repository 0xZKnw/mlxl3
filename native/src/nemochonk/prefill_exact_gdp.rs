// SPDX-License-Identifier: GPL-3.0-or-later
// MLX 0.32.2 col_reduce_small sums the four separately rounded products
// from oldest to newest. Q/K unit reduction uses four adjacent channels
// per lane and a single simd_sum. V is not normalized.
const NANO_CONV: &str = r#"
    #pragma clang fp contract(off)
    uint t = thread_position_in_grid.y;
    uint c = 4 * thread_position_in_grid.x;
    uint channels = input_shape[1];
    float sum[4] = {0, 0, 0, 0};
    for (uint j = 0; j < 4; ++j) {
        uint r = t + j;
        for (uint i = 0; i < 4; ++i) {
            float a = r < 3 ? prior[r * channels + c + i]
                            : input[(r - 3) * channels + c + i];
            sum[i] += a * weights[(c + i) * 4 + j];
        }
    }
    for (uint i = 0; i < 4; ++i) {
        float z = sum[i];
        float f = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
        sum[i] = z * (z < 0.0f ? f : 1.0f - f);
    }
    if (channels != 4608) {
        float sq = 0.0f;
        for (uint i = 0; i < 4; ++i) sq += sum[i] * sum[i];
        float scale = metal::precise::rsqrt(simd_sum(sq) + 1e-6f);
        for (uint i = 0; i < 4; ++i) sum[i] *= scale;
    }
    for (uint i = 0; i < 4; ++i) filtered[t * channels + c + i] = sum[i];
    if (t == 0) {
        for (uint j = 0; j < 3; ++j) {
            uint r = input_shape[0] + j;
            for (uint i = 0; i < 4; ++i) {
                history[j * channels + c + i] = r < 3
                    ? prior[r * channels + c + i]
                    : input[(r - 3) * channels + c + i];
            }
        }
    }
"#;

fn exact_gdp_filter(history: &mut Option<Array>, input: &Array, weights: &Array) -> Result<Array> {
    let [t, c] = *input.shape() else {
        anyhow::bail!("invalid Nano convolution shape");
    };
    let grid = nano_conv_grid(t, c).context("invalid Nano convolution dimensions")?;
    ensure!(
        input.dtype() == Float32
            && weights.dtype() == Float32
            && weights.shape() == [c, 4]
            && history
                .as_ref()
                .is_none_or(|h| h.dtype() == Float32 && h.shape() == [3, c]),
        "invalid Nano convolution inputs"
    );
    let zero;
    let prior = match history {
        Some(prev) => &*prev,
        None => {
            zero = Array::zeros_dtype(&[3, c], Float32)?;
            &zero
        }
    };
    let outputs = array::metal_kernel(
        "mlxl3_rs_nano_conv_unit",
        &["input", "weights", "prior"],
        &["filtered", "history"],
        "",
        NANO_CONV,
        &[input, weights, prior],
        &[vec![t, c], vec![3, c]],
        &[Float32, Float32],
        grid,
        [128, 1, 1],
    )?;
    let [y, next]: [Array; 2] = outputs
        .try_into()
        .map_err(|_| anyhow::anyhow!("invalid Nano convolution outputs"))?;
    *history = Some(next);
    Ok(y)
}

#[cfg(test)]
mod exact_gdp_filter_tests {
    use super::*;

    fn sample(t: i32, c: i32, seed: &mut u32) -> Result<Array> {
        let data = (0..t * c)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (*seed >> 8) as f32 / 4_194_304. - 2.
            })
            .collect::<Vec<_>>();
        Array::from_f32(&data, &[t, c])
    }

    fn scalar(history: &mut Option<Array>, x: &Array, w: &Array) -> Result<Array> {
        let t = x.shape()[0];
        let c = x.shape()[1];
        let mut ys = Vec::new();
        for i in 0..t {
            let y = conv(history, &x.slice(0, i, i + 1)?, w, true)?;
            ys.push(match c {
                3072 => unit(&y.reshape(&[24, 1, 128])?)?,
                9216 => unit(&y.reshape(&[24, 3, 128])?)?,
                _ => y,
            });
        }
        Array::concatenate(&ys.iter().collect::<Vec<_>>(), 0)?.reshape(&[t, c])
    }

    fn gather(history: &mut Option<Array>, x: &Array, w: &Array) -> Result<Array> {
        let t = x.shape()[0];
        let c = x.shape()[1];
        let indices: Vec<i32> = (0..t).flat_map(|i| i..i + 4).collect();
        let indices = Array::from_i32(&indices, &[4 * t])?;
        let prev = match history.take() {
            Some(x) => x,
            None => Array::zeros_dtype(&[3, c], Float32)?,
        };
        let rows = Array::concatenate(&[&prev, x], 0)?;
        *history = Some(rows.take(&Array::from_i32(&[t, t + 1, t + 2], &[3])?, 0)?);
        let y = rows
            .take(&indices, 0)?
            .reshape(&[t, 4, c])?
            .mul(&w.transpose(&[1, 0])?)?
            .sum(1, false)?
            .silu()?;
        match c {
            3072 => unit(&y.reshape(&[t, 24, 1, 128])?)?.reshape(&[t, c]),
            9216 => unit(&y.reshape(&[t, 24, 3, 128])?)?.reshape(&[t, c]),
            _ => Ok(y),
        }
    }

    #[test]
    #[ignore = "physical Apple M5, MLX 0.32.2 required"]
    fn filter_matches_scalar_and_long_gather() -> Result<()> {
        let mut seed = 0x7d84_6f31;
        for c in [3072, 9216, 4608] {
            let w = sample(c, 4, &mut seed)?;
            for (t, seeded) in [
                (1, false),
                (1, true),
                (2, true),
                (3, true),
                (4, false),
                (7, true),
                (129, false),
                (1924, false),
                (2048, true),
            ] {
                let x = sample(t, c, &mut seed)?;
                let mut reference = seeded.then(|| sample(3, c, &mut seed)).transpose()?;
                let mut history = reference.clone();
                let expected = if t <= 129 {
                    scalar(&mut reference, &x, &w)?
                } else {
                    gather(&mut reference, &x, &w)?
                };
                let actual = exact_gdp_filter(&mut history, &x, &w)?;
                let label = format!("filter t={t} c={c} seeded={seeded}");
                assert_eq!(actual.shape(), &[t, c]);
                same_nano_values(&label, &expected, &actual)?;
                assert_eq!(history.as_ref().unwrap().shape(), &[3, c]);
                same_nano_values(
                    "history",
                    reference.as_ref().unwrap(),
                    history.as_ref().unwrap(),
                )?;
            }
            let x = sample(2, c, &mut seed)?;
            let mut bad = Some(sample(2, c, &mut seed)?);
            assert!(exact_gdp_filter(&mut bad, &x, &w).is_err());
            assert!(exact_gdp_filter(&mut None, &x, &w.transpose(&[1, 0])?).is_err());
            assert!(exact_gdp_filter(&mut None, &x, &w.astype(array::Dtype::Float16)?).is_err());
            assert!(exact_gdp_filter(&mut None, &x.slice(1, 0, c - 1)?, &w).is_err());
            assert!(exact_gdp_filter(&mut None, &x.reshape(&[2, c, 1])?, &w).is_err());
        }
        Ok(())
    }
}
