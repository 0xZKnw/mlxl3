// SPDX-License-Identifier: GPL-3.0-or-later
// One SIMD group per head and four value columns. Each lane keeps its
// portion of the FP32 state for the whole chunk. The dot products follow
// MLX 0.32.2 GEMVT's four-key tiles and eight-way reduction (gemv.h).
const NANO_GDP_SOURCE: &str = r#"
    #pragma clang fp contract(off)
    constexpr uint cols = 4;
    constexpr uint rows = 32 / cols;
    constexpr uint count = 128 / rows;
    uint lane = thread_index_in_simdgroup;
    uint head = thread_position_in_grid.z;
    uint col = thread_position_in_grid.y * cols + lane % cols;
    uint row = (lane / cols) * 4;
    uint base = head * 128 * 64 + col;
    bool seeded = incoming_shape[0] == 24;
    float s[count];
    for (uint j = 0; j < count; ++j) {
        uint r = row + (j / 4) * rows * 4 + j % 4;
        s[j] = seeded ? incoming[base + r * 64] : 0.0f;
    }
    for (uint t = 0; t < uint(q_shape[0]); ++t) {
        uint h = t * 24 + head;
        if (seeded || t != 0) {
            for (uint j = 0; j < count; ++j) s[j] *= decay[h];
        }
        // Three ordered writes, followed by one read.
        #ifdef NANO_EXACT_GDP
        #pragma clang loop unroll(full)
        #endif
        for (uint pass = 0; pass < 4; ++pass) {
            uint slot = h * 3 + pass;
            float key[count];
            float dot = 0.0f;
            for (uint j = 0; j < count; ++j) {
                uint r = row + (j / 4) * rows * 4 + j % 4;
                key[j] = pass == 3 ? q[h * 128 + r] : k[slot * 128 + r];
                dot = fma(key[j], s[j], dot);
            }
            for (ushort d = 16; d >= cols; d >>= 1) {
                dot += simd_shuffle_down(dot, d);
            }
            if (pass == 3) {
                if (lane < cols) y[h * 64 + col] = dot * 0.0883883461356163f;
            } else {
                float prediction = simd_shuffle(dot, ushort(lane % cols));
                float update = (v[slot * 64 + col] - prediction) * beta[slot];
                // Match MLX 0.32.2's M5 FP32 rank-one matmul input truncation.
                float u = as_type<float>(as_type<uint>(update) & 0xffffe000u);
                for (uint j = 0; j < count; ++j) {
                    float a = as_type<float>(as_type<uint>(key[j]) & 0xffffe000u);
                    s[j] += a * u;
                }
            }
        }
    }
    for (uint j = 0; j < count; ++j) {
        uint r = row + (j / 4) * rows * 4 + j % 4;
        outgoing[base + r * 64] = s[j];
    }
"#;

fn gdp_block(
    state: Option<&Array>,
    q: &Array,
    k: &Array,
    v: &Array,
    beta: &Array,
    decay: &Array,
    exact: bool,
) -> Result<(Array, Array)> {
    let [t, 24, 1, 128] = *q.shape() else {
        anyhow::bail!("invalid Nano GDP query shape");
    };
    let (name, header, grid) =
        nano_gdp_launch(t, exact).context("invalid Nano GDP query length")?;
    ensure!(
        k.shape() == [t, 24, 3, 128]
            && v.shape() == [t, 24, 3, 64]
            && beta.shape() == [t, 24, 3, 1]
            && decay.shape() == [t, 24, 1, 1]
            && [q, k, v, beta, decay].iter().all(|a| a.dtype() == Float32)
            && state.is_none_or(|a| a.shape() == [24, 128, 64] && a.dtype() == Float32),
        "invalid Nano GDP inputs"
    );
    // No prior state means the first position skips decay. The dummy's
    // shape identifies that case without reading any of its elements.
    let dummy;
    let incoming = match state {
        Some(s) => s,
        None => {
            dummy = Array::from_f32(&[0.], &[1, 1, 1])?;
            &dummy
        }
    };
    let outputs = array::metal_kernel(
        name,
        &["incoming", "q", "k", "v", "beta", "decay"],
        &["outgoing", "y"],
        header,
        NANO_GDP_SOURCE,
        &[incoming, q, k, v, beta, decay],
        &[vec![24, 128, 64], vec![t, 24, 64]],
        &[Float32, Float32],
        grid,
        [32, 1, 1],
    )?;
    let [state, y]: [Array; 2] = outputs
        .try_into()
        .map_err(|_| anyhow::anyhow!("invalid Nano GDP outputs"))?;
    Ok((state, y))
}

// MLX can select different matmul implementations depending on device and
// runtime. Compare the full state and readout once before enabling this path.
fn use_nano_gdp(exact: bool) -> bool {
    // The compiled kernels differ. Check each variant before its first use.
    use std::sync::OnceLock;
    static VERIFIED: [OnceLock<bool>; 2] = [const { OnceLock::new() }; 2];
    *VERIFIED[usize::from(exact)].get_or_init(|| {
        env!("MLXL3_MLX_VERSION") == "0.32.2"
            && array::supports_exl3_tensor_ops().unwrap_or(false)
            && verify_nano_gdp(2, true, exact).is_ok()
    })
}

fn verify_nano_gdp(t: i32, seeded: bool, exact: bool) -> Result<()> {
    let mut seed = 0x7d84_6f31u32;
    let mut sample = |shape: &[i32], scale: f32, offset: f32| {
        let n = shape.iter().product::<i32>();
        let values = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 * (scale / 16_777_216.) + offset
            })
            .collect::<Vec<_>>();
        Array::from_f32(&values, shape)
    };
    let q = sample(&[t, 24, 1, 128], 0.3, -0.15)?;
    let k = sample(&[t, 24, 3, 128], 0.3, -0.15)?;
    let v = sample(&[t, 24, 3, 64], 2., -1.)?;
    let beta = sample(&[t, 24, 3, 1], 0.9, 0.05)?;
    let decay = sample(&[t, 24, 1, 1], 0.2, 0.8)?;
    let mut state = seeded
        .then(|| sample(&[24, 128, 64], 1., -0.5))
        .transpose()?;
    #[cfg(test)]
    {
        assert!(gdp_block(Some(&q), &q, &k, &v, &beta, &decay, exact).is_err());
        assert!(gdp_block(None, &q, &k, &v, &decay, &beta, exact).is_err());
    }
    let (actual_state, actual_y) = gdp_block(state.as_ref(), &q, &k, &v, &beta, &decay, exact)?;
    let mut outputs = Vec::new();
    for i in 0..t {
        let row = |a: &Array| a.slice(0, i, i + 1)?.reshape(&a.shape()[1..]);
        let current = match state.take() {
            Some(s) => s.mul(&row(&decay)?)?,
            None => Array::zeros_dtype(&[24, 128, 64], Float32)?,
        };
        let (next, y) = delta(current, &row(&q)?, &row(&k)?, &row(&v)?, &row(&beta)?)?;
        state = Some(next);
        outputs.push(y);
    }
    let expected_y =
        Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?.reshape(&[t, 24, 64])?;
    for (name, expected, actual) in [
        ("state", state.as_ref().unwrap(), &actual_state),
        ("output", &expected_y, &actual_y),
    ] {
        ensure!(actual.shape() == expected.shape() && actual.dtype() == Float32);
        let want = expected.to_f32()?;
        let got = actual.to_f32()?;
        ensure!(!want.is_empty() && want.len() == got.len());
        ensure!(want.iter().chain(&got).all(|x| x.is_finite()));
        let unmatched = |(a, b): &(&f32, &f32)| a.to_bits() != b.to_bits();
        if let Some(i) = want.iter().zip(&got).position(|pair| unmatched(&pair)) {
            let mismatches = want.iter().zip(&got).filter(unmatched).count();
            anyhow::bail!(
                "GDP {name} rows={t}: {mismatches}/{} mismatch, first [{i}] {} != {}",
                got.len(),
                want[i],
                got[i]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a physical Apple M5 GPU with MLX 0.32.2"]
fn gdp_block_matches_ordered_updates() -> Result<()> {
    for exact in [false, true] {
        for (t, seeded) in [(1, true), (2, false), (58, true), (128, false)] {
            verify_nano_gdp(t, seeded, exact)?;
        }
        assert!(use_nano_gdp(exact));
    }
    Ok(())
}

// Keep projections and convolution histories at the decode shape. Only the
// recurrence spans rows. The kernel applies decay to the incoming state.
impl Mixer {
    fn suffix_gdp(&mut self, w: &Weights, p: &str, inputs: &[Array]) -> Result<Vec<Array>> {
        ensure!(valid_nano_suffix(inputs.len()), "invalid GDP suffix length");
        let rows = inputs
            .iter()
            .map(|x| self.gdp_row(w, p, x, true))
            .collect::<Result<Vec<_>>>()?;
        let stack = |field: fn(&GdpRow) -> &Array| {
            let values = rows.iter().map(field).collect::<Vec<_>>();
            let shape = values[0].shape();
            Array::concatenate(&values, 0)?.reshape(&[rows.len() as i32, 24, shape[1], shape[2]])
        };
        let (state, y) = gdp_block(
            self.state.as_ref(),
            &stack(|r| &r.q)?,
            &stack(|r| &r.k)?,
            &stack(|r| &r.v)?,
            &stack(|r| &r.beta)?,
            &stack(|r| &r.decay)?,
            false,
        )?;
        self.state = Some(state);
        inputs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let i = i as i32;
                Self::gdp_output(w, p, x, &y.slice(0, i, i + 1)?)
            })
            .collect()
    }
}

#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn suffix_gdp_matches_individual_rows_and_histories() -> Result<()> {
    fn exact(a: &Array, b: &Array, shape: &[i32]) -> Result<()> {
        assert_eq!(a.shape(), shape);
        assert_eq!(b.shape(), shape);
        let x = a.to_f32()?;
        let y = b.to_f32()?;
        assert_eq!(x.len(), shape.iter().product::<i32>() as usize);
        assert_eq!(y.len(), x.len());
        assert!(x.iter().chain(&y).all(|v| v.is_finite()));
        assert!(x.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
        Ok(())
    }

    assert!(use_nano_gdp(false));
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    let w = &model.weights;
    let p = "layers.0.attention";
    let mut grouped = Mixer::default();
    let mut serial = Mixer::default();
    let mut seed = 0xdecafbad_u32;
    let mut sample = || {
        let data = (0..3072)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
            .collect::<Vec<_>>();
        Array::from_f32(&data, &[1, 3072])
    };
    let invalid = (0..12).map(|_| sample()).collect::<Result<Vec<_>>>()?;
    assert!(grouped.suffix_gdp(w, p, &[]).is_err());
    assert!(grouped.suffix_gdp(w, p, &invalid).is_err());
    assert!(grouped.state.is_none() && grouped.history.iter().all(Option::is_none));
    // First call starts empty. Later calls continue with nonzero state and histories.
    for n in [4, 1, 8, 9, 10, 11] {
        let inputs = (0..n).map(|_| sample()).collect::<Result<Vec<_>>>()?;
        let actual = grouped.suffix_gdp(w, p, &inputs)?;
        assert_eq!(actual.len(), n);
        for (x, y) in inputs.iter().zip(&actual) {
            exact(y, &serial.gdp(w, p, x, false)?, &[1, 3072])?;
        }
        exact(
            grouped.state.as_ref().unwrap(),
            serial.state.as_ref().unwrap(),
            &[24, 128, 64],
        )?;
        for (i, channels) in [3072, 9216, 4608].into_iter().enumerate() {
            exact(
                grouped.history[i].as_ref().unwrap(),
                serial.history[i].as_ref().unwrap(),
                &[3, channels],
            )?;
        }
    }
    Ok(())
}
