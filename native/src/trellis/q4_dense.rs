//! Dense Qwen4 projections. Preserve the increasing-K FMA chain per SIMD lane
//! and the final reduction, even on the M5 8-token by 4-channel path.
#[cfg(feature = "mlx")]
use crate::{
    array::{Array, Dtype, metal_kernel},
    checkpoint::Checkpoint,
};
#[cfg(feature = "mlx")]
use anyhow::{Context, Result, ensure};

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn row_batch(rows: i32, enabled: bool) -> Option<(i32, i32)> {
    if rows < 1 {
        return None;
    }
    let batch = if enabled && rows >= 4 {
        4
    } else if enabled && rows >= 2 {
        2
    } else {
        1
    };
    Some((batch, 1 + (rows - 1) / batch))
}

// Decode uses two whole 32-lane SIMD groups per threadgroup. Each
// group writes four columns. K2 experts also require whole 128x128 blocks.
#[cfg(any(feature = "mlx", test, kani))]
fn decode_shape(rows: i32, input: i32, output: i32) -> bool {
    rows == 1 && input > 0 && input % 128 == 0 && output > 0 && output % 128 == 0
}

#[cfg(feature = "mlx")]
pub(crate) fn q4_decode(rows: i32, input: i32, output: i32) -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    decode_shape(rows, input, output)
        && *FAST.get_or_init(|| std::env::var("TRELLIS_Q4_DECODE").as_deref() != Ok("0"))
}

#[cfg(feature = "mlx")]
pub(super) const DECODE: &str = include_str!("../../shaders/q4_decode_dense.metal");

#[cfg(kani)]
#[kani::proof]
fn q4_decode_covers_aligned_channels() {
    let (m, k, n): (i32, i32, i32) = kani::any();
    if decode_shape(m, k, n) {
        assert!(m == 1 && k >= 128 && n >= 128);
        assert!(k / 128 * 128 == k && n / 128 * 128 == n);
        assert!(n / 4 % 2 == 0 && n / 4 * 4 == n);
        let (i, o): (i32, i32) = kani::any();
        if (0..n).contains(&o) && (0..k).contains(&i) {
            assert!(o / 4 < n / 4 && o / 4 * 4 + o % 4 == o);
            let block = i / 128;
            let lane = i % 32;
            let step = i % 128 / 32;
            assert!(block * 128 + step * 32 + lane == i);
            assert!(step * 8 + lane / 4 < 32);
            kani::cover!(i == k - 1 && o == n - 1 && n == 248320 && k == 2048);
        }
        kani::cover!(k == 2048 && n == 512);
    } else {
        assert!(m != 1 || k < 128 || n < 128 || k % 128 != 0 || n % 128 != 0);
        kani::cover!(m == 2 && k == 2048 && n == 8192);
        kani::cover!(m == 1 && n == 127 && k == 128);
    }
}

#[test]
fn decode_only_accepts_single_rows_and_whole_blocks() {
    for n in [128, 256, 512, 2048, 8192, 248320, i32::MAX - 127] {
        assert!(decode_shape(1, 2048, n));
        for m in [-1, 0, 2, 7, 32, 512, i32::MAX] {
            assert!(!decode_shape(m, 2048, n));
        }
    }
    for bad in [i32::MIN, -128, 0, 1, 32, 127, 129, 255, i32::MAX] {
        assert!(!decode_shape(1, bad, 128));
        assert!(!decode_shape(1, 128, bad));
    }
}

#[cfg(all(test, feature = "mlx"))]
thread_local! {
    static HEAD_REFERENCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static HEAD_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Only used after verifying single-row decode and the M5 backend.
#[cfg(feature = "mlx")]
pub(super) fn fused_head(input: i32, output: i32, dtype: Dtype) -> bool {
    let active =
        input == 2048 && output == 248_320 && dtype == Dtype::Float16 && super::head_enabled();
    #[cfg(test)]
    if active {
        if HEAD_REFERENCE.get() {
            return false;
        }
        HEAD_CALLS.set(HEAD_CALLS.get() + 1);
    }
    active
}

/// M5 prefill tile. Four full output columns are required; only the token axis is padded.
#[cfg(any(feature = "mlx", test, kani))]
pub(super) fn g32_tile_grid(rows: i32, columns: i32) -> Option<[i32; 3]> {
    (rows >= 16 && columns >= 4 && columns % 4 == 0).then(|| [32, columns / 4, 1 + (rows - 1) / 8])
}

/// Full tiles only. Bound the scratch for one projection to 16 MiB of
/// unpacked weights and at most 8M activation elements (the 512-row prompt
/// normally needs 1M). No extra permanent weights or model state.
#[cfg(any(feature = "mlx", test, kani))]
pub(super) fn vector_tile(rows: i32, input: i32, output: i32) -> bool {
    (32..=2048).contains(&rows)
        && rows % 8 == 0
        && input > 0
        && input % 128 == 0
        && output >= 512
        && output % 16 == 0
        && input.checked_mul(output).is_some_and(|n| n <= 1 << 24)
        && input.checked_mul(rows).is_some_and(|n| n <= 1 << 23)
}

#[cfg(feature = "mlx")]
pub(super) const VECTORS: &str = include_str!("../../shaders/q4_prefill_vectors.metal");

/// MLX's row-contiguous custom-kernel inputs materialize this permutation
/// once, instead of gathering eight strided reads for every output group.
#[cfg(feature = "mlx")]
pub(super) fn interleave(v: &Array) -> Result<Array> {
    let &[rows, input] = v.shape() else {
        anyhow::bail!("expected a Qwen4 activation matrix")
    };
    ensure!(
        rows > 0 && rows % 8 == 0 && input > 0,
        "incomplete token tile"
    );
    v.reshape(&[rows / 8, 8, input])?.transpose(&[0, 2, 1])
}

#[cfg(kani)]
#[kani::proof]
fn q4_vectors_fit_projection_budget() {
    let (rows, k, n): (i32, i32, i32) = kani::any();
    if vector_tile(rows, k, n) {
        assert!(rows >= 32 && rows <= 2048 && rows / 8 * 8 == rows);
        assert!(k > 0 && k % 128 == 0 && n >= 512 && n % 16 == 0);
        assert!(k * n > 0 && k * n <= 1 << 24 && k * rows <= 1 << 23);
        assert!((k * n / 4) % 256 == 0);
        assert!(g32_tile_grid(rows, n) == Some([32, n / 4, rows / 8]));
        kani::cover!(k * n == 1 << 24 && rows == 512);
        kani::cover!(n == 512 && rows == 32);
    } else {
        kani::cover!(rows == 33 && k == 2048 && n == 8192);
        kani::cover!(rows == 512 && k == 4096 && n == 8192);
    }
}

#[test]
fn vector_prefill_requires_whole_bounded_panels() {
    for (m, k, n, ok) in [
        (32, 2048, 8192, true),
        (512, 256, 8192, true),
        (512, 8192, 256, false),
        (16, 2048, 8192, false),
        (33, 2048, 8192, false),
        (512, 2048, 8208, false),
        (512, 0, 8192, false),
        (512, 4096, 513, false),
        (512, 129, 512, false),
        (2048, 8192, 512, false),
        (2048, 4096, 512, true),
        (512, 1 << 25, 2048, false),
        (512, 2048, i32::MAX, false),
    ] {
        assert_eq!(vector_tile(m, k, n), ok);
    }
}

#[cfg(kani)]
#[kani::proof]
fn q4_g32_prefill_tiles_cover_matrix_bounds() {
    let (rows, cols): (i32, i32) = kani::any();
    let result = g32_tile_grid(rows, cols);
    assert_eq!(result.is_some(), rows >= 16 && cols >= 4 && cols % 4 == 0);
    if let Some([lanes, y, z]) = result {
        assert_eq!(lanes, 32);
        assert_eq!(y * 4, cols);
        assert!(i64::from(z - 1) * 8 < i64::from(rows) && i64::from(z) * 8 >= i64::from(rows));
        let (r, c): (i32, i32) = kani::any();
        if (0..rows).contains(&r) && (0..cols).contains(&c) {
            assert!(r / 8 < z && c / 4 < y);
            assert_eq!(r / 8 * 8 + r % 8, r);
            assert_eq!(c / 4 * 4 + c % 4, c);
        }
        kani::cover!(rows % 8 == 1);
        kani::cover!(rows == i32::MAX);
    }
    kani::cover!(cols > 4 && cols % 4 != 0 && rows >= 16);
    kani::cover!(rows < 16 && cols == 4);
}

#[cfg(kani)]
#[kani::proof]
fn q4_dense_prefill_rows_cover_each_token_once() {
    let n: i32 = kani::any();
    let enabled: bool = kani::any();
    let row: i32 = kani::any();
    let Some((batch, groups)) = row_batch(n, enabled) else {
        assert!(n <= 0);
        kani::cover!(n == 0);
        return;
    };
    assert!(matches!(batch, 1 | 2 | 4) && groups > 0 && n > 0);
    assert!((groups - 1) * batch < n && i64::from(groups) * i64::from(batch) >= i64::from(n));
    if row >= 0 && row < n {
        assert!(row / batch < groups);
        assert!(row / batch * batch + row % batch == row);
        kani::cover!(batch == 4 && n % batch == 1 && row == n - 1);
        kani::cover!(batch == 2 && n == 3);
        kani::cover!(batch == 1 && !enabled);
    }
}

#[cfg(feature = "mlx")]
pub(crate) struct Q8 {
    weights: Array,
    scales: Array,
    input: i32,
    output: i32,
}

#[cfg(feature = "mlx")]
impl Q8 {
    pub(crate) fn load(cp: &Checkpoint, stem: &str, input: i32, output: i32) -> Result<Self> {
        let w = cp
            .tensors
            .get(&format!("{stem}.q8"))
            .context("missing EXLR8 q8")?;
        let s = cp
            .tensors
            .get(&format!("{stem}.s8"))
            .context("missing EXLR8 s8")?;
        ensure!(
            input > 0
                && input % 32 == 0
                && output > 0
                && w.dtype == "I8"
                && s.dtype == "F16"
                && w.shape == [output as usize, input as usize]
                && s.shape == [output as usize, input as usize / 32],
            "invalid Q8 groups for {stem}"
        );
        if stem == "lm_head"
            && crate::trellis::head_enabled()
            && let Some((weights, scales)) = super::exlr8::load_q8_head(cp, w, s, input, output)?
        {
            return Ok(Self {
                weights,
                scales,
                input,
                output,
            });
        }
        let bytes = w.read_bytes()?;
        let scales = s.read_bytes()?;
        super::exlr8::verify_q8(cp, stem, &bytes, &scales)?;
        ensure!(
            super::exlr8::valid_q8_values(&bytes, &scales),
            "invalid EXLR8 Q8 values for {stem}"
        );
        Ok(Self {
            weights: Array::from_bytes(&bytes, &[output, input], Dtype::Int8)?,
            scales: Array::from_bytes(&scales, &[output, input / 32], Dtype::Float16)?,
            input,
            output,
        })
    }

    pub(crate) fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend([&self.weights, &self.scales]);
    }

    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        self.apply(x, super::q4_fast_path())
    }

    fn apply(&self, x: &Array, enabled: bool) -> Result<Array> {
        let mut shape = x.shape().to_vec();
        ensure!(
            shape.last() == Some(&self.input)
                && matches!(x.dtype(), Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32),
            "invalid Q8 activation"
        );
        *shape.last_mut().unwrap() = self.output;
        let v = x.reshape(&[-1, self.input])?;
        let rows = v.shape()[0];
        if enabled && q4_decode(rows, self.input, self.output) && crate::array::is_m5_gpu()? {
            let header = format!(
                "#define IN {}u\n#define G32 1\n#define CHANNELS 4u\n",
                self.input
            );
            // The vocabulary has no post-projection scale or rotation in Q8.
            // A half output rounds the sum once, as the separate cast did.
            let head = fused_head(self.input, self.output, x.dtype());
            return metal_kernel(
                if head {
                    "trellis_q4_g32_head"
                } else {
                    "trellis_q4_g32_decode"
                },
                &["x", "q", "s"],
                &["y"],
                &header,
                DECODE,
                &[&v, &self.weights, &self.scales],
                &[vec![1, self.output]],
                &[if head { Dtype::Float16 } else { Dtype::Float32 }],
                [32, self.output / 4, 1],
                [32, 2, 1],
            )?
            .remove(0)
            .reshape(&shape)?
            .astype(x.dtype());
        }
        if enabled
            && super::p0_enabled()
            && let Some(grid) = g32_tile_grid(rows, self.output)
            && crate::array::is_m5_gpu()?
        {
            let mut header = format!("#define IN {}u\n#define OUT {}u\n", self.input, self.output);
            let (name, body, input) = if super::p1_enabled()
                && vector_tile(rows, self.input, self.output)
                && matches!(v.dtype(), Dtype::Float16 | Dtype::Float32)
            {
                let act = if v.dtype() == Dtype::Float16 {
                    "half4"
                } else {
                    "float4"
                };
                header.push_str(&format!("#define Q4_G32 1\n#define ACT4 {act}\n"));
                ("trellis_q4_g32_vectors", VECTORS, interleave(&v)?)
            } else {
                (
                    "trellis_q4_g32_tile_8x4",
                    include_str!("../../shaders/q4_dense_g32_tile.metal"),
                    v,
                )
            };
            return metal_kernel(
                name,
                &["x", "q", "s"],
                &["y"],
                &header,
                body,
                &[&input, &self.weights, &self.scales],
                &[vec![rows, self.output]],
                &[Dtype::Float32],
                grid,
                [32, 1, 1],
            )?
            .remove(0)
            .reshape(&shape)?
            .astype(x.dtype());
        }
        let (batch, groups) = row_batch(rows, enabled).context("empty Q8 activation")?;
        let header = format!(
            "#define IN {}u\n#define OUT {}u\n#define BATCH {batch}u\n",
            self.input, self.output
        );
        metal_kernel(
            "trellis_q4_g32",
            &["x", "q", "s"],
            &["y"],
            &header,
            r#"
            uint lane=thread_position_in_threadgroup.x;
            uint o=threadgroup_position_in_grid.y;
            uint first=threadgroup_position_in_grid.z*BATCH;
            float acc[BATCH]={};
            for(uint k=lane;k<IN;k+=32){
                size_t index=size_t(o)*IN+k;
                float w=float(q[index])*float(s[index/32]);
                #pragma unroll
                for(uint b=0;b<BATCH;b++){
                    if(first+b<x_shape[0]) acc[b]=fma(float(x[size_t(first+b)*IN+k]),w,acc[b]);
                }
            }
            #pragma unroll
            for(uint b=0;b<BATCH;b++){
                float sum=simd_sum(acc[b]);
                if(lane==0 && first+b<x_shape[0]) y[size_t(first+b)*OUT+o]=sum;
            }
        "#,
            &[&v, &self.weights, &self.scales],
            &[vec![rows, self.output]],
            &[Dtype::Float32],
            [32, self.output, groups],
            [32, 1, 1],
        )?
        .remove(0)
        .reshape(&shape)?
        .astype(x.dtype())
    }
}

#[test]
fn q4_dense_prefill_grid_includes_each_tail_once() {
    assert_eq!(row_batch(0, true), None);
    assert_eq!(row_batch(-1, false), None);
    for n in 1..=513 {
        for fast in [false, true] {
            let (batch, groups) = row_batch(n, fast).unwrap();
            let rows =
                (0..groups).flat_map(|group| (0..batch).map(move |lane| group * batch + lane));
            assert!(rows.filter(|&row| row < n).eq(0..n));
        }
    }
}

#[test]
fn g32_grid_admits_whole_channel_tiles_and_masks_token_tail() {
    for (rows, columns, grid) in [
        (15, 2048, None),
        (16, 3, None),
        (17, 7, None),
        (17, 8, Some([32, 2, 3])),
        (512, 8192, Some([32, 2048, 64])),
        (i32::MAX, 4, Some([32, 1, 268435456])),
    ] {
        assert_eq!(g32_tile_grid(rows, columns), grid);
    }
}

#[cfg(all(test, feature = "mlx"))]
mod tests {
    use super::*;
    use crate::trellis::fitq::gpu::Matrix;

    #[test]
    #[ignore = "real EXLR8 K2 or FITQ 3.20 vocabulary, M5 and TRELLIS_Q4_MODEL"]
    fn q4_full_head_preserves_every_logit() -> Result<()> {
        let path = std::env::var("TRELLIS_Q4_MODEL")?;
        let cp = crate::checkpoint::inspect(std::path::Path::new(&path))?;
        let head = crate::lfm2::Projection::load(&cp, "lm_head", 2048, 248_320, false)?;
        let run = |x: &Array, fused: bool| -> Result<Array> {
            HEAD_REFERENCE.set(!fused);
            HEAD_CALLS.set(0);
            let result = head.forward(x);
            HEAD_REFERENCE.set(false);
            let y = result?;
            ensure!(
                HEAD_CALLS.get() == usize::from(fused),
                "unexpected head dispatch"
            );
            ensure!(
                y.shape() == [1, 248_320] && y.dtype() == Dtype::Float16,
                "wrong logits layout"
            );
            y.eval()?;
            Ok(y)
        };
        let mut inputs = Vec::new();
        for seed in [11, 23, 47, 83] {
            let vals: Vec<_> = (0..2048)
                .map(|i| (((i * 371 + seed) % 787) as f32 - 393.) / 512.)
                .collect();
            let x = Array::from_f32(&vals, &[1, 2048])?.astype(Dtype::Float16)?;
            let baseline = run(&x, false)?.to_f16_bits()?;
            let actual = run(&x, true)?.to_f16_bits()?;
            ensure!(baseline.len() == 248_320 && baseline.iter().any(|b| b & 0x7fff != 0));
            ensure!(
                baseline
                    .iter()
                    .all(|&b| half::f16::from_bits(b).is_finite())
            );
            ensure!(
                actual == baseline,
                "vocabulary logits changed at seed {seed}"
            );
            inputs.push(x);
        }
        // Timings are diagnostic and never a pass condition.
        for round in 0..8 {
            for fused in [round % 2 == 1, round % 2 == 0] {
                let t = std::time::Instant::now();
                for x in &inputs {
                    run(x, fused)?;
                }
                eprintln!(
                    "HEAD us={:.3} fused={fused} round={round}",
                    t.elapsed().as_secs_f64() * 1e6 / inputs.len() as f64
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal, Qwen4 K2 or FITQ 3.20 in TRELLIS_Q4_MODEL"]
    fn q4_projection_rows_equal_scalar() -> Result<()> {
        let path = std::env::var("TRELLIS_Q4_MODEL")?;
        let cp = crate::checkpoint::inspect(std::path::Path::new(&path))?;
        let key = "model.language_model.layers.0.linear_attn.in_proj_qkv";
        let x = Array::from_f32(
            &(0..64 * 2048)
                .map(|i| (((i * 371 + 111) % 787) as f32 - 393.) / 1024.)
                .collect::<Vec<_>>(),
            &[64, 2048],
        )?;
        let equal = |a: Array, b: Array, rows: i32| -> Result<()> {
            let v = a.to_f32()?;
            ensure!(
                a.shape() == [rows, 8192]
                    && b.shape() == a.shape()
                    && v.len() == rows as usize * 8192
                    && v.iter().all(|z| z.is_finite())
                    && v.iter().any(|z| z.abs() > 0.01),
                "invalid GDN output"
            );
            ensure!(
                a.to_bytes()? == b.to_bytes()?,
                "GDN failed exact parity for {rows} rows"
            );
            Ok(())
        };
        let sizes = [1, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 40, 63, 64];
        if let Some(s) = cp.fitq(key) {
            let a = Matrix::load(&cp, key, s)?;
            let zkey = "model.language_model.layers.0.linear_attn.in_proj_z";
            let z = Matrix::load(&cp, zkey, cp.fitq(zkey).context("missing z")?)?;
            ensure!(a.shares_input(&z));
            for n in sizes {
                let t = x.slice(0, 0, n)?;
                let v = a.prepare(&t)?;
                equal(a.project(&t, &v, false)?, a.forward(&t)?, n)?;
                ensure!(
                    z.project(&t, &v, true)?.to_bytes()?
                        == z.project(&t, &z.prepare(&t)?, false)?.to_bytes()?
                );
            }
            for (name, width, outputs, dtype) in [
                (
                    "attn_hyper_connection.input_mix_weight_down",
                    8192,
                    256,
                    Dtype::Float32,
                ),
                (
                    "attn_hyper_connection.input_mix_weight_up",
                    256,
                    8192,
                    Dtype::Float32,
                ),
                ("linear_attn.out_proj", 4096, 2048, Dtype::Float16),
            ] {
                for m in [1, 17, 32] {
                    let key = format!("model.language_model.layers.0.{name}");
                    let a = Matrix::load(
                        &cp,
                        &key,
                        cp.fitq(&key).context("missing FITQ dense matrix")?,
                    )?;
                    let t = Array::from_f32(
                        &(0..m * width)
                            .map(|i| (i % 113) as f32 / 64. - 0.75)
                            .collect::<Vec<_>>(),
                        &[m, width],
                    )?
                    .astype(dtype)?;
                    let expected = a.project(&t, &a.prepare(&t)?, false)?;
                    let got = a.forward(&t)?;
                    let v = got.astype(Dtype::Float32)?.to_f32()?;
                    ensure!(
                        got.shape() == [m, outputs]
                            && v.len() == m as usize * outputs as usize
                            && v.iter().all(|z| z.is_finite())
                            && v.iter().any(|z| z.abs() > 0.001),
                        "invalid {name} output"
                    );
                    ensure!(
                        got.to_bytes()? == expected.to_bytes()?,
                        "FITQ {name} tile diverged"
                    );
                }
            }
        } else {
            let q = Q8::load(&cp, key, 2048, 8192)?;
            for n in sizes {
                let t = x.slice(0, 0, n)?;
                equal(q.apply(&t, false)?, q.forward(&t)?, n)?;
            }
            // Independent, direct scalar accumulation on the first token. Check
            // group boundaries using the original signed bytes and FP16 scales.
            let codes = cp.tensors[&format!("{key}.q8")].read_bytes()?;
            let scales = cp.tensors[&format!("{key}.s8")].read_bytes()?;
            let token = x.slice(0, 0, 1)?;
            let got = q.forward(&token)?.to_f32()?;
            let input = token.to_f32()?;
            for row in [0, 1, 127, 128, 8191] {
                let mut want = 0f64;
                for (i, &xi) in input.iter().enumerate() {
                    let p = row * 2048 + i;
                    let off = p / 32 * 2;
                    let scale = half::f16::from_le_bytes([scales[off], scales[off + 1]]);
                    want += f64::from(xi) * f64::from(codes[p] as i8) * scale.to_f64();
                }
                ensure!(
                    (want - f64::from(got[row])).abs() < 2e-5 * (1. + want.abs()),
                    "incorrect Q8 output {row}"
                );
            }
        }
        Ok(())
    }
}
