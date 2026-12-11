//! Dense Qwen4 projections. One 32-lane SIMD group owns a column of up to
//! four tokens. Keep the same increasing-K FMA chain and reduction per row.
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
        let bytes = w.read_bytes()?;
        let scales = s.read_bytes()?;
        super::exlr8::verify_q8(cp, stem, &bytes, &scales)?;
        ensure!(
            !bytes.contains(&0x80)
                && scales.as_chunks::<2>().0.iter().all(|pair| {
                    let v = half::f16::from_le_bytes(*pair);
                    v.is_finite() && v >= half::f16::ZERO
                }),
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

#[cfg(all(test, feature = "mlx"))]
mod tests {
    use super::*;
    use crate::trellis::fitq::gpu::Matrix;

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
        let sizes = [1, 2, 3, 4, 7, 16, 33, 64];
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
