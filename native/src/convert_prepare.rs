//! Converter preparation on the CPU: calibration Hessian, damping and block LDL.
//!
//! Each step mirrors PonyExl3's NumPy converter operation for operation and calls
//! the Accelerate entry points NumPy itself links (`$NEWLAPACK$ILP64`), so the same
//! machine produces the same bits. Parity is a tested property, not a guarantee of
//! the BLAS: `tests/physical_convert_prepare.py` compares against digests frozen from
//! the NumPy code (opti.md, CONVERT-RUST C1a and CONVERT-INDEP-20261208).
use anyhow::{Result, bail, ensure};

/// LDL diagonal block, equal to the LDLQ tile height.
pub const BLOCK: usize = 16;
const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;
const UPPER: i32 = 121;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    #[link_name = "cblas_ssyrk$NEWLAPACK$ILP64"]
    fn ssyrk(
        order: i32,
        uplo: i32,
        trans: i32,
        n: i64,
        k: i64,
        alpha: f32,
        a: *const f32,
        lda: i64,
        beta: f32,
        c: *mut f32,
        ldc: i64,
    );
    #[link_name = "cblas_sgemm$NEWLAPACK$ILP64"]
    fn sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i64,
        n: i64,
        k: i64,
        alpha: f32,
        a: *const f32,
        lda: i64,
        b: *const f32,
        ldb: i64,
        beta: f32,
        c: *mut f32,
        ldc: i64,
    );
    #[link_name = "dpotrf$NEWLAPACK$ILP64"]
    fn dpotrf(uplo: *const u8, n: *const i64, a: *mut f64, lda: *const i64, info: *mut i64);
    #[link_name = "dgesv$NEWLAPACK$ILP64"]
    fn dgesv(
        n: *const i64,
        nrhs: *const i64,
        a: *mut f64,
        lda: *const i64,
        pivots: *mut i64,
        b: *mut f64,
        ldb: *const i64,
        info: *mut i64,
    );
}

fn zeros<T: Clone + Default>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count)?;
    values.resize(count, T::default());
    Ok(values)
}

/// NumPy's FP32 pairwise summation over `count` values `step` apart.
fn pairwise(values: &[f32], start: usize, step: usize, count: usize) -> f32 {
    let at = |i: usize| values[start + i * step];
    if count < 8 {
        let mut sum = -0.0f32;
        for i in 0..count {
            sum += at(i);
        }
        sum
    } else if count <= 128 {
        let mut r: [f32; 8] = std::array::from_fn(at);
        let whole = count - count % 8;
        for i in (8..whole).step_by(8) {
            for (j, slot) in r.iter_mut().enumerate() {
                *slot += at(i + j);
            }
        }
        let mut sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for i in whole..count {
            sum += at(i);
        }
        sum
    } else {
        let mut half = count / 2;
        half -= half % 8;
        pairwise(values, start, step, half)
            + pairwise(values, start + half * step, step, count - half)
    }
}

/// `float(np.mean(np.diag(h)))` for an FP32 `n x n` matrix.
fn diagonal_mean(h: &[f32], n: usize) -> f64 {
    f64::from((0.0f32 + pairwise(h, 0, n + 1, n)) / n as f32)
}

pub struct Prepared {
    /// Damped Hessian, including any Cholesky retry damping.
    pub hessian: Vec<f32>,
    /// Block LDL factor with identity diagonal blocks.
    pub factor: Vec<f32>,
    /// Mean diagonal after dead-channel repair, before damping.
    pub diag_mean: f64,
    pub dead: usize,
    pub retries: u32,
}

/// `capture_hessian`, `apply_hessian_shrinkage`, `prepare_hessian_for_ldl` and `block_ldl`
/// for `rows x features` inner activations.
pub fn prepare(
    activations: &[f32],
    rows: usize,
    features: usize,
    sigma_reg: f64,
    shrinkage: f64,
) -> Result<Prepared> {
    let n = features;
    ensure!(
        rows >= 2
            && n >= 2 * BLOCK
            && n.is_multiple_of(BLOCK)
            && n <= 65536
            && rows <= 1 << 31
            && rows.checked_mul(n) == Some(activations.len()),
        "invalid calibration activation shape"
    );
    ensure!(
        sigma_reg.is_finite() && (0.0..=1.0).contains(&sigma_reg),
        "invalid Hessian damping"
    );
    ensure!(
        shrinkage.is_finite() && (0.0..=1.0).contains(&shrinkage),
        "invalid Hessian shrinkage"
    );
    ensure!(
        activations.iter().all(|v| v.is_finite()),
        "calibration activations must be finite"
    );
    let mut h = zeros::<f32>(n * n)?;
    // `x.T @ x`: NumPy takes the symmetric rank-k path, then mirrors the upper triangle.
    // Validated row-major `rows x n` input; only this call writes the fresh `n x n` output.
    unsafe {
        ssyrk(
            ROW_MAJOR,
            UPPER,
            TRANS,
            n as i64,
            rows as i64,
            1.0,
            activations.as_ptr(),
            n as i64,
            0.0,
            h.as_mut_ptr(),
            n as i64,
        )
    };
    for i in 0..n {
        for j in i + 1..n {
            h[j * n + i] = h[i * n + j];
        }
    }
    let count = rows as f32;
    for value in &mut h {
        *value /= count;
    }
    // `(h + h.T) * 0.5`, kept even though the mirror already made `h` symmetric.
    for i in 0..n {
        for j in i..n {
            let (a, b) = (h[i * n + j], h[j * n + i]);
            h[i * n + j] = (a + b) * 0.5;
            h[j * n + i] = (b + a) * 0.5;
        }
    }
    if shrinkage != 0.0 {
        let keep = (1.0 - shrinkage) as f32;
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    h[i * n + j] *= keep;
                }
            }
        }
    }
    let mut dead = 0;
    for d in 0..n {
        if h[d * n + d] == 0.0 {
            h[d * n + d] = 1.0;
            dead += 1;
        }
    }
    let diag_mean = diagonal_mean(&h, n);
    if diag_mean > 0.0 {
        let damping = (sigma_reg * diag_mean) as f32;
        for d in 0..n {
            h[d * n + d] += damping;
        }
    }
    ensure!(h.iter().all(|v| v.is_finite()), "nonfinite Hessian");

    // Block LDL: FP64 Cholesky with damping retries, then unit diagonal blocks.
    let retry_mean = diagonal_mean(&h, n);
    let (size, mut info) = (n as i64, 0i64);
    let mut wide = zeros::<f64>(n * n)?;
    let mut retries = 0;
    loop {
        for (slot, value) in wide.iter_mut().zip(&h) {
            *slot = f64::from(*value);
        }
        // `wide` is a private symmetric `n x n` copy; LAPACK rewrites its lower triangle.
        unsafe { dpotrf(b"L".as_ptr(), &size, wide.as_mut_ptr(), &size, &mut info) };
        ensure!(info >= 0, "invalid Cholesky argument");
        if info == 0 {
            break;
        }
        retries += 1;
        if retries > 10 || retry_mean <= 0.0 {
            bail!("calibration Hessian is not positive definite");
        }
        let damping = (2.0 * sigma_reg * retry_mean) as f32;
        for d in 0..n {
            h[d * n + d] += damping;
        }
    }
    // Column-major lower factor to a row-major FP32 matrix with a zero upper triangle.
    let mut factor = zeros::<f32>(n * n)?;
    for i in 0..n {
        for j in 0..=i {
            factor[i * n + j] = wide[j * n + i] as f32;
        }
    }
    drop(wide);
    let block = BLOCK as i64;
    let mut product = zeros::<f32>(n * BLOCK)?;
    for start in (0..n).step_by(BLOCK) {
        // `np.linalg.inv` of the FP64 diagonal block: column-major copy, identity right side.
        let mut diagonal = [0f64; BLOCK * BLOCK];
        let mut inverse = [0f64; BLOCK * BLOCK];
        for i in 0..BLOCK {
            for j in 0..BLOCK {
                diagonal[j * BLOCK + i] = f64::from(factor[(start + i) * n + start + j]);
            }
            inverse[i * BLOCK + i] = 1.0;
        }
        let mut pivots = [0i64; BLOCK];
        // Fixed 16x16 stack matrices; `dgesv` leaves the inverse in `inverse`.
        unsafe {
            dgesv(
                &block,
                &block,
                diagonal.as_mut_ptr(),
                &block,
                pivots.as_mut_ptr(),
                inverse.as_mut_ptr(),
                &block,
                &mut info,
            )
        };
        ensure!(info == 0, "singular LDL diagonal block");
        let mut narrow = [0f32; BLOCK * BLOCK];
        for i in 0..BLOCK {
            for j in 0..BLOCK {
                narrow[i * BLOCK + j] = inverse[j * BLOCK + i] as f32;
            }
        }
        // `l[:, c0:c1] @ inv`: an `n x 16` column slice with leading dimension `n`,
        // read-only here and written to the separate `product` buffer.
        unsafe {
            sgemm(
                ROW_MAJOR,
                NO_TRANS,
                NO_TRANS,
                size,
                block,
                block,
                1.0,
                factor.as_ptr().add(start),
                size,
                narrow.as_ptr(),
                block,
                0.0,
                product.as_mut_ptr(),
                block,
            )
        };
        for (row, values) in product.as_chunks::<BLOCK>().0.iter().enumerate() {
            factor[row * n + start..row * n + start + BLOCK].copy_from_slice(values);
        }
    }
    for start in (0..n).step_by(BLOCK) {
        for i in 0..BLOCK {
            for j in 0..BLOCK {
                factor[(start + i) * n + start + j] = if i == j { 1.0 } else { 0.0 };
            }
        }
    }
    ensure!(factor.iter().all(|v| v.is_finite()), "nonfinite LDL factor");
    Ok(Prepared {
        hessian: h,
        factor,
        diag_mean,
        dead,
        retries,
    })
}

/// `prepare-ldl`: read `rows x features` FP32 activations, publish `hessian.f32`,
/// `factor.f32` and `report.json` atomically.
#[cfg(all(target_os = "macos", feature = "direct-metal"))]
pub fn run(
    activations: &std::path::Path,
    destination: &std::path::Path,
    rows: u32,
    features: u32,
    sigma_reg: f64,
    shrinkage: f64,
) -> Result<()> {
    use anyhow::Context;
    use std::io::Write;
    let (rows, features) = (rows as usize, features as usize);
    let values = rows
        .checked_mul(features)
        .filter(|v| *v <= 1 << 32)
        .context("calibration activations exceed 16 GiB")?;
    ensure!(
        !destination.try_exists()?,
        "output directory already exists"
    );
    let input = crate::convert_matmul::read_values(activations, values)?;
    let prepared = prepare(&input, rows, features, sigma_reg, shrinkage)?;
    drop(input);
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let stage = tempfile::Builder::new()
        .prefix(".mlxl3-prepare-")
        .tempdir_in(parent)?;
    for (name, data) in [
        ("hessian.f32", &prepared.hessian),
        ("factor.f32", &prepared.factor),
    ] {
        let mut out = std::io::BufWriter::new(std::fs::File::create(stage.path().join(name))?);
        for value in data {
            out.write_all(&value.to_le_bytes())?;
        }
        out.into_inner()
            .map_err(|error| error.into_error())?
            .sync_all()?;
    }
    let report = serde_json::json!({"schema":1,"status":"complete","rows":rows,"features":features,"sigma_reg":sigma_reg,"hessian_shrinkage":shrinkage,"block":BLOCK,"values":features * features,"diag_mean":prepared.diag_mean,"dead":prepared.dead,"retries":prepared.retries});
    std::fs::write(
        stage.path().join("report.json"),
        serde_json::to_vec(&report)?,
    )?;
    crate::quantize::publish_directory(stage.path(), destination)?;
    let _ = stage.keep();
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn activations(rows: usize, n: usize) -> Vec<f32> {
        // Deterministic, correlated and full rank for rows >= n.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut values = vec![0f32; rows * n];
        for (index, value) in values.iter_mut().enumerate() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
            *value = noise + 0.25 * ((index % n) as f32 / n as f32);
        }
        values
    }

    #[test]
    fn pairwise_sum_matches_the_blocked_order_at_every_branch() {
        let values: Vec<f32> = (0..1000).map(|i| 1.0 + i as f32 * 1e-7).collect();
        assert_eq!(pairwise(&values, 0, 1, 0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(pairwise(&values, 3, 1, 5), values[3..8].iter().sum::<f32>());
        // 8 accumulators, then the three-level tree and the tail.
        let mut r = [0f32; 8];
        for (i, v) in values[..16].iter().enumerate() {
            r[i % 8] += v;
        }
        let tree = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        assert_eq!(
            pairwise(&values, 0, 1, 19),
            tree + values[16] + values[17] + values[18]
        );
        // Above the block size the split point is a multiple of eight.
        assert_eq!(
            pairwise(&values, 0, 1, 300),
            pairwise(&values, 0, 1, 144) + pairwise(&values, 144, 1, 156)
        );
        assert_eq!(
            pairwise(&values, 1, 3, 4),
            values[1] + values[4] + values[7] + values[10]
        );
    }

    #[test]
    fn factor_has_unit_blocks_and_reproduces_the_damped_hessian() -> Result<()> {
        let (rows, n) = (96, 48);
        let prepared = prepare(&activations(rows, n), rows, n, 0.025, 0.0)?;
        assert_eq!((prepared.dead, prepared.retries), (0, 0));
        let (h, l) = (&prepared.hessian, &prepared.factor);
        for i in 0..n {
            for j in 0..n {
                assert_eq!(h[i * n + j].to_bits(), h[j * n + i].to_bits());
                if i / BLOCK == j / BLOCK {
                    assert_eq!(l[i * n + j], if i == j { 1.0 } else { 0.0 });
                } else if j > i {
                    assert_eq!(l[i * n + j], 0.0);
                }
            }
        }
        // H = L D L^T with block-diagonal D: the strictly lower blocks solve
        // L[i, b] D[b] = H[i, b] - sum over earlier blocks, so the first column block
        // must satisfy L[i, 0] H[0, 0] = H[i, 0].
        for i in BLOCK..n {
            for j in 0..BLOCK {
                let mut value = 0f64;
                for m in 0..BLOCK {
                    value += f64::from(l[i * n + m]) * f64::from(h[m * n + j]);
                }
                let expected = f64::from(h[i * n + j]);
                assert!((value - expected).abs() <= 1e-4 * (1.0 + expected.abs()));
            }
        }
        Ok(())
    }

    #[test]
    fn dead_channels_rank_deficiency_and_bad_requests_are_handled() -> Result<()> {
        let (rows, n) = (64, 32);
        let mut x = activations(rows, n);
        for row in 0..rows {
            x[row * n + 5] = 0.0;
        }
        let prepared = prepare(&x, rows, n, 0.025, 0.25)?;
        assert_eq!(prepared.dead, 1);
        assert!(prepared.diag_mean > 0.0);
        // Fewer rows than features: singular without damping, repaired with it.
        let short = prepare(&activations(8, 64), 8, 64, 0.0, 0.0);
        assert!(
            short.is_err(),
            "zero damping cannot repair a singular Hessian"
        );
        let damped = prepare(&activations(8, 64), 8, 64, 0.025, 0.0)?;
        assert!(damped.retries == 0 && damped.factor.iter().all(|v| v.is_finite()));
        for (rows, n, sigma, shrink) in [
            (1, 32, 0.025, 0.0),
            (64, 16, 0.025, 0.0),
            (64, 40, 0.025, 0.0),
            (64, 32, -0.1, 0.0),
            (64, 32, f64::NAN, 0.0),
            (64, 32, 0.025, 1.5),
        ] {
            assert!(prepare(&vec![1.0; rows * n], rows, n, sigma, shrink).is_err());
        }
        let mut nan = activations(rows, n);
        nan[7] = f32::NAN;
        assert!(prepare(&nan, rows, n, 0.025, 0.0).is_err());
        assert!(prepare(&x[1..], rows, n, 0.025, 0.0).is_err());
        Ok(())
    }
}
