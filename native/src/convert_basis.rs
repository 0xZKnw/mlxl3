//! Converter quantization basis on the CPU: random signs, row/column scales, the
//! 128-point Hadamard rotations and the global-scale search.
//!
//! Operation-for-operation port of PonyExl3's NumPy converter (`regularize.py`,
//! `transforms.py`, `ref/hadamard.py`), with NumPy's own PCG64/ziggurat stream and the
//! Accelerate `sgemm` NumPy links. Parity was established against that code (opti.md,
//! CONVERT-RUST C1b); `tests/physical_convert_module.py` now checks every output against
//! the digests frozen from it.
use crate::ziggurat_f32::{FI, KI, WI};
use anyhow::{Result, ensure};

pub const HAD: usize = 128;
const CODEBOOK_SCALE: f64 = 1.24371088;
/// NumPy's ufunc buffer: a cast reduction sums one buffer at a time.
const BUFFER: usize = 8192;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn log1pf(x: f32) -> f32;
    fn exp(x: f64) -> f64;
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
}

pub(crate) fn zeros<T: Clone + Default>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count)?;
    values.resize(count, T::default());
    Ok(values)
}

/// `np.random.default_rng(seed)`: SeedSequence-seeded PCG64 (XSL-RR 128/64).
struct Pcg64 {
    state: u128,
    increment: u128,
    spare: Option<u32>,
}

impl Pcg64 {
    const MULTIPLIER: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    fn new(seed: u64) -> Self {
        let entropy: &[u32] = &[seed as u32, (seed >> 32) as u32];
        let entropy = &entropy[..if seed >> 32 != 0 { 2 } else { 1 }];
        let mut constant = 0x43B0_D7E5u32;
        let mut hash = |value: u32| {
            let mut value = value ^ constant;
            constant = constant.wrapping_mul(0x931E_8875);
            value = value.wrapping_mul(constant);
            value ^ value >> 16
        };
        let mix = |x: u32, y: u32| {
            let r = 0xCA01_F9DDu32
                .wrapping_mul(x)
                .wrapping_sub(0x4973_F715u32.wrapping_mul(y));
            r ^ r >> 16
        };
        let mut pool = [0u32; 4];
        for (index, slot) in pool.iter_mut().enumerate() {
            *slot = hash(entropy.get(index).copied().unwrap_or(0));
        }
        for source in 0..4 {
            for target in 0..4 {
                if source != target {
                    pool[target] = mix(pool[target], hash(pool[source]));
                }
            }
        }
        let mut constant = 0x8B51_F9DDu32;
        let mut words = [0u64; 4];
        for index in 0..8 {
            let mut value = pool[index % 4] ^ constant;
            constant = constant.wrapping_mul(0x58F3_8DED);
            value = value.wrapping_mul(constant);
            value ^= value >> 16;
            words[index / 2] |= u64::from(value) << (32 * (index % 2));
        }
        let initial = u128::from(words[0]) << 64 | u128::from(words[1]);
        let sequence = u128::from(words[2]) << 64 | u128::from(words[3]);
        let mut generator = Self {
            state: 0,
            increment: sequence << 1 | 1,
            spare: None,
        };
        generator.step();
        generator.state = generator.state.wrapping_add(initial);
        generator.step();
        generator
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(self.increment);
    }

    fn next_u32(&mut self) -> u32 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        self.step();
        let word = ((self.state >> 64) as u64 ^ self.state as u64)
            .rotate_right((self.state >> 122) as u32);
        self.spare = Some((word >> 32) as u32);
        word as u32
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// Whether the next `standard_normal(dtype=float32)` draw is negative.
    fn normal_is_negative(&mut self) -> bool {
        loop {
            let r = self.next_u32();
            let index = (r & 0xFF) as usize;
            let magnitude = r >> 9 & 0x007F_FFFF;
            let mut x = magnitude as f32 * f32::from_bits(WI[index]);
            if r >> 8 & 1 != 0 {
                x = -x;
            }
            if magnitude < KI[index] {
                return x < 0.0;
            }
            if index == 0 {
                loop {
                    // Tail: libm's `log1pf`, as NumPy calls it.
                    let xx = -0.273_661_23_f32 * unsafe { log1pf(-self.next_f32()) };
                    let yy = -unsafe { log1pf(-self.next_f32()) };
                    if yy + yy > xx * xx {
                        let value = 3.654_152_9_f32 + xx;
                        return (if magnitude >> 8 & 1 != 0 {
                            -value
                        } else {
                            value
                        }) < 0.0;
                    }
                }
            }
            let (upper, lower) = (f32::from_bits(FI[index - 1]), f32::from_bits(FI[index]));
            let edge = (upper - lower) * self.next_f32() + lower;
            // The acceptance bound is evaluated in FP64 by libm's `exp`.
            if f64::from(edge) < unsafe { exp(-0.5 * f64::from(x) * f64::from(x)) } {
                return x < 0.0;
            }
        }
    }

    fn signs(&mut self, count: usize) -> Result<Vec<f32>> {
        let mut values = zeros::<f32>(count)?;
        for value in &mut values {
            *value = if self.normal_is_negative() { -1.0 } else { 1.0 };
        }
        Ok(values)
    }
}

/// NumPy's pairwise summation; `T` is `f32` or `f64`.
pub(crate) fn pairwise<T>(values: &[T]) -> T
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Neg<Output = T> + Default,
{
    let count = values.len();
    if count < 8 {
        let mut sum = -T::default();
        for value in values {
            sum = sum + *value;
        }
        sum
    } else if count <= 128 {
        let mut r: [T; 8] = std::array::from_fn(|j| values[j]);
        let whole = count - count % 8;
        for chunk in values[8..whole].as_chunks::<8>().0 {
            for (slot, value) in r.iter_mut().zip(chunk) {
                *slot = *slot + *value;
            }
        }
        let mut sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for value in &values[whole..] {
            sum = sum + *value;
        }
        sum
    } else {
        let mut half = count / 2;
        half -= half % 8;
        pairwise(&values[..half]) + pairwise(&values[half..])
    }
}

/// `float(np.mean(values, dtype=np.float64))` of FP32 values in C order.
fn mean64(values: impl Iterator<Item = f32>, count: usize) -> f64 {
    let mut total = 0f64;
    let mut buffer = Vec::with_capacity(BUFFER);
    for value in values {
        buffer.push(f64::from(value));
        if buffer.len() == BUFFER {
            total += pairwise(&buffer);
            buffer.clear();
        }
    }
    if !buffer.is_empty() {
        total += pairwise(&buffer);
    }
    total / count as f64
}

/// Normalized Sylvester matrix, as `sylvester_hadamard(128) * HAD_SCALE` in FP32.
pub(crate) fn hadamard() -> Vec<f32> {
    let scale = (1.0 / (HAD as f64).sqrt()) as f32;
    (0..HAD * HAD)
        .map(|index| {
            if ((index / HAD) & (index % HAD))
                .count_ones()
                .is_multiple_of(2)
            {
                scale
            } else {
                -scale
            }
        })
        .collect()
}

/// `a @ b` for dense row-major FP32 matrices, through the BLAS entry NumPy uses.
fn product(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    assert!(a.len() == m * k && b.len() == k * n && out.len() == m * n && m > 1 && n > 1);
    // Shapes asserted above; `out` is a distinct buffer written only by this call.
    unsafe {
        sgemm(
            101,
            111,
            111,
            m as i64,
            n as i64,
            k as i64,
            1.0,
            a.as_ptr(),
            k as i64,
            b.as_ptr(),
            n as i64,
            0.0,
            out.as_mut_ptr(),
            n as i64,
        )
    };
}

/// `block_rms_np(weight, axis=0)`: one RMS per column, 32-row blocks summed in order.
fn column_rms(weight: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
    let mut total = zeros::<f32>(cols)?;
    let mut block = zeros::<f32>(cols)?;
    for (index, chunk) in weight.chunks(32 * cols).enumerate() {
        block.fill(0.0);
        for row in chunk.chunks_exact(cols) {
            for (slot, value) in block.iter_mut().zip(row) {
                *slot += value * value;
            }
        }
        for (slot, value) in total.iter_mut().zip(&block) {
            *slot = if index == 0 { *value } else { *slot + *value };
        }
    }
    let count = rows as f32;
    for value in &mut total {
        *value = (*value / count).sqrt();
    }
    Ok(total)
}

/// `block_rms_np(weight, axis=1)`: one RMS per row, 32-column blocks summed pairwise.
fn row_rms(weight: &[f32], cols: usize) -> Vec<f32> {
    let count = cols as f32;
    weight
        .chunks_exact(cols)
        .map(|row| {
            let mut total = 0f32;
            for (index, block) in row.chunks(32).enumerate() {
                let mut squares = [0f32; 32];
                for (slot, value) in squares.iter_mut().zip(block) {
                    *slot = value * value;
                }
                let sum = 0.0 + pairwise(&squares[..block.len()]);
                total = if index == 0 { sum } else { total + sum };
            }
            (total / count).sqrt()
        })
        .collect()
}

/// `a @ b.T` for row-major `a` (`[m, k]`) and `b` (`[n, k]`): NumPy's call when the
/// right operand is a transposed view, as the converter's public weight is.
pub fn product_transposed(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
    ensure!(
        a.len() == m * k && b.len() == n * k && m > 1 && n > 1 && k > 0,
        "invalid product shape"
    );
    let mut out = zeros::<f32>(m * n)?;
    // Shapes checked above; only this call writes the fresh output.
    unsafe {
        sgemm(
            101,
            111,
            112,
            m as i64,
            n as i64,
            k as i64,
            1.0,
            a.as_ptr(),
            k as i64,
            b.as_ptr(),
            k as i64,
            0.0,
            out.as_mut_ptr(),
            n as i64,
        )
    };
    Ok(out)
}

/// `a @ b` for dense row-major matrices.
pub fn product_dense(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
    ensure!(
        a.len() == m * k && b.len() == k * n && m > 1 && n > 1 && k > 0,
        "invalid product shape"
    );
    let mut out = zeros::<f32>(m * n)?;
    product(a, b, m, k, n, &mut out);
    Ok(out)
}

/// `inner_matrix_to_public`: left rotation, `suh`, right rotation, `svh`, FP16 rounding.
pub fn inner_to_public(
    inner: &[f32],
    rows: usize,
    cols: usize,
    suh: &[f32],
    svh: &[f32],
) -> Result<Vec<f32>> {
    ensure!(
        rows.is_multiple_of(HAD)
            && cols.is_multiple_of(HAD)
            && rows.checked_mul(cols) == Some(inner.len())
            && !inner.is_empty()
            && suh.len() == rows
            && svh.len() == cols,
        "invalid inner matrix or scales"
    );
    let had = hadamard();
    let mut out = zeros::<f32>(inner.len())?;
    for (target, block) in out
        .chunks_exact_mut(HAD * cols)
        .zip(inner.chunks_exact(HAD * cols))
    {
        product(&had, block, HAD, HAD, cols, target);
    }
    for (row, scale) in out.chunks_exact_mut(cols).zip(suh) {
        for value in row {
            *value *= scale;
        }
    }
    let mut block = zeros::<f32>(rows * HAD)?;
    let mut rotated = zeros::<f32>(rows * HAD)?;
    for start in (0..cols).step_by(HAD) {
        for (row, target) in block.as_chunks_mut::<HAD>().0.iter_mut().enumerate() {
            target.copy_from_slice(&out[row * cols + start..row * cols + start + HAD]);
        }
        product(&block, &had, rows, HAD, HAD, &mut rotated);
        for (row, source) in rotated.as_chunks::<HAD>().0.iter().enumerate() {
            out[row * cols + start..row * cols + start + HAD].copy_from_slice(source);
        }
    }
    for row in out.chunks_exact_mut(cols) {
        for (value, scale) in row.iter_mut().zip(svh) {
            *value = half::f16::from_f32(*value * scale).to_f32();
        }
    }
    Ok(out)
}

pub struct Basis {
    /// Trellis target, `[rows, cols]` row-major (public layout: inputs by outputs).
    pub inner: Vec<f32>,
    pub suh: Vec<f32>,
    pub svh: Vec<f32>,
    pub zero_out: usize,
    pub zero_in: usize,
}

/// `regularize_public_weight(public, seed=seed)` with its default output scaling.
pub fn regularize(public: &[f32], rows: usize, cols: usize, seed: u64) -> Result<Basis> {
    ensure!(
        rows > 0
            && cols > 0
            && rows.is_multiple_of(HAD)
            && cols.is_multiple_of(HAD)
            && rows.checked_mul(cols) == Some(public.len()),
        "public weight shape must be a multiple of 128"
    );
    ensure!(
        public.iter().all(|v| v.is_finite()),
        "public weight must be finite"
    );
    let mut generator = Pcg64::new(seed);
    let mut suh = generator.signs(rows)?;
    let mut svh = generator.signs(cols)?;
    let mut weight = zeros::<f32>(public.len())?;
    weight.copy_from_slice(public);

    let mut out_scales = column_rms(&weight, rows, cols)?;
    let out_mean = mean64(out_scales.iter().copied(), cols);
    if out_mean > 1e-30 {
        let mean = out_mean as f32;
        for value in &mut out_scales {
            *value /= mean;
        }
    } else {
        out_scales.fill(0.0);
    }
    let zero_out: Vec<bool> = out_scales.iter().map(|v| v.abs() < 1e-30).collect();
    for ((sign, scale), zero) in svh.iter_mut().zip(&out_scales).zip(&zero_out) {
        *sign = *sign * if *zero { 0.1 } else { *scale } + 1e-10;
    }
    for row in weight.chunks_exact_mut(cols) {
        for (value, scale) in row.iter_mut().zip(&svh) {
            *value /= scale;
        }
    }
    for (scale, zero) in svh.iter_mut().zip(&zero_out) {
        if *zero {
            *scale = 0.0;
        }
    }
    let had = hadamard();
    // Right rotation: each 128-column block is copied out, multiplied and written back.
    let mut block = zeros::<f32>(rows * HAD)?;
    let mut rotated = zeros::<f32>(rows * HAD)?;
    for start in (0..cols).step_by(HAD) {
        for (row, target) in block.as_chunks_mut::<HAD>().0.iter_mut().enumerate() {
            target.copy_from_slice(&weight[row * cols + start..row * cols + start + HAD]);
        }
        product(&block, &had, rows, HAD, HAD, &mut rotated);
        for (row, source) in rotated.as_chunks::<HAD>().0.iter().enumerate() {
            weight[row * cols + start..row * cols + start + HAD].copy_from_slice(source);
        }
    }
    drop((block, rotated));

    let mut in_scales = row_rms(&weight, cols);
    let mut zero_in = 0;
    for value in &mut in_scales {
        if value.abs() < 1e-30 {
            *value = 0.1;
            zero_in += 1;
        }
    }
    let divisor = -CODEBOOK_SCALE as f32;
    for (sign, scale) in suh.iter_mut().zip(&in_scales) {
        *sign = *sign * *scale / divisor + 1e-10;
    }
    for (row, scale) in weight.chunks_exact_mut(cols).zip(&suh) {
        for value in row {
            *value /= scale;
        }
    }
    // Left rotation of each 128-row block.
    let mut rotated = zeros::<f32>(HAD * cols)?;
    for block in weight.chunks_exact_mut(HAD * cols) {
        product(&had, block, HAD, HAD, cols, &mut rotated);
        block.copy_from_slice(&rotated);
    }
    ensure!(
        weight.iter().chain(&suh).chain(&svh).all(|v| v.is_finite()),
        "nonfinite quantization basis"
    );
    Ok(Basis {
        inner: weight,
        suh,
        svh,
        zero_out: zero_out.iter().filter(|z| **z).count(),
        zero_in,
    })
}

/// `sample_tile_matrix`: a wrapped diagonal of 16x16 tiles, each row-major.
pub fn sample_tiles(inner: &[f32], rows: usize, cols: usize, width: usize) -> Result<Vec<f32>> {
    ensure!(
        rows > 0
            && cols > 0
            && width > 0
            && rows.is_multiple_of(16)
            && cols.is_multiple_of(16)
            && rows.checked_mul(cols) == Some(inner.len()),
        "invalid matrix for tile sampling"
    );
    let (tiles_k, tiles_n) = (rows / 16, cols / 16);
    let count = tiles_k.max(tiles_n) * width;
    let mut tiles = Vec::new();
    tiles.try_reserve_exact(count * 256)?;
    for i in 0..tiles_k.max(tiles_n) {
        for w in 0..width {
            let (row, col) = ((i % tiles_k) * 16, ((i + w) % tiles_n) * 16);
            for r in 0..16 {
                let start = (row + r) * cols + col;
                tiles.extend_from_slice(&inner[start..start + 16]);
            }
        }
    }
    Ok(tiles)
}

/// Mean squared error of `reconstructed / scale - sample`, as the converter scores a scale.
pub fn scale_error(sample: &[f32], reconstructed: &[f32], scale: f32) -> f64 {
    assert_eq!(sample.len(), reconstructed.len());
    mean64(
        sample.iter().zip(reconstructed).map(|(s, q)| {
            let delta = q / scale - s;
            delta * delta
        }),
        sample.len(),
    )
}

pub struct GlobalScale {
    pub scale: f64,
    pub mse: f64,
    pub evaluations: u32,
}

/// `g_scale_gss` on `[0.1, 1.9]` with tolerance `0.01`.
pub fn global_scale(mut score: impl FnMut(f64) -> Result<f64>) -> Result<GlobalScale> {
    let phi = (1.0 + 5f64.sqrt()) / 2.0;
    let resphi = 2.0 - phi;
    let (mut a, mut b) = (0.1f64, 1.9f64);
    let mut x1 = a + resphi * (b - a);
    let mut x2 = b - resphi * (b - a);
    let mut f1 = score(x1)?;
    let mut f2 = score(x2)?;
    let mut evaluations = 2;
    while (b - a).abs() > 0.01 {
        ensure!(f1.is_finite() && f2.is_finite(), "nonfinite scale score");
        if f1 < f2 {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = a + resphi * (b - a);
            f1 = score(x1)?;
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = b - resphi * (b - a);
            f2 = score(x2)?;
        }
        evaluations += 1;
    }
    Ok(GlobalScale {
        scale: (a + b) / 2.0,
        mse: (f1 + f2) / 2.0,
        evaluations,
    })
}

/// `apply_global_scale`: `inner *= g`, `suh /= g`.
pub fn apply_global_scale(basis: &mut Basis, scale: f64) {
    let scale = scale as f32;
    for value in &mut basis.inner {
        *value *= scale;
    }
    for value in &mut basis.suh {
        *value /= scale;
    }
}

fn flush(values: &mut [f32]) {
    // Metal FP32 arithmetic flushes subnormals and keeps the zero sign.
    for value in values {
        if value.to_bits() & 0x7F80_0000 == 0 {
            *value = f32::from_bits(value.to_bits() & 0x8000_0000);
        }
    }
}

/// Public calibration rows to the inner row domain: prescale by `suh`, then the
/// right 128-point Hadamard. From 192 rows the converter uses exact butterflies with
/// Metal flush boundaries; below, the NumPy matrix product.
pub fn activations_to_inner(
    activations: &[f32],
    rows: usize,
    features: usize,
    suh: &[f32],
) -> Result<Vec<f32>> {
    ensure!(
        rows >= 2
            && features > 0
            && features.is_multiple_of(HAD)
            && suh.len() == features
            && rows.checked_mul(features) == Some(activations.len()),
        "invalid calibration rows or scale"
    );
    ensure!(
        activations.iter().chain(suh).all(|v| v.is_finite()),
        "calibration rows and scale must be finite"
    );
    let mut values = zeros::<f32>(activations.len())?;
    values.copy_from_slice(activations);
    if rows >= 192 {
        let mut scale = suh.to_vec();
        flush(&mut values);
        flush(&mut scale);
        for row in values.chunks_exact_mut(features) {
            for (value, factor) in row.iter_mut().zip(&scale) {
                *value *= factor;
            }
        }
        flush(&mut values);
        let normal = (1.0 / (HAD as f64).sqrt()) as f32;
        for block in values.as_chunks_mut::<HAD>().0 {
            let mut stride = 1;
            while stride < HAD {
                for group in block.chunks_exact_mut(2 * stride) {
                    let (left, right) = group.split_at_mut(stride);
                    for (a, b) in left.iter_mut().zip(right) {
                        let (x, y) = (*a, *b);
                        *a = x + y;
                        *b = x - y;
                    }
                }
                flush(block);
                stride *= 2;
            }
            for value in block.iter_mut() {
                *value *= normal;
            }
            flush(block);
        }
    } else {
        let had = hadamard();
        let mut block = zeros::<f32>(rows * HAD)?;
        let mut rotated = zeros::<f32>(rows * HAD)?;
        for start in (0..features).step_by(HAD) {
            for (row, target) in block.as_chunks_mut::<HAD>().0.iter_mut().enumerate() {
                let source = &values[row * features + start..row * features + start + HAD];
                for ((slot, value), factor) in
                    target.iter_mut().zip(source).zip(&suh[start..start + HAD])
                {
                    *slot = value * factor;
                }
            }
            product(&block, &had, rows, HAD, HAD, &mut rotated);
            for (row, source) in rotated.as_chunks::<HAD>().0.iter().enumerate() {
                values[row * features + start..row * features + start + HAD]
                    .copy_from_slice(source);
            }
        }
    }
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "Hadamard output overflowed"
    );
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generator_reproduces_numpy_streams_and_signs() -> Result<()> {
        // `np.random.default_rng(seed).bit_generator.random_raw(2)` and
        // `np.where(rng.standard_normal(24, dtype=np.float32) < 0, "-", "+")`.
        for (seed, raw, signs) in [
            (
                0u64,
                [0xA30F_EBCF_D9C2_825Fu64, 0x4510_BDF8_82D9_D721],
                "+---+-+--++-+-+----+--++",
            ),
            (
                20_261_202,
                [0x60C0_6ECD_207A_8BB4, 0x28DE_B87F_B6DD_1867],
                "-++++--++-++-+-----+----",
            ),
        ] {
            let mut generator = Pcg64::new(seed);
            let mut words = [0u64; 2];
            for word in &mut words {
                let low = u64::from(generator.next_u32());
                *word = low | u64::from(generator.next_u32()) << 32;
            }
            assert_eq!(words, raw, "seed {seed}");
            let drawn: String = Pcg64::new(seed)
                .signs(24)?
                .iter()
                .map(|v| if *v < 0.0 { '-' } else { '+' })
                .collect();
            assert_eq!(drawn, signs, "seed {seed}");
        }
        Ok(())
    }

    #[test]
    fn hadamard_is_symmetric_orthonormal_and_butterflies_match_it() -> Result<()> {
        let had = hadamard();
        for i in 0..HAD {
            for j in 0..HAD {
                assert_eq!(had[i * HAD + j], had[j * HAD + i]);
                let dot: f64 = (0..HAD)
                    .map(|m| f64::from(had[i * HAD + m]) * f64::from(had[j * HAD + m]))
                    .sum();
                assert!((dot - f64::from(u8::from(i == j))).abs() < 1e-6);
            }
        }
        // Both activation paths apply the same rotation up to FP32 rounding.
        let rows = 200;
        let x: Vec<f32> = (0..rows * HAD)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 16.0)
            .collect();
        let suh: Vec<f32> = (0..HAD).map(|i| 0.5 + (i % 7) as f32 * 0.125).collect();
        let exact = activations_to_inner(&x, rows, HAD, &suh)?;
        let blas = activations_to_inner(&x[..150 * HAD], 150, HAD, &suh)?;
        for (a, b) in exact.iter().zip(&blas) {
            assert!((a - b).abs() <= 1e-3 * (1.0 + a.abs()));
        }
        assert!(activations_to_inner(&x, rows, HAD, &suh[1..]).is_err());
        assert!(activations_to_inner(&x[..HAD], 1, HAD, &suh).is_err());
        Ok(())
    }

    #[test]
    fn regularized_weight_reconstructs_the_public_matrix() -> Result<()> {
        let (rows, cols) = (128, 256);
        let mut public: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 2_654_435_761usize) >> 7) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        for row in 0..rows {
            public[row * cols + 9] = 0.0;
        }
        let basis = regularize(&public, rows, cols, 0)?;
        assert_eq!((basis.zero_out, basis.zero_in), (1, 0));
        assert_eq!(basis.svh[9], 0.0);
        // public = diag(suh) H inner H diag(svh), with H symmetric orthonormal.
        let had = hadamard();
        let mut left = vec![0f32; rows * cols];
        product(&had, &basis.inner, HAD, HAD, cols, &mut left);
        for (row, scale) in left.chunks_exact_mut(cols).zip(&basis.suh) {
            for value in row {
                *value *= scale;
            }
        }
        for start in (0..cols).step_by(HAD) {
            for row in 0..rows {
                for j in 0..HAD {
                    let value: f64 = (0..HAD)
                        .map(|m| {
                            f64::from(left[row * cols + start + m]) * f64::from(had[m * HAD + j])
                        })
                        .sum::<f64>()
                        * f64::from(basis.svh[start + j]);
                    let expected = f64::from(public[row * cols + start + j]);
                    assert!((value - expected).abs() < 2e-3, "{value} {expected}");
                }
            }
        }
        for (rows, cols) in [(0, 128), (128, 100), (100, 128)] {
            assert!(regularize(&vec![1.0; rows * cols], rows, cols, 0).is_err());
        }
        public[3] = f32::INFINITY;
        assert!(regularize(&public, rows, cols, 0).is_err());
        Ok(())
    }

    #[test]
    fn tile_sampling_scale_search_and_error_follow_their_contracts() -> Result<()> {
        let (rows, cols) = (32, 48);
        let inner: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
        let tiles = sample_tiles(&inner, rows, cols, 3)?;
        assert_eq!(tiles.len(), 3 * 3 * 256);
        // Tile (i=1, w=2): row tile 1, column tile (1 + 2) % 3 = 0.
        let tile = &tiles[(3 + 2) * 256..(3 + 3) * 256];
        assert_eq!(tile[0], (16 * cols) as f32);
        assert_eq!(tile[17], (17 * cols + 1) as f32);
        assert!(sample_tiles(&inner, rows, cols, 0).is_err());
        let found = global_scale(|x| Ok((x - 0.7) * (x - 0.7)))?;
        assert!((found.scale - 0.7).abs() < 0.01 && found.evaluations >= 2);
        assert!(global_scale(|_| anyhow::bail!("search failed")).is_err());
        assert!(global_scale(|_| Ok(f64::NAN)).is_err());
        assert_eq!(scale_error(&[1.0, -2.0], &[2.0, -4.0], 2.0), 0.0);
        assert_eq!(scale_error(&[1.0, 0.0], &[3.0, 0.0], 1.0), 2.0);
        Ok(())
    }
}
