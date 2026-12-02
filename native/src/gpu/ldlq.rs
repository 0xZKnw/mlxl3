//! Whole-matrix LDLQ feedback on one retained device: the maintained converter's
//! row-buffer/feedback-group recursion, with its trellis and FP32 product kernels.
use super::{
    MatrixView, buffer, convert_matmul::ConverterMatmul, quantize::TileQuantizer, upload,
    view::FloatType,
};
use crate::{codec, codec::Codebook, convert_matmul::matrix_plan, tensor_layout::MatrixLayout};
use anyhow::{Context, Result, ensure};
use metal::{CommandQueue, Device, MTLCommandBufferStatus, MTLResourceOptions as Storage};
use std::sync::atomic::{AtomicBool, Ordering};

/// Largest operand or result of one product launch, in FP32 values.
const PRODUCT_VALUES: u64 = 67_108_864;

/// Row and column slices of one product; the reduction dimension is never split.
pub fn product_blocks(m: u64, n: u64, k: u64, limit: u64) -> Option<(u64, u64)> {
    if m.min(n).min(k).min(limit) == 0
        || m.max(n).max(k) > u64::from(u32::MAX)
        || limit > PRODUCT_VALUES
        || k > limit
    {
        return None;
    }
    let mut cols = n.min(limit / k).min(limit / m.min(16).min(limit));
    if cols < n && cols >= 32 {
        cols = cols / 32 * 32;
    }
    let mut rows = m.min(limit / k).min(limit / cols);
    if rows < m && rows >= 16 {
        rows = rows / 16 * 16;
    }
    Some((rows, cols))
}

pub struct LdlqMatrix {
    pub reconstructed: Vec<f32>,
    pub packed: Vec<u16>,
    pub arithmetic: &'static str,
}

/// Device state kept between matrices: one resident process serves a whole conversion.
pub struct LdlqEngine {
    device: Device,
    queue: CommandQueue,
    pipeline: ConverterMatmul,
    /// Only the last search is retained: its scratch may hold the whole budget.
    quantizer: Option<(u32, Codebook, TileQuantizer)>,
}

struct Products<'a> {
    device: &'a Device,
    queue: &'a CommandQueue,
    pipeline: &'a ConverterMatmul,
    factor: metal::Buffer,
}

impl Products<'_> {
    /// `left` views the retained factor; `right` is a host `[k, n]` row-major matrix.
    fn run(
        &self,
        left: MatrixLayout,
        right: &[f32],
        n: usize,
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let [m, k] = left.shape;
        ensure!(
            right.len() == k as usize * n && n <= u32::MAX as usize,
            "feedback product shape mismatch"
        );
        let (block_rows, block_cols) =
            product_blocks(u64::from(m), n as u64, u64::from(k), PRODUCT_VALUES)
                .context("feedback product exceeds the transport budget")?;
        let (block_rows, block_cols) = (block_rows as usize, block_cols as usize);
        let mut result = Vec::new();
        result.try_reserve_exact(m as usize * n)?;
        result.resize(m as usize * n, 0f32);
        objc::rc::autoreleasepool(|| -> Result<()> {
            let right_buffer = upload(self.device, right)?;
            for row in (0..m as usize).step_by(block_rows) {
                let rows = block_rows.min(m as usize - row);
                for col in (0..n).step_by(block_cols) {
                    let cols = block_cols.min(n - col);
                    ensure!(!cancelled.load(Ordering::Relaxed), "conversion cancelled");
                    matrix_plan(rows as u32, cols as u32, k)
                        .context("invalid feedback product geometry")?;
                    let a = MatrixView {
                        buffer: self.factor.clone(),
                        dtype: FloatType::F32,
                        layout: MatrixLayout {
                            shape: [rows as u32, k],
                            strides: left.strides,
                            offset: left.offset + row as i64 * left.strides[0],
                        },
                    };
                    let b = MatrixView {
                        buffer: right_buffer.clone(),
                        dtype: FloatType::F32,
                        layout: MatrixLayout {
                            shape: [k, cols as u32],
                            strides: [n as i64, 1],
                            offset: col as i64,
                        },
                    };
                    let output = MatrixView {
                        buffer: buffer(
                            self.device,
                            (rows * cols * 4) as u64,
                            Storage::StorageModeShared,
                        )?,
                        dtype: FloatType::F32,
                        layout: MatrixLayout {
                            shape: [rows as u32, cols as u32],
                            strides: [cols as i64, 1],
                            offset: 0,
                        },
                    };
                    let command = self.queue.new_command_buffer();
                    self.pipeline.encode(command, &a, &b, &output)?;
                    command.commit();
                    command.wait_until_completed();
                    ensure!(
                        command.status() == MTLCommandBufferStatus::Completed,
                        "feedback product failed ({:?})",
                        command.status()
                    );
                    let values = output.read_output()?;
                    ensure!(values.len() == rows * cols, "incomplete feedback product");
                    for (r, line) in values.chunks_exact(cols).enumerate() {
                        let start = (row + r) * n + col;
                        for (slot, bits) in result[start..start + cols].iter_mut().zip(line) {
                            *slot = f32::from_bits(*bits);
                        }
                    }
                }
            }
            Ok(())
        })?;
        ensure!(
            result.iter().all(|v| v.is_finite()),
            "nonfinite feedback product"
        );
        Ok(result)
    }
}

/// One matrix on a fresh engine; see [`LdlqEngine::run`].
#[allow(clippy::too_many_arguments)]
pub fn ldlq_matrix(
    inner: &[f32],
    l: &[f32],
    rows: usize,
    cols: usize,
    k: u32,
    codebook: Codebook,
    buf_rows: usize,
    feedback_rows: usize,
    scratch_bytes: u64,
    cancelled: &AtomicBool,
) -> Result<LdlqMatrix> {
    LdlqEngine::new()?.run(
        inner,
        l,
        rows,
        cols,
        k,
        codebook,
        buf_rows,
        feedback_rows,
        scratch_bytes,
        cancelled,
    )
}

impl LdlqEngine {
    pub fn new() -> Result<Self> {
        let device = Device::system_default().context("no Metal device")?;
        Ok(Self {
            queue: device.new_command_queue(),
            pipeline: ConverterMatmul::new(&device, false)?,
            device,
            quantizer: None,
        })
    }

    /// The retained trellis search for `(k, codebook)`, replacing any other one.
    pub fn search(&mut self, k: u32, codebook: Codebook) -> Result<&TileQuantizer> {
        if !matches!(&self.quantizer, Some((a, b, _)) if *a == k && *b == codebook) {
            // Release the previous scratch before the next search allocates its own.
            self.quantizer = None;
            self.quantizer = Some((k, codebook, TileQuantizer::new(k, codebook)?));
        }
        Ok(&self.quantizer.as_ref().context("no trellis search")?.2)
    }

    /// Quantize `inner` (`[rows, cols]`, row-major) against the unit-lower factor `l`.
    /// Outputs are the reconstructed inner matrix and the packed `[rows/16, cols/16, 16k]` trellis.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        inner: &[f32],
        l: &[f32],
        rows: usize,
        cols: usize,
        k: u32,
        codebook: Codebook,
        buf_rows: usize,
        feedback_rows: usize,
        scratch_bytes: u64,
        cancelled: &AtomicBool,
    ) -> Result<LdlqMatrix> {
        ensure!(
            rows > 0
                && cols > 0
                && rows.is_multiple_of(16)
                && cols.is_multiple_of(16)
                && rows <= 1 << 20
                && cols <= 1 << 24
                && inner.len() == rows.checked_mul(cols).context("matrix extent overflow")?
                && l.len() == rows.checked_mul(rows).context("factor extent overflow")?,
            "invalid LDLQ matrix or factor shape"
        );
        ensure!(
            buf_rows > 0
                && buf_rows.is_multiple_of(16)
                && feedback_rows > 0
                && feedback_rows.is_multiple_of(16)
                && feedback_rows <= buf_rows,
            "invalid LDLQ row buffer or feedback group"
        );
        ensure!(
            inner.iter().chain(l).all(|v| v.is_finite()),
            "LDLQ inputs must be finite"
        );
        ensure!(!cancelled.load(Ordering::Relaxed), "conversion cancelled");
        self.search(k, codebook)?;
        let quantizer = &self.quantizer.as_ref().context("no trellis search")?.2;
        let device = &self.device;
        let mut factor = Vec::new();
        factor.try_reserve_exact(l.len())?;
        factor.extend_from_slice(l);
        for d in 0..rows {
            factor[d * rows + d] = 0.0;
        }
        let products = Products {
            queue: &self.queue,
            pipeline: &self.pipeline,
            factor: upload(device, &factor)?,
            device,
        };
        drop(factor);
        let stride = rows as i64;
        let perm = codec::permutation();
        let tiles_n = cols / 16;
        let words = 16 * k as usize;
        let mut reconstructed = vec![0f32; inner.len()];
        let mut cache = vec![0f32; inner.len()];
        let mut packed = vec![0u16; rows / 16 * tiles_n * words];
        let mut tiles = Vec::new();
        let profile = std::env::var_os("MLXL3_LDLQ_PROFILE").is_some();
        let started = std::time::Instant::now();
        let (mut product_time, mut search_time) =
            (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let mut j = rows;
        while j > 0 {
            let i = j.saturating_sub(buf_rows);
            let mut bj = j - i;
            while bj > 0 {
                let bi = bj.saturating_sub(feedback_rows);
                let (top, bottom, group) = (i + bi, i + bj, bj - bi);
                let mut target = cache[top * cols..bottom * cols].to_vec();
                if bottom < j {
                    let error: Vec<f32> = inner[bottom * cols..j * cols]
                        .iter()
                        .zip(&reconstructed[bottom * cols..j * cols])
                        .map(|(w, q)| w - q)
                        .collect();
                    // Transposed view: element (a, b) is L[bottom + b, top + a].
                    let clock = std::time::Instant::now();
                    let product = products.run(
                        MatrixLayout {
                            shape: [group as u32, (j - bottom) as u32],
                            strides: [1, stride],
                            offset: (bottom * rows + top) as i64,
                        },
                        &error,
                        cols,
                        cancelled,
                    )?;
                    product_time += clock.elapsed();
                    for (t, p) in target.iter_mut().zip(product) {
                        *t += p;
                    }
                }
                for (t, w) in target.iter_mut().zip(&inner[top * cols..bottom * cols]) {
                    *t += *w;
                }
                ensure!(
                    target.iter().all(|v| v.is_finite()),
                    "nonfinite LDLQ feedback rows"
                );
                tiles.clear();
                tiles.try_reserve_exact(target.len())?;
                for tile_row in 0..group / 16 {
                    for tile_col in 0..tiles_n {
                        tiles.extend(perm.iter().map(|p| {
                            target[(tile_row * 16 + p / 16) * cols + tile_col * 16 + p % 16]
                        }));
                    }
                }
                let clock = std::time::Instant::now();
                let (decoded, states) = quantizer.quantize(&tiles, scratch_bytes, cancelled)?;
                search_time += clock.elapsed();
                let block = codec::pack(&states, k as usize)?;
                let start = top / 16 * tiles_n * words;
                packed[start..start + block.len()].copy_from_slice(&block);
                let rows_out = &mut reconstructed[top * cols..bottom * cols];
                for (tile, values) in decoded.as_chunks::<256>().0.iter().enumerate() {
                    let (tile_row, tile_col) = (tile / tiles_n, tile % tiles_n);
                    for (p, value) in perm.iter().zip(values) {
                        rows_out[(tile_row * 16 + p / 16) * cols + tile_col * 16 + p % 16] = *value;
                    }
                }
                bj = bi;
            }
            if i > 0 {
                let error: Vec<f32> = inner[i * cols..j * cols]
                    .iter()
                    .zip(&reconstructed[i * cols..j * cols])
                    .map(|(w, q)| w - q)
                    .collect();
                // Transposed view: element (a, b) is L[i + b, a].
                let clock = std::time::Instant::now();
                let product = products.run(
                    MatrixLayout {
                        shape: [i as u32, (j - i) as u32],
                        strides: [1, stride],
                        offset: (i * rows) as i64,
                    },
                    &error,
                    cols,
                    cancelled,
                )?;
                product_time += clock.elapsed();
                for (c, p) in cache[..i * cols].iter_mut().zip(product) {
                    *c += p;
                }
            }
            j = i;
        }
        if profile {
            eprintln!(
                "ldlq profile: total {:.3}s products {:.3}s search {:.3}s",
                started.elapsed().as_secs_f64(),
                product_time.as_secs_f64(),
                search_time.as_secs_f64()
            );
        }
        ensure!(
            reconstructed.iter().all(|v| v.is_finite()),
            "nonfinite LDLQ reconstruction"
        );
        Ok(LdlqMatrix {
            reconstructed,
            packed,
            arithmetic: products.pipeline.arithmetic,
        })
    }
}

#[cfg(test)]
#[test]
fn product_blocks_never_split_the_reduction_and_stay_inside_the_budget() {
    assert_eq!(
        product_blocks(16, 1536, 112, PRODUCT_VALUES),
        Some((16, 1536))
    );
    assert_eq!(product_blocks(0, 8, 8, 64), None);
    assert_eq!(product_blocks(8, 8, 65, 64), None);
    assert_eq!(product_blocks(8, 8, 8, PRODUCT_VALUES + 1), None);
    for (m, n, k, limit) in [
        (4096u64, 262_144u64, 128u64, PRODUCT_VALUES),
        (1920, 200_064, 128, PRODUCT_VALUES),
        (70, 90, 7, 64),
        (3, 7, 5, 16),
        (1 << 20, 1 << 20, 1, PRODUCT_VALUES),
    ] {
        let (rows, cols) = product_blocks(m, n, k, limit).unwrap();
        assert!(rows > 0 && rows <= m && cols > 0 && cols <= n);
        assert!(rows * k <= limit && cols * k <= limit && rows * cols <= limit);
    }
}

#[cfg(test)]
#[test]
fn ldlq_rejects_bad_shapes_groups_values_and_cancel_before_device_allocation() {
    let active = AtomicBool::new(false);
    let run = |inner: &[f32], l: &[f32], rows, cols, buf, feedback, flag: &AtomicBool| {
        ldlq_matrix(
            inner,
            l,
            rows,
            cols,
            4,
            Codebook::Default,
            buf,
            feedback,
            1 << 28,
            flag,
        )
        .is_err()
    };
    let (inner, l) = (vec![0f32; 256], vec![0f32; 256]);
    assert!(run(&inner, &l, 16, 15, 16, 16, &active));
    assert!(run(&inner[..255], &l, 16, 16, 16, 16, &active));
    assert!(run(&inner, &l[..255], 16, 16, 16, 16, &active));
    assert!(run(&inner, &l, 16, 16, 0, 16, &active));
    assert!(run(&inner, &l, 16, 16, 16, 8, &active));
    assert!(run(&inner, &l, 16, 16, 16, 32, &active));
    let mut bad = inner.clone();
    bad[7] = f32::NAN;
    assert!(run(&bad, &l, 16, 16, 16, 16, &active));
    assert!(run(&inner, &bad, 16, 16, 16, 16, &active));
    assert!(run(&inner, &l, 16, 16, 16, 16, &AtomicBool::new(true)));
}
