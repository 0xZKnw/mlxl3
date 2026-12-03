//! Direct Metal execution of the conversion trellis, without model weights.
use super::{Metal, buffer, upload};
use crate::{codec::Codebook, quantize::tile_search_plan};
use anyhow::{Context, Result, ensure};
use metal::{CommandQueue, CompileOptions, Device, MTLResourceOptions as Storage, MTLSize};
use std::sync::atomic::{AtomicBool, Ordering};

pub fn quantize_tiles(
    values: &[f32],
    k: u32,
    codebook: Codebook,
    scratch_bytes: u64,
    cancelled: &AtomicBool,
) -> Result<(Vec<f32>, Vec<u16>)> {
    quantize_tiles_counted(values, k, codebook, scratch_bytes, cancelled)
        .map(|(decoded, states, _)| (decoded, states))
}

/// As [`quantize_tiles`], also returning how many tiles the packed search handed back
/// to the ported kernel (always 0 for the other kernels).
pub fn quantize_tiles_counted(
    values: &[f32],
    k: u32,
    codebook: Codebook,
    scratch_bytes: u64,
    cancelled: &AtomicBool,
) -> Result<(Vec<f32>, Vec<u16>, u64)> {
    let _ = tile_search_plan(values.len(), k, scratch_bytes)
        .context("invalid tile count, K or scratch budget")?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "tile values must be finite"
    );
    ensure!(!cancelled.load(Ordering::Relaxed), "conversion cancelled");
    let quantizer = TileQuantizer::new(k, codebook)?;
    let (decoded, states) = quantizer.quantize(values, scratch_bytes, cancelled)?;
    Ok((decoded, states, quantizer.retried_tiles()))
}

/// Per-edge codewords sorted by value (`[position * edges + edge]`) and their fresh
/// labels, ties in increasing label order like the maintained converter's stable sort.
fn sorted_codewords(k: u32, codebook: Codebook) -> (Vec<f32>, Vec<u8>) {
    let (edges, labels) = (1usize << (16 - k), 1usize << k);
    let mut values = vec![0f32; 65536];
    let mut fresh = vec![0u8; 65536];
    let mut column: Vec<(f32, u8)> = Vec::with_capacity(labels);
    for edge in 0..edges {
        column.clear();
        column.extend((0..labels).map(|label| {
            let word = (label << (16 - k)) | edge;
            (
                crate::codec::decode_codeword(word as u16, codebook).to_f32(),
                label as u8,
            )
        }));
        // Stable, and -0.0 ties with 0.0 as in the reference ordering.
        column.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (position, (value, label)) in column.iter().enumerate() {
            values[position * edges + edge] = *value;
            fresh[position * edges + edge] = *label;
        }
    }
    (values, fresh)
}

#[cfg(test)]
#[test]
fn sorted_codewords_are_ordered_permutations_with_stable_ties() {
    for (k, codebook) in [
        (7, Codebook::Default),
        (8, Codebook::Mcg),
        (8, Codebook::Mul1),
    ] {
        let (edges, labels) = (1usize << (16 - k), 1usize << k);
        let (values, fresh) = sorted_codewords(k, codebook);
        for edge in [0, 1, edges / 2, edges - 1] {
            let mut seen = vec![false; labels];
            for position in 0..labels {
                let (value, label) = (
                    values[position * edges + edge],
                    fresh[position * edges + edge],
                );
                assert!(!std::mem::replace(&mut seen[label as usize], true));
                let word = ((label as usize) << (16 - k)) | edge;
                assert_eq!(
                    value,
                    crate::codec::decode_codeword(word as u16, codebook).to_f32()
                );
                if position > 0 {
                    let (before, earlier) = (
                        values[(position - 1) * edges + edge],
                        fresh[(position - 1) * edges + edge],
                    );
                    assert!(before < value || (before == value && earlier < label));
                }
            }
        }
    }
}

/// Fixed configuration owned by one converter, not an unbounded pipeline cache.
pub struct TileQuantizer {
    device: Device,
    queue: CommandQueue,
    pipeline: metal::ComputePipelineState,
    k: u32,
    /// Read-only codeword tables of the selected search, bound after the scratch.
    tables: Vec<metal::Buffer>,
    /// Buffers of the largest launch so far: input, output, indices, backpointers, costs,
    /// per-tile flags. A shorter launch uses their prefix; every tile addresses only its
    /// own slots. The kernel writes every word it later reads, so reuse cannot change a result.
    scratch: std::cell::RefCell<Option<(u64, [metal::Buffer; 6])>>,
    /// Stored bits per backpointer: 16 for the reference and ported layouts (allocated
    /// at their widest), 2 or 4 for the packed searches.
    backpointer_bits: u64,
    /// Ported search for the tiles a packed search flags (traceback from a saturated
    /// cost, where a default predecessor is not representable in the packed labels).
    /// Built on the first flagged tile only: real tiles rarely saturate.
    fallback: Option<(Codebook, std::cell::OnceCell<Box<TileQuantizer>>)>,
    retried: std::cell::Cell<u64>,
}

impl TileQuantizer {
    pub fn new(k: u32, codebook: Codebook) -> Result<Self> {
        match std::env::var("MLXL3_QUANT_KERNEL") {
            Ok(kernel) => Self::with_kernel(k, codebook, &kernel),
            // Packed backpointers for K2–4 (identical words, CONVERT-NATIVE-20261203-P1).
            Err(std::env::VarError::NotPresent) => Self::with_kernel(k, codebook, "packed"),
            Err(error) => Err(error.into()),
        }
    }

    /// Tiles the packed search handed back to the ported kernel so far.
    pub fn retried_tiles(&self) -> u64 {
        self.retried.get()
    }

    pub fn with_kernel(k: u32, codebook: Codebook, kernel: &str) -> Result<Self> {
        ensure!((2..=8).contains(&k), "invalid quantizer K");
        let device = Device::system_default().context("no Metal device")?;
        let queue: CommandQueue = device.new_command_queue();
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        // Every kernel emits identical words. `ported` are the maintained converter's
        // searches (shared predecessor reads, codeword table, ordered K7/8); `packed`,
        // the default, is `ported` with K-bit backpointers for K2–4.
        // `packed` stores K-bit labels for K2–4 (the ported K4/codebook-2 pair keeps
        // the original search) and is the ported search everywhere else.
        let (kernel, packed_bits) = match (kernel, k, codebook) {
            ("packed", 4, Codebook::Mul1) | ("packed", 5.., _) => ("ported", None),
            ("packed", 2, _) => ("packed", Some(2)),
            ("packed", _, _) => ("packed", Some(4)),
            _ => (kernel, None),
        };
        let shader = match kernel {
            "reference" => include_str!("../../shaders/quantize_tiles.metal"),
            "packed" => match k {
                2 => include_str!("../../shaders/quantize_tiles_packed_k2.metal"),
                3 => include_str!("../../shaders/quantize_tiles_packed_k3.metal"),
                _ => include_str!("../../shaders/quantize_tiles_packed_k4.metal"),
            },
            "ported" => match (k, codebook) {
                // The maintained converter keeps the original search for this pair.
                (4, Codebook::Mul1) => include_str!("../../shaders/quantize_tiles.metal"),
                (2, _) => include_str!("../../shaders/quantize_tiles_k2.metal"),
                (3, _) => include_str!("../../shaders/quantize_tiles_k3.metal"),
                (4, _) => include_str!("../../shaders/quantize_tiles_k4.metal"),
                (5, _) => include_str!("../../shaders/quantize_tiles_k5.metal"),
                (6, _) => include_str!("../../shaders/quantize_tiles_k6.metal"),
                (7, _) => include_str!("../../shaders/quantize_tiles_k7.metal"),
                _ => include_str!("../../shaders/quantize_tiles_k8.metal"),
            },
            _ => anyhow::bail!("MLXL3_QUANT_KERNEL must be reference, ported or packed"),
        };
        let fallback = packed_bits.map(|_| (codebook, std::cell::OnceCell::new()));
        let tables = if !shader.contains("[[buffer(5)]]") {
            Vec::new()
        } else if k >= 7 {
            let (values, fresh) = sorted_codewords(k, codebook);
            vec![upload(&device, &values)?, upload(&device, &fresh)?]
        } else {
            let table: Vec<u16> = (0..=u16::MAX)
                .map(|word| crate::codec::decode_codeword(word, codebook).to_bits())
                .collect();
            vec![upload(&device, &table)?]
        };
        let source = format!(
            "#define MLXL3_QUANT_K {k}\n#define MLXL3_QUANT_CB {}\n{shader}",
            codebook as u32,
        );
        let library = device
            .new_library_with_source(&source, &options)
            .map_err(anyhow::Error::msg)?;
        let function = library
            .get_function("mlxl3_quantize_tiles", None)
            .map_err(anyhow::Error::msg)?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            pipeline.max_total_threads_per_threadgroup() >= 256,
            "unsupported quantizer threadgroup"
        );
        Ok(Self {
            device,
            queue,
            pipeline,
            k,
            tables,
            scratch: std::cell::RefCell::new(None),
            backpointer_bits: packed_bits.unwrap_or(16),
            fallback,
            retried: std::cell::Cell::new(0),
        })
    }

    pub fn quantize(
        &self,
        values: &[f32],
        scratch_bytes: u64,
        cancelled: &AtomicBool,
    ) -> Result<(Vec<f32>, Vec<u16>)> {
        let (launch_tiles, scratch_per_tile) =
            tile_search_plan(values.len(), self.k, scratch_bytes)
                .context("invalid tile count, K or scratch budget")?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "tile values must be finite"
        );
        let Self {
            device,
            queue,
            pipeline,
            k,
            tables,
            scratch,
            backpointer_bits,
            fallback,
            retried,
        } = self;
        let mut decoded = Vec::new();
        let mut states = Vec::new();
        decoded.try_reserve_exact(values.len())?;
        states.try_reserve_exact(values.len())?;
        for chunk in values.chunks(launch_tiles * 256) {
            ensure!(!cancelled.load(Ordering::Relaxed), "conversion cancelled");
            objc::rc::autoreleasepool(|| -> Result<()> {
                let n = chunk.len() as u64;
                let edges = (1u64 << 16) >> *k;
                let mut retained = scratch.borrow_mut();
                if retained.as_ref().is_none_or(|(size, _)| *size < n) {
                    // Release the previous launch size before allocating the next one.
                    *retained = None;
                    *retained = Some((
                        n,
                        [
                            buffer(device, n * 4, Storage::StorageModeShared)?,
                            buffer(device, n * 4, Storage::StorageModeShared)?,
                            buffer(device, n * 2, Storage::StorageModeShared)?,
                            buffer(
                                device,
                                n * edges * backpointer_bits / 8,
                                Storage::StorageModePrivate,
                            )?,
                            buffer(device, n / 256 * 2 * edges * 2, Storage::StorageModePrivate)?,
                            buffer(device, n / 256 * 4, Storage::StorageModeShared)?,
                        ],
                    ));
                }
                let [input, output, indices, back, costs, flags] =
                    &retained.as_ref().context("missing trellis scratch")?.1;
                // The shared input holds exactly `n` FP32 values and no command is in flight.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        chunk.as_ptr(),
                        input.contents().cast::<f32>(),
                        chunk.len(),
                    );
                }
                ensure!(
                    back.length() >= n * edges * backpointer_bits / 8
                        && costs.length() >= n / 256 * 2 * edges * 2
                        && n / 256 * (edges * backpointer_bits / 8 * 256 + 4 * edges)
                            <= n / 256 * scratch_per_tile
                );
                let mut bound = vec![input, output, indices, back, costs];
                bound.extend(tables.iter());
                if fallback.is_some() {
                    ensure!(bound.len() == 6, "packed search expects one codeword table");
                    bound.push(flags);
                }
                let cmd = queue.new_command_buffer();
                Metal::encode(
                    cmd,
                    pipeline,
                    &bound,
                    [] as [u32; 0],
                    MTLSize::new(n / 256, 1, 1),
                    256,
                );
                cmd.commit();
                cmd.wait_until_completed();
                super::command_status::completed(cmd, "trellis quantization")?;
                ensure!(!cancelled.load(Ordering::Relaxed), "conversion cancelled");
                // The completed buffer is shared, aligned and allocated for exactly this FP32 row count.
                let start = decoded.len();
                decoded.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(output.contents().cast::<f32>(), chunk.len())
                });
                states.extend(Metal::read(indices, chunk.len()));
                if let Some(fallback) = fallback {
                    // The completed shared buffer holds at least one u32 flag per tile of this launch.
                    let marks: Vec<u32> = unsafe {
                        std::slice::from_raw_parts(
                            flags.contents().cast::<u32>(),
                            chunk.len() / 256,
                        )
                    }
                    .to_vec();
                    ensure!(marks.iter().all(|m| *m <= 1), "invalid packed search flag");
                    let flagged: Vec<usize> = (0..marks.len()).filter(|t| marks[*t] == 1).collect();
                    if !flagged.is_empty() {
                        let mut again = Vec::new();
                        again.try_reserve_exact(flagged.len() * 256)?;
                        for tile in &flagged {
                            again.extend_from_slice(&chunk[tile * 256..(tile + 1) * 256]);
                        }
                        let (codebook, ported) = fallback;
                        let ported = match ported.get() {
                            Some(ported) => ported,
                            None => {
                                let built = Self::with_kernel(*k, *codebook, "ported")?;
                                ported.get_or_init(|| Box::new(built))
                            }
                        };
                        let (redone, restated) =
                            ported.quantize(&again, scratch_bytes, cancelled)?;
                        for (slot, tile) in flagged.iter().enumerate() {
                            let (to, from) = (start + tile * 256, slot * 256);
                            decoded[to..to + 256].copy_from_slice(&redone[from..from + 256]);
                            states[to..to + 256].copy_from_slice(&restated[from..from + 256]);
                        }
                        retried.set(retried.get() + flagged.len() as u64);
                    }
                }
                Ok(())
            })?;
        }
        ensure!(
            decoded.len() == values.len()
                && states.len() == values.len()
                && decoded.iter().all(|v| v.is_finite())
        );
        Ok((decoded, states))
    }
}

#[cfg(test)]
#[test]
fn conversion_validation_and_cancellation_reject_before_device_allocation() {
    let cancelled = AtomicBool::new(true);
    assert!(
        quantize_tiles(&[0.; 256], 4, Codebook::Default, 1 << 28, &cancelled)
            .unwrap_err()
            .to_string()
            .contains("cancelled")
    );
    let active = AtomicBool::new(false);
    for values in [&[][..], &[0.; 255], &[f32::NAN; 256], &[f32::INFINITY; 256]] {
        assert!(quantize_tiles(values, 4, Codebook::Default, 1 << 28, &active).is_err());
    }
}

#[cfg(test)]
#[test]
#[ignore = "needs an Apple GPU"]
fn packed_backpointers_match_the_ported_search_and_retry_saturated_tiles() {
    // Normal tiles, a constant tile, and tiles whose every path saturates the FP16 cost.
    let mut values = Vec::new();
    let mut seed = 0x2026_1203_u32;
    for tile in 0..24 {
        for _ in 0..256 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = (seed >> 8) as f32 / (1u32 << 24) as f32 * 2. - 1.;
            values.push(match tile {
                0 => 0.,
                1 | 2 => unit.signum() * 3.0e4,
                3 => unit * 250.,
                _ => unit * 2.,
            });
        }
    }
    let cancelled = AtomicBool::new(false);
    for (k, codebook) in [
        (2, Codebook::Mcg),
        (3, Codebook::Default),
        (4, Codebook::Mcg),
        (4, Codebook::Mul1),
    ] {
        let ported = TileQuantizer::with_kernel(k, codebook, "ported").unwrap();
        let packed = TileQuantizer::with_kernel(k, codebook, "packed").unwrap();
        // A budget of a few tiles per launch also exercises retries across launches.
        let budget = 516 * (1u64 << (16 - k)) * 5;
        let expected = ported.quantize(&values, budget, &cancelled).unwrap();
        let actual = packed.quantize(&values, budget, &cancelled).unwrap();
        assert_eq!(
            expected.0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            actual.0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "K{k} decoded"
        );
        assert_eq!(expected.1, actual.1, "K{k} states");
        assert_eq!(ported.retried_tiles(), 0);
        if codebook == Codebook::Mul1 && k == 4 {
            assert_eq!(
                packed.retried_tiles(),
                0,
                "K4/MUL1 keeps the original search"
            );
        } else {
            assert!(
                packed.retried_tiles() >= 2,
                "K{k} saturated tiles were not retried"
            );
        }
    }
}
