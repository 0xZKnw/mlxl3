use super::super::qwen4::B;
use super::*;
use half::f16;

const N: usize = 256;
const NE: usize = 2;

// Independent scalar oracle. Expand in the specified stream order and rotate with
// the signs of the explicit Sylvester matrix, instead of using the GPU butterfly.
fn h128(values: &[f64]) -> Vec<f64> {
    let mut dst = vec![0.; values.len()];
    for (x, y) in values
        .as_chunks::<128>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<128>().0.iter_mut())
    {
        for (i, out) in y.iter_mut().enumerate() {
            *out = x
                .iter()
                .enumerate()
                .map(|(j, &a)| if (i & j).count_ones() % 2 == 0 { a } else { -a })
                .sum::<f64>()
                / 128f64.sqrt();
        }
    }
    dst
}

fn codebook() -> Vec<f64> {
    let positive = (0u32..127)
        .map(|code| {
            let exponent = (code >> 3) as i32;
            if exponent == 0 {
                f64::from(code % 8) * 2f64.powi(-9)
            } else {
                (1. + f64::from(code % 8) / 8.) * 2f64.powi(exponent - 7)
            }
        })
        .collect::<Vec<_>>();
    (0u32..=u16::MAX as u32)
        .map(|s| {
            let word = s.wrapping_mul(0x83dc_d12d);
            let sum: u32 = word.to_le_bytes().iter().map(|&v| u32::from(v)).sum();
            let v = f64::from(
                f16::from_f32(((1024 + sum) as f32).mul_add(
                    f16::from_bits(0x1eee).to_f32(),
                    f16::from_bits(0xc931).to_f32(),
                ))
                .to_f32(),
            );
            let nearest = positive.partition_point(|&b| b < v.abs()).min(126);
            let lower = nearest.saturating_sub(1);
            let (lo, hi) = (v.abs() - positive[lower], positive[nearest] - v.abs());
            let index = if lo < hi || (lo == hi && lower % 2 == 0) {
                lower
            } else {
                nearest
            };
            positive[index].copysign(v)
        })
        .collect()
}

fn expand(codes: &[u8], input: usize, output: usize, down: bool, book: &[f64]) -> Vec<f64> {
    expand_rate(codes, input, output, down, book, Rate::K2)
}

fn expand_rate(
    codes: &[u8],
    input: usize,
    output: usize,
    down: bool,
    book: &[f64],
    rate: Rate,
) -> Vec<f64> {
    let tile_bytes = 16 * rate as usize;
    let bits = tile_bytes * 8;
    let (state_bits, vector) = if rate.paired() { (20, 2) } else { (16, 1) };
    assert_eq!(codes.len() * 256, input * output * tile_bytes);
    let mut w = vec![0.; input * output];
    for (which, tile) in codes.chunks_exact(tile_bytes).enumerate() {
        let (tr, tc) = if down {
            let unit = which / (output / 128 * 64);
            (
                unit * 8 + which / 8 % 8,
                (which / 64 % (output / 128)) * 8 + which % 8,
            )
        } else {
            let unit = which / (input / 16 * 8);
            ((which / 8) % (input / 16), unit * 8 + which % 8)
        };
        for s in 0..256 {
            let mut state = 0usize;
            for b in 0..state_bits {
                let bit = ((s / vector + 1) * bits * vector / 256 + bits - state_bits + b) % bits;
                let pos = ((bit / 16) ^ 1) * 2;
                let word = u16::from_le_bytes([tile[pos], tile[pos + 1]]);
                state = (state << 1) | usize::from((word >> (15 - bit % 16)) & 1);
            }
            let (t, j) = (s / 8, s % 8);
            let r = 2 * (t % 4) + (j & 1) + 8 * ((j >> 1) & 1);
            let c = t / 4 + 8 * (j / 4);
            w[(tr * 16 + r) * output + tc * 16 + c] = if rate.paired() {
                let a = (state as u32).wrapping_mul(0x13755ec1).to_le_bytes();
                let b = (state as u32).wrapping_mul(0xf8d9b559).to_le_bytes();
                let (lo, hi) = if s % 2 == 0 { (a, b) } else { (b, a) };
                let sum = [lo[0], lo[1], hi[2], hi[3]]
                    .into_iter()
                    .map(i32::from)
                    .sum::<i32>();
                f64::from((sum - 510) as f32 * f16::from_bits(0x1eee).to_f32())
            } else {
                book[state]
            };
        }
    }
    w
}

fn linear(x: &[f64], w: &[f64], input_scale: &[f64], output_scale: &[f64]) -> Vec<f64> {
    let x = h128(
        &x.iter()
            .zip(input_scale)
            .map(|(a, b)| a * b)
            .collect::<Vec<_>>(),
    );
    let output = output_scale.len();
    assert_eq!(w.len(), x.len() * output);
    let mut dot = vec![0.; output];
    for (row, &v) in w.chunks_exact(output).zip(&x) {
        for (sum, &weight) in dot.iter_mut().zip(row) {
            *sum += v * weight;
        }
    }
    h128(&dot)
        .into_iter()
        .zip(output_scale)
        .map(|(a, b)| a * b)
        .collect()
}

#[test]
#[ignore = "requires a physical Apple GPU"]
fn qwen4_k2_routed_experts_match_independent_scalar() -> Result<()> {
    routed_oracle([Rate::K2; 2])
}
#[test]
#[ignore = "requires a physical Apple GPU"]
fn qwen4_multirate_routed_experts_match_independent_scalar() -> Result<()> {
    for pair in [
        [Rate::K2, Rate::K3],
        [Rate::K3; 2],
        [Rate::K4; 2],
        [Rate::K45; 2],
    ] {
        routed_oracle(pair)?;
    }
    Ok(())
}
fn routed_oracle(pair: [Rate; 2]) -> Result<()> {
    let mut seed = 86u32;
    let mut gen_codes = |r: Rate| {
        (0..NE * N * N * r as usize / 16)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            })
            .collect::<Vec<_>>()
    };
    let rates = [pair[0], pair[0], pair[1]];
    let raw = rates.map(&mut gen_codes);
    let book = codebook();
    let mats = raw
        .each_ref()
        .into_iter()
        .enumerate()
        .map(|(p, r)| {
            r.chunks_exact(N * N * rates[p] as usize / 16)
                .map(|c| expand_rate(c, N, N, p == 2, &book, rates[p]))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let as_array = |v: &[f64], shape: &[i32]| -> Result<Array> {
        Array::from_f32(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), shape)
    };
    let signs = |stride| {
        (0..N)
            .map(|i| if (i * stride) % 7 < 3 { 1. } else { -1. })
            .collect::<Vec<_>>()
    };
    let (sin, sout) = (signs(3), signs(2));
    let scales = |n, seed: usize| {
        (0..NE * n)
            .map(|i| ((i * 5 + seed) % 7 + 1) as f64 / 32.)
            .collect::<Vec<_>>()
    };
    let blocks = [scales(2, 1), scales(2, 2), scales(2, 3)];
    let chans = [scales(N, 4), scales(N, 5), scales(N, 6)];
    let load = |v: &Vec<f64>, n| as_array(v, &[NE as i32, n])?.astype(Dtype::Float16);
    let mut bank = Experts {
        kernel: KernelShape::for_rates(N as i32, N as i32, NE as i32, 2, false, pair),
        weights: raw
            .each_ref()
            .map(|r| Array::from_bytes(r, &[r.len() as i32], Dtype::UInt8))
            .into_iter()
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .ok()
            .unwrap(),
        input_sign: as_array(&sin, &[N as i32])?,
        output_sign: as_array(&sout, &[N as i32])?,
        gate_block: load(&blocks[0], 2)?,
        up_block: load(&blocks[1], 2)?,
        down_block: load(&blocks[2], 2)?,
        gate_scale: load(&chans[0], N as i32)?,
        up_scale: load(&chans[1], N as i32)?,
        down_scale: load(&chans[2], N as i32)?,
    };
    let x = (0..3 * N)
        .map(|i| ((i % 31) as f64 - 15.) / 64.)
        .collect::<Vec<_>>();
    let ids = [1, 0, 0, 1, 1, 1];
    let scores = [0.25, 0.75, 0.5, 0.5, 0.125, 0.875];
    let mut expected = vec![0f64; 3 * N];
    for row in 0..3 {
        for pick in 0..2 {
            let e = ids[row * 2 + pick] as usize;
            let in_scale = |p: usize| {
                (0..N)
                    .map(|i| sin[i] * blocks[p][e * 2 + i / 128])
                    .collect::<Vec<_>>()
            };
            let gateup = |p: usize| {
                linear(
                    &x[row * N..(row + 1) * N],
                    &mats[p][e],
                    &in_scale(p),
                    &chans[p][e * N..(e + 1) * N],
                )
            };
            let mid = gateup(0)
                .into_iter()
                .zip(gateup(1))
                .map(|(g, u)| g / (1. + (-g).exp()) * u)
                .collect::<Vec<_>>();
            let out_scale = (0..N)
                .map(|o| sout[o] * blocks[2][e * 2 + o / 128])
                .collect::<Vec<_>>();
            let down = linear(&mid, &mats[2][e], &chans[2][e * N..(e + 1) * N], &out_scale);
            for (o, &v) in down.iter().enumerate() {
                expected[row * N + o] += scores[row * 2 + pick] * v;
            }
        }
    }
    let (x, ids, scores) = (
        as_array(&x, &[3, N as i32])?,
        Array::from_i32(&ids, &[3, 2])?,
        as_array(&scores, &[3, 2])?,
    );
    let got = bank.forward(&x, &ids, &scores)?.to_f16_bits()?;
    assert_eq!(got.len(), expected.len());
    assert!(expected.iter().any(|a| a.abs() > 0.0002));
    for (i, (&actual, &want)) in got.iter().zip(&expected).enumerate() {
        let (actual, want) = (
            f16::from_bits(actual).to_f32(),
            f16::from_f64(want).to_f32(),
        );
        assert!(
            actual.is_finite() && (actual - want).abs() <= 2e-5 + 2e-5 * want.abs(),
            "routed output {i}: {actual} vs {want}"
        );
    }
    if pair != [Rate::K2; 2] {
        return Ok(());
    }
    for mode in [Routing::Group4, Routing::Segmented16, Routing::Panel16] {
        assert_eq!(
            got,
            bank.routed_as(&x, &ids, &scores, mode, Dtype::Float16)?
                .to_f16_bits()?
        );
    }
    // Cross both a full 16-route descriptor and a short tail. Signed and
    // oversized IDs must contribute zero, even when sorted at the end.
    let rows = 21;
    let many_x = Array::from_f32(
        &(0..rows * N)
            .map(|i| ((i * 3 % 67) as f32 - 33.) / 64.)
            .collect::<Vec<_>>(),
        &[rows as i32, N as i32],
    )?;
    let mut many_ids = vec![0i32; rows * 2];
    for (i, id) in many_ids.iter_mut().enumerate() {
        *id = match i % 13 {
            7 => -1,
            10 => 256,
            2 | 4 => 1,
            _ => 0,
        };
    }
    let many_ids = Array::from_i32(&many_ids, &[rows as i32, 2])?;
    let many_scores = Array::from_f32(&vec![0.5; rows * 2], &[rows as i32, 2])?;
    let raw = |mode| -> Result<Vec<u32>> {
        Ok(bank
            .routed_as(&many_x, &many_ids, &many_scores, mode, Dtype::Float32)?
            .to_f32()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    };
    let scalar = raw(Routing::Single)?;
    assert_eq!(scalar.len(), rows * N);
    assert!(scalar.iter().all(|&b| f32::from_bits(b).is_finite()));
    assert!(scalar.iter().any(|&b| f32::from_bits(b).abs() > 0.0002));
    assert_eq!(scalar, raw(Routing::Group4)?);
    assert_eq!(scalar, raw(Routing::Segmented16)?);
    assert_eq!(scalar, raw(Routing::Panel16)?);
    assert_eq!(
        bank.forward(&many_x, &many_ids, &many_scores)?
            .to_f16_bits()?,
        scalar
            .iter()
            .map(|&b| f16::from_f32(f32::from_bits(b)).to_bits())
            .collect::<Vec<_>>()
    );
    bank.kernel = KernelShape::new(N as i32, N as i32, NE as i32, 2, true);
    assert_eq!(got, bank.forward(&x, &ids, &scores)?.to_f16_bits()?);
    Ok(())
}

#[test]
#[ignore = "requires a physical Apple GPU and TRELLIS_QWEN4_EXLR8_MODEL (Kindling small K2)"]
fn qwen4_k2_checkpoint_routed_experts_match_scalar() -> Result<()> {
    use crate::checkpoint::{TensorInfo, inspect, read_header};
    use std::{os::unix::fs::FileExt, path::PathBuf};
    fn part(t: &TensorInfo, row: usize, count: usize, elem: usize) -> Result<Vec<u8>> {
        let (file, start) = t.source()?;
        let n = count.checked_mul(elem).context("oracle length")?;
        let offset = row.checked_mul(n).context("oracle offset")?;
        ensure!(
            offset + n <= (t.data_offsets[1] - t.data_offsets[0]) as usize,
            "oracle slice outside tensor"
        );
        let mut bytes = vec![0; n];
        file.read_exact_at(&mut bytes, start + offset as u64)?;
        Ok(bytes)
    }
    let path = PathBuf::from(
        std::env::var_os("TRELLIS_QWEN4_EXLR8_MODEL").context("set TRELLIS_QWEN4_EXLR8_MODEL")?,
    );
    let c = inspect(&path)?;
    let mut bank = Experts::load(&c, "model.language_model.layers.0.mlp.experts")?;
    // Read the file namespace independently. Using the full-file absolute index
    // here catches swapped unit axes or a loader that ignores the manifest overlay.
    let weights = std::fs::File::open(path.join("experts/exlr8-layer-000.k2.safetensors"))?;
    let index = read_header(&path.join("experts/exlr8-layer-000.index.safetensors"))?;
    let manifest = read_header(&path.join("manifests/exlr8-manifest-k2.safetensors"))?;
    let get_sign = |name: &str| -> Result<Vec<f64>> {
        Ok(index[name]
            .read_bytes()?
            .iter()
            .map(|&b| f64::from(b as i8))
            .collect())
    };
    let (sin, sout) = (get_sign("signs.in")?, get_sign("signs.out")?);
    let side = |name: &str, e: usize, n: usize| -> Result<Vec<f64>> {
        let b = part(&manifest[&format!("experts.L000.k2.{name}")], e, n, 2)?;
        Ok(b.as_chunks::<2>()
            .0
            .iter()
            .map(|word| f16::from_bits(u16::from_le_bytes(*word)).to_f64())
            .collect())
    };
    let book = codebook();
    let x = (0..2 * H)
        .map(|i| ((i.wrapping_mul(7) % 67) as f64 - 33.) / 32.)
        .collect::<Vec<_>>();
    let ids = [
        0, 37, 255, 37, 0, 255, 37, 255, 255, 0, 37, 0, 37, 255, 0, 37,
    ];
    let scores = [
        1., 2., 3., 4., 5., 6., 7., 4., 4., 1., 7., 3., 6., 2., 4., 5.,
    ]
    .map(|s| s / 32.);
    let mut expected = vec![0.; 2 * H];
    for e in [0, 37, 255] {
        let offsets = part(&index["k2.index"], e, 3 * U * 2, 8)?;
        let matrix = |p: usize, input, output| -> Result<Vec<f64>> {
            let mut raw = Vec::new();
            for h in 0..U {
                let i = (p * U + h) * 16;
                let offset = u64::from_le_bytes(offsets[i..i + 8].try_into()?);
                let length =
                    usize::try_from(u64::from_le_bytes(offsets[i + 8..i + 16].try_into()?))?;
                ensure!(length == B, "unexpected oracle unit length");
                let start = raw.len();
                raw.resize(start + length, 0);
                weights.read_exact_at(&mut raw[start..], offset)?;
            }
            Ok(expand(&raw, input, output, p == 2, &book))
        };
        let hidden_side = |p: &str, sign: &[f64]| -> Result<Vec<f64>> {
            let scale = side(p, e, H / 128)?;
            Ok(sign
                .iter()
                .enumerate()
                .map(|(i, &s)| s * scale[i / 128])
                .collect())
        };
        let gate = matrix(0, H, I)?;
        let up = matrix(1, H, I)?;
        let down = matrix(2, I, H)?;
        let (gu, gv) = (hidden_side("gate.su_block", &sin)?, side("gate.svh", e, I)?);
        let (uu, uv) = (hidden_side("up.su_block", &sin)?, side("up.svh", e, I)?);
        let (du, dv) = (
            side("down.suh", e, I)?,
            hidden_side("down.sv_block", &sout)?,
        );
        for row in 0..2 {
            let a = linear(&x[row * H..(row + 1) * H], &gate, &gu, &gv);
            let b = linear(&x[row * H..(row + 1) * H], &up, &uu, &uv);
            let mid = a
                .into_iter()
                .zip(b)
                .map(|(g, u)| g / (1. + (-g).exp()) * u)
                .collect::<Vec<_>>();
            let y = linear(&mid, &down, &du, &dv);
            let sum = f64::from(
                scores[row * 8..(row + 1) * 8]
                    .iter()
                    .zip(&ids[row * 8..(row + 1) * 8])
                    .filter(|&(_, &id)| id == e as u32)
                    .map(|(&w, _)| w)
                    .sum::<f32>(),
            );
            for (dst, val) in expected[row * H..(row + 1) * H].iter_mut().zip(y) {
                *dst += sum * val;
            }
        }
    }
    let x = Array::from_f32(
        &x.iter().map(|&a| a as f32).collect::<Vec<_>>(),
        &[2, H as i32],
    )?;
    let ids = Array::from_u32(&ids, &[2, 8])?;
    let scores = Array::from_f32(&scores, &[2, 8])?;
    bank.kernel = KernelShape::new(H as i32, I as i32, E as i32, 8, false);
    let got = bank.forward(&x, &ids, &scores)?.to_f16_bits()?;
    assert_eq!(got.len(), 2 * H);
    assert!(expected.iter().all(|v| v.is_finite()) && expected.iter().any(|v| v.abs() > 1e-4));
    let raw = bank
        .routed_as(&x, &ids, &scores, Routing::Single, Dtype::Float32)?
        .to_f32()?;
    assert_eq!(raw.len(), expected.len());
    let mut max_error = 0f64;
    let mut half_differences = 0;
    for (i, ((&bits, &actual), &want)) in got.iter().zip(&raw).zip(&expected).enumerate() {
        let error = (f64::from(actual) - want).abs();
        assert!(
            actual.is_finite() && error <= 2e-5 + 2e-5 * want.abs(),
            "actual Qwen4 K2 route {i}: {actual} vs {want}, abs {error}"
        );
        assert_eq!(
            bits,
            f16::from_f32(actual).to_bits(),
            "final FP16 cast at {i}"
        );
        half_differences += usize::from(bits != f16::from_f64(want).to_bits());
        max_error = max_error.max(error);
    }
    let as_bits = |x: Vec<f32>| x.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let raw = as_bits(raw);
    // Test the production M=1 entry and the four-column kernel against the
    // two independently expanded rows, including the final FP16 conversion.
    for row in 0..2 {
        let input = x.slice(0, row, row + 1)?;
        let picks = ids.slice(0, row, row + 1)?;
        let weights = scores.slice(0, row, row + 1)?;
        let start = row as usize * H;
        assert_eq!(
            as_bits(
                bank.routed_as(&input, &picks, &weights, Routing::Decode4, Dtype::Float32)?
                    .to_f32()?
            ),
            raw[start..start + H],
        );
        assert_eq!(
            bank.routed_as(&input, &picks, &weights, Routing::Decode4, Dtype::Float16)?
                .to_f16_bits()?,
            got[start..start + H],
        );
        assert_eq!(
            bank.forward(&input, &picks, &weights)?.to_f16_bits()?,
            got[start..start + H]
        );
    }
    let input = x.slice(0, 0, 1)?;
    let weights = scores.slice(0, 0, 1)?;
    for picks in [
        [0, 1, 2, 3, 5, 37, 128, 255],
        [-1, 256, 255, 0, 37, 0, 37, i32::MAX],
        [-1; 8],
    ] {
        let invalid = picks == [-1; 8];
        let picks = Array::from_i32(&picks, &[1, 8])?;
        let baseline = bank
            .routed_as(&input, &picks, &weights, Routing::Single, Dtype::Float32)?
            .to_f32()?;
        let candidate = bank
            .routed_as(&input, &picks, &weights, Routing::Decode4, Dtype::Float32)?
            .to_f32()?;
        assert_eq!(candidate.len(), H);
        assert!(candidate.iter().all(|v| v.is_finite()));
        assert_eq!(candidate.iter().all(|&v| v == 0.), invalid);
        assert_eq!(as_bits(candidate), as_bits(baseline));
    }
    for mode in [Routing::Group4, Routing::Segmented16, Routing::Panel16] {
        assert_eq!(
            got,
            bank.routed_as(&x, &ids, &scores, mode, Dtype::Float16)?
                .to_f16_bits()?
        );
        assert_eq!(
            raw,
            as_bits(
                bank.routed_as(&x, &ids, &scores, mode, Dtype::Float32)?
                    .to_f32()?
            )
        );
    }
    bank.kernel = KernelShape::new(H as i32, I as i32, E as i32, 8, true);
    assert_eq!(got, bank.forward(&x, &ids, &scores)?.to_f16_bits()?);
    assert_eq!(
        raw,
        as_bits(
            bank.routed_as(&x, &ids, &scores, Routing::Single, Dtype::Float32)?
                .to_f32()?
        )
    );
    eprintln!(
        "Qwen4 K2 L0, 3 experts and 2x8 routes, {} finite outputs, max abs error {max_error} before FP16 vs FP64, {half_differences} final half-rounding differences vs FP64",
        got.len()
    );
    Ok(())
}

#[test]
#[ignore = "requires a physical Apple GPU"]
fn qwen4_k2_p0_mul1_all_states_match_e4m3() -> Result<()> {
    let states = Array::from_u32(&(0..65536).collect::<Vec<_>>(), &[65536])?;
    let mut outputs = metal_kernel(
        "q4_exlr8_check_mul1_and_table_all_states",
        &["states"],
        &["out", "table"],
        &panel_header(include_str!("../../../../shaders/q4_exlr8_pair.h")),
        "uint i = thread_position_in_grid.x; out[i] = q4_exlr8_mul1(states[i]); table[i] = float(q4_panel_value(states[i]));",
        &[&states],
        &[vec![65536], vec![65536]],
        &[Dtype::Float32, Dtype::Float32],
        [65536, 1, 1],
        [128, 1, 1],
    )?;
    let expected = codebook();
    assert_eq!(outputs.len(), 2);
    for output in outputs.drain(..) {
        let actual = output.to_f32()?;
        assert_eq!(actual.len(), 65536);
        for (state, (actual, &expected)) in actual.into_iter().zip(&expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                (expected as f32).to_bits(),
                "state {state}"
            );
        }
    }
    Ok(())
}
