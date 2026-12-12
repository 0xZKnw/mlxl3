//! Qwen4 routes one activation through eight mixed-rate FITQ experts. The gate/up
//! rotations share their signs and A8 scale. The down rotations belong to the expert.
use super::{Kind, Spec, qwen4_route_grid};
use crate::{
    array::{Array, Dtype, metal_kernel},
    checkpoint::{Checkpoint, TensorInfo},
};
use anyhow::{Context, Result, ensure};

const EXPERTS: usize = 256;
const TOP: i32 = 8;
const MODEL: usize = 2048;
const INNER: usize = 512;
const CODEC: &str = include_str!("../../../shaders/fitq.h");
const INDEX: &str = include_str!("../../../shaders/q4_fitq_index.h");
const DOT_HEADER: &str = include_str!("../../../shaders/q4_fitq_experts.h");
const DOT: &str = include_str!("../../../shaders/q4_fitq_experts.metal");
const MPP_HEADER: &str = include_str!("../../../shaders/q4_fitq_experts_mpp.h");
const MPP: &str = include_str!("../../../shaders/q4_fitq_experts_mpp.metal");
const A8: &str = include_str!("../../../shaders/q4_fitq_a8.metal");
const SIGNS: &str = r#"
    uint k=thread_position_in_grid.x, row=thread_position_in_grid.y;
#if PER_EXPERT
    uint e=uint(ids[row]);
    if(e>=EXPERTS) { y[size_t(row)*WIDTH+k]=0.f; return; }
#else
    uint e=0;
#endif
    bool neg=(signs[(e*WIDTH+k)/32] >> (k%32)) & 1u;
    float a=float(x[size_t(row)*WIDTH+k]);
    y[size_t(row)*WIDTH+k]=neg ? -a : a;
"#;

struct Bank {
    input: usize,
    output: usize,
    input_block: i32,
    shared_input: bool,
    streams: Array,
    scales: Array,
    input_signs: Array,
    output_signs: Array,
    descriptors: Array,
}

struct Activation {
    quant: Array,
    scale: Array,
    sums: Array,
}

pub(crate) struct Experts {
    gate_up: Bank,
    down: Bank,
}

fn get<'a>(c: &'a Checkpoint, prefix: &str, part: &str) -> Result<&'a TensorInfo> {
    c.tensors
        .get(&format!("{prefix}.fitq_{part}"))
        .with_context(|| format!("missing {prefix}.fitq_{part}"))
}

fn matches_profile(s: Spec, input: usize, output: usize, rot_in: usize) -> bool {
    s.kind == Kind::Packed
        && s.valid()
        && s.a8
        && s.input == input
        && s.output == output
        && s.rot_in == rot_in
        && s.rot_out == 128
}

impl Bank {
    fn load(
        c: &Checkpoint,
        prefix: &str,
        projection: &str,
        input: usize,
        output: usize,
        rot_in: usize,
        shared_input: bool,
    ) -> Result<Self> {
        let mut streams = Vec::new();
        let mut scales = Vec::with_capacity(EXPERTS * output * 2);
        let mut input_signs = Vec::new();
        let mut output_signs = Vec::with_capacity(EXPERTS * output / 8);
        let mut descriptors = Vec::with_capacity(EXPERTS * 3);
        let mut common_source = None;
        for id in 0..EXPERTS {
            let p = format!("{prefix}.{id}.{projection}");
            let spec = c
                .fitq(&p)
                .with_context(|| format!("missing FITQ expert {p}"))?;
            ensure!(
                matches_profile(spec, input, output, rot_in),
                "unsupported FITQ Qwen4 layout in {p}"
            );
            descriptors.extend_from_slice(&[
                u32::try_from(streams.len() / 4)?,
                spec.code as u32,
                spec.unit.to_bits(),
            ]);
            let data = get(c, &p, "streams")?;
            ensure!(
                data.dtype == "U32" && data.shape == [input / 16 * (output / 16), spec.words()],
                "invalid FITQ stream {p}"
            );
            streams.extend_from_slice(&data.read_bytes()?);
            let part = |name: &str, width: usize, dtype: &str| -> Result<&TensorInfo> {
                let t = get(c, &p, name)?;
                ensure!(
                    t.dtype == dtype && t.shape == [width],
                    "invalid {p}.fitq_{name}"
                );
                Ok(t)
            };
            scales.extend_from_slice(&part("s_row", output, "F16")?.read_bytes()?);
            output_signs.extend_from_slice(&part("sign_out", output / 32, "U32")?.read_bytes()?);
            let sign = part("sign_in", input / 32, "U32")?;
            if shared_input {
                let identity = (&sign.file, sign.payload_offset, sign.data_offsets);
                if let Some(first) = common_source {
                    ensure!(
                        first == identity,
                        "FITQ experts must share gate/up input signs: {p}"
                    );
                    continue;
                }
                common_source = Some(identity);
            }
            input_signs.extend_from_slice(&sign.read_bytes()?);
        }
        let upload = |bytes: Vec<u8>, dtype: Dtype| {
            let n = i32::try_from(bytes.len() / dtype.item_size())?;
            Array::from_bytes(&bytes, &[n], dtype)
        };
        Ok(Self {
            input,
            output,
            input_block: rot_in as i32,
            shared_input,
            streams: upload(streams, Dtype::UInt32)?,
            scales: upload(scales, Dtype::Float16)?,
            input_signs: upload(input_signs, Dtype::UInt32)?,
            output_signs: upload(output_signs, Dtype::UInt32)?,
            descriptors: Array::from_u32(&descriptors, &[EXPERTS as i32, 3])?,
        })
    }

    fn signs(&self, x: &Array, ids: &Array, input: bool) -> Result<Array> {
        let width = if input { self.input } else { self.output } as i32;
        let n = x.shape()[0];
        let packed = if input {
            &self.input_signs
        } else {
            &self.output_signs
        };
        let per_expert = u8::from(!input || !self.shared_input);
        let header = format!(
            "#define WIDTH {width}u\n#define EXPERTS {EXPERTS}u\n#define PER_EXPERT {per_expert}\n"
        );
        Ok(metal_kernel(
            &format!("trellis_q4_fitq_sign_w{width}_e{per_expert}"),
            &["x", "ids", "signs"],
            &["y"],
            &header,
            SIGNS,
            &[x, ids, packed],
            &[vec![n, width]],
            &[Dtype::Float32],
            [width, n, 1],
            [32, 1, 1],
        )?
        .remove(0))
    }

    fn prepare(&self, x: &Array, ids: &Array) -> Result<Activation> {
        let n = x.shape()[0];
        let width = self.input as i32;
        let v = self
            .signs(x, ids, true)?
            .reshape(&[-1, self.input_block])?
            .hadamard_transform(None)?
            .reshape(&[n, width])?;
        let header = format!("#define WIDTH {width}u\n");
        let arrays = metal_kernel(
            &format!("trellis_q4_fitq_quantize_w{width}"),
            &["x"],
            &["quant", "scale", "sums"],
            &header,
            A8,
            &[&v],
            &[vec![n, width], vec![n], vec![n]],
            &[Dtype::Int8, Dtype::Float32, Dtype::Int32],
            [32, n, 1],
            [32, 1, 1],
        )?;
        let [quant, scale, sums] = arrays
            .try_into()
            .map_err(|_| anyhow::anyhow!("FITQ A8 output count"))?;
        Ok(Activation { quant, scale, sums })
    }

    fn dot_simd(
        &self,
        a: &Activation,
        ids: &Array,
        order: &Array,
        group: i32,
        tiles: i32,
    ) -> Result<Array> {
        let n = ids.shape()[0];
        let width = self.output as i32;
        let repeat = if self.shared_input { TOP } else { 1 };
        let header = format!(
            "#define IN {}u\n#define OUT {width}u\n#define EXPERTS {EXPERTS}u\n#define GROUP {group}\n#define X_REPEAT {repeat}u\n#define FITQ_ONLY_QUADS\n{CODEC}\n{INDEX}\n{DOT_HEADER}",
            self.input
        );
        Ok(metal_kernel(
            &format!("trellis_q4_fitq_routed_k{}_g{group}", self.input),
            &[
                "x", "xscale", "xsum", "ids", "order", "packed", "desc", "scale",
            ],
            &["y"],
            &header,
            DOT,
            &[
                &a.quant,
                &a.scale,
                &a.sums,
                ids,
                order,
                &self.streams,
                &self.descriptors,
                &self.scales,
            ],
            &[vec![n, width]],
            &[Dtype::Float32],
            [32, width, tiles],
            [32, 1, 1],
        )?
        .remove(0))
    }

    fn dot_mpp(&self, a: &Activation, order: &Array, plan: &Array) -> Result<Array> {
        let width = self.output as i32;
        let repeat = if self.shared_input { TOP } else { 1 };
        let header = format!(
            "#define IN {}u\n#define OUT {width}u\n#define EXPERTS {EXPERTS}u\n#define X_REPEAT {repeat}u\n#define FITQ_ONLY_QUADS\n{CODEC}\n{INDEX}\n{DOT_HEADER}\n{MPP_HEADER}",
            self.input
        );
        Ok(metal_kernel(
            &format!("trellis_q4_fitq_mpp_k{}_n{width}_r{repeat}", self.input),
            &[
                "x", "xscale", "xsum", "order", "plan", "packed", "desc", "scale",
            ],
            &["y"],
            &header,
            MPP,
            &[
                &a.quant,
                &a.scale,
                &a.sums,
                order,
                plan,
                &self.streams,
                &self.descriptors,
                &self.scales,
            ],
            &[vec![order.shape()[0], width]],
            &[Dtype::Float32],
            [128, width / 64, plan.shape()[0]],
            [128, 1, 1],
        )?
        .remove(0))
    }

    fn project(
        &self,
        x: &Array,
        ids: &Array,
        order: &Array,
        group: i32,
        tiles: i32,
        plan: Option<&Array>,
    ) -> Result<Array> {
        let a = self.prepare(x, ids)?;
        let n = ids.shape()[0];
        let width = self.output as i32;
        let y = match plan {
            Some(plan) => self.dot_mpp(&a, order, plan)?,
            None => self.dot_simd(&a, ids, order, group, tiles)?,
        };
        let y = y
            .reshape(&[-1, 128])?
            .hadamard_transform(None)?
            .reshape(&[n, width])?;
        self.signs(&y, ids, false)
    }
}

// Native int8 and int4 tensors arrived together in macOS 26.4.
// M5 alone (or the 26.3 cooperative-input bit) does not guarantee this API.
fn supports_integer_mpp() -> Result<bool> {
    Ok(crate::array::supports_packed_dflash_q4()? && crate::array::is_m5_gpu()?)
}

impl Experts {
    pub(crate) fn load(c: &Checkpoint, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate_up: Bank::load(c, prefix, "gate_up", MODEL, 2 * INNER, 2048, true)?,
            down: Bank::load(c, prefix, "down", INNER, MODEL, 256, false)?,
        })
    }

    pub(crate) fn forward(&self, x: &Array, ids: &Array, scores: &Array) -> Result<Array> {
        self.forward_impl(x, ids, scores, crate::trellis::q4_fast_path())
    }

    fn forward_impl(&self, x: &Array, ids: &Array, scores: &Array, sorting: bool) -> Result<Array> {
        let rows = *x.shape().first().context("missing FITQ route rows")?;
        let (slots, group, tiles) =
            qwen4_route_grid(rows, sorting).context("invalid FITQ route count")?;
        ensure!(
            x.shape() == [rows, MODEL as i32]
                && ids.shape() == [rows, TOP]
                && scores.shape() == ids.shape()
                && matches!(ids.dtype(), Dtype::Int32 | Dtype::UInt32)
                && matches!(x.dtype(), Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32)
                && matches!(
                    scores.dtype(),
                    Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32
                ),
            "invalid FITQ Qwen4 routed inputs"
        );
        let ids = ids.reshape(&[slots])?.view(Dtype::UInt32)?;
        let order = if group > 1 {
            ids.argsort()?
        } else {
            ids.clone()
        };
        let plan = if group > 1 && crate::trellis::p0_enabled() && supports_integer_mpp()? {
            Some(crate::trellis::route_tiles_16(&ids, &order)?)
        } else {
            None
        };
        let gu = self
            .gate_up
            .project(x, &ids, &order, group, tiles, plan.as_ref())?
            .astype(Dtype::BFloat16)?;
        let gate = gu
            .slice(1, 0, INNER as i32)?
            .astype(Dtype::Float32)?
            .silu()?
            .astype(Dtype::BFloat16)?;
        let inner = gate.mul(&gu.slice(1, INNER as i32, 2 * INNER as i32)?)?;
        let down = self
            .down
            .project(&inner, &ids, &order, group, tiles, plan.as_ref())?
            .astype(Dtype::BFloat16)?;
        down.reshape(&[rows, TOP, MODEL as i32])?
            .astype(Dtype::Float32)?
            .mul(&scores.astype(Dtype::Float32)?.reshape(&[rows, TOP, 1])?)?
            .sum(1, false)?
            .astype(Dtype::Float16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitq_mpp_rejects_older_metal_runtimes() -> Result<()> {
        for flags in [0, crate::metal_capabilities::COOPERATIVE_INPUTS, !3u32] {
            assert!(!crate::array::with_metal_os_for_test(
                flags,
                supports_integer_mpp
            )?);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an Apple M5 for integer Metal tensor operations"]
    fn fitq_mpp_all_codes_route_tails_match_legacy() -> Result<()> {
        ensure!(supports_integer_mpp()?, "M5 and macOS 26.4+ required");
        // Two K panels, two N panels and both gate/up and down indexing. The
        // eight segment lengths include empty descriptor padding and invalid IDs.
        const WIDTH: usize = 128;
        let counts = [1, 3, 7, 15, 16, 17, 31, 6];
        let sorted: Vec<u32> = counts
            .into_iter()
            .enumerate()
            .flat_map(|(e, count)| {
                std::iter::repeat_n(if e == 7 { u32::MAX } else { e as u32 }, count)
            })
            .collect();
        let routes: Vec<_> = (0..sorted.len())
            .map(|i| sorted[(35 * i) % sorted.len()])
            .collect();
        let slots = routes.len() as i32;
        let ids = Array::from_u32(&routes, &[slots])?;
        let order = ids.argsort()?;
        let plan = crate::trellis::route_tiles_16(&ids, &order)?;

        // Random-looking independent packed words, including ring wrap and refinement bits.
        // For expert 0 every decoded byte is zero (t2) so its dot has a second, closed-form oracle.
        let mut streams = vec![0x4a9d_27b5u32];
        let mut desc = vec![0u32; EXPERTS * 3];
        let mut word = 0x1524_7577u32;
        for (code, words) in [16, 20, 24, 28, 32, 40, 48].into_iter().enumerate() {
            desc[3 * code] = streams.len() as u32;
            desc[3 * code + 1] = code as u32;
            desc[3 * code + 2] = 0.125f32.to_bits();
            for _ in 0..(WIDTH / 16).pow(2) * words {
                word ^= word << 13;
                word ^= word >> 17;
                word ^= word << 5;
                streams.push(if code == 0 { 0 } else { word });
            }
        }
        let scales: Vec<_> = (0..EXPERTS * WIDTH)
            .map(|i| 1.0 + (i % 7) as f32 * 0.25)
            .collect();
        let mut bank = Bank {
            input: WIDTH,
            output: WIDTH,
            input_block: WIDTH as i32,
            shared_input: false,
            streams: Array::from_u32(&streams, &[streams.len() as i32])?,
            descriptors: Array::from_u32(&desc, &[EXPERTS as i32, 3])?,
            scales: Array::from_f32(&scales, &[scales.len() as i32])?.astype(Dtype::Float16)?,
            input_signs: Array::zeros_dtype(&[1], Dtype::UInt32)?,
            output_signs: Array::zeros_dtype(&[1], Dtype::UInt32)?,
        };
        for shared in [false, true] {
            bank.shared_input = shared;
            let repeat = if shared { TOP as usize } else { 1 };
            let rows = routes.len() / repeat;
            let values: Vec<_> = (0..rows * WIDTH)
                .map(|i| (((i * 43 + i / WIDTH * 13 + 19) % 255) as i32 - 127) as i8 as u8)
                .collect();
            let sums: Vec<i32> = values
                .as_chunks::<WIDTH>()
                .0
                .iter()
                .map(|row| row.iter().map(|&v| i32::from(v as i8)).sum())
                .collect();
            let a = Activation {
                quant: Array::from_bytes(&values, &[rows as i32, WIDTH as i32], Dtype::Int8)?,
                sums: Array::from_i32(&sums, &[rows as i32])?,
                scale: Array::from_f32(&vec![0.25; rows], &[rows as i32])?,
            };
            let reference = bank.dot_simd(&a, &ids, &order, 4, slots / 4)?.to_f32()?;
            let actual = bank.dot_mpp(&a, &order, &plan)?.to_f32()?;
            assert_eq!(actual.len(), routes.len() * WIDTH);
            assert_eq!(actual.len(), reference.len());
            assert!(actual.iter().any(|&v| v.abs() > 0.5));
            for (i, (&x, &y)) in actual.iter().zip(&reference).enumerate() {
                assert!(x.is_finite());
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "MPP raw dot at {i}, shared={shared}"
                );
                match routes[i / WIDTH] {
                    u32::MAX => assert_eq!(x, 0.0),
                    0 => {
                        let sum = sums[i / WIDTH / repeat] as f32;
                        let expected =
                            ((-sum * (32347.0 / 256.0)) * 0.25 * 0.125) * scales[i % WIDTH];
                        assert_eq!(x, expected, "zero-stream t2 oracle");
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires M5, Morrowmake 3.20 v1.0.2 and native/tests/fitq_expert_oracle.py output"]
    fn real_qwen4_routes_match_reference() -> Result<()> {
        let model = std::env::var_os("TRELLIS_TEST_FITQ_MODEL")
            .context("set TRELLIS_TEST_FITQ_MODEL to the Qwen4 model folder")?;
        let oracle = std::env::var_os("TRELLIS_TEST_FITQ_ORACLE")
            .context("set TRELLIS_TEST_FITQ_ORACLE to the generated float32 oracle")?;
        let bytes = std::fs::read(oracle)?;
        ensure!(bytes.len() == 33 * MODEL * 4, "bad Qwen4 oracle size");
        let expected = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect::<Vec<_>>();
        ensure!(
            expected.iter().all(|v| v.is_finite()) && expected.iter().any(|v| v.abs() > 1e-3),
            "empty or nonfinite FITQ oracle"
        );
        let cp = crate::checkpoint::inspect(std::path::Path::new(&model))?;
        let bank = Experts::load(&cp, "model.language_model.layers.0.mlp.experts")?;
        let selected = [0u32, 1, 2, 6, 8, 29, 60, 155];
        let mut one = Vec::new();
        for rows in [1usize, 33] {
            let inputs = (0..rows)
                .flat_map(|r| {
                    (0..MODEL).map(move |k| (((17 * k + 37 * (r % 2)) % 97) as f32 - 48.) / 32.)
                })
                .collect::<Vec<_>>();
            let ids = (0..rows)
                .flat_map(|r| (0..8).map(move |j| selected[(r + j) % 8]))
                .collect::<Vec<_>>();
            let scores = (0..rows)
                .flat_map(|_| (1..=8).map(|j| j as f32 / 36.))
                .collect::<Vec<_>>();
            let out = bank.forward(
                &Array::from_f32(&inputs, &[rows as i32, MODEL as i32])?.astype(Dtype::Float16)?,
                &Array::from_u32(&ids, &[rows as i32, 8])?,
                &Array::from_f32(&scores, &[rows as i32, 8])?,
            )?;
            assert_eq!(out.shape(), &[rows as i32, MODEL as i32]);
            let values = out.to_f32()?;
            assert_eq!(values.len(), rows * MODEL);
            let mut sq = 0.;
            let mut err = 0.;
            let mut peak = 0f32;
            let mut max_err = 0f32;
            for (&a, &b) in values.iter().zip(&expected) {
                assert!(a.is_finite());
                sq += f64::from(b).powi(2);
                err += f64::from(a - b).powi(2);
                peak = peak.max(b.abs());
                max_err = max_err.max((a - b).abs());
            }
            let relative = (err / sq).sqrt();
            eprintln!(
                "FITQ layer 0 rows={rows} relative L2={relative}, max abs={max_err}, peak={peak}"
            );
            assert!(
                relative < 0.006 && max_err < 0.012 * peak,
                "FITQ output disagrees with official decoder and CPU A8 oracle"
            );
            if rows == 1 {
                // Exchanging the experts while preserving each slot's score must be detectable.
                let mut wrong = ids.clone();
                wrong.rotate_left(1);
                let shifted = bank
                    .forward(
                        &Array::from_f32(&inputs, &[1, MODEL as i32])?.astype(Dtype::Float16)?,
                        &Array::from_u32(&wrong, &[1, 8])?,
                        &Array::from_f32(&scores, &[1, 8])?,
                    )?
                    .to_f32()?;
                assert_eq!(shifted.len(), MODEL);
                let mismatch: f64 = shifted
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum();
                assert!(
                    (mismatch / sq).sqrt() > 0.02,
                    "oracle missed a route/score permutation"
                );
                one = values;
            } else {
                let xs = Array::from_f32(&inputs, &[rows as i32, MODEL as i32])?
                    .astype(Dtype::Float16)?;
                let ids = Array::from_u32(&ids, &[rows as i32, 8])?;
                let scores = Array::from_f32(&scores, &[rows as i32, 8])?;
                let scalar = bank.forward_impl(&xs, &ids, &scores, false)?.to_f32()?;
                let grouped = bank.forward_impl(&xs, &ids, &scores, true)?.to_f32()?;
                assert_eq!(
                    scalar, grouped,
                    "sorted four-route dispatch and single-slot dispatch differ"
                );
                assert_eq!(
                    one.as_slice(),
                    &values[..MODEL],
                    "sorted route batch and single decode differ"
                );
            }
        }
        Ok(())
    }
}
