use super::{
    checksums::xxh64,
    qwen4::{E, H, I, PROJS, Rate, U},
};
use crate::{
    array::{Array, Dtype, metal_kernel},
    checkpoint::Checkpoint,
    linear::checkpoint_array,
};
use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Routing {
    Single,
    Decode4,
    Group4,
    Segmented16,
    Panel16,
}

struct KernelShape {
    input: i32,
    hidden: i32,
    picks: i32,
    fast: bool,
    gu: String,
    down: String,
    panel_gu: String,
    panel_down: String,
}

// MUL1 indexes this table by the sum of four bytes. Generate it once from the
// format's two rounding steps (half, then nearest-even E4M3).
fn panel_header(base: &str) -> String {
    static LUT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let table = LUT.get_or_init(|| {
        let bits = (0..=1020)
            .map(|sum| {
                let raw = half::f16::from_f32(((1024 + sum) as f32).mul_add(
                    half::f16::from_bits(0x1eee).to_f32(),
                    half::f16::from_bits(0xc931).to_f32(),
                ))
                .to_f32();
                let exponent = ((raw.abs().to_bits() >> 23) as i32 - 127 - 3).max(-9);
                let step = 2.0_f32.powi(exponent);
                let value = ((raw.abs() / step).round_ties_even() * step).copysign(raw);
                half::f16::from_f32(value).to_bits().to_string()
            })
            .collect::<Vec<_>>()
            .join(",");
        format!("constant ushort q4_mul1_lut[1021] = {{{bits}}};")
    });
    format!(
        "{base}\n{table}\n{}",
        include_str!("../../../shaders/q4_exlr8_panel.h")
    )
}

impl KernelShape {
    #[cfg(test)]
    fn new(input: i32, hidden: i32, experts: i32, picks: i32, reference: bool) -> Self {
        Self::for_rates(input, hidden, experts, picks, reference, [Rate::K2; 2])
    }
    fn for_rates(
        input: i32,
        hidden: i32,
        experts: i32,
        picks: i32,
        reference: bool,
        rates: [Rate; 2],
    ) -> Self {
        let reference = reference || rates != [Rate::K2; 2];
        let header = |i, o, layout, rate: Rate| {
            let width = rate as u32;
            let (bits, vec, book, e4m3) = if rate.paired() {
                (20, 2, 9, 0)
            } else {
                (16, 1, 7, 1)
            };
            format!(
                "#define IN {i}u\n#define OUT {o}u\n#define PICKS {picks}u\n#define EXPERTS {experts}u\n#define RATE2 {width}u\n#define STATE_BITS {bits}u\n#define VEC {vec}u\n#define BOOK {book}u\n#define LUT_BITS 0u\n#define E4M3 {e4m3}\n#define TRELLIS_LAYOUT {layout}\n#define EXLR8_REFERENCE {}\n{}\n{}\n{}",
                u8::from(reference),
                include_str!("../../../shaders/trellis_packed.h"),
                include_str!("../../../shaders/q4_exlr8_state.h"),
                include_str!("../../../shaders/q4_exlr8_pair.h")
            )
        };
        let gu = header(input, hidden, 2, rates[0]);
        let down = header(hidden, input, 3, rates[1]);
        Self {
            input,
            hidden,
            picks,
            fast: !reference,
            panel_gu: panel_header(&gu),
            panel_down: panel_header(&down),
            gu,
            down,
        }
    }
}

pub(crate) struct Experts {
    kernel: KernelShape,
    weights: [Array; 3],
    input_sign: Array,
    output_sign: Array,
    gate_block: Array,
    up_block: Array,
    down_block: Array,
    gate_scale: Array,
    up_scale: Array,
    down_scale: Array,
}

fn rotated(x: &Array) -> Result<Array> {
    x.reshape(&[-1, 128])?
        .hadamard_transform(None)?
        .reshape(x.shape())
}

impl Experts {
    pub(crate) fn load(c: &Checkpoint, prefix: &str) -> Result<Self> {
        let info = |suffix: &str| {
            c.tensors
                .get(&format!("{prefix}.{suffix}"))
                .with_context(|| format!("missing {prefix}.{suffix}"))
        };
        let array = |suffix: &str| checkpoint_array(c, &format!("{prefix}.{suffix}"));
        let mut rates = [Rate::K2; 3];
        let mut weights = Vec::with_capacity(3);
        let mut buffer = Vec::with_capacity(Rate::K45.bytes() + 2 * 128 + 2 * H / 128);
        for (pi, p) in PROJS.iter().enumerate() {
            let checksum = info(&format!("{p}.checksum"))?.read_bytes()?;
            ensure!(checksum.len() == E * 3 * U * 8, "wrong EXLR8 checksums");
            let (block, channel) = if *p == "down" {
                ("sv_block", "suh")
            } else {
                ("su_block", "svh")
            };
            let side = info(&format!("{p}.{block}.base"))?.read_bytes()?;
            let chan = info(&format!("{p}.{channel}.base"))?.read_bytes()?;
            let raw = info(&format!("trellis.{p}.codes"))?.read_bytes()?;
            let rate = Rate::ALL
                .into_iter()
                .find(|r| raw.len() == E * U * r.bytes())
                .context("invalid EXLR8 payload size")?;
            rates[pi] = rate;
            ensure!(
                raw.len() == E * U * rate.bytes()
                    && side.len() == E * (H / 128) * 2
                    && chan.len() == E * I * 2,
                "invalid EXLR8 expert payload {p}"
            );
            for (unit, codes) in raw.chunks_exact(rate.bytes()).enumerate() {
                let e = unit / U;
                let i = ((e * 3 + pi) * U + unit % U) * 8;
                let expected = u64::from_le_bytes(checksum[i..i + 8].try_into()?);
                buffer.clear();
                buffer.extend_from_slice(codes);
                buffer.extend_from_slice(&chan[unit * 256..(unit + 1) * 256]);
                buffer.extend_from_slice(&side[e * (H / 128) * 2..(e + 1) * (H / 128) * 2]);
                ensure!(
                    xxh64(&buffer) == expected,
                    "EXLR8 checksum failed for {prefix}.{p} expert {e} unit {}",
                    unit % U
                );
            }
            weights.push(Array::from_bytes(
                &raw,
                &[i32::try_from(raw.len())?],
                Dtype::UInt8,
            )?);
        }
        let sign = |name| -> Result<Array> {
            let v: Vec<f32> = info(name)?
                .read_bytes()?
                .iter()
                .map(|&b| f32::from(b as i8))
                .collect();
            Array::from_f32(&v, &[H as i32])
        };
        ensure!(rates[0] == rates[1], "inconsistent EXLR8 gate/up widths");
        Ok(Self {
            kernel: KernelShape::for_rates(
                H as i32,
                I as i32,
                E as i32,
                8,
                !crate::trellis::q4_fast_path(),
                [rates[0], rates[2]],
            ),
            weights: weights
                .try_into()
                .map_err(|_| anyhow::anyhow!("incomplete EXLR8 weights"))?,
            input_sign: sign("signs.in")?,
            output_sign: sign("signs.out")?,
            gate_block: array("gate.su_block")?,
            up_block: array("up.su_block")?,
            down_block: array("down.sv_block")?,
            gate_scale: array("gate.svh")?,
            up_scale: array("up.svh")?,
            down_scale: array("down.suh")?,
        })
    }

    pub(crate) fn forward(&self, x: &Array, ids: &Array, scores: &Array) -> Result<Array> {
        let k = &self.kernel;
        let rows = x.shape().first().copied().unwrap_or(0);
        let mode = if k.fast
            && crate::trellis::q4_decode(rows, k.input, k.hidden)
            && crate::array::is_m5_gpu()?
        {
            Routing::Decode4
        } else if !k.fast || rows < 16 {
            Routing::Single
        } else if crate::trellis::p0_enabled() && crate::array::is_m5_gpu()? {
            if crate::trellis::p1_enabled() {
                Routing::Panel16
            } else {
                Routing::Segmented16
            }
        } else {
            Routing::Group4
        };
        self.routed_as(x, ids, scores, mode, Dtype::Float16)
    }

    fn routed_as(
        &self,
        x: &Array,
        ids: &Array,
        scores: &Array,
        mode: Routing,
        output: Dtype,
    ) -> Result<Array> {
        let k = &self.kernel;
        let &[rows, input] = x.shape() else {
            anyhow::bail!("invalid EXLR8 hidden shape")
        };
        ensure!(
            rows > 0
                && input == k.input
                && ids.shape() == [rows, k.picks]
                && scores.shape() == ids.shape()
                && matches!(ids.dtype(), Dtype::UInt32 | Dtype::Int32)
                && matches!(scores.dtype(), Dtype::Float16 | Dtype::Float32)
                && matches!(x.dtype(), Dtype::Float16 | Dtype::Float32 | Dtype::BFloat16),
            "invalid EXLR8 routes or hidden state"
        );
        let routes = rows
            .checked_mul(k.picks)
            .context("EXLR8 route count overflow")?;
        let x = rotated(&x.astype(Dtype::Float32)?.mul(&self.input_sign)?)?;
        let (permutation, tiles) = match mode {
            Routing::Single | Routing::Decode4 => (None, None),
            Routing::Group4 => (Some(ids.reshape(&[routes])?.argsort()?), None),
            Routing::Segmented16 | Routing::Panel16 => {
                let flat = ids.reshape(&[routes])?.view(Dtype::UInt32)?;
                let order = flat.argsort()?;
                let tiles = crate::trellis::route_tiles_16(&flat, &order)?;
                (Some(order), Some(tiles))
            }
        };
        let order = permutation.as_ref().unwrap_or(ids);
        let meta = tiles.as_ref().unwrap_or(ids);
        let (blocks, columns, gate_name, down_name, gate_body, down_body) = match mode {
            Routing::Single => (
                routes,
                1,
                "q4_exlr8_gate_up",
                "q4_exlr8_down",
                include_str!("../../../shaders/q4_exlr8_gate_up.metal"),
                include_str!("../../../shaders/q4_exlr8_down.metal"),
            ),
            Routing::Decode4 => {
                let src = include_str!("../../../shaders/q4_exlr8_decode.metal");
                (
                    routes,
                    4,
                    "q4_exlr8_gate_up_decode4",
                    "q4_exlr8_down_decode4",
                    src,
                    src,
                )
            }
            Routing::Group4 => {
                let src = include_str!("../../../shaders/q4_exlr8_grouped.metal");
                (
                    super::qwen4::route_tiles(routes, true).context("invalid EXLR8 route count")?,
                    1,
                    "q4_exlr8_gate_up_group4",
                    "q4_exlr8_down_group4",
                    src,
                    src,
                )
            }
            Routing::Segmented16 => {
                let src = include_str!("../../../shaders/q4_exlr8_segmented.metal");
                (
                    meta.shape()[0],
                    2,
                    "q4_exlr8_gate_up_segment16",
                    "q4_exlr8_down_segment16",
                    src,
                    src,
                )
            }
            Routing::Panel16 => {
                let src = include_str!("../../../shaders/q4_exlr8_panel.metal");
                (
                    meta.shape()[0],
                    4,
                    "q4_exlr8_gate_up_panel16",
                    "q4_exlr8_down_panel16",
                    src,
                    src,
                )
            }
        };
        let (threads, gu_header, down_header) = match mode {
            Routing::Panel16 => (128, &k.panel_gu, &k.panel_down),
            Routing::Decode4 => (32, &k.panel_gu, &k.panel_down),
            _ => (32, &k.gu, &k.down),
        };
        let gu = metal_kernel(
            gate_name,
            &["x", "ids", "order", "gate", "up", "gs", "us"],
            &["g_out", "u_out"],
            gu_header,
            gate_body,
            &[
                &x,
                meta,
                order,
                &self.weights[0],
                &self.weights[1],
                &self.gate_block,
                &self.up_block,
            ],
            &[vec![routes, k.hidden], vec![routes, k.hidden]],
            &[Dtype::Float32, Dtype::Float32],
            [threads, k.hidden / columns, blocks],
            [threads, 1, 1],
        )?;
        let [gate, up] = gu.as_slice() else {
            anyhow::bail!("incomplete EXLR8 gate/up outputs")
        };
        let shape = vec![routes, k.hidden];
        let gate = rotated(gate)?;
        let up = rotated(up)?;
        let mid = metal_kernel(
            "q4_exlr8_intermediate",
            &["gate", "up", "ids", "gs", "us", "ds"],
            &["out"],
            &k.down,
            include_str!("../../../shaders/q4_exlr8_intermediate.metal"),
            &[
                &gate,
                &up,
                ids,
                &self.gate_scale,
                &self.up_scale,
                &self.down_scale,
            ],
            &[shape],
            &[Dtype::Float32],
            [k.hidden, routes, 1],
            [128, 1, 1],
        )?
        .pop()
        .context("missing EXLR8 intermediate")?;
        let mid = rotated(&mid)?;
        let down = metal_kernel(
            down_name,
            &["x", "ids", "order", "packed"],
            &["result"],
            down_header,
            down_body,
            &[&mid, meta, order, &self.weights[2]],
            &[vec![routes, k.input]],
            &[Dtype::Float32],
            [threads, k.input / columns, blocks],
            [threads, 1, 1],
        )?
        .pop()
        .context("missing EXLR8 down")?;
        let down = rotated(&down)?;
        metal_kernel(
            "q4_exlr8_reduce",
            &["x", "ids", "sv", "scores", "signs"],
            &["out"],
            &k.down,
            include_str!("../../../shaders/q4_exlr8_reduce.metal"),
            &[&down, ids, &self.down_block, scores, &self.output_sign],
            &[vec![rows, k.input]],
            &[output],
            [k.input, rows, 1],
            [128, 1, 1],
        )?
        .pop()
        .context("missing EXLR8 weighted output")
    }
}

#[cfg(test)]
mod tests;
