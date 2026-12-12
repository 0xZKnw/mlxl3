//! Packed projections that have different codebooks, rotations or byte order from EXL3.
use crate::checkpoint::TensorInfo;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::BTreeMap;

pub(crate) mod exlr8;
pub(crate) mod fitq;
mod q4_dense;
#[cfg(feature = "mlx")]
pub(crate) use q4_dense::{Q8, q4_decode, row_batch};
#[cfg(feature = "mlx")]
pub(crate) mod linear;
#[cfg(feature = "mlx")]
pub(crate) mod llama;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Qtip,
    Glq,
    Exlr8,
}

impl Family {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Qtip => "QTIP",
            Self::Glq => "GLQ",
            Self::Exlr8 => "EXLR8",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Layout {
    Natural,
    Mma,
    Exlr8Out,
    Exlr8In,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Book {
    Lut,
    QuantLut,
    Sym,
    Mad1,
    Mad2,
    Inst3,
    Mcg,
    Mul1,
    Pmcgx,
    Pmul1x,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Packed {
    pub family: Family,
    pub layout: Layout,
    pub book: Book,
    pub twice_rate: u32,
    pub state_bits: u32,
    pub vector: u32,
    pub lut_bits: u32,
    pub e4m3: bool,
    pub input: usize,
    pub output: usize,
}

impl Packed {
    pub(crate) fn tile_bytes(&self) -> usize {
        16 * self.twice_rate as usize
    }

    /// Bounds shared with the Metal dispatch: no partial tile, empty ring or overflowing byte index.
    pub(crate) fn size(&self) -> Option<usize> {
        let align = match self.layout {
            Layout::Natural => 16,
            Layout::Mma => 32,
            _ => 128,
        };
        if self.input == 0
            || self.output == 0
            || !self.input.is_multiple_of(align)
            || !self.output.is_multiple_of(align)
            || self.input > i32::MAX as usize
            || self.output > i32::MAX as usize
            || !(1..=20).contains(&self.state_bits)
            || (self.e4m3 && self.family != Family::Exlr8)
            || !(1..=16).contains(&self.twice_rate)
        {
            return None;
        }
        (self.input / 16)
            .checked_mul(self.output / 16)?
            .checked_mul(self.tile_bytes())
    }
}

type Tensors = BTreeMap<String, TensorInfo>;

fn dimension(tensors: &Tensors, name: &str) -> Result<usize> {
    let t = tensors
        .get(name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(
        matches!(t.dtype.as_str(), "F16" | "BF16" | "F32") && t.shape.len() == 1 && t.shape[0] > 0,
        "invalid scale {name}"
    );
    Ok(t.shape[0])
}

fn u32_field(v: &Value, name: &str) -> Result<u32> {
    v[name]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .with_context(|| format!("invalid {name}"))
}

fn qtip(params: &Value) -> Result<Packed> {
    ensure!(
        params["codebook"] == "bitshift"
            && params["codebook_version"] == 0
            && params["td_x"] == 16
            && params["td_y"] == 16,
        "unsupported QTIP codebook version or tile geometry"
    );
    let k = u32_field(params, "K")?;
    let l = u32_field(params, "L")?;
    let v = u32_field(params, "V")?;
    let bits = u32_field(params, "tlut_bits")?;
    ensure!(
        (1..=8).contains(&k)
            && (1..=16).contains(&l)
            && v.is_power_of_two()
            && v <= 16
            && k * v <= l
            && bits <= 16,
        "invalid QTIP bitshift parameters"
    );
    let book = match params["decode_mode"].as_str() {
        Some("lut") if bits == l => Book::Lut,
        Some("quantlut") if bits > 0 => Book::QuantLut,
        Some("quantlut_sym") if v == 2 && (1..16).contains(&bits) => Book::Sym,
        Some("1mad") if v == 1 => Book::Mad1,
        Some("2mad") if v == 1 => Book::Mad2,
        Some("3inst") if v == 1 => Book::Inst3,
        _ => bail!("unsupported QTIP decode mode or lookup table width"),
    };
    let swizzled = book == Book::Sym && l == 16 && bits == 9 && (2..=4).contains(&k);
    Ok(Packed {
        family: Family::Qtip,
        layout: if swizzled {
            Layout::Mma
        } else {
            Layout::Natural
        },
        book,
        twice_rate: 2 * k,
        state_bits: l,
        vector: v,
        lut_bits: bits,
        e4m3: false,
        input: 0,
        output: 0,
    })
}

fn glq(config: &Value, prefix: &str, words: usize, second: bool) -> Result<Packed> {
    ensure!(
        config["codebook"] == "trellis"
            && config["block_diagonal"] == true
            && config["codesz"] == 16,
        "unsupported GLQ codebook or rotation"
    );
    let book = match config["variant"].as_str().unwrap_or("hyb") {
        "hyb" => Book::Sym,
        "3inst" => Book::Inst3,
        other => bail!("unsupported GLQ variant {other}"),
    };
    let layout = match config["trellis_layout"].as_str() {
        Some("natural") => Layout::Natural,
        Some("kernel") => Layout::Mma,
        None if book == Book::Sym => Layout::Mma,
        None if book == Book::Inst3 => Layout::Natural,
        _ => bail!("unknown GLQ tile layout"),
    };
    let bpw = config["layer_bpw"]
        .get(prefix)
        .unwrap_or(&config["bpw"])
        .as_f64()
        .context("missing GLQ rate")?;
    ensure!(
        bpw.fract() == 0.0 && (2.0..=8.0).contains(&bpw),
        "invalid GLQ layer rate"
    );
    let k = if second {
        ensure!(bpw > 4.0, "unexpected residual GLQ stage");
        bpw as u32 - 4
    } else {
        (bpw as u32).min(4)
    };
    ensure!(
        words == 16 * k as usize,
        "GLQ rate and packed width disagree at {prefix}"
    );
    Ok(Packed {
        family: Family::Glq,
        layout,
        book,
        twice_rate: 2 * k,
        state_bits: 16,
        vector: if book == Book::Sym { 2 } else { 1 },
        lut_bits: if book == Book::Sym { 9 } else { 0 },
        e4m3: false,
        input: 0,
        output: 0,
    })
}

/// QTIP TP checkpoints rotate one contiguous shard at a time, even on a single device.
pub(super) fn rotation_widths(
    tensors: &Tensors,
    prefix: &str,
    input: usize,
    output: usize,
) -> Result<(usize, usize)> {
    let read = |name: &str, default: i64| -> Result<i64> {
        let Some(t) = tensors.get(&format!("{prefix}.{name}")) else {
            return Ok(default);
        };
        ensure!(
            t.dtype == "I64" && t.shape.is_empty(),
            "{prefix}.{name} must be a scalar I64"
        );
        Ok(i64::from_le_bytes(
            t.read_bytes()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid {name} length"))?,
        ))
    };
    let side = read("rcp", 0)?;
    let rank = if side == 0 {
        1
    } else {
        usize::try_from(read("tp_rank", 8)?)?
    };
    group_widths(input, output, side, rank).context("invalid or partial QTIP rotation group")
}

fn group_widths(input: usize, output: usize, side: i64, rank: usize) -> Option<(usize, usize)> {
    if side == 0 {
        return Some((input, output));
    }
    if rank == 0 {
        return None;
    }
    match side {
        1 if input.is_multiple_of(rank) => Some((input / rank, output)),
        2 if output.is_multiple_of(rank) => Some((input, output / rank)),
        _ => None,
    }
}

pub(crate) fn bitshift_modules(
    config: &Value,
    tensors: &mut Tensors,
) -> Result<(Vec<String>, Option<f64>)> {
    let qtip = config.get("quip_params").map(qtip).transpose()?;
    let glq_config = &config["quantization_config"];
    let suffix = if qtip.is_some() {
        ".trellis"
    } else {
        ".trellis_packed"
    };
    let modules: Vec<String> = tensors
        .keys()
        .filter_map(|n| n.strip_suffix(suffix).map(str::to_owned))
        .collect();
    ensure!(
        !modules.is_empty(),
        "checkpoint contains no packed bitshift modules"
    );
    for prefix in &modules {
        let su = dimension(tensors, &format!("{prefix}.SU"))?;
        let sv = dimension(tensors, &format!("{prefix}.SV"))?;
        let (input, output) = if qtip.is_some() { (su, sv) } else { (sv, su) };
        if qtip.is_some() {
            rotation_widths(tensors, prefix, input, output)?;
        }
        let stage2 = tensors.contains_key(&format!("{prefix}.trellis_packed2"));
        if qtip.is_none() {
            let rate = glq_config["layer_bpw"]
                .get(prefix)
                .unwrap_or(&glq_config["bpw"])
                .as_f64()
                .context("missing GLQ rate")?;
            ensure!(
                stage2 == (rate > 4.0),
                "missing or unexpected GLQ residual stage for {prefix}"
            );
            if stage2 {
                let scale = tensors
                    .get(&format!("{prefix}.inv_resid_scale2"))
                    .context("missing GLQ residual scale")?;
                ensure!(
                    scale.shape.is_empty() && scale.dtype == "F32",
                    "invalid GLQ residual scale"
                );
            }
            let scale = tensors
                .get(&format!("{prefix}.Wscale"))
                .context("missing GLQ weight scale")?;
            ensure!(
                scale.shape.iter().all(|&n| n == 1)
                    && matches!(scale.dtype.as_str(), "F32" | "F16" | "BF16"),
                "invalid GLQ weight scale"
            );
        }
        for stage in 0..=usize::from(stage2) {
            let key = if stage == 1 {
                format!("{prefix}.trellis_packed2")
            } else {
                format!("{prefix}{suffix}")
            };
            let t = &tensors[&key];
            ensure!(
                matches!(t.dtype.as_str(), "I16" | "U16") && t.shape.len() == 2,
                "invalid packed tensor {key}"
            );
            let mut spec = match qtip {
                Some(s) => s,
                None => glq(glq_config, prefix, t.shape[1], stage == 1)?,
            };
            spec.input = input;
            spec.output = output;
            ensure!(
                spec.size().is_some()
                    && t.shape == [(input / 16) * (output / 16), spec.tile_bytes() / 2],
                "invalid tile geometry at {key}"
            );
            if matches!(spec.book, Book::Lut | Book::QuantLut | Book::Sym) {
                let name = "tlut";
                let table = tensors
                    .get(&format!("{prefix}.{name}"))
                    .context("missing trellis lookup table")?;
                ensure!(
                    table.shape == [1 << spec.lut_bits, spec.vector as usize]
                        && matches!(table.dtype.as_str(), "F16" | "F32" | "BF16"),
                    "invalid {name} at {prefix}"
                );
            }
            tensors.get_mut(&key).unwrap().packed = Some(spec);
        }
    }
    Ok((
        modules,
        qtip.map(|s| f64::from(s.twice_rate) / 2.0)
            .or_else(|| glq_config["bpw"].as_f64()),
    ))
}

#[cfg(kani)]
mod proof {
    use super::*;
    #[kani::proof]
    fn packed_rotation_partitions_only_its_axis() {
        let input = usize::from(kani::any::<u16>());
        let output = usize::from(kani::any::<u16>());
        let rank = usize::from(kani::any::<u8>());
        let side = i64::from(kani::any::<i8>());
        let result = group_widths(input, output, side, rank);
        assert_eq!(
            result.is_some(),
            side == 0
                || (rank != 0
                    && ((side == 1 && input % rank == 0) || (side == 2 && output % rank == 0)))
        );
        if let Some((i, o)) = result {
            assert_eq!(i * if side == 1 { rank } else { 1 }, input);
            assert_eq!(o * if side == 2 { rank } else { 1 }, output);
        }
        kani::cover!(side == 1 && rank > 1 && result.is_some());
        kani::cover!(side == 2 && rank > 1 && result.is_some());
        kani::cover!(result.is_none());
    }
    #[kani::proof]
    fn packed_byte_count_covers_whole_tiles() {
        let input = u32::from(kani::any::<u16>()) as usize;
        let output = u32::from(kani::any::<u16>()) as usize;
        let twice_rate = u32::from(kani::any::<u8>());
        let layout = match kani::any::<u8>() {
            0 => Layout::Mma,
            1 => Layout::Natural,
            2 => Layout::Exlr8In,
            _ => Layout::Exlr8Out,
        };
        let p = Packed {
            family: Family::Qtip,
            book: Book::Lut,
            layout,
            twice_rate,
            state_bits: 16,
            vector: 2,
            lut_bits: 9,
            e4m3: false,
            input,
            output,
        };
        let size = p.size();
        if let Some(bytes) = size {
            assert_eq!(
                bytes as u64 * 16,
                input as u64 * output as u64 * u64::from(twice_rate)
            );
            assert!(bytes > 0);
        }
        kani::cover!(size.is_some() && twice_rate % 2 == 1);
        kani::cover!(size.is_none());
    }
}

#[cfg(test)]
mod tests;

#[cfg(feature = "mlx")]
pub(crate) fn q4_fast_path() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| std::env::var("TRELLIS_Q4_REFERENCE").as_deref() != Ok("1"))
}

/// Roll back both the direct uploads and the single-row head to G6.
#[cfg(feature = "mlx")]
pub(crate) fn head_enabled() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| std::env::var("TRELLIS_Q4_HEAD").as_deref() != Ok("0"))
}

mod q4_prefill;
#[cfg(feature = "mlx")]
pub(crate) use q4_prefill::{p0_enabled, p1_enabled, route_tiles_16};
