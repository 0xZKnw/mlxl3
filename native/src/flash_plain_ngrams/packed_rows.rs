//! Row-addressable Qwen4 PLE payloads. FITQ keeps scales in a second tensor;
//! Tessera g6ple-v1 NF4 stores its BF16 scale immediately after the packed pairs.
use super::{Checkpoint, TensorInfo};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs::File, io::BufReader, sync::Arc};

const NF4: [f32; 16] = [
    -1.,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_036,
    0.,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.,
];

fn half_bits(v: f32) -> Result<u16> {
    let v = half::f16::from_f32(v);
    ensure!(v.is_finite(), "nonfinite packed embedding value");
    Ok(v.to_bits())
}

fn codes(byte: u8) -> (usize, usize) {
    (usize::from(byte & 15), usize::from(byte >> 4))
}

pub(super) fn nf4(bytes: &[u8], width: usize, output: &mut Vec<u16>) -> Result<()> {
    ensure!(width.is_multiple_of(2), "odd NF4 embedding width");
    let (pairs, scale) = bytes.split_at_checked(width / 2).context("short NF4 row")?;
    let scale =
        half::bf16::from_le_bytes(*scale.first_chunk::<2>().context("missing NF4 scale")?).to_f32();
    ensure!(scale.is_finite() && scale >= 0., "invalid NF4 scale");
    for &byte in pairs {
        let (lo, hi) = codes(byte);
        output.push(half_bits(NF4[lo] * scale)?);
        output.push(half_bits(NF4[hi] * scale)?);
    }
    Ok(())
}

pub(super) fn int8(bytes: &[u8], scale: [u8; 2], dest: &mut [u16]) -> Result<()> {
    ensure!(bytes.len() == dest.len(), "wrong FITQ embedding width");
    let scale = half::f16::from_le_bytes(scale).to_f32();
    ensure!(
        scale.is_finite() && scale != 0.,
        "invalid FITQ embedding scale"
    );
    for (&q, dst) in bytes.iter().zip(dest) {
        *dst = half_bits((f32::from(q) - 128.) * scale)?;
    }
    Ok(())
}

pub(super) fn validate_int8(
    table: &TensorInfo,
    scale: &TensorInfo,
    rows: usize,
    width: usize,
) -> Result<()> {
    let length = |t: &TensorInfo| t.data_offsets[1].checked_sub(t.data_offsets[0]);
    ensure!(
        rows > 0
            && width > 0
            && table.dtype == "U8"
            && table.shape == [rows, width]
            && table
                .fitq
                .as_deref()
                .is_some_and(|s| s.kind == crate::trellis::fitq::Kind::Int8Row
                    && s.input == width
                    && s.output == rows
                    && s.valid()
                    && s.unit == 1.)
            && scale.dtype == "F16"
            && scale.shape == [rows]
            && rows
                .checked_mul(width)
                .is_some_and(|n| Some(n as u64) == length(table))
            && rows
                .checked_mul(2)
                .is_some_and(|n| Some(n as u64) == length(scale)),
        "invalid FITQ int8row embedding"
    );
    Ok(())
}

#[derive(Deserialize)]
struct Sidecar {
    format: String,
    layer: usize,
    dtype: String,
    rows: usize,
    dim: usize,
    row_bytes: usize,
    file: String,
    file_bytes: u64,
    shards: usize,
    shard_rows: Vec<usize>,
}

/// Return the verified raw file and NF4 stride (None for BF16). The blobs concatenate the
/// original shards in order, preserving their global n-gram row numbers including padding.
pub(super) fn sidecar(
    c: &Checkpoint,
    prefix: &str,
    width: usize,
) -> Result<Option<(TensorInfo, Option<usize>)>> {
    let Some(layer) = prefix
        .strip_prefix("model.language_model.layers.")
        .and_then(|v| v.strip_suffix(".ple.ple_embedding.ngram_embedding"))
    else {
        return Ok(None);
    };
    if c.model_type != "qwen4_moe" || c.format_name() != "EXLR8" {
        return Ok(None);
    }
    let layer: usize = layer.parse().context("invalid EXLR8 PLE layer")?;
    let stem = format!("exlr8-ple-L{layer:03}");
    let directory = c.path.join("ple");
    let metadata =
        File::open(directory.join(format!("{stem}.json"))).context("opening EXLR8 PLE manifest")?;
    let desc: Sidecar = serde_json::from_reader(BufReader::new(metadata))?;
    let expected = match desc.dtype.as_str() {
        "nf4_row" if width.is_multiple_of(2) => (width / 2).checked_add(2),
        "bf16" | "BF16" => width.checked_mul(2),
        _ => None,
    }
    .context("unsupported EXLR8 PLE row encoding")?;
    ensure!(
        desc.format == "g6ple-v1"
            && desc.layer == layer
            && desc.rows > 0
            && desc.dim == width
            && desc.row_bytes == expected
            && desc.file == format!("{stem}.bin")
            && desc.shards > 0
            && desc.shard_rows.len() == desc.shards
            && desc.shard_rows.iter().all(|&n| n > 0)
            && desc
                .shard_rows
                .iter()
                .try_fold(0usize, |total, n| total.checked_add(*n))
                == Some(desc.rows)
            && desc
                .rows
                .checked_mul(expected)
                .is_some_and(|n| n as u64 == desc.file_bytes)
            && desc.file_bytes <= i64::MAX as u64,
        "invalid EXLR8 PLE manifest dimensions or file"
    );
    let file = directory.join(desc.file);
    let handle = File::open(&file).context("opening EXLR8 PLE data")?;
    ensure!(
        handle.metadata()?.len() == desc.file_bytes,
        "EXLR8 PLE file size mismatch"
    );
    let nf4 = desc.dtype == "nf4_row";
    Ok(Some((
        TensorInfo {
            dtype: if nf4 { "U8" } else { "BF16" }.into(),
            shape: vec![desc.rows, if nf4 { expected } else { width }],
            file,
            handle: Some(Arc::new(handle)),
            payload_offset: 0,
            data_offsets: [0, desc.file_bytes],
            fitq: None,
            packed: None,
            affine_input: None,
        },
        nf4.then_some(expected),
    )))
}

/// Byte positions for the same logical row of both FITQ parts, independently range checked.
pub(super) fn int8_offsets(
    data: u64,
    scale: u64,
    row: u64,
    rows: u64,
    width: u64,
) -> Option<(u64, u64)> {
    Some((
        crate::flash_support::row_offset(data, row, rows, width)?,
        crate::flash_support::row_offset(scale, row, rows, 2)?,
    ))
}

#[cfg(kani)]
#[kani::proof]
fn fitq_row_offsets_are_bounded_and_aligned() {
    let (data, scale): (u64, u64) = kani::any();
    // Symbolic single-byte row counts/widths, arbitrary 64-bit file bases including overflow.
    let row = u64::from(kani::any::<u8>());
    let rows = u64::from(kani::any::<u8>());
    let width = u64::from(kani::any::<u8>());
    let pos = int8_offsets(data, scale, row, rows, width);
    let rel = row * width;
    let valid = row < rows
        && width > 0
        && data <= i64::MAX as u64 - rel - width
        && scale <= i64::MAX as u64 - row * 2 - 2;
    assert_eq!(pos.is_some(), valid);
    if let Some((q, s)) = pos {
        assert_eq!(q - data, rel);
        assert_eq!(s - scale, row * 2);
    }
    kani::cover!(valid && row > 0);
    kani::cover!(row >= rows);
    kani::cover!(row < rows && width > 0 && !valid);
}

#[cfg(kani)]
#[kani::proof]
fn nf4_wire_indices_are_lossless_and_in_bounds() {
    let byte: u8 = kani::any();
    let (even, odd) = codes(byte);
    assert!(even < NF4.len() && odd < NF4.len());
    assert_eq!(even + 16 * odd, usize::from(byte));
    kani::cover!(even == 15 && odd == 0);
    kani::cover!(even == 0 && odd == 15);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nf4_matches_all_tessera_levels_and_kindling_first_row() -> Result<()> {
        // Tessera 01592131, engine/hooks/src/ple/format.rs: decode in FP32 then round to F16.
        let mut output = Vec::new();
        nf4(
            &[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x80, 0x3f],
            16,
            &mut output,
        )?;
        assert_eq!(
            output,
            [
                0xbc00, 0xb992, 0xb833, 0xb652, 0xb48d, 0xb1ea, 0xadd4, 0x0000, 0x2d18, 0x3126,
                0x33e0, 0x3568, 0x370d, 0x3880, 0x39c9, 0x3c00
            ]
        );
        output.clear();
        // Kindling Qwen4 small PLE SHA256 161fb63c…a19096f03: first four bytes
        // of global row zero followed by that row's BF16 scale (original bytes 64 and 65).
        nf4(&[0xcd, 0xf8, 0xa5, 0x2c, 0x05, 0x3f], 8, &mut output)?;
        assert_eq!(
            output,
            [
                0x34ad, 0x3354, 0x294b, 0x3828, 0xae25, 0x3017, 0x3354, 0xb45d
            ]
        );
        assert!(nf4(&[0xf0, 0], 2, &mut Vec::new()).is_err());
        assert!(nf4(&[0xf0, 0, 0], 3, &mut Vec::new()).is_err());
        Ok(())
    }
}
