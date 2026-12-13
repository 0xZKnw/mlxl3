//! EXL3 compatibility projection. Each descriptor addresses a matrix in the
//! original bitstream. Only the small descriptor table is indexed by a route.
//! No host routing, padding to the widest K, or expanded expert weights.
use super::{Array, Codebook, Dtype, array, codebook_header, codec};
use anyhow::{Context, Result, ensure};

/// Matrix order is gate[0..E], up[0..E] (or just down[0..E]).
pub(crate) fn pack(
    matrices: &[Array],
    modes: &[Codebook],
    input: i32,
    output: i32,
) -> Result<(Array, Array)> {
    ensure!(
        !matrices.is_empty() && matrices.len() == modes.len(),
        "invalid EXL3 matrix count"
    );
    let mut flat = Vec::with_capacity(matrices.len());
    let mut descriptors = Vec::new();
    let mut base = 0u32;
    for (m, &mode) in matrices.iter().zip(modes) {
        let &[r, c, w] = m.shape() else {
            anyhow::bail!("invalid EXL3 matrix rank")
        };
        ensure!(
            r.checked_mul(16) == Some(input)
                && c.checked_mul(16) == Some(output)
                && input > 0
                && output > 0
                && matches!(m.dtype(), Dtype::UInt16 | Dtype::Int16),
            "invalid EXL3 matrix dimensions"
        );
        let pitch = c.checked_mul(w / 2).context("EXL3 pitch overflow")?;
        descriptors.extend([
            base,
            u32::try_from(pitch)?,
            u32::try_from(w / 2)?,
            mode as u32,
        ]);
        base = codec::packed_end(
            base,
            u32::try_from(r)?,
            u32::try_from(c)?,
            usize::try_from(w)?,
            mode,
        )
        .context("invalid EXL3 tile width or bank overflow")?;
        flat.push(m.view(Dtype::UInt32)?.reshape(&[-1])?);
    }
    let data = Array::concatenate(&flat.iter().collect::<Vec<_>>(), 0)?;
    ensure!(
        data.shape() == [i32::try_from(base)?],
        "EXL3 pack length mismatch"
    );
    Ok((
        data,
        Array::from_u32(&descriptors, &[i32::try_from(matrices.len())?, 4])?,
    ))
}

/// A uniform bank is interleaved by input tile. This also covers a single dense matrix.
pub(crate) fn uniform(bank: &Array, count: i32, mode: Codebook) -> Result<Array> {
    let &[rows, cols, w] = bank.shape() else {
        anyhow::bail!("invalid EXL3 bank rank")
    };
    ensure!(count > 0 && cols % count == 0, "invalid EXL3 bank count");
    codec::packed_end(0, rows.try_into()?, cols.try_into()?, w.try_into()?, mode)
        .context("invalid EXL3 bank")?;
    let pitch = cols.checked_mul(w / 2).context("EXL3 pitch overflow")? as u32;
    let descriptors: Vec<_> = (0..count as u32)
        .flat_map(|i| {
            [
                i * (pitch / count as u32),
                pitch,
                (w / 2) as u32,
                mode as u32,
            ]
        })
        .collect();
    Array::from_u32(&descriptors, &[count, 4])
}

/// MLX reference transforms around the GPU projection, for dense weights
/// and GeGLU experts. Scale rows are already ordered by the router.
pub(crate) fn mapped(
    x: &Array,
    bank: &Array,
    table: &Array,
    routes: &Array,
    scales: [&Array; 2],
    output: i32,
    projections: i32,
) -> Result<Array> {
    let [su, sv] = scales;
    let input = x
        .astype(Dtype::Float16)?
        .mul(&su.astype(Dtype::Float16)?)?
        .reshape(&[-1, 128])?
        .hadamard_transform(Some(1. / 128.0f32.sqrt()))?
        .reshape(x.shape())?;
    raw(&input, bank, table, routes, output, projections)?
        .astype(Dtype::Float16)?
        .reshape(&[-1, 128])?
        .hadamard_transform(Some(1. / 128.0f32.sqrt()))?
        .reshape(&[-1, output])?
        .mul(&sv.astype(Dtype::Float16)?)
}

pub(crate) fn raw(
    x: &Array,
    bank: &Array,
    table: &Array,
    routes: &Array,
    output: i32,
    projections: i32,
) -> Result<Array> {
    let &[rows, input] = x.shape() else {
        anyhow::bail!("invalid EXL3 projection input")
    };
    ensure!(
        matches!(projections, 1 | 2)
            && rows > 0
            && rows % projections == 0
            && input > 0
            && output > 0
            && input % 16 == 0
            && output % 16 == 0
            && routes.shape() == [rows / projections]
            && routes.dtype() == Dtype::UInt32
            && table.dtype() == Dtype::UInt32
            && table.shape().len() == 2
            && table.shape()[1] == 4
            && table.shape()[0] % projections == 0
            && rows.checked_mul(input).is_some()
            && rows.checked_mul(output).is_some(),
        "invalid EXL3 projection layout"
    );
    let experts = table.shape()[0] / projections;
    let inverse = codec::permutation_inverse()
        .map(|v| v.to_string())
        .join(",");
    let mut header = format!(
        "constant ushort exl3_inv[256]={{{inverse}}};\n#define INPUT_DIMS {input}u\n#define OUTPUT_DIMS {output}u\n#define PROJECTIONS {projections}u\n#define EXPERTS {experts}u\n"
    );
    for (mode, name) in [
        (Codebook::Default, "exl_default"),
        (Codebook::Mcg, "exl_mcg"),
        (Codebook::Mul1, "exl_mul1"),
    ] {
        header += &codebook_header(mode).replace("mlxl3_decode_codeword", name);
    }
    let words = bank.view(Dtype::UInt32)?.reshape(&[-1])?;
    Ok(array::metal_kernel(
        &format!("mlxl3_exl3_packed_{input}_{output}_{projections}_{experts}"),
        &["xhat", "trellis", "desc", "routes"],
        &["yhat"],
        &header,
        include_str!("../../shaders/exl3_packed.metal"),
        &[x, &words, table, routes],
        &[vec![rows, output]],
        &[Dtype::Float32],
        [
            output.checked_mul(32).context("EXL3 grid overflow")?,
            rows,
            1,
        ],
        [32, 1, 1],
    )?
    .remove(0))
}

#[test]
#[ignore = "requires an Apple GPU"]
fn general_exl3_weight_oracle() -> Result<()> {
    use half::f16;
    let mut modes = Vec::new();
    let mut bank = Vec::new();
    let mut expected = Vec::new();
    let mut seed = 1234567u32;
    for cb in [Codebook::Default, Codebook::Mcg, Codebook::Mul1] {
        for w in (16..=128).step_by(8) {
            if w % 16 != 0 && !(cb == Codebook::Mul1 && matches!(w, 24 | 40 | 56)) {
                continue;
            }
            let words: Vec<_> = (0..64 * w)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as u16
                })
                .collect();
            modes.push(cb);
            bank.push(Array::from_u16(&words, &[8, 8, w as i32])?);
            let weights = if w % 16 == 0 {
                codec::reconstruct_inner(&words, w / 16, cb, 128, 128)?
            } else {
                codec::reconstruct_inner_half(&words, w / 16, cb, 128, 128)?
            };
            expected.extend(weights.into_iter().map(f16::to_f32));
        }
    }
    assert_eq!(modes.len(), 27);
    let (data, table) = pack(&bank, &modes, 128, 128)?;
    let ids: Vec<_> = (0..27u32)
        .flat_map(|i| std::iter::repeat_n(i, 128))
        .collect();
    let routes = Array::from_u32(&ids, &[27 * 128])?;
    let x: Vec<_> = (0..27 * 128 * 128)
        .map(|i| {
            if i % 128 == i / 128 % 128 {
                f16::ONE.to_bits()
            } else {
                0
            }
        })
        .collect();
    let input = Array::from_f16_bits(&x, &[27 * 128, 128])?;
    let actual = raw(&input, &data, &table, &routes, 128, 1)?.to_f32()?;
    assert_eq!(actual.len(), 27 * 128 * 128);
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && a == b,
            "weight {i}: {a} vs {b}"
        );
    }
    Ok(())
}
