use super::*;
use std::collections::BTreeMap;

fn inputs(rows: i32, width: i32) -> Result<(Array, Array)> {
    let mut seed = 0x4a13_7c88u32;
    let values = (0..rows * width)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 * (1.0 / 8_388_608.0) - 1.0
        })
        .collect::<Vec<_>>();
    let bits = values
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect::<Vec<_>>();
    let x = Array::from_f16_bits(&bits, &[rows, width])?;
    let wide = Array::from_f32(&values, &[rows, width])?;
    ensure!(wide.astype(Dtype::Float16)?.to_f16_bits()? == bits);
    Ok((x, wide))
}

fn check(output: &Array, rows: i32, width: i32) -> Result<Vec<u16>> {
    ensure!(output.shape() == [rows, width] && output.dtype() == Dtype::Float16);
    let values = output.to_f16_bits()?;
    ensure!(values.len() == (rows * width) as usize && !values.is_empty());
    ensure!(values.iter().all(|v| v & 0x7c00 != 0x7c00));
    ensure!(values.iter().any(|v| v & 0x7fff != 0));
    Ok(values)
}

fn scalar(p: &Exl3Linear, x: &Array) -> Result<Vec<u16>> {
    let mut bits = Vec::new();
    let rows = x.shape()[0];
    for start in (0..rows).step_by(64) {
        let end = rows.min(start + 64);
        let lines = (start..end)
            .map(|r| p.forward(&x.slice(0, r, r + 1)?))
            .collect::<Result<Vec<_>>>()?;
        let y = Array::concatenate(&lines.iter().collect::<Vec<_>>(), 0)?;
        bits.extend(check(&y, end - start, p.cols)?);
    }
    ensure!(bits.len() == (rows * p.cols) as usize);
    Ok(bits)
}

fn snapshot() -> Result<Checkpoint> {
    ensure!(array::supports_exl3_tensor_ops()?, "physical M5 required");
    array::set_default_cache_limit(512 << 20)?;
    let dir = std::env::var_os("NEMO_TEST_SNAPSHOT").context("set NEMO_TEST_SNAPSHOT")?;
    let cp = crate::checkpoint::inspect(std::path::Path::new(&dir))?;
    ensure!(cp.model_type == "mistral_large5");
    Ok(cp)
}

fn geometries(cp: &Checkpoint) -> Result<BTreeMap<[usize; 3], (&str, usize)>> {
    let mut table = BTreeMap::new();
    for key in cp.modules.iter().filter(|s| !s.contains(".experts.")) {
        let shape: [usize; 3] = cp.tensors[&format!("{key}.trellis")].shape[..].try_into()?;
        let (_, count) = table.entry(shape).or_insert((key.as_str(), 0));
        *count += 1;
    }
    ensure!(table.len() == 14 && table.values().map(|v| v.1).sum::<usize>() == 313);
    Ok(table)
}

#[test]
#[ignore = "physical Apple M5 and Henk0o Nano EXL3 MCG 2.045 bpw"]
fn matches_scalar_projection_on_every_dense_geometry() -> Result<()> {
    let cp = snapshot()?;
    ensure!(
        Exl3Linear::nano_hybrid_available(),
        "M5 sparse MMA self-test failed"
    );
    let mut checked = 0;
    for (_, (name, _)) in geometries(&cp)? {
        let p = Exl3Linear::from_checkpoint(&cp, name)?;
        let rows = if name == "output" { 1 } else { LIMIT };
        let (x, wide) = inputs(rows, p.rows)?;
        let reference = scalar(&p, &x)?;
        for n in [1, 2, 3, 4, 5, 15, 16, 17, 127, 128, 129, 1924, 2047, 2048] {
            if n > rows {
                continue;
            }
            let prefix = x.slice(0, 0, n)?;
            let got = check(&p.forward_nano_exact(&prefix)?, n, p.cols)?;
            if let Some(i) = got.iter().zip(&reference).position(|(a, b)| a != b) {
                anyhow::bail!(
                    "{name} n={n} first mismatch at {i}: {:04x} != {:04x}",
                    got[i],
                    reference[i]
                );
            }
            let y = p.forward_nano_exact(&wide.slice(0, 0, n)?)?;
            ensure!(y.shape() == [n, p.cols] && y.dtype() == Dtype::Float32);
            let values = y.to_f32()?;
            ensure!(values.len() == got.len());
            ensure!(
                values.iter().zip(&got).all(|(&v, &b)| v.is_finite()
                    && v.to_bits() == half::f16::from_bits(b).to_f32().to_bits()),
                "{name} n={n} FP32 output differs"
            );
            checked += got.len();
        }
        eprintln!(
            "ok {name} {}x{} k={} rows={rows} checked={checked} per dtype",
            p.rows, p.cols, p.k
        );
    }
    assert!(checked > 0);
    let mut p = Exl3Linear::from_checkpoint(&cp, "layers.0.attention.wq")?;
    for dtype in [Dtype::Float16, Dtype::Float32] {
        for shape in [vec![p.rows], vec![2, p.rows - 1], vec![2049, p.rows]] {
            let x = Array::zeros_dtype(&shape, dtype)?;
            assert!(p.forward_nano_exact(&x).is_err());
        }
    }
    for dtype in [Dtype::UInt16, Dtype::UInt32, Dtype::BFloat16] {
        let x = Array::zeros_dtype(&[1, p.rows], dtype)?;
        assert!(p.forward_nano_exact(&x).is_err());
    }
    // This checkpoint has no dense bias. Add one to exercise the required
    // order of operations without using the candidate as its own oracle.
    ensure!(p.bias.is_none());
    let (a, wide) = inputs(17, p.rows)?;
    let base = Array::from_f16_bits(&scalar(&p, &a)?, &[17, p.cols])?;
    for dtype in [Dtype::Float16, Dtype::Float32] {
        let bias = inputs(1, p.cols)?.1.reshape(&[p.cols])?.astype(dtype)?;
        let target = base.add(&bias)?.astype(Dtype::Float32)?;
        let expected = target.to_f32()?;
        ensure!(expected.len() == 17 * p.cols as usize && expected.iter().all(|v| v.is_finite()));
        if dtype == Dtype::Float16 {
            let wrong = base
                .astype(Dtype::Float32)?
                .add(&bias.astype(Dtype::Float32)?)?
                .to_f32()?;
            ensure!(wrong.len() == expected.len() && wrong != expected);
        }
        p.bias = Some(bias);
        for n in [1, 17] {
            let y = p.forward_nano_exact(&wide.slice(0, 0, n)?)?;
            ensure!(y.shape() == [n, p.cols] && y.dtype() == Dtype::Float32);
            let got = y.to_f32()?;
            ensure!(
                got.len() == (n * p.cols) as usize
                    && got
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "physical Apple M5 with MPP"]
fn m5_rejects_mismatched_dense_layout() -> Result<()> {
    ensure!(array::supports_exl3_tensor_ops()? && Exl3Linear::nano_hybrid_available());
    for (name, original, replacement) in [
        ("probe_bad_simd_order", "k == row", "k == 7 - row"),
        ("probe_bad_map", "x[0] == k", "x[0] == k + 1"),
        ("probe_bad_order", "slots[row]", "slots[7 - row]"),
        ("probe_bad_lane", "8 * row + col + 1", "8 * row + col"),
    ] {
        let mutant = PROBE.replace(original, replacement);
        ensure!(mutant != PROBE && !probe_layout(name, &mutant)?);
    }
    ensure!(probe_layout("probe_dense_layout_restored", PROBE)?);
    Ok(())
}

#[test]
#[ignore = "physical Apple M5 and Henk0o Nano EXL3 MCG 2.045 bpw"]
fn fused_epilogue_preserves_rounding_and_nonfinite_bits() -> Result<()> {
    let cp = snapshot()?;
    ensure!(Exl3Linear::nano_hybrid_available());
    let mut geometries_checked = 0;
    for (_, (name, _)) in geometries(&cp)? {
        let p = Exl3Linear::from_checkpoint(&cp, name)?;
        if !nano_epilogue(p.rows, p.cols, p.k, p.splits(p.rows / 16, p.cols / 16)) {
            continue;
        }
        ensure!(p.bias.is_none());
        let n = 17;
        let mut values = inputs(n, p.rows)?.1.to_f32()?;
        for (i, v) in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            65504.,
            1e10,
            -1e10,
        ]
        .into_iter()
        .enumerate()
        {
            values[(i + 1) * p.rows as usize + 17] = v;
        }
        let x = Array::from_f32(&values, &[n, p.rows])?;
        let bits = |y: Array| -> Result<Vec<u32>> {
            ensure!(y.shape() == [n, p.cols] && y.dtype() == Dtype::Float32);
            let v = y.to_f32()?;
            ensure!(
                v.len() == (n * p.cols) as usize
                    && v.iter().any(|f| f.is_finite() && *f != 0.0)
                    && v.iter().any(|f| !f.is_finite())
            );
            Ok(v.into_iter().map(f32::to_bits).collect())
        };
        let raw = p.nano_product(&x, n, false, None)?;
        let reference = bits(p.nano_finish(&raw, n, Dtype::Float32)?)?;
        ensure!(
            bits(p.forward_nano_exact(&x)?)? == reference,
            "epilogue {name}"
        );
        let wrong = Array::zeros_dtype(&[p.cols], Dtype::Float16)?;
        let bad = p
            .nano_product(&x, n, false, Some(&wrong))?
            .reshape(&[n, p.cols])?;
        let wrong_values = bad.to_f32()?;
        ensure!(
            wrong_values.len() == reference.len()
                && wrong_values
                    .iter()
                    .zip(&reference)
                    .any(|(x, b)| x.is_finite()
                        && f32::from_bits(*b).is_finite()
                        && x.to_bits() != *b)
        );
        ensure!(p.nano_product(&x, n, false, Some(&x)).is_err());
        geometries_checked += 1;
    }
    ensure!(geometries_checked == 6);
    Ok(())
}
