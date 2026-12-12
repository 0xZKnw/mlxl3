use super::*;
use crate::qwen35::MIA_GDN_HITS;

fn stimulus(rows: i32, seed: u64) -> Result<Array> {
    let a = Array::from_f32(&noise(seed, rows as usize * 2048), &[1, rows, 2048])?
        .astype(Dtype::Float16)?;
    a.eval()?;
    Ok(a)
}

fn finite_bytes(a: &Array, shape: &[i32], dtype: Dtype) -> Result<Vec<u8>> {
    ensure!(
        a.shape() == shape && a.dtype() == dtype,
        "unexpected GDN output"
    );
    let bytes = a.to_bytes()?;
    let count = shape.iter().map(|&d| d as usize).product::<usize>();
    let ok = match dtype {
        Dtype::Float16 => {
            bytes.len() == count * 2
                && bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|v| u16::from_ne_bytes(*v) & 0x7c00 != 0x7c00)
        }
        Dtype::Float32 => {
            bytes.len() == count * 4
                && bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|v| f32::from_ne_bytes(*v).is_finite())
        }
        _ => false,
    };
    ensure!(
        ok && count > 0 && bytes.iter().any(|&v| v != 0),
        "invalid or empty GDN result"
    );
    Ok(bytes)
}

fn transition(gdn: &mut GatedDelta, x: &Array) -> Result<[Vec<u8>; 3]> {
    let y = gdn.forward(x)?;
    let (conv, rec) = gdn.states()?;
    Array::eval_many(&[&y, conv, rec])?;
    Ok([
        finite_bytes(&y, x.shape(), Dtype::Float16)?,
        finite_bytes(conv, &[1, 3, 8192], Dtype::Float16)?,
        finite_bytes(rec, &[1, 32, 128, 128], Dtype::Float32)?,
    ])
}

#[test]
#[ignore = "requires isolated M5 and MLXL3_QWEN4_TEST_MODEL=Mia v2 MUL1"]
fn mia_gdn_prefill_grid_matches_stock() -> Result<()> {
    let mut model = test_model().context("missing Mia v2 model")?;
    let x = stimulus(512, 159)?;
    let mut layers = 0;
    for layer in &mut model.layers {
        let Mixer::Gdn(gdn) = &mut layer.mixer else {
            continue;
        };
        MIA_GDN_HITS.with(|v| v.set((0, 0)));
        gdn.set_mia_prefill_for_test(false, false)?;
        let reference = gdn.prefill_inputs(&x, 512, false)?;
        ensure!(reference.len() == 2);
        let q = finite_bytes(&reference[0], &[1, 512, 8192], Dtype::Float16)?;
        let z = finite_bytes(&reference[1], &[1, 512, 4096], Dtype::Float16)?;
        gdn.reset();
        let state = transition(gdn, &x)?;
        gdn.set_mia_prefill_for_test(true, false)?;
        let candidate = gdn.prefill_inputs(&x, 512, false)?;
        ensure!(candidate.len() == 2);
        ensure!(q == finite_bytes(&candidate[0], &[1, 512, 8192], Dtype::Float16)?);
        ensure!(z == finite_bytes(&candidate[1], &[1, 512, 4096], Dtype::Float16)?);
        gdn.reset();
        ensure!(
            state == transition(gdn, &x)?,
            "GDN state mismatch at {layers}"
        );
        ensure!(
            MIA_GDN_HITS.with(std::cell::Cell::get) == (2, 0),
            "grouped dispatch missing"
        );
        if layers == 0 {
            crate::linear::MIA_GDN_WRONG_SCALE.with(|v| v.set(true));
            let bad = gdn.prefill_inputs(&x, 512, false);
            crate::linear::MIA_GDN_WRONG_SCALE.with(|v| v.set(false));
            let bad = bad?;
            ensure!(q == finite_bytes(&bad[0], &[1, 512, 8192], Dtype::Float16)?);
            ensure!(
                z != finite_bytes(&bad[1], &[1, 512, 4096], Dtype::Float16)?,
                "scale mutation went undetected"
            );
        }
        layers += 1;
    }
    ensure!(layers == 30);
    Ok(())
}

#[test]
#[ignore = "requires isolated M5 and MLXL3_QWEN4_TEST_MODEL=Mia v2 MUL1"]
fn mia_gdn_prefill_tails_match_stock() -> Result<()> {
    let mut model = test_model().context("missing Mia v2 model")?;
    let seed = stimulus(512, 271)?;
    let mut layers = 0;
    for layer in &mut model.layers {
        let Mixer::Gdn(gdn) = &mut layer.mixer else {
            continue;
        };
        gdn.set_mia_prefill_for_test(false, false)?;
        gdn.reset();
        let _ = transition(gdn, &seed)?;
        let (conv, recurrent) = gdn.states()?;
        let initial = (conv.try_clone()?, recurrent.try_clone()?);
        for rows in [62, 63, 64, 65, 127, 128, 129] {
            let x = stimulus(rows, 31 + rows as u64)?;
            let restore = |gdn: &mut GatedDelta| {
                gdn.set_state(Some(initial.0.try_clone()?), Some(initial.1.try_clone()?))
            };
            gdn.set_mia_prefill_for_test(false, false)?;
            restore(gdn)?;
            let a = transition(gdn, &x)?;
            gdn.set_mia_prefill_for_test(false, true)?;
            restore(gdn)?;
            MIA_GDN_HITS.with(|v| v.set((0, 0)));
            ensure!(
                a == transition(gdn, &x)?,
                "tail mismatch on layer {layers}, rows {rows}"
            );
            ensure!(
                MIA_GDN_HITS.with(std::cell::Cell::get)
                    == (0, u32::from(matches!(rows, 63 | 64 | 128))),
                "tail dispatch mismatch at {rows}"
            );
        }
        layers += 1;
    }
    ensure!(layers == 30);
    Ok(())
}
