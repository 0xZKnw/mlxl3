use super::*;

fn load_bank(layer: usize) -> Result<Exl3SwitchGlu> {
    ensure!(array::is_m5_gpu()?, "test requires M5");
    let path = std::env::var_os("MLXL3_QWEN4_TEST_MODEL").context("missing Mia v2")?;
    let cp = crate::checkpoint::inspect(std::path::Path::new(&path))?;
    let bank = Exl3SwitchGlu::from_checkpoint(
        &cp,
        &format!("model.language_model.layers.{layer}.mlp.experts"),
        256,
        8,
    )?;
    ensure!(bank.mia_prefill_bank(), "expected Mia v2 K2 MUL1 bank");
    Ok(bank)
}

fn inputs(rows: i32) -> Result<(Array, Array, Array)> {
    let n = usize::try_from(rows)?;
    let x = Array::from_f32(
        &(0..n * 2048)
            .map(|i| (((i * 73 + i / 2048 * 31) % 739) as f32 - 369.0) / 201.0)
            .collect::<Vec<_>>(),
        &[rows, 2048],
    )?;
    // One dense segment for each of the first eight experts, then dispersed routes.
    let ids = (0..n * 8)
        .map(|i| {
            let row = i / 8;
            ((i % 8 + if row < 64 { 0 } else { row * 37 }) % 256) as u32
        })
        .collect::<Vec<_>>();
    let scores = (0..n * 8)
        .map(|i| ((i % 8 + 1) as f32) / 36.0)
        .collect::<Vec<_>>();
    Ok((
        x,
        Array::from_u32(&ids, &[rows, 8])?,
        Array::from_f32(&scores, &[rows, 8])?,
    ))
}

fn checked_bytes(a: &Array, shape: [i32; 2]) -> Result<Vec<u8>> {
    ensure!(a.shape() == shape, "wrong shape");
    let values = a.astype(Dtype::Float32)?.to_f32()?;
    ensure!(
        values.len() == (shape[0] * shape[1]) as usize
            && values.iter().all(|v| v.is_finite())
            && values.iter().any(|v| *v != 0.0),
        "invalid expert output"
    );
    a.to_bytes()
}

#[test]
#[ignore = "physical M5, Mia v2, TRELLIS_MIA_PREFILL_K2=1"]
fn mia_prefill_k2_products_match_reference() -> Result<()> {
    for layer in [0, 17] {
        let mut bank = load_bank(layer)?;
        ensure!(
            bank.prefill_reader == QmmReader::Compact,
            "missing prefill K2 option"
        );
        let (x, ids, scores) = inputs(73)?;
        let flat = ids.reshape(&[-1])?;
        let plan = route_plan(&flat, 73, 8, 256, false)?;
        for (trellis, input, output, offset) in [
            (&bank.gu_trellis, 2048, 512, 0),
            (&bank.gu_trellis, 2048, 512, 8192),
            (&bank.down_trellis, 512, 2048, 0),
        ] {
            let values = (0..plan.padded * input)
                .map(|i| half::f16::from_f32(((i * 79 % 463) as f32 - 231.0) / 317.0).to_bits())
                .collect::<Vec<_>>();
            let prepared = Array::from_f16_bits(&values, &[plan.padded, input])?;
            let project = |reader| -> Result<Vec<u8>> {
                let out = expert_segmented_qmm_rate(
                    &prepared,
                    trellis,
                    &plan,
                    input,
                    output,
                    256,
                    offset,
                    2,
                    false,
                    Codebook::Mul1,
                    reader,
                )?;
                checked_bytes(&out, [plan.slots, output])
            };
            let reference = project(QmmReader::Reference)?;
            ensure!(
                reference == project(QmmReader::Compact)?,
                "projection mismatch layer {layer}, in {input}, offset {offset}"
            );
            ensure!(
                reference != project(QmmReader::Mutated)?,
                "undetected source-index mutation"
            );
        }
        let count = MIA_QMM_COMPACT_CALLS.with(std::cell::Cell::get);
        let actual = checked_bytes(&bank.forward(&x, &ids, &scores)?, [73, 2048])?;
        ensure!(
            MIA_QMM_COMPACT_CALLS.with(std::cell::Cell::get) - count == 3,
            "missing prefill dispatch"
        );
        bank.prefill_reader = QmmReader::Reference;
        ensure!(
            actual == checked_bytes(&bank.forward(&x, &ids, &scores)?, [73, 2048])?,
            "MoE mismatch"
        );
    }
    Ok(())
}

#[test]
#[ignore = "physical M5, Mia v2, TRELLIS_MIA_PREFILL_SMALL=1"]
fn mia_prefill_small_matches_mapped() -> Result<()> {
    let mut bank = load_bank(0)?;
    ensure!(bank.prefill_small, "missing small prefill option");
    bank.prefill_reader = QmmReader::Reference;
    for rows in [31, 32, 40, 48, 56, 62, 63, 64, 65] {
        let (x, ids, scores) = inputs(rows)?;
        bank.prefill_small = false;
        let reference = checked_bytes(&bank.forward(&x, &ids, &scores)?, [rows, 2048])?;
        bank.prefill_small = true;
        let count = crate::linear::MIA_STREAM_CALLS.with(std::cell::Cell::get);
        let actual = checked_bytes(&bank.forward(&x, &ids, &scores)?, [rows, 2048])?;
        ensure!(actual == reference, "mapped small mismatch at {rows}");
        let delta = crate::linear::MIA_STREAM_CALLS.with(std::cell::Cell::get) - count;
        ensure!(
            delta == if (32..64).contains(&rows) { 2 } else { 0 },
            "wrong small dispatch for {rows}: {delta}"
        );
    }
    Ok(())
}
