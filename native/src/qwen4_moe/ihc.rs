use super::*;

/// Check shapes, nonempty finite values, and all FP32 bits (including signed zero).
fn checked_words(value: &Array, rows: i32) -> Result<Vec<u8>> {
    assert_eq!(value.shape(), [rows, 8192]);
    assert_eq!(value.dtype(), Dtype::Float32);
    let bytes = value.to_bytes()?;
    assert_eq!(bytes.len(), rows as usize * 8192 * 4);
    assert!(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|word| { f32::from_ne_bytes(*word).is_finite() })
    );
    Ok(bytes)
}

#[test]
#[ignore = "requires the real Mia v2 checkpoint and physical M5; run alone"]
fn mia_prefill_write_norm_matches_both_outputs() -> Result<()> {
    let model = test_model().context("set MLXL3_QWEN4_TEST_MODEL to Mia v2")?;
    assert_eq!(model.layers.len(), 40);
    for (case, rows) in [2, 45, 512].into_iter().enumerate() {
        let mut streams = noise(4000 + case as u64, rows as usize * 8192);
        let mut gate = noise(5000 + case as u64, rows as usize * 4);
        let mut branch = noise(6000 + case as u64, rows as usize * 2048);
        // The F32 case distinguishes the separately rounded product from an FMA.
        streams[0] = -f32::from_bits(0x3f800002);
        gate[0] = f32::from_bits(0x3f800001);
        branch[0] = gate[0];
        let streams = Array::from_f32(&streams, &[rows, 8192])?;
        let gate = Array::from_f32(&gate, &[rows, 4])?;
        let branch = Array::from_f32(&branch, &[rows, 2048])?;
        for dtype in [Dtype::Float32, Dtype::Float16] {
            let branch = branch.astype(dtype)?;
            // All 40 real gain arrays at two rows, then first and last at larger sizes.
            for (i, layer) in model.layers.iter().enumerate() {
                if rows > 2 && i != 0 && i != 39 {
                    continue;
                }
                assert!(layer.mlp_hc.mia_mlp);
                let norm = &layer.mlp_hc.norm;
                let (state, normalized) = hc_glue::with(false, || -> Result<_> {
                    let state = Hc::write(&streams, &branch, &gate, 2048)?;
                    let normalized = norm.forward(&state)?;
                    Ok((
                        checked_words(&state, rows)?,
                        checked_words(&normalized, rows)?,
                    ))
                })?;
                let run = |mode| -> Result<_> {
                    let (updated, scaled) = hc_glue::with(true, || {
                        hc_glue::with_write_norm(mode, || {
                            hc_glue::write_norm(&streams, &branch, &gate, norm)
                        })
                    })?
                    .context("Mia fused write/norm was not selected")?;
                    Ok((
                        checked_words(&updated, rows)?,
                        checked_words(&scaled, rows)?,
                    ))
                };
                let (a, b) = run(1)?;
                assert!(
                    a == state && b == normalized,
                    "layer {i}, rows {rows}, {dtype:?}"
                );
                if i == 0 && rows == 2 && dtype == Dtype::Float32 {
                    assert_eq!(&state[..4], &0.0f32.to_ne_bytes());
                    let (wrong_state, wrong_norm) = run(2)?;
                    assert!(wrong_state != state && wrong_norm != normalized);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the real Mia v2 checkpoint and physical M5; run alone"]
fn mia_prefill_write_norm_runs_in_all_trunk_layers() -> Result<()> {
    let mut model = test_model().context("set MLXL3_QWEN4_TEST_MODEL to Mia v2")?;
    assert_eq!(model.layers.len(), 40);
    let tokens = prompt_tokens(65);
    let mut run = |mode| -> Result<_> {
        model.reset();
        hc_glue::WRITE_NORM_CALLS.with(|n| n.set(0));
        hc_glue::with(true, || {
            hc_glue::with_write_norm(mode, || -> Result<_> {
                let mut values = Vec::new();
                for chunk in [&tokens[..64], &tokens[64..]] {
                    let logits = model.forward_tokens(chunk)?;
                    assert_eq!(logits.shape(), [1, 1, model.dims.vocab]);
                    assert!(logits.to_f32()?.iter().all(|v| v.is_finite()));
                    values.push(logits.to_bytes()?);
                    values.extend(state_bytes(&model)?);
                }
                Ok((values, hc_glue::WRITE_NORM_CALLS.with(std::cell::Cell::get)))
            })
        })
    };
    let (canonical, base_calls) = run(0)?;
    let (actual, fused_calls) = run(1)?;
    assert_eq!((base_calls, fused_calls), (0, 40));
    assert_eq!(first_difference(&canonical, &actual), None);
    Ok(())
}
