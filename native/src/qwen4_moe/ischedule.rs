use super::*;

// A serial pass is the numerical oracle. The counter prevents an accidental
// fallback to the same schedule from passing the comparison.
#[test]
#[ignore = "Mia v2, M5, group 4, TRELLIS_MIA_PREFILL_TAIL=1 and TRELLIS_MIA_PREFILL_PIPE=1"]
fn mia_prefill_schedule_preserves_state() -> Result<()> {
    let mut model = test_model().context("set MLXL3_QWEN4_TEST_MODEL to Mia v2")?;
    ensure!(
        model.join_tail && model.overlap_pairs && model.moe_group() == 4,
        "expected both scheduling options and group 4"
    );
    let path = model.checkpoint_path().to_path_buf();
    let mut head = Qwen4MtpHead::load(&path, &model)?;
    assert_eq!(model.prefill_end(0, 575, false), Some(512));
    assert_eq!(model.prefill_end(0, 576, false), Some(576));
    assert_eq!(model.prefill_end(0, 576, true), Some(512));
    assert!(model.forward_group_hidden(&prompt_tokens(575)).is_err());
    assert_eq!(model.position(), 0);
    for (len, mtp, tail, pipe, expected) in [
        (576, false, true, false, 0),
        (640, false, true, false, 0),
        (1023, false, true, false, 0),
        (1024, false, false, true, 40),
        (1089, false, true, true, 40),
        (577, true, true, true, 40),
        (1600, true, true, true, 80),
    ] {
        let tokens = group_tokens(&model, len)?;
        let mut run = |join: bool, overlap: bool| -> Result<_> {
            model.reset();
            head.reset();
            model.join_tail = join;
            model.overlap_pairs = overlap;
            PAIR_SUBMITS.with(|n| n.set(0));
            let logits = if mtp {
                let mut start = 0;
                let mut out = None;
                while let Some(end) = model.prefill_end(start, len, false) {
                    out = Some(head.prefill_span(&mut model, &tokens, start, end)?);
                    start = end;
                }
                assert_eq!(head.position(), model.position() - 1);
                out.context("empty prefill")?
            } else {
                model.forward_tokens(&tokens)?
            };
            assert_eq!(model.position() as usize, len);
            assert_eq!(logits.shape(), [1, 1, model.dims.vocab]);
            assert!(!last_row(&logits)?.is_empty());
            let mut out = state_bytes(&model)?;
            // 30 pairs of GDN states, 10 QSA quartets and PLE history plus two IDs.
            assert_eq!(out.len(), 30 * 2 + 10 * 4 + 3);
            for layer in &model.layers {
                if let Mixer::Qsa(qsa) = &layer.mixer {
                    let has_tail = qsa.offset % qsa.d.ratio != 0;
                    assert_eq!(qsa.index_tail.is_some(), has_tail);
                    if let Some(tail) = &qsa.index_tail {
                        out.push(tail.to_bytes()?);
                    }
                }
            }
            out.push(logits.to_bytes()?);
            let hidden = model.mtp_hidden()?;
            assert_eq!(hidden.shape(), [1, 8192]);
            assert!(hidden.to_f32()?.iter().all(|v| v.is_finite()));
            out.push(hidden.to_bytes()?);
            assert!(out.iter().all(|v| !v.is_empty()));
            if mtp {
                let bytes = head.cache_bytes()?;
                assert_eq!(bytes.len(), 5);
                assert!(bytes[..4].iter().all(|v| !v.is_empty()));
                out.extend(bytes);
            }
            out.extend(continue_bytes(&mut model, &[], &[279, 3974, 13, 576])?);
            Ok((out, PAIR_SUBMITS.with(std::cell::Cell::get)))
        };
        let (reference, base) = run(false, false)?;
        let (actual, submits) = run(tail, pipe)?;
        assert_eq!((base, submits), (0, expected));
        assert_eq!(
            first_difference(&reference, &actual),
            None,
            "len={len} mtp={mtp}"
        );
        eprintln!(
            "schedule len={len} mtp={mtp} arrays={} submits={submits}",
            actual.len()
        );
    }
    Ok(())
}
