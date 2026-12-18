#[test]
fn automatic_experts_require_a_supported_gpu_and_enough_ram() {
    let minimum = 24 * 1024u64.pow(3);
    assert_eq!(default_expert_slots(true, None), None);
    assert_eq!(default_expert_slots(false, Some(u64::MAX)), None);
    assert_eq!(default_expert_slots(true, Some(minimum - 1)), None);
    assert_eq!(default_expert_slots(true, Some(minimum)), Some(32));
    assert_eq!(default_expert_slots(true, Some(u64::MAX)), Some(32));
    use decode_budget::*;
    assert_eq!(layer_limit(0), Some(192 << 20));
    let boundary = 12_000_000_000 - (1568 << 20) - 139264 * 5280 - 28 * 10 * 1_638_400;
    assert_eq!(layer_limit(boundary), Some(16_384_000));
    assert_eq!(layer_limit(boundary + 1), None);
    assert!(adjacent(20, 786432, 786452));
    for next in [20, 786451, 786453] {
        assert!(!adjacent(20, 786432, next));
    }
    assert!(!adjacent(u64::MAX, 1, 0));
    assert_eq!(layer_limit(u64::MAX), None);
    assert_eq!(row_offset(6148, 262143, 2), Some(1610618884 - 6144));
    assert_eq!(row_offset(0, 262144, 2), None);
    assert_eq!(row_offset(u64::MAX - 6143, 0, 2), None);
    assert_eq!(row_offset(0, 0, 1), None);
}

#[test]
fn trellis_split_only_for_short_batches() {
    for misses in 0..=10 {
        for (size, half) in [(1_179_648, 589_824), (1_572_864, 786_432)] {
            let expected = matches!(misses, 1 | 2).then_some(half);
            assert_eq!(decode_budget::split_at(misses, size), expected);
            for other in [0, 19456, size - 1, size + 1, usize::MAX] {
                assert_eq!(decode_budget::split_at(misses, other), None);
            }
        }
    }
}

#[test]
fn expert_retention_bounds() {
    for cap in [0, 9, 10, 11, 32, 64, 65, 161, 162, usize::MAX] {
        for used in 0..=216 {
            for hits in 0..=11 {
                let keep = retain_experts(cap, used, hits);
                if (10..=161).contains(&cap) && used <= cap && hits <= used && hits <= 10 {
                    let total = used + (10 - hits);
                    assert_eq!(keep.unwrap() + 10, total.min(cap));
                } else {
                    assert!(keep.is_none());
                }
            }
        }
    }
}

#[test]
fn text_context_includes_the_prompt() {
    assert!(super::text_context(2047, 1));
    assert!(super::text_context(1, 2047));
    assert!(text_context(2048, 1));
    assert!(text_context(131071, 1));
    assert_eq!(reply_budget(131072, 131071, -1), Some(1));
    assert_eq!(reply_budget(131072, 131070, 999), Some(2));
    assert_eq!(reply_budget(131073, 131070, 1), None);
    assert_eq!(reply_budget(131072, 131072, -1), None);
    for pair in [(0, 1), (1, 0), (131072, 1), (1, usize::MAX), (131071, 2)] {
        assert!(!super::text_context(pair.0, pair.1));
    }
}

use super::*;
use std::io::Write;

pub(super) fn params() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/nemochonk-params.json"
    ))
    .unwrap()
}

#[test]
fn preview_metadata_and_budget() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let mut p = params();
    fs::write(path.join("params.json"), p.to_string())?;
    let result = plan(path, None, Some(4096), 4096)?;
    assert_eq!(result["slots_per_layer"], 96);
    assert_eq!(result["all_routed_bytes"], 22_827_614_208u64);
    assert_eq!(result["cold_bytes_per_token"], 445_851_840);
    let layers: Vec<_> = result["layers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l["sublayer"].as_u64().unwrap())
        .collect();
    assert_eq!(
        layers,
        [
            5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52,
            54, 57, 59, 61, 64, 66
        ]
    );
    assert!(plan(path, None, Some(425), 4096).is_err());
    assert_eq!(plan(path, None, Some(426), 4096)?["slots_per_layer"], 10);
    assert_eq!(plan(path, None, Some(65536), 4096)?["slots_per_layer"], 146);
    assert!(plan(path, None, Some(u64::MAX), 4096).is_err());
    assert!(plan(path, Some(path), Some(4096), 4096).is_err());
    fs::write(
        path.join("consolidated.safetensors.index.json"),
        r#"{"weight_map":{}}"#,
    )?;
    assert!(
        plan(path, None, Some(4096), 4096)
            .unwrap_err()
            .to_string()
            .contains("layers.5.gate")
    );
    p["moe"]["router_bias_space"] = json!("logit");
    assert!(check_params(&p).is_err());
    Ok(())
}

#[test]
fn selection_uses_bias_but_weights_do_not() -> Result<()> {
    let mut scores = [0.5; 512];
    let mut bias = [0.; 512];
    scores[511] = 0.25;
    bias[511] = 1.;
    let (ids, w) = route(&scores, &bias)?;
    assert_eq!(ids, [511, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert!((w.iter().sum::<f32>() - 3.16).abs() < 1e-6);
    assert_eq!(w[0] * 2., w[1]);
    assert!(route(&[0.; 512], &bias).is_err());
    assert!(route(&scores[..511], &bias).is_err());
    bias[0] = f32::NAN;
    assert!(route(&scores, &bias).is_err());
    Ok(())
}

#[test]
fn partial_selection_agrees_with_full_sort() -> Result<()> {
    let mut state = 17u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 26) as f32 / 64.
    };
    for _ in 0..128 {
        let scores = [(); 512].map(|_| sample());
        let bias = [(); 512].map(|_| sample() - 0.5);
        let mut order: Vec<_> = (0..512).collect();
        order.sort_by_key(|&i| -(((scores[i] + bias[i]) * 64.) as i32));
        let (ids, weights) = route(&scores, &bias)?;
        assert_eq!(ids.map(|i| i as usize), &order[..10]);
        let sum: f64 = order[..10].iter().map(|&i| scores[i] as f64).sum();
        for (i, w) in weights.iter().enumerate() {
            assert!((*w as f64 - scores[order[i]] as f64 * 3.16 / sum).abs() < 1e-6);
        }
    }
    Ok(())
}

// Real safetensors offsets and sizes, sparse payload. Only selected scales need writing.
pub(super) fn fixture(path: &Path, k: [usize; 2]) -> Result<BTreeMap<String, TensorInfo>> {
    let mut header = json!({});
    let mut cursor = 0u64;
    let mut add = |name: String, shape: &[usize], dtype: &str| {
        let start = cursor;
        cursor += shape.iter().product::<usize>() as u64 * if dtype == "I32" { 4 } else { 2 };
        header[name] = json!({"dtype":dtype,"shape":shape,"data_offsets":[start,cursor]});
    };
    for id in 0..512 {
        for (w, a, b, bits) in [("w1", 768, 4096, k[0]), ("w2", 4096, 768, k[1])] {
            let prefix = format!("layers.5.experts.{id}.{w}");
            add(format!("{prefix}.suh"), &[a], "F16");
            add(format!("{prefix}.svh"), &[b], "F16");
            add(format!("{prefix}.mul1"), &[], "I32");
            add(
                format!("{prefix}.trellis"),
                &[a / 16, b / 16, 16 * bits],
                "I16",
            );
        }
    }
    for (name, shape) in [
        ("gate.weight", vec![512, 3072]),
        ("router_biases", vec![512]),
        ("routed_expert_down_proj.weight", vec![768, 3072]),
        ("routed_expert_norm.weight", vec![768]),
        ("routed_expert_up_proj.weight", vec![3072, 768]),
        ("shared_experts.w1.weight", vec![4096, 3072]),
        ("shared_experts.w2.weight", vec![3072, 4096]),
    ] {
        add(format!("layers.5.{name}"), &shape, "F16");
    }
    let bytes = serde_json::to_vec(&header)?;
    let mut file = fs::File::create(path)?;
    file.write_all(&(bytes.len() as u64).to_le_bytes())?;
    file.write_all(&bytes)?;
    file.set_len(cursor + 8 + bytes.len() as u64)?;
    read_header(path)
}

#[test]
fn records_validate_all_slots_and_both_tile_widths() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut tensors = fixture(&dir.path().join("model.safetensors"), [1, 3])?;
    let records = Records::inspect(&tensors, 5)?;
    assert_eq!(records.layout.0, [1, 3]);
    for slot in 0..512 {
        for (i, start, n) in records.layout.destinations(slot) {
            assert_eq!(start, slot * n);
            assert_eq!(n, [1536, 8192, 4, 393216, 8192, 1536, 4, 1179648][i]);
        }
    }
    assert!(Records::inspect(&tensors, 6).is_err());
    let last = "layers.5.experts.511.w2.trellis";
    tensors.get_mut(last).unwrap().data_offsets[0] += 2;
    assert!(Records::inspect(&tensors, 5).is_err());
    tensors.get_mut(last).unwrap().data_offsets[0] -= 2;
    tensors.get_mut(last).unwrap().shape[2] = 32;
    assert!(Records::inspect(&tensors, 5).is_err());
    tensors.remove("layers.5.experts.0.w1.suh");
    assert!(Records::inspect(&tensors, 5).is_err());
    Ok(())
}

#[test]
fn memory_plan_fits_the_largest_whole_bank_across_contexts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("params.json"), params().to_string())?;
    for (positions, expected, count) in [
        (4096, 146, 4095u64),
        (32768, 142, 4000),
        (131072, 131, 3674),
    ] {
        let p = plan(dir.path(), None, None, positions)?;
        assert_eq!(p["slots_per_layer"], expected);
        assert_eq!(p["total_slots"], count);
        let total = p["estimated_total_bytes"].as_u64().unwrap();
        assert_eq!(
            total,
            5_435_817_984 + 5280 * (u64::from(positions) + 4096) + 1_592_328 * count
        );
        assert!(total <= 12_000_000_000 && total + 1_592_328 > 12_000_000_000);
    }
    assert_eq!(
        plan(dir.path(), None, None, MAX_CONTEXT)?["slots_per_layer"],
        22
    );
    for positions in [0, 1_048_577, u32::MAX] {
        assert!(plan(dir.path(), None, None, positions).is_err());
    }
    Ok(())
}

#[test]
fn header_accounting_excludes_experts_and_includes_promotions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let t = fixture(&dir.path().join("model.safetensors"), [2, 2])?;
    let dense = 4 * (512 * 3072 + 512 + 768) + 2 * (2 * 3072 * 768 + 2 * 3072 * 4096);
    assert_eq!(resident_bytes(&t, 512 * 1_592_328)?, dense);
    assert!(resident_bytes(&t, u64::MAX).is_err());
    assert_eq!(bank_budget(6 << 30, 4096, u64::MAX), Some(4_373_444_608));
    assert_eq!(bank_budget(u64::MAX, 4096, u64::MAX), None);
    Ok(())
}

#[test]
fn dsa_pages_keep_tail_and_reject_out_of_context_appends() {
    for n in [1, 4095, 4096, 4097, 8193, 131072, 1048576] {
        assert_eq!(attention_bytes(n), 5280 * (n + n.min(4096)) as u64);
        for used in [0, 1, 4095, 4096, n - 1, n, u32::MAX] {
            for rows in [0, 1, 2, 4096, 4097, u32::MAX] {
                let sum = u64::from(used) + u64::from(rows);
                let valid = rows > 0 && rows <= 4096 && sum <= u64::from(n);
                assert_eq!(append_end(n, used, rows), valid.then_some(sum as u32));
            }
        }
    }
}

#[test]
fn spare_budget_matches_exhaustive_mixed_banks() {
    // At most two remaining slots per layer. Enumerate all feasible triples
    // independently, including exhausted and partially affordable banks.
    for a in 1..=3 {
        for b in 1..=3 {
            for c in 1..=3 {
                let costs = [a, b, c];
                for budget in 0..=18 {
                    let (counts, left) = spread_spare(&costs, 510, budget);
                    let mut best = 0;
                    for x in 0..=2 {
                        for y in 0..=2 {
                            for z in 0..=2 {
                                if a * x + b * y + c * z <= budget {
                                    best = best.max(x + y + z);
                                }
                            }
                        }
                    }
                    assert!(counts.iter().all(|n| (510..=512).contains(n)));
                    assert_eq!(counts.iter().sum::<u64>(), 1530 + best);
                    assert_eq!(
                        left + counts
                            .iter()
                            .zip(costs)
                            .map(|(n, c)| (n - 510) * c)
                            .sum::<u64>(),
                        budget
                    );
                }
            }
        }
    }
    assert_eq!(spread_spare(&[5, 5, 5], 10, 21), (vec![12, 11, 11], 1));
}
#[test]
fn dense_tiles_cover_the_output_and_reject_invalid_geometry() {
    assert_eq!(super::rotation_grid(1, 768), Some([48, 1, 1]));
    assert_eq!(super::rotation_grid(10, 4096), Some([256, 10, 1]));
    assert_eq!(super::rotation_grid(20, 4096), Some([256, 20, 1]));
    assert_eq!(super::rotation_grid(20, 768), Some([48, 20, 1]));
    assert_eq!(super::expert_words(768, 4096, 2), Some(196608));
    assert_eq!(super::expert_words(4096, 768, 1), Some(98304));
    assert_eq!(super::expert_words(4096, 768, 2), Some(196608));
    assert_eq!(super::expert_words(768, 4096, 1), None);
    assert_eq!(super::expert_words(4096, 768, 3), None);
    for (n, d) in [
        (0, 768),
        (11, 4096),
        (19, 768),
        (21, 768),
        (usize::MAX, 768),
        (1, 128),
        (1, -1),
    ] {
        assert!(super::rotation_grid(n, d).is_none());
    }
    assert_eq!(super::gdp_grid(&[24, 128, 64]), Some(3072));
    for dims in [
        &[24, 128][..],
        &[24, 64, 128],
        &[23, 128, 64],
        &[24, 128, 64, 1],
    ] {
        assert!(super::gdp_grid(dims).is_none());
    }
    for (input, output, k, nt) in [
        (3072, 262144, 6, 2),
        (3072, 256, 4, 4),
        (12288, 3072, 4, 4),
        (768, 3072, 5, 4),
    ] {
        assert_eq!(
            super::nemo_tile(input, output, k, false),
            Some((nt, output * 16 / nt))
        );
    }
    for (input, output, k) in [
        (0, 256, 4),
        (3072, 129, 4),
        (128, 262272, 4),
        (12289, 256, 4),
        (128, 128, 7),
        (128, 128, usize::MAX),
        (i32::MIN, i32::MAX, 5),
    ] {
        for tuned in [false, true] {
            assert!(super::nemo_tile(input, output, k, tuned).is_none());
        }
    }
}

#[test]
fn paired_tiles_match_the_m5_sweep_and_preserve_unmeasured_shapes() {
    for (input, output, bits, width) in [
        (12288, 3072, 4, 2),
        (1536, 3072, 5, 2),
        (3072, 12288, 4, 2),
        (3072, 1536, 4, 1),
        (3072, 256, 4, 2),
        (3072, 262144, 6, 1),
        (3072, 3072, 4, 2),
        (3072, 4096, 4, 1),
        (3072, 4608, 4, 1),
        (3072, 768, 5, 1),
        (3072, 9216, 4, 1),
        (4096, 3072, 4, 2),
        (4096, 3072, 5, 1),
        (768, 3072, 5, 2),
        (3072, 4096, 5, 4),
        (3072, 262144, 4, 2),
        (3072, 40960, 6, 2),
    ] {
        assert_eq!(
            super::nemo_tile(input, output, bits, true),
            Some((width, output * 16 / width))
        );
        let original = if output == 262144 || output == 40960 {
            2
        } else {
            4
        };
        assert_eq!(
            super::nemo_tile(input, output, bits, false),
            Some((original, output * 16 / original))
        );
    }
}
#[test]
fn mtp_history_counts_only_the_last_eight_proposals() {
    for sequence in 0..1024u32 {
        let mut history = DraftHistory::default();
        let mut misses = Vec::new();
        for i in 0..10 {
            let hit = sequence & (1 << i) == 0;
            if !hit {
                misses.push(i);
            }
            history.record(hit);
            assert_eq!(
                history.stop(),
                misses.iter().filter(|&&m| i - m < 8).count() >= 2
            );
        }
    }
}

#[test]
fn mtp_commits_only_a_confirmed_nonterminal_second_row() {
    for (prompt, paired) in [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 2),
        (4, 2),
        (2046, 2044),
        (2047, 2046),
    ] {
        assert_eq!(paired_prefix(prompt), paired);
    }
    for (budget, draft, winner, keep) in [
        (0, 7, 7, false),
        (1, 7, 7, false),
        (2, 7, 7, true),
        (2, 2, 2, false),
        (2, 9, 2, false),
        (2047, 2, 9, false),
        (2047, 5, 6, false),
        (2047, 0, 0, true),
    ] {
        assert_eq!(keep_second(budget, draft, winner), keep);
    }
}

#[test]
fn mtp_rejects_bad_scores_and_preserves_target_ties() {
    for a in -2..=2 {
        for b in -2..=2 {
            for c in -2..=2 {
                let expected = [a, b, c].iter().position(|&x| x == a.max(b).max(c));
                for proposal in 0..3 {
                    assert_eq!(
                        verify_draft(&[a as f32, b as f32, c as f32], proposal),
                        expected
                    );
                }
            }
        }
    }
    assert_eq!(verify_draft(&[], 0), None);
    assert_eq!(verify_draft(&[0.], usize::MAX), None);
    assert_eq!(verify_draft(&[0., -0.], 1), Some(0));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(verify_draft(&[0., bad], 0), None);
        assert_eq!(verify_draft(&[0., bad], 1), None);
    }
}
#[test]
fn draft_blocks_retain_recent_context_and_map_complete_rotations() {
    let mut recent = super::DraftBlocks::default();
    assert_eq!(recent.sorted(), std::array::from_fn(|i| i as u32));
    for block in 256..320 {
        recent.observe(block * 128);
    }
    recent.observe(256 * 128 + 127);
    recent.observe(262143);
    recent.observe(2);
    let blocks = recent.sorted();
    assert_eq!(&blocks[255..258], &[255, 256, 258]);
    assert_eq!(&blocks[318..], &[319, 2047]);
    assert!(blocks.windows(2).all(|p| p[0] < p[1]));
    for (i, &block) in blocks.iter().enumerate() {
        for j in 0..128 {
            assert_eq!(
                super::draft_token(block, i * 128 + j),
                Some(block as usize * 128 + j)
            );
        }
    }
    assert_eq!(super::draft_token(2048, 0), None);
    assert_eq!(super::draft_token(0, 40960), None);
    let mut history = Vec::new();
    for i in 0..2048 {
        let id = (i * 7919) % 262144;
        recent.observe(id);
        history.push((id / 128) as u32);
        let result = recent.sorted();
        assert!(result.windows(2).all(|p| p[0] < p[1]));
        assert_eq!(result[255], 255);
        let mut seen = std::collections::BTreeSet::new();
        for &b in history.iter().rev().filter(|&&b| b >= 256) {
            assert!(result.contains(&b));
            seen.insert(b);
            if seen.len() == 64 {
                break;
            }
        }
    }
}
