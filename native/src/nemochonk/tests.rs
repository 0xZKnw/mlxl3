#[test]
fn short_context_includes_the_prompt() {
    assert!(super::short_context(2047, 1));
    assert!(super::short_context(1, 2047));
    for pair in [(0, 1), (1, 0), (2048, 1), (1, usize::MAX), (2047, 2)] {
        assert!(!super::short_context(pair.0, pair.1));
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
