//! The card's text against the app's own `BenchmarkCard.swift` (oracle in `MLXL3_CARD_ORACLE`).

use serde_json::{Value, json};

use super::*;

#[test]
fn names_versions_hardware_and_text() {
    assert_eq!(
        display_name("/models/Qwen4-35B-A3B-EXL3-v2-12GB-0989dd0c"),
        "Qwen4 35B A3B · 2 bpw"
    );
    assert_eq!(
        display_name("/models/Qwen3.6-35B-exl3-1234abcd"),
        "Qwen3.6-35B-exl3"
    );
    assert_eq!(
        display_name("Qwen-1234ABCD"),
        "Qwen-1234ABCD",
        "an uppercase suffix is a name"
    );
    assert_eq!(
        display_name("-1234abcd"),
        "-1234abcd",
        "a name that is only the suffix stays"
    );
    assert_eq!(
        display_name(&"a".repeat(49)),
        format!("{}…", "a".repeat(47))
    );
    assert_eq!(display_name("Mo\u{7}del"), "Model");
    assert_eq!(display_name(" "), MISSING);
    assert_eq!(
        engine_version("mlx · 2.5.20 · qwen35 · 9f2c1ab · mlx 0.30.1").as_deref(),
        Some("2.5.20")
    );
    assert_eq!(engine_version("mlx · 2 · x"), None);
    assert_eq!(
        hardware("Mac17,2 · Apple M5 Pro · 51539607552 B"),
        (Some("Apple M5 Pro".into()), Some(51_539_607_552))
    );
    assert_eq!(hardware("Mac · — · 0 B"), (None, None));
    assert_eq!(
        (speed(Some(1234.5)), speed(Some(61.25)), speed(Some(0.0))),
        ("1,234".into(), "61.2".into(), MISSING.into())
    );
    assert_eq!(
        (duration(Some(0.24)), duration(Some(6.2)), duration(None)),
        ("240 ms".into(), "6.20 s".into(), MISSING.into())
    );
    assert_eq!(
        (bits(Some(2.49)), bits(Some(4.0)), bits(Some(-1.0))),
        (Some("2.49 bpw".into()), Some("4 bpw".into()), None)
    );
    assert_eq!(memory(Some(51_539_607_552)), "48 GB");
    assert_eq!(
        (
            decimal(-0.0004, 0, 2),
            decimal(-0.0, 1, 1),
            decimal(-0.0051, 0, 2)
        ),
        ("-0".into(), "-0.0".into(), "-0.01".into()),
        "Foundation keeps the sign"
    );
}

#[test]
fn a_generation_card_keeps_no_prompt_answer_or_path_and_round_trips() {
    let sample = json!({"model": "/Users/me/models/Qwen-exl3-1234abcd", "bits": 2.49, "runtime": "mlx · 2.5.20 · x", "hardware": "Mac17,2 · Apple M5 Pro · 51539607552 B",
        "mtp": true, "dflash": false, "stats": {"decode_tps": 61.4, "generated_tokens": 120, "prompt_tokens": 600, "prefill_tps": 1500.0, "ttft_seconds": 0.18,
        "end_to_end_ttft_seconds": 0.24, "mtp_blocks": 40, "mtp_proposed_tokens": 120, "mtp_accepted_tokens": 87}});
    let card = generation(&sample, Some("fallback".into()), Some(1));
    assert_eq!(
        (card.chip.as_deref(), card.memory, card.engine.as_deref()),
        (Some("Apple M5 Pro"), Some(51_539_607_552), Some("2.5.20"))
    );
    let e = &card.entries[0];
    assert_eq!(
        (
            e.model.as_str(),
            e.drafter,
            drafter_text(e).as_str(),
            e.first_token_seconds
        ),
        ("Qwen-exl3", Some(Drafter::Mtp), "MTP · 72%", Some(0.24))
    );
    assert!(
        card.all_text().iter().all(|t| !t.contains("/Users")),
        "{:?}",
        card.all_text()
    );
    assert_eq!(card.file_name(), "Trellis-benchmark-Qwen-exl3.png");
    assert_eq!(Card::from_json(&card.to_json()), Some(card.clone()));
    // Drafter order: DSpark, then DFlash2, then MTP; switched on without proposals: no rate.
    assert_eq!(
        drafter(
            &json!({"dspark_blocks": 1, "mtp_blocks": 3, "dspark_proposed_tokens": 4, "dspark_accepted_tokens": 5}),
            true,
            true
        ),
        (Drafter::DSpark, None)
    );
    assert_eq!(drafter(&json!({}), true, false), (Drafter::Mtp, None));
    assert_eq!(drafter(&json!({}), false, false), (Drafter::None, None));
}

#[test]
#[ignore = "needs MLXL3_CARD_ORACLE (cases.jsonl + swift.jsonl from BenchmarkCard.swift)"]
fn swift_oracle() {
    let Some(dir) = std::env::var_os("MLXL3_CARD_ORACLE").map(std::path::PathBuf::from) else {
        return;
    };
    let cases: Vec<Value> = std::fs::read_to_string(dir.join("cases.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let want: Vec<Value> = std::fs::read_to_string(dir.join("swift.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(cases.len(), want.len());
    let mut differences = vec![];
    for (c, w) in cases.iter().zip(&want) {
        let name = c["name"].as_str().unwrap();
        let x = c["x"].as_f64();
        let (chip, mem) = hardware(c["identity"].as_str().unwrap());
        let e = Entry {
            model: display_name(name),
            drafter: c["drafter"].as_str().and_then(Drafter::from_raw),
            acceptance: c["acceptance"].as_f64(),
            ..Entry::default()
        };
        let entries = if c["pair"].as_bool().unwrap() {
            vec![e.clone(), e.clone()]
        } else {
            vec![e.clone()]
        };
        let mut got = json!({"display": display_name(name), "engine": engine_version(c["runtime"].as_str().unwrap()), "chip": chip, "memory": mem,
            "speed": speed(x), "duration": duration(x), "bits": bits(x), "mem": memory(c["bytes"].as_u64()), "drafterText": drafter_text(&e),
            "file": Card { entries, ..Card::default() }.file_name()});
        if let Some(x) = x.filter(|x| x.is_finite() && x.abs() < 1e15) {
            got["integer"] = json!(integer(x as i64));
            got["decimal"] = json!(decimal(x, 0, 2))
        }
        if &got != w {
            differences.push(format!("{c}\n  rust  {got}\n  swift {w}"))
        }
    }
    println!("{} cases, {} differences", cases.len(), differences.len());
    assert!(
        differences.is_empty(),
        "{}",
        differences
            .iter()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
