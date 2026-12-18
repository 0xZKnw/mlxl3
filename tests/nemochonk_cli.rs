use std::{fs, process::Command};

#[cfg(all(feature = "mlx", feature = "chat"))]
#[test]
#[ignore = "physical Apple GPU and local Henk0o 2.045 bpw snapshot required"]
fn desktop_bridge_recovers_and_streams_a_text_turn() -> anyhow::Result<()> {
    use serde_json::json;
    let path = std::env::var("NEMO_TEST_SNAPSHOT")?;
    let mtp = std::env::var_os("MLXL3_NEMO_MTP_HEAD").is_some();
    let requests = [
        json!({"type":"generate","request_id":"bad","messages":[{"role":"user","content":"describe","images":["x"]}]}),
        json!({"type":"generate","request_id":"ok","max_tokens":-1,"temperature":0.0,
            "mtp":true,"mtp_depth":1,"repetition_penalty":1.0,
            "messages":[{"role":"user","content":"Quelle est la capitale de la France ?"}]}),
        json!({"type":"shutdown"}),
    ];
    let events = run_bridge(&path, "37", &requests)?;
    assert_eq!(events[1]["type"], "ready");
    assert_eq!(events[1]["context_limit"], 37);
    assert_eq!(events[1]["mtp_supported"], mtp);
    let mode = events
        .iter()
        .find(|e| e["type"] == "generation_mode" && e["request_id"] == "ok")
        .unwrap();
    assert_eq!(mode["mtp_active"], mtp);
    assert_eq!(mode["mtp_depth"], usize::from(mtp));
    assert_eq!(events[2]["type"], "error");
    assert_eq!(events[2]["request_id"], "bad");
    let answer: String = events
        .iter()
        .filter(|v| v["type"] == "delta" && v["request_id"] == "ok" && v["phase"] == "answer")
        .map(|v| v["text"].as_str().unwrap())
        .collect();
    assert!(answer.contains("Paris"), "{events:?}");
    let done = events.last().unwrap();
    assert_eq!(done["type"], "complete");
    assert_eq!(done["request_id"], "ok");
    assert_eq!(done["assistant_context"], answer);
    assert_eq!(done["stats"]["prompt_tokens"], 13);
    let verified = done["stats"]["mtp_proposed"].as_u64().unwrap();
    let accepted = done["stats"]["mtp_accepted"].as_u64().unwrap();
    let windows = done["stats"]["mtp_windows"].as_u64().unwrap();
    let bonus = done["stats"]["mtp_bonus"].as_u64().unwrap();
    let paired = matches!(
        std::env::var("MLXL3_NEMO_MTP_WINDOW").as_deref(),
        Ok("2" | "2-io" | "auto" | "compact" | "compact-io")
    );
    assert_eq!(windows > 0, paired);
    let compact = matches!(
        std::env::var("MLXL3_NEMO_MTP_WINDOW").as_deref(),
        Ok("compact" | "compact-io")
    );
    let vocab = if compact { 40960 } else { 262144 };
    assert_eq!(done["stats"]["mtp_draft_vocab"], vocab * usize::from(mtp));
    assert_eq!(bonus > 0, paired);
    assert_eq!(
        done["stats"]["mtp_prefill_pairs"],
        if paired { 6 } else { 0 }
    );
    assert!(bonus <= windows && windows <= verified && bonus <= accepted);
    assert!(accepted <= verified);
    assert_eq!(verified > 0, mtp);
    assert!((1..=24).contains(&done["stats"]["generated_tokens"].as_u64().unwrap()));
    Ok(())
}

#[cfg(all(feature = "mlx", feature = "chat"))]
#[test]
#[ignore = "physical Apple GPU and local Henk0o 2.045 bpw snapshot required"]
fn nemo_answers_in_french() -> anyhow::Result<()> {
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT")
        .ok_or_else(|| anyhow::anyhow!("set NEMO_TEST_SNAPSHOT to the local checkpoint"))?;
    let out = Command::new(env!("CARGO_BIN_EXE_trellis"))
        .arg("nemo")
        .arg(path)
        .args(["-p", "Quelle est la capitale de la France ?", "-n", "24"])
        .output()?;
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let answer = String::from_utf8(out.stdout)?;
    assert!(answer.contains("Paris"), "{answer}");
    let stats: serde_json::Value = serde_json::from_slice(&out.stderr)?;
    assert_eq!(stats["prompt_tokens"], 13);
    let expected = if std::env::var("MLXL3_NEMO_MTP_TILES").as_deref() == Ok("1") {
        [169, 144, 0]
    } else if stats["mtp_prefill_pairs"] == 6 {
        [0, 1, 312]
    } else {
        [0, 0, 0]
    };
    assert_eq!(stats["mtp_tile_counts"], serde_json::json!(expected));
    let ids = stats["ids"].as_array().unwrap();
    assert!(!ids.is_empty() && ids.len() <= 24);
    assert_eq!(stats["tokens"], ids.len());
    assert!(ids.iter().all(|id| id.as_u64().unwrap() < 262144));
    Ok(())
}

#[cfg(all(feature = "mlx", feature = "chat"))]
#[test]
#[ignore = "physical Apple GPU and pinned Henk0o 2.045 bpw snapshot required"]
fn rainbow_continues_after_final_ffn_overflow() -> anyhow::Result<()> {
    use std::{
        thread,
        time::{Duration, Instant},
    };
    let path = std::env::var("NEMO_TEST_SNAPSHOT")?;
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("answer");
    let log = dir.path().join("stats");
    let prompt =
        "Explique en français, en trois paragraphes détaillés, comment se forme un arc-en-ciel.";
    let mut child = Command::new(env!("CARGO_BIN_EXE_mlxl3-rs"))
        .env("MLXL3_HOME", dir.path())
        .env("MLXL3_NEMO_DECODE", "32")
        .env("MLXL3_NEMO_PIPELINE", "off")
        .args(["nemo", &path, "-p", prompt, "-n", "64"])
        .stdout(fs::File::create(&out)?)
        .stderr(fs::File::create(&log)?)
        .spawn()?;
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                anyhow::ensure!(status.success(), "{}", fs::read_to_string(&log)?);
                break;
            }
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(50)),
            other => {
                let _ = child.kill();
                child.wait()?;
                anyhow::bail!("rainbow decode stopped: {other:?}");
            }
        }
    }
    let stats: serde_json::Value =
        serde_json::from_str(fs::read_to_string(log)?.lines().last().unwrap())?;
    assert_eq!(stats["prompt_tokens"], 26);
    assert_eq!(stats["tokens"], 64);
    assert_eq!(stats["ids"].as_array().unwrap().len(), 64);
    assert_eq!(stats["expert_slots"], 32);
    assert_eq!(stats["expert_cached"], 896);
    assert_eq!(stats["expert_layer_slots"], serde_json::json!(vec![32; 28]));
    for key in [
        "expert_prefetched",
        "expert_prefetch_hits",
        "expert_overlaps",
    ] {
        assert_eq!(stats[key], 0);
    }
    assert_eq!(stats["kv_bytes"], 89 * 8 * 2 * 256 * 2);
    assert_eq!(stats["ram_budget_bytes"], 12_000_000_000_u64);
    let peak = stats["memory"]["process_lifetime_peak_bytes"]
        .as_u64()
        .unwrap();
    assert!((1..=12_000_000_000).contains(&peak));
    assert!(stats["expert_hits"].as_u64().unwrap() > 0);
    assert!(stats["readout_retries"].as_u64().unwrap() > 0);
    let answer = fs::read(out)?;
    let prefix = "Un arc-en-ciel se forme lorsque la lumière du Soleil rencontre des gouttes d'eau suspendues dans l'atmosphère";
    assert!(answer.starts_with(prefix.as_bytes()) && answer.len() > prefix.len() + 40);
    Ok(())
}

#[cfg(all(feature = "mlx", feature = "chat"))]
#[test]
fn generation_rejects_bad_budgets_before_opening_weights() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    for n in ["0", "131072"] {
        let out = Command::new(env!("CARGO_BIN_EXE_mlxl3-rs"))
            .current_dir(dir.path())
            .args(["nemo", ".", "-p", "hello", "-n", n])
            .output()?;
        assert!(!out.status.success() && out.stdout.is_empty());
        assert!(String::from_utf8_lossy(&out.stderr).contains("invalid token budget"));
    }
    Ok(())
}

#[test]
fn plans_without_weights_and_never_falls_back_on_invalid_exl3() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("params.json"),
        include_bytes!("fixtures/nemochonk-params.json"),
    )?;
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_mlxl3-rs"))
            .current_dir(dir.path())
            .args(["plan-nemochonk", "."])
            .args(args)
            .output()
    };
    let automatic = run(&[])?;
    assert!(automatic.status.success());
    let p: serde_json::Value = serde_json::from_slice(&automatic.stdout)?;
    assert_eq!(p["ram_budget_bytes"], 12_000_000_000u64);
    assert_eq!(p["context"], 131072);
    assert_eq!(p["attention_format"], "e4m3fn_128_pow2_f32");
    assert_eq!(p["attention_bytes_per_token"], 5280);
    assert_eq!(p["cache_bytes"], 5_850_213_072u64);
    assert_eq!(p["attention_payload_bytes"], 692_060_160);
    assert_eq!(p["attention_reserve_bytes"], 713_687_040);
    assert_eq!(p["slots_per_layer"], 131);
    assert_eq!(p["estimated_total_bytes"], 11_999_718_096u64);
    assert_eq!(p["total_slots"], 3674);
    let layers = p["layers"].as_array().unwrap();
    assert_eq!(layers.len(), 28);
    for (i, layer) in layers.iter().enumerate() {
        assert_eq!(layer["slots"], if i < 6 { 132 } else { 131 });
    }
    let long = run(&["--context", "131072", "--cache-mib", "12288"])?;
    assert!(long.status.success());
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&long.stdout)?["slots_per_layer"],
        131
    );
    let out = run(&["--cache-mib", "426"])?;
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let plan: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(plan["slots_per_layer"], 10);
    assert_eq!(plan["layout"], "assumed_exl3_mul1_k2");
    assert_eq!(plan["source_index_checked"], false);
    for args in [
        ["--cache-mib", "425"],
        ["--exl3", "."],
        ["--context", "0"],
        ["--context", "1048577"],
    ] {
        let out = run(&args)?;
        assert!(!out.status.success() && out.stdout.is_empty() && !out.stderr.is_empty());
    }
    let path = dir.path().join("params.json");
    let params: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
    for field in [
        "/dsa/fp8_indexer",
        "/dsa/fp8_kv_cache",
        "/dsa/head_dim",
        "/n_kv_heads",
        "/head_dim",
    ] {
        let mut bad = params.clone();
        *bad.pointer_mut(field).unwrap() = serde_json::json!(false);
        fs::write(&path, bad.to_string())?;
        let out = run(&[])?;
        assert!(!out.status.success() && out.stdout.is_empty());
        assert!(String::from_utf8_lossy(&out.stderr).contains("FP8 DSA"));
    }
    Ok(())
}

#[cfg(all(feature = "mlx", feature = "chat"))]
fn run_bridge(
    path: &str,
    limit: &str,
    requests: &[serde_json::Value],
) -> anyhow::Result<Vec<serde_json::Value>> {
    use serde_json::Value;
    use std::{
        thread,
        time::{Duration, Instant},
    };
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("requests");
    let output = dir.path().join("events");
    fs::write(
        &input,
        requests
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    let mut child = Command::new(env!("CARGO_BIN_EXE_mlxl3-rs"))
        .env("MLXL3_HOME", dir.path())
        .args(["bridge", path, "--context-length", limit])
        .stdin(fs::File::open(input)?)
        .stdout(fs::File::create(&output)?)
        .spawn()?;
    let deadline = Instant::now() + Duration::from_secs(300);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                assert!(status.success());
                break;
            }
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(50)),
            other => {
                let _ = child.kill();
                child.wait()?;
                anyhow::bail!("bridge timed out or failed: {other:?}");
            }
        }
    }
    let events: Vec<Value> = fs::read_to_string(output)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(events)
}

#[cfg(all(feature = "mlx", feature = "chat"))]
#[test]
#[ignore = "physical Apple M5 and Henk0o 2.045 bpw snapshot required"]
fn desktop_sparse_context_reuses_prefix_and_recovers() -> anyhow::Result<()> {
    use serde_json::json;
    let path = std::env::var("NEMO_TEST_SNAPSHOT")?;
    let prompt = format!(
        "Remember the key CEDAR-42. Here is a list of colors. {}What was the key at the beginning? Reply with only the key.",
        "Red green blue orange purple. ".repeat(380)
    );
    let turn = |id: &str, text: &str| {
        json!({"type":"generate","request_id":id,"max_tokens":8,"temperature":0.0,
        "mtp":true,"mtp_depth":1,"repetition_penalty":1.0,
        "messages":[{"role":"user","content":text}]})
    };
    let events = run_bridge(
        &path,
        "0",
        &[
            turn("overflow", &" red".repeat(131072)),
            turn("first", &prompt),
            turn("repeat", &prompt),
            json!({"type":"ping","request_id":"memory"}),
            json!({"type":"shutdown"}),
        ],
    )?;
    assert_eq!(events[1]["context_limit"], 131072);
    assert_eq!(events[1]["model_context_limit"], 131072);
    assert_eq!(events[2]["type"], "error");
    assert_eq!(events[2]["request_id"], "overflow");
    for id in ["first", "repeat"] {
        let find = |kind: &str| {
            events
                .iter()
                .find(|e| e["request_id"] == id && e["type"] == kind)
        };
        assert!(find("error").is_none(), "{:?}", find("error"));
        assert_eq!(find("generation_mode").unwrap()["mtp_active"], false);
        let done = find("complete").unwrap();
        assert_eq!(
            done["assistant_context"].as_str().unwrap().trim(),
            "CEDAR-42"
        );
        let s = &done["stats"];
        let n = s["prompt_tokens"].as_u64().unwrap();
        assert!(n > 2048);
        assert!(s["dsa_fp8_tokens"].as_u64().unwrap() >= n);
        assert_eq!(s["ram_budget_bytes"], 12_000_000_000u64);
        assert_eq!(
            s["nano_reused_tokens"].as_u64().unwrap() >= 2048,
            id == "repeat"
        );
    }
    let peak = events.last().unwrap()["memory"]["process_lifetime_peak_bytes"]
        .as_u64()
        .unwrap();
    assert!((1..=12_000_000_000).contains(&peak));
    Ok(())
}
