use std::{fs, process::Command};

#[cfg(all(feature = "mlx", feature = "chat"))]
fn run_device(
    cmd: &mut Command,
    dir: &std::path::Path,
    mode: Option<&str>,
) -> anyhow::Result<std::process::Output> {
    use std::{
        thread,
        time::{Duration, Instant},
    };
    let output = dir.join("events");
    let errors = dir.join("errors");
    cmd.env_remove("TRELLIS_NANO_BLOCK")
        .env_remove("MLXL3_MLX_ROOT")
        .env("MLXL3_HOME", dir)
        .stdout(fs::File::create(&output)?)
        .stderr(fs::File::create(&errors)?);
    if let Some(value) = mode {
        cmd.env("TRELLIS_NANO_BLOCK", value);
    }
    let mut child = cmd.spawn()?;
    let deadline = Instant::now() + Duration::from_secs(120);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(50)),
            other => {
                let _ = child.kill();
                child.wait()?;
                anyhow::bail!("Nano process timed out or failed: {other:?}");
            }
        }
    };
    Ok(std::process::Output {
        status,
        stdout: fs::read(output)?,
        stderr: fs::read(errors)?,
    })
}

#[cfg(all(feature = "mlx", feature = "chat"))]
#[test]
#[ignore = "physical Apple GPU and local Henk0o 2.045 bpw snapshot required"]
fn desktop_bridge_recovers_and_streams_a_text_turn() -> anyhow::Result<()> {
    check_bridge(None)
}

#[cfg(all(feature = "mlx", feature = "chat"))]
#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn exact_bridge_recovers_and_streams_a_text_turn() -> anyhow::Result<()> {
    check_bridge(Some("exact"))
}

#[cfg(all(feature = "mlx", feature = "chat"))]
fn check_bridge(mode: Option<&str>) -> anyhow::Result<()> {
    use serde_json::{Value, json};
    let path = std::env::var("NEMO_TEST_SNAPSHOT")?;
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("requests");
    let requests = [
        json!({"type":"generate","request_id":"bad","messages":[{"role":"user","content":"describe","images":["x"]}]}),
        json!({"type":"generate","request_id":"ok","max_tokens":-1,"temperature":0.0,"messages":[{"role":"user","content":"Quelle est la capitale de la France ?"}]}),
        json!({"type":"shutdown"}),
    ];
    fs::write(
        &input,
        requests
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    let out = run_device(
        Command::new(env!("CARGO_BIN_EXE_mlxl3-rs"))
            .args(["bridge", &path, "--context-length", "37"])
            .stdin(fs::File::open(input)?),
        dir.path(),
        mode,
    )?;
    anyhow::ensure!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let events = std::str::from_utf8(&out.stdout)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(events[1]["type"], "ready");
    assert_eq!(events[1]["context_limit"], 37);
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
    assert_eq!(
        done["stats"]
            .get("prefill_mode")
            .map(|v| v.as_str().unwrap()),
        mode
    );
    assert!((1..=24).contains(&done["stats"]["generated_tokens"].as_u64().unwrap()));
    Ok(())
}

#[cfg(all(feature = "mlx", feature = "chat"))]
#[test]
#[ignore = "physical Apple GPU and local Henk0o 2.045 bpw snapshot required"]
fn nemo_answers_in_french() -> anyhow::Result<()> {
    check_cli(None)
}

#[cfg(all(feature = "mlx", feature = "chat"))]
#[test]
#[ignore = "physical Apple M5, MLX 0.32.2 and Henk0o Nano snapshot required"]
fn nemo_exact_answers_in_french() -> anyhow::Result<()> {
    check_cli(Some("exact"))?;
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT").unwrap();
    let dir = tempfile::tempdir()?;
    let out = run_device(
        Command::new(env!("CARGO_BIN_EXE_trellis"))
            .arg("nemo")
            .arg(path)
            .args(["-p", "hello", "-n", "1"]),
        dir.path(),
        Some("exactx"),
    )?;
    assert!(!out.status.success() && out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("invalid TRELLIS_NANO_BLOCK"));
    Ok(())
}

#[cfg(all(feature = "mlx", feature = "chat"))]
fn check_cli(mode: Option<&str>) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = std::env::var_os("NEMO_TEST_SNAPSHOT")
        .ok_or_else(|| anyhow::anyhow!("set NEMO_TEST_SNAPSHOT to the local checkpoint"))?;
    let out = run_device(
        Command::new(env!("CARGO_BIN_EXE_trellis"))
            .arg("nemo")
            .arg(path)
            .args(["-p", "Quelle est la capitale de la France ?", "-n", "24"]),
        dir.path(),
        mode,
    )?;
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let answer = String::from_utf8(out.stdout)?;
    assert!(answer.contains("Paris"), "{answer}");
    let stats: serde_json::Value = serde_json::from_slice(&out.stderr)?;
    assert_eq!(stats["prompt_tokens"], 13);
    assert_eq!(stats.get("prefill_mode").map(|v| v.as_str().unwrap()), mode);
    let ids = stats["ids"].as_array().unwrap();
    assert!(!ids.is_empty() && ids.len() <= 24);
    assert_eq!(stats["tokens"], ids.len());
    assert!(ids.iter().all(|id| id.as_u64().unwrap() < 262144));
    Ok(())
}

#[cfg(all(feature = "mlx", feature = "chat"))]
#[test]
fn generation_rejects_bad_budgets_before_opening_weights() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    for n in ["0", "2048"] {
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
