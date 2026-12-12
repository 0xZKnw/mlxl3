use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::*;

#[test]
fn tokens_repositories_addresses_and_text() {
    assert!(
        plausible_token("hf_abcde")
            && !plausible_token("hf_abcd")
            && !plausible_token(&format!("hf_{}", "a".repeat(254)))
            && plausible_token(&format!("hf_{}", "a".repeat(253)))
    );
    assert!(
        !plausible_token("hf_abc def")
            && !plausible_token("hf_abcdé12")
            && !plausible_token("xx_abcdefg")
    );
    assert!(
        valid_repo("me/model-1.5_x")
            && valid_repo(" me/model ")
            && !valid_repo("me/.hidden")
            && !valid_repo("me/a..b")
            && !valid_repo("me/")
            && !valid_repo("a/b/c")
    );
    assert!(
        !valid_repo("me/modèle")
            && valid_repo(&format!("me/{}", "a".repeat(96)))
            && !valid_repo(&format!("me/{}", "a".repeat(97)))
    );
    assert!(
        huggingface_url("https://huggingface.co/me/model")
            && huggingface_url("https://user@huggingface.co:443/x")
    );
    assert!(
        !huggingface_url("https://evilhuggingface.co/x")
            && !huggingface_url("https://huggingface.co.evil.com/x")
            && !huggingface_url("https://evil.com/huggingface.co")
            && !huggingface_url("huggingface.co/me")
    );
    assert_eq!(
        quality_line(
            &json!({"ppl": 7.123456, "teacher_ppl": 7.0, "kl": 0.0123456789, "tokens": 256})
        )
        .as_deref(),
        Some("PPL 7.1235 · Source 7.0000 · KL 0.012346 · 256 tokens")
    );
    assert_eq!(
        quality_line(&json!({"ppl": 1.0, "teacher_ppl": 1.0, "kl": 0.0})).as_deref(),
        Some("PPL 1.0000 · Source 1.0000 · KL 0.000000 · 0 tokens")
    );
    assert_eq!(quality_line(&json!({"ppl": 1.0, "kl": 0.0})), None);
    assert_eq!(
        exclusions("model.layers.0\n model.layers.1 ,, mlp\r\n"),
        vec!["model.layers.0", "model.layers.1", "mlp"]
    );
    assert_eq!(
        (
            step(1024, 32, 32, 8192),
            step(8192, 32, 32, 8192),
            step(32, -32, 32, 8192)
        ),
        (1056, 8192, 32)
    );
    assert_eq!(
        (step_bits(4.0, 1), step_bits(2.0, -1), step_bits(7.95, 1)),
        (4.1, 2.0, 8.0)
    );
    assert!(parse_probe(b"noise\n{\"type\":\"progress\"}\n").is_err());
}

const WORKER: &str = r#"#!/bin/sh
cat > "$DIR/request-$$.json"
req=$(cat "$DIR/request-$$.json")
echo "$req" >> "$DIR/requests"
env | grep -E '^(HF_TOKEN|HF_HUB_DISABLE_TELEMETRY|MLXL3_OWNER_PID)=' | sed 's/=.*//' | sort | tr '\n' ' ' >> "$DIR/env"; echo >> "$DIR/env"
case "$req" in
*'"operation":"probe"'*)
  case "$req" in *qwen4*) kind=qwen4_exp;; *) kind=qwen3_5;; esac
  echo 'noise'
  echo '{"type":"result","result":{"source":"/src/m","revision":"local","fingerprint":"f","model_type":"'$kind'","inference_supported":true,"conversion_supported":true,"reason":"ok","source_bytes":1000000,"parameters":7,"modules":["model.layers.0"],"header_checked":true,"tied_head":false}}';;
*'"operation":"convert"'*)
  out=$(printf '%s' "$req" | sed 's/.*"output":"\([^"]*\)".*/\1/')
  mkdir -p "$DIR/job"; echo '{"status":"running"}' > "$DIR/job/job.json"
  echo '{"type":"job","path":"'$DIR'/job"}'
  echo '{"type":"progress","phase":"Quantize","text":"layer 1","completed":1,"total":4}'
  echo '{"type":"log","text":"hello"}'
  case "$req" in *slow*) exec /bin/sleep 30;; esac
  case "$req" in *fail*) echo '{"type":"error","text":"boom"}';; esac
  echo '{"type":"result","result":{"status":"complete","output":"'$out'","quality":{"ppl":7.5,"teacher_ppl":7.25,"kl":0.001,"tokens":256}}}';;
*'"operation":"publish"'*)
  case "$req" in *evil*) echo '{"type":"result","result":{"status":"published","url":"https://evil.com/x"}}';;
  *) echo '{"type":"result","result":{"status":"published","url":"https://huggingface.co/me/model"}}';; esac;;
esac
"#;

struct Fixture {
    s: State,
    dir: std::path::PathBuf,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn fixture() -> Fixture {
    let dir = std::env::temp_dir().join(format!("mlxl3-rune-quantize-{}", crate::store::uuid()));
    std::fs::create_dir_all(&dir).unwrap();
    let worker = dir.join("worker.sh");
    std::fs::write(&worker, WORKER.replace("$DIR", &dir.to_string_lossy())).unwrap();
    std::fs::set_permissions(&worker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let mut s = State::default();
    s.inbox = Some(crate::engine::Inbox::new(Arc::new(|| {})));
    s.quant.worker_override = Some(worker);
    s.quant.jobs_dir = dir.join("jobs");
    s.quant.token_store = Some(Arc::new(Mutex::new(None)));
    Fixture { s, dir }
}

fn pump(s: &mut State, done: impl Fn(&State) -> bool) {
    let start = Instant::now();
    while !done(s) {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "timed out: {:?} {:?} {}",
            s.quant.error,
            s.quant.publish_error,
            s.quant.phase
        );
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn requests(f: &Fixture) -> Vec<Value> {
    std::fs::read_to_string(f.dir.join("requests"))
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn inspected(f: &mut Fixture, input: &str) {
    f.s.quant.input = TextEdit::new(input);
    f.s.quantize_inspect();
    assert!(f.s.quant.inspecting);
    pump(&mut f.s, |s| !s.quant.inspecting);
}

#[test]
fn inspect_reads_the_last_line_and_an_edit_forgets_it() {
    let mut f = fixture();
    inspected(&mut f, "  /src/m \n");
    let src = f.s.quant.source.clone().expect("source");
    assert_eq!(
        (
            src.model_type.as_str(),
            src.source_bytes,
            src.modules.len(),
            src.tied_head
        ),
        ("qwen3_5", 1_000_000, 1, false)
    );
    assert_eq!(
        requests(&f)[0],
        json!({"operation": "probe", "source": "/src/m"}),
        "the input is trimmed"
    );
    f.s.quant.input = TextEdit::new("/src/other");
    f.s.quantize_follow_input();
    assert!(f.s.quant.source.is_none() && !f.s.quant.inspecting);
    // No worker: the package says so.
    f.s.quant.worker_override = Some(f.dir.join("missing"));
    f.s.quant.worker_override = None;
    if std::env::var_os("MLXL3_QUANTIZER").is_none() {
        f.s.quantize_inspect();
        assert_eq!(
            f.s.quant.error.as_deref(),
            Some(crate::i18n::l(
                "Le convertisseur est absent de ce paquet. Utilise le DMG bêta 5 complet.",
                "This package has no converter. Use the full beta 5 DMG."
            ))
        );
        assert!(!f.s.quant.inspecting);
    }
}

#[test]
fn a_conversion_streams_progress_and_ends_with_a_verified_output() {
    let mut f = fixture();
    inspected(&mut f, "/src/m");
    let out = f
        .dir
        .join("Model-EXL3-4.0bpw")
        .to_string_lossy()
        .to_string();
    f.s.quant.preset = 3.0;
    f.s.quantize_start(Some(out.clone()));
    assert!(f.s.quant.converting && f.s.quantize_blocked());
    pump(&mut f.s, |s| !s.quant.converting);
    let q = &f.s.quant;
    assert_eq!(
        (q.output.as_deref(), q.progress, q.error.as_deref()),
        (Some(out.as_str()), Some(1.0), None)
    );
    assert_eq!(
        q.quality.as_deref(),
        Some("PPL 7.5000 · Source 7.2500 · KL 0.001000 · 256 tokens")
    );
    assert_eq!(q.logs, "hello\n");
    assert_eq!(
        q.phase,
        crate::i18n::l(
            "Conversion EXL3 terminée et fichiers vérifiés",
            "EXL3 conversion complete; checkpoint files verified"
        )
    );
    assert_eq!(
        q.completed_job.as_deref(),
        Some(format!("{}/job/job.json", f.dir.display()).as_str())
    );
    let r = &requests(&f)[1];
    assert_eq!(r["operation"], "convert");
    assert_eq!(
        r["settings"],
        json!({"bits": 3.0, "head_bits": 6, "rows": 1024, "sequence": 1024, "excluded": [], "keep_head": false, "calibration": "", "validation": ""}),
        "Simple mode: the preset only"
    );
    assert_eq!(
        (
            r["source"]["modules"].clone(),
            r["source"]["model_type"].clone(),
            r["output"].as_str()
        ),
        (json!([]), json!("qwen3_5"), Some(out.as_str()))
    );
    assert_eq!(
        r["jobs"].as_str(),
        Some(f.dir.join("jobs").to_string_lossy().as_ref())
    );
    assert!(r.get("engine").is_some_and(Value::is_string));
    // The worker gets the app's pid and nothing of the Hub.
    assert_eq!(
        std::fs::read_to_string(f.dir.join("env"))
            .unwrap()
            .lines()
            .nth(1),
        Some("MLXL3_OWNER_PID ")
    );
    // Add to library registers it (no process in dry run), Publish needs a repository.
    assert!(!valid_repo(&f.s.quant.publish_repo.text));
}

#[test]
fn flash_next_keeps_its_own_profile_and_expert_mode_sends_the_exclusions() {
    let mut f = fixture();
    inspected(&mut f, "/src/qwen4");
    f.s.quant.flash_bits = 2.0;
    f.s.quantize_start(Some(f.dir.join("a").to_string_lossy().to_string()));
    pump(&mut f.s, |s| !s.quant.converting);
    let r = &requests(&f)[1];
    assert_eq!(
        (
            r["settings"]["bits"].as_f64(),
            r["settings"]["rows"].as_i64(),
            r["settings"]["keep_head"].as_bool()
        ),
        (Some(2.0), Some(128), Some(true))
    );
    // Expert, a dense model: typed exclusions; validation asked without a file blocks the start.
    let mut f = fixture();
    inspected(&mut f, "/src/m");
    f.s.quant.expert = true;
    f.s.quant.exclusions = TextEdit::new("model.layers.0\nmodel.layers.1");
    f.s.quant.settings.rows = 64;
    f.s.quant.validate = true;
    assert!(f.s.quantize_blocked());
    f.s.quantize_start(Some(f.dir.join("b").to_string_lossy().to_string()));
    assert!(!f.s.quant.converting);
    f.s.quant.validate = false;
    f.s.quantize_start(Some(f.dir.join("b").to_string_lossy().to_string()));
    pump(&mut f.s, |s| !s.quant.converting);
    let r = &requests(&f)[1];
    assert_eq!(
        (
            r["settings"]["excluded"].clone(),
            r["settings"]["rows"].as_i64()
        ),
        (json!(["model.layers.0", "model.layers.1"]), Some(64))
    );
}

#[test]
fn a_worker_error_wins_and_a_stop_marks_the_job_interrupted() {
    let mut f = fixture();
    inspected(&mut f, "/src/m");
    f.s.quantize_start(Some(f.dir.join("fail").to_string_lossy().to_string()));
    pump(&mut f.s, |s| !s.quant.converting);
    assert_eq!(
        (f.s.quant.error.as_deref(), f.s.quant.output.as_deref()),
        (Some("boom"), None)
    );
    f.s.quantize_start(Some(f.dir.join("slow").to_string_lossy().to_string()));
    pump(&mut f.s, |s| {
        s.quant.job.is_some() && s.quant.progress.is_some()
    });
    f.s.quantize_cancel();
    assert_eq!(f.s.quant.progress, None);
    pump(&mut f.s, |s| !s.quant.converting);
    let job: Value =
        serde_json::from_slice(&std::fs::read(f.dir.join("job/job.json")).unwrap()).unwrap();
    assert_eq!(job["status"], "interrupted");
    assert_eq!(
        f.s.quant.phase,
        crate::i18n::l(
            "Arrêt demandé. Les fichiers partiels restent hors de la bibliothèque.",
            "Stop requested. Partial files remain outside the library."
        )
    );
    assert!(f.s.quant.output.is_none() && f.s.quant.error.is_none());
}

#[test]
fn publishing_sends_the_saved_token_and_accepts_only_the_hub() {
    let mut f = fixture();
    inspected(&mut f, "/src/m");
    f.s.quantize_start(Some(f.dir.join("out").to_string_lossy().to_string()));
    pump(&mut f.s, |s| !s.quant.converting);
    f.s.quant.token_input = TextEdit::new(" hf_secret123 ");
    f.s.quantize_save_token();
    assert!(f.s.quant.token_saved && f.s.quant.token_input.text.is_empty());
    f.s.quant.publish_repo = TextEdit::new("me/model");
    f.s.quantize_publish();
    pump(&mut f.s, |s| !s.quant.publishing);
    assert_eq!(
        (
            f.s.quant.published.as_deref(),
            f.s.quant.publish_error.as_deref()
        ),
        (Some("https://huggingface.co/me/model"), None)
    );
    let r = requests(&f).pop().unwrap();
    assert_eq!(
        r,
        json!({"operation": "publish", "output": f.dir.join("out").to_string_lossy(), "repo": "me/model", "private": true,
        "job": format!("{}/job/job.json", f.dir.display())})
    );
    assert_eq!(
        std::fs::read_to_string(f.dir.join("env"))
            .unwrap()
            .lines()
            .last(),
        Some("HF_HUB_DISABLE_TELEMETRY HF_TOKEN MLXL3_OWNER_PID ")
    );
    // Another host is refused; forgetting the token stops sending it.
    f.s.quantize_forget_token();
    f.s.quant.publish_repo = TextEdit::new("me/evil");
    f.s.quantize_publish();
    pump(&mut f.s, |s| !s.quant.publishing);
    assert_eq!(
        f.s.quant.publish_error.as_deref(),
        Some(crate::i18n::l(
            "La publication n’a pas abouti.",
            "Publishing did not complete."
        ))
    );
    assert_eq!(
        std::fs::read_to_string(f.dir.join("env"))
            .unwrap()
            .lines()
            .last(),
        Some("HF_HUB_DISABLE_TELEMETRY MLXL3_OWNER_PID ")
    );
}

#[test]
fn simple_mode_forgets_expert_settings_lines_after_a_stop_are_dropped_and_the_log_is_capped() {
    let mut f = fixture();
    inspected(&mut f, "/src/m");
    f.s.quant.settings.rows = 64;
    f.s.quant.settings.keep_head = true;
    f.s.quant.exclusions = TextEdit::new("model.layers.0");
    f.s.quantize_start(Some(f.dir.join("simple").to_string_lossy().to_string()));
    pump(&mut f.s, |s| !s.quant.converting);
    let r = &requests(&f)[1];
    assert_eq!(
        (
            r["settings"]["rows"].as_i64(),
            r["settings"]["keep_head"].as_bool(),
            r["settings"]["excluded"].clone()
        ),
        (Some(1024), Some(false), json!([])),
        "Simple mode sends the preset with the default settings"
    );
    // A running conversion's lines, then a stop: only the job's path is still taken.
    let line = |s: &mut State, text: &str| {
        let serial = s.quant.serial;
        s.quantize_receive(Msg::Line {
            serial,
            kind: Kind::Convert,
            line: text.as_bytes().to_vec(),
        })
    };
    f.s.quant.converting = true;
    f.s.quant.logs.clear();
    for _ in 0..12_001 {
        line(&mut f.s, r#"{"type":"log","text":"x"}"#)
    }
    assert_eq!(
        f.s.quant.logs.len(),
        24_000,
        "the log keeps its last 24,000 characters"
    );
    f.s.quant.stop_requested = true;
    line(
        &mut f.s,
        r#"{"type":"progress","phase":"Late","text":"x","completed":1,"total":2}"#,
    );
    line(&mut f.s, r#"{"type":"error","text":"late"}"#);
    line(&mut f.s, r#"{"type":"job","path":"/jobs/7"}"#);
    assert!(!f.s.quant.phase.starts_with("Late") && f.s.quant.error.is_none());
    assert_eq!(f.s.quant.job.as_deref(), Some("/jobs/7"));
    f.s.quant.converting = false;
}
