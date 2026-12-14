use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::*;
use crate::engine::Inbox;

fn model(name: &str, dir: &std::path::Path) -> LocalModel {
    let path = dir.join(name);
    std::fs::create_dir_all(&path).unwrap();
    serde_json::from_value(json!({"name": name, "path": path.to_string_lossy(), "model_type": "qwen3_5", "format": "EXL3", "bits": 4.0})).unwrap()
}

struct Fixture {
    s: State,
    dir: std::path::PathBuf,
    log: std::path::PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if let Some(live) = self.s.lab.compare.live.take() {
            live.bridge.stop();
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A bridge stand-in: `ready`, then for each request the reply `body` describes, then it waits
/// to be stopped. `$2` is the model; every line it reads and every start goes to the log.
fn fixture(body: &str) -> Fixture {
    let dir = std::env::temp_dir().join(format!("mlxl3-rune-compare-{}", crate::store::uuid()));
    std::fs::create_dir_all(&dir).unwrap();
    let log = dir.join("log");
    let script = dir.join("bridge.sh");
    std::fs::write(&script, format!(r#"#!/bin/sh
echo "start $2" >> '{log}'
echo '{{"type":"ready","model":"'$2'","context_limit":32768,"version":"2.5.20","agent_loop_supported":true}}'
{body}
"#, log = log.display())).unwrap();
    std::fs::set_permissions(&script, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let mut s = State::default();
    s.inbox = Some(Inbox::new(Arc::new(|| {})));
    s.bridge_executable = Some(script);
    s.models = vec![
        model("Alpha-exl3-4bpw", &dir),
        model("Beta-exl3-3bpw", &dir),
    ];
    s.page = crate::Page::Lab;
    s.lab.page = crate::lab_view::LabPage::Compare;
    s.compare_sync_draft();
    Fixture { s, dir, log }
}

#[test]
fn comparison_recognizes_installed_trellis_models_and_skips_unknown_formats() {
    let mut f = fixture("");
    let cases = [
        ("llama", "qTiP"),
        ("llama", "GLQ"),
        ("qwen3_5", "EXLR8"),
        ("lfm3", "FITQ"),
        ("qwen3", "EXL3"),
        ("qwen4_moe", "EXL3"),
        ("lfm3_omni", "MLX affine"),
        ("llama", "GGUF"),
        ("unknown", "QTIP"),
    ];
    f.s.models = cases
        .iter()
        .enumerate()
        .map(|(i, (family, format))| {
            let mut m = model(&format!("format-{i}"), &f.dir);
            m.model_type = (*family).into();
            m.format = (*format).into();
            m
        })
        .collect();
    let selected: Vec<_> =
        f.s.comparison_models()
            .into_iter()
            .map(|m| m.name)
            .collect();
    assert_eq!(
        selected,
        [
            "format-0", "format-1", "format-2", "format-3", "format-4", "format-5", "format-6"
        ]
    );
}

const ANSWER: &str = r#"read line
echo "$line" >> LOG
rid=$(printf '%s' "$line" | sed 's/.*"request_id":"\([^"]*\)".*/\1/')
echo '{"type":"delta","request_id":"'$rid'","phase":"thinking","text":"hmm"}'
echo '{"type":"delta","request_id":"'$rid'","text":"Hello from '$2'"}'
printf '%s\n' '{"type":"delta","request_id":"'$rid'","text":"\n\n```html\n<p>'$2'</p>\n```"}'
echo '{"type":"complete","request_id":"'$rid'","stop_reason":"eos","stats":{"decode_tps":50.5,"generated_tokens":12,"prompt_tokens":20,"prefill_tps":900.0,"ttft_seconds":0.1,"end_to_end_ttft_seconds":0.2,"elapsed_seconds":1.0}}'
exec /bin/sleep 30"#;

fn pump(s: &mut State, done: impl Fn(&State) -> bool) {
    let start = Instant::now();
    while !done(s) {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "timed out: runs {:?}",
            s.lab
                .compare
                .runs
                .iter()
                .map(|r| (r.phase, r.stop_reason, r.error.clone()))
                .collect::<Vec<_>>()
        );
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn body(answer: &str, f: &Fixture) -> String {
    answer.replace("LOG", &format!("'{}'", f.log.display()))
}

fn with(answer: &str) -> Fixture {
    let f = fixture("");
    let script = f.s.bridge_executable.clone().unwrap();
    let text = std::fs::read_to_string(&script).unwrap();
    std::fs::write(&script, format!("{text}{}\n", body(answer, &f))).unwrap();
    f
}

#[test]
fn bounds_labels_and_targets() {
    assert!(
        valid_prompt("Bonjour")
            && !valid_prompt(" \n ")
            && !valid_prompt(&"x".repeat(65_537))
            && valid_prompt(&"é".repeat(32_768))
    );
    assert!(
        !valid_prompt(&"é".repeat(32_769)),
        "the limit counts UTF-8 bytes"
    );
    assert!(
        valid_budget(-1)
            && valid_budget(1)
            && valid_budget(4096)
            && !valid_budget(0)
            && !valid_budget(4097)
            && !valid_budget(-2)
    );
    assert!(
        Target::Extended.fits_context(Some(8193))
            && !Target::Extended.fits_context(Some(8192))
            && Target::Automatic.fits_context(Some(1))
            && Target::Brief.fits_context(None)
    );
    assert_eq!(
        Target::Balanced.card_label(),
        "Thinking target 1,024 tokens"
    );
    assert_eq!(Target::Automatic.card_label(), "Thinking target auto");
    let among = ["a/Qwen-12345678".to_string(), "b/Qwen-abcdef01".to_string()];
    assert_eq!(label("a/Qwen-12345678", &among[..1]), "Qwen");
    assert_eq!(
        label("a/Qwen-12345678", &among),
        "Qwen-12345678",
        "names that clash keep their suffix"
    );
    assert_eq!(duration(0.4567), "457 ms");
    assert_eq!(
        stop_reason(Some(StopReason::OutputLimit)),
        Some(crate::i18n::l("Plafond atteint", "Output limit"))
    );
}

#[test]
fn two_models_run_one_after_the_other_with_greedy_requests() {
    let mut f = with(ANSWER);
    let s = &mut f.s;
    assert_eq!(
        (
            s.lab.compare.draft.left.as_str(),
            s.lab.compare.draft.right.as_str()
        ),
        ("Alpha-exl3-4bpw", "Beta-exl3-3bpw")
    );
    assert!(!s.compare_can_start(), "no prompt yet");
    s.lab.compare.draft.prompt = rune::TextEdit::new("Why?");
    s.lab.compare.draft.budget = 256;
    assert!(s.compare_can_start());
    // Picking the same model on both sides swaps them; the same model twice never starts.
    s.compare_pick(false, "Alpha-exl3-4bpw");
    assert_eq!(
        (
            s.lab.compare.draft.left.as_str(),
            s.lab.compare.draft.right.as_str()
        ),
        ("Beta-exl3-3bpw", "Alpha-exl3-4bpw")
    );
    s.lab.compare.draft.left = "Alpha-exl3-4bpw".into();
    assert!(!s.compare_can_start(), "two models, the same one");
    s.lab.compare.draft.left = "Beta-exl3-3bpw".into();
    s.compare_pick(false, "Beta-exl3-3bpw");
    assert!(s.compare_can_start());
    s.compare_start();
    assert!(s.lab.compare.running && !s.compare_can_start());
    pump(s, |s| !s.lab.compare.running);
    let runs = &s.lab.compare.runs;
    assert_eq!(
        runs.iter()
            .map(|r| (r.phase, r.stop_reason))
            .collect::<Vec<_>>(),
        vec![(RunPhase::Complete, Some(StopReason::Eos)); 2]
    );
    assert_eq!(
        runs[0].answer,
        "Hello from Alpha-exl3-4bpw\n\n```html\n<p>Alpha-exl3-4bpw</p>\n```"
    );
    assert_eq!(
        runs[1].answer,
        "Hello from Beta-exl3-3bpw\n\n```html\n<p>Beta-exl3-3bpw</p>\n```"
    );
    // Each complete answer keeps its page for « Comparer les sites ».
    assert_eq!(
        runs.iter()
            .map(|r| r.html_document.as_deref())
            .collect::<Vec<_>>(),
        [
            Some("<p>Alpha-exl3-4bpw</p>"),
            Some("<p>Beta-exl3-3bpw</p>")
        ]
    );
    assert_eq!(
        (
            runs[0].decode_tps,
            runs[0].generated_tokens,
            runs[0].engine_version.as_deref()
        ),
        (Some(50.5), Some(12), Some("2.5.20"))
    );
    assert!(
        runs.iter()
            .all(|r| r.first_text_seconds.is_some_and(|t| t > 0.0)
                && r.total_seconds.unwrap() >= r.first_text_seconds.unwrap()
                && !r.is_thinking)
    );
    let log = std::fs::read_to_string(&f.log).unwrap();
    let lines: Vec<&str> = log.lines().collect();
    assert_eq!(
        (lines[0], lines[2]),
        ("start Alpha-exl3-4bpw", "start Beta-exl3-3bpw"),
        "the second loads after the first answered: {log}"
    );
    for line in [lines[1], lines[3]] {
        let v: Value = serde_json::from_str(line).unwrap();
        assert_eq!(
            (
                v["temperature"].as_f64(),
                v["top_k"].as_i64(),
                v["repetition_penalty"].as_f64(),
                v["max_tokens"].as_i64(),
                v["dspark"].as_bool()
            ),
            (Some(0.0), Some(0), Some(1.0), Some(256), Some(false))
        );
        assert_eq!(v["messages"], json!([{"role": "user", "content": "Why?"}]));
        assert_eq!(
            v["reasoning_budget"].as_i64(),
            Some(256),
            "agent-loop engines get a short thinking budget when thinking stays on"
        );
        assert!(v.get("reasoning_effort").is_none());
    }
    // The card: both runs, one engine version.
    let card = card_of(
        &f.s.lab.compare.runs,
        Some("Apple M5".into()),
        Some(1 << 30),
    )
    .unwrap();
    assert_eq!(
        (
            card.entries.len(),
            card.engine.as_deref(),
            card.entries[0].prefill_tps,
            card.entries[0].first_token_seconds,
            card.entries[0].prompt_tokens
        ),
        (2, Some("2.5.20"), Some(900.0), Some(0.2), Some(20))
    );
    assert_eq!(card.entries[1].model, "Beta · 3 bpw");
    assert_eq!(f.s.lab.compare.runs[1].model.name, "Beta-exl3-3bpw");
    // Nothing of it reached a conversation or the usage ledger.
    assert!(f.s.ws.conversations.is_empty() && f.s.lab.samples.is_empty());
}

#[test]
fn a_process_that_dies_fails_its_run_and_the_other_still_runs() {
    let mut f = with(ANSWER);
    // The first model's process dies while loading, before `ready`.
    let script = f.s.bridge_executable.clone().unwrap();
    let text = std::fs::read_to_string(&script).unwrap().replacen("echo '{\"type\":\"ready\"", "if [ \"$2\" = \"Alpha-exl3-4bpw\" ]; then echo \"weights missing\" >&2; exit 3; fi\necho '{\"type\":\"ready\"", 1);
    std::fs::write(&script, text).unwrap();
    let s = &mut f.s;
    s.lab.compare.draft.prompt = rune::TextEdit::new("Why?");
    s.compare_start();
    pump(s, |s| !s.lab.compare.running);
    let runs = &s.lab.compare.runs;
    assert_eq!(
        (runs[0].phase, runs[0].stop_reason, runs[0].error.as_deref()),
        (
            RunPhase::Failed,
            Some(StopReason::Error),
            Some("weights missing")
        )
    );
    assert_eq!(runs[1].phase, RunPhase::Complete);
    assert_eq!(
        card_of(runs, None, None).unwrap().entries.len(),
        1,
        "only complete runs on the card"
    );
    assert_eq!(
        s.lab.compare.awaiting, None,
        "no wait is left on a process already gone"
    );
}

#[test]
fn a_silent_engine_times_out() {
    let mut f = with("exec /bin/sleep 30");
    let s = &mut f.s;
    s.lab.compare.idle_timeout = Duration::from_millis(150);
    s.lab.compare.draft.prompt = rune::TextEdit::new("Why?");
    s.compare_start();
    pump(s, |s| !s.lab.compare.running);
    assert!(
        s.lab
            .compare
            .runs
            .iter()
            .all(|r| r.phase == RunPhase::Failed && r.stop_reason == Some(StopReason::TimedOut))
    );
    assert_eq!(
        s.lab.compare.runs[0].error.as_deref(),
        Some(crate::i18n::l(
            "Le moteur a dépassé le délai de réponse.",
            "The engine timed out."
        ))
    );
}

#[test]
fn stop_cancels_the_run_and_skips_the_next_then_leaving_closes_the_lab() {
    let mut f = with("exec /bin/sleep 30");
    let s = &mut f.s;
    s.lab.compare.draft.prompt = rune::TextEdit::new("Why?");
    s.compare_start();
    pump(s, |s| s.lab.compare.runs[0].phase == RunPhase::Generating);
    // Esc / Back: stop first, close once the process is gone.
    s.lab_close();
    assert_eq!(
        s.page,
        crate::Page::Lab,
        "the Lab waits for the comparison to stop"
    );
    pump(s, |s| !s.lab.compare.running);
    let runs = &s.lab.compare.runs;
    assert_eq!(
        runs.iter()
            .map(|r| (r.phase, r.stop_reason))
            .collect::<Vec<_>>(),
        vec![
            (RunPhase::Cancelled, Some(StopReason::Stopped)),
            (RunPhase::Cancelled, Some(StopReason::Skipped))
        ]
    );
    assert!(runs[0].total_seconds.is_some() && runs[1].total_seconds.is_none());
    assert_eq!(s.page, crate::Page::Agent);
    assert!(card_of(runs, None, None).is_none());
}

#[test]
fn thinking_targets_need_an_agent_engine_and_room_in_the_context() {
    let mut f = with(ANSWER);
    let s = &mut f.s;
    s.lab.compare.draft.compare_thinking = true;
    s.lab.compare.draft.prompt = rune::TextEdit::new("Why?");
    assert!(
        !s.compare_can_start(),
        "no thinking control in a folder without a template"
    );
    // Thinking runs on one model, two targets; the bridge checks the context.
    s.lab.compare.runs = vec![
        Run::new(s.models[0].clone(), Some(Target::Brief)),
        Run::new(s.models[0].clone(), Some(Target::Extended)),
    ];
    s.lab.compare.running = true;
    s.lab.compare.serial += 1;
    s.lab.compare.budget = THINKING_OUTPUT_LIMIT;
    s.lab.compare.prompt = "Why?".into();
    let serial = s.lab.compare.serial;
    s.compare_signal(&format!("lab:compare:next:{serial}"));
    let small = crate::engine::ReadyInfo {
        agent_loop: true,
        ..Default::default()
    };
    s.apply(Event::Ready {
        model: "Alpha-exl3-4bpw".into(),
        load_seconds: 0.0,
        context_limit: Some(8192),
        info: small,
    });
    assert_eq!(
        s.lab.compare.runs[0].error.as_deref(),
        Some(crate::i18n::l(
            "Le contexte du modèle est trop court pour ces deux cibles de réflexion.",
            "The model context is too short for these two thinking targets."
        ))
    );
    pump(s, |s| !s.lab.compare.running);
    assert_eq!(
        s.lab.compare.runs[1].phase,
        RunPhase::Complete,
        "the next run gets the fixture's bigger context"
    );
    // A stale signal from an earlier step does nothing.
    let before = s.lab.compare.runs.clone().len();
    s.compare_signal(&format!("lab:compare:next:{serial}"));
    assert_eq!(
        (s.lab.compare.running, s.lab.compare.runs.len()),
        (false, before)
    );
}

#[test]
fn two_processes_that_die_leave_no_wait_behind() {
    let mut f = with(ANSWER);
    let script = f.s.bridge_executable.clone().unwrap();
    let text = std::fs::read_to_string(&script).unwrap().replacen(
        "echo '{\"type\":\"ready\"",
        "echo \"weights missing\" >&2; exit 3\necho '{\"type\":\"ready\"",
        1,
    );
    std::fs::write(&script, text).unwrap();
    let s = &mut f.s;
    s.lab.compare.draft.prompt = rune::TextEdit::new("Why?");
    s.compare_start();
    pump(s, |s| !s.lab.compare.running);
    assert!(
        s.lab
            .compare
            .runs
            .iter()
            .all(|r| r.phase == RunPhase::Failed && r.error.as_deref() == Some("weights missing"))
    );
    assert_eq!(
        s.lab.compare.awaiting, None,
        "a process already gone is never waited for"
    );
}

#[test]
fn beta12_compare_uses_only_measured_memory() {
    assert_eq!(measured_memory(None), None);
    assert_eq!(measured_memory(Some(&json!({"model_size_gb":4}))), None);
    let stats = json!({"memory":{"mlx_peak_bytes":1u64<<31, "process_footprint_bytes":1u64<<30}});
    assert_eq!(measured_memory(Some(&stats)).unwrap().1, "1.00 GiB");
    let mut s = State::default();
    crate::scene_lab_compare_done(&mut s);
    let mut ui = rune::Runtime::new(s, crate::view::view, (1180., 780.), rune::Env::default());
    ui.frame(0.);
    assert!(ui.find("lab-prefer-1").is_none());
    ui.update(|s, _| {
        let run = &mut s.lab.compare.runs[1];
        run.phase = RunPhase::Complete;
        run.error = None;
        run.stop_reason = Some(StopReason::Eos);
        run.stats = Some(stats);
    });
    ui.frame(0.1);
    ui.click("lab-prefer-1");
    ui.frame(0.2);
    assert_eq!(ui.state.lab.compare.preference, Some(1));
    ui.click("lab-prefer-0");
    ui.frame(0.3);
    assert_eq!(ui.state.lab.compare.preference, Some(0));
}
