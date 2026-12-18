use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::*;
use crate::{EngineState, Page};

fn kinds(events: &[Value]) -> Vec<String> {
    events
        .iter()
        .map(|e| e["type"].as_str().unwrap().to_string())
        .collect()
}
fn update(kind: &str, extra: Value) -> Value {
    let mut u = json!({"type": kind});
    for (k, v) in extra.as_object().unwrap() {
        u[k] = v.clone()
    }
    json!({"type": "message_update", "assistantMessageEvent": u})
}
fn end(input: i64, cached: i64, output: i64, stop: &str) -> Value {
    json!({"type": "message_end", "message": {"role": "assistant", "stopReason": stop, "usage": {"input": input, "cacheRead": cached, "output": output}}})
}

#[test]
fn a_turn_streams_reads_tools_and_completes_with_the_bridges_stats() {
    crate::i18n::set_french(false);
    let mut t = Translator::new("r", 100.0, Some(8192));
    assert_eq!(
        t.translate(&json!({"type": "turn_start"}), 100.0),
        vec![
            json!({"type": "generation_status", "request_id": "r", "text": "Reading context", "phase": "prefill"})
        ]
    );
    assert_eq!(
        t.translate(&update("thinking_delta", json!({"delta": "hmm"})), 102.0)[0],
        json!({"type": "delta", "request_id": "r", "text": "hmm", "phase": "thinking"})
    );
    assert!(
        t.translate(&update("text_delta", json!({"delta": ""})), 103.0)
            .is_empty()
    );
    t.translate(&update("text_delta", json!({"delta": "Hi"})), 104.0);
    // 1000 prompt tokens read in 2 s, 11 tokens in 2 s (the first counts in the read).
    let usage = t.translate(&end(1000, 24, 11, "toolUse"), 104.0);
    assert_eq!(
        usage,
        vec![
            json!({"type": "context_usage", "request_id": "r", "used_tokens": 1035, "context_limit": 8192})
        ]
    );
    // A call announced while written, then run under the same id: one row.
    let announced = t.translate(
        &update("toolcall_start", json!({"id": "c1", "toolName": "write"})),
        104.5,
    );
    assert_eq!(
        announced[0],
        json!({"type": "tool_start", "request_id": "r", "tool_call_id": "c1", "tool_name": "write", "server_name": "pi", "arguments": null})
    );
    assert!(
        t.translate(
            &update("toolcall_start", json!({"id": "c1", "toolName": "write"})),
            104.6
        )
        .is_empty(),
        "once"
    );
    let start = t.translate(&json!({"type": "tool_execution_start", "toolCallId": "c1", "toolName": "write", "args": {"path": "a.txt"}}), 105.0);
    assert_eq!(start[0]["arguments"], json!({"path": "a.txt"}));
    let numeric = t.translate(
        &json!({"type": "tool_execution_start", "toolCallId": "c2", "toolName": "ls", "args": 3}),
        105.0,
    );
    assert_eq!(
        numeric[0]["arguments"],
        Value::Null,
        "neither an object, a list nor a string"
    );
    let result = t.translate(&json!({"type": "tool_execution_end", "toolCallId": "c1", "isError": false,
        "result": {"content": [{"type": "text", "text": "done"}, {"type": "image", "data": "…"}, {"type": "other"}]}}), 105.5);
    assert_eq!(
        result[0],
        json!({"type": "tool_result", "request_id": "r", "tool_call_id": "c1", "text": "done\n[image]", "is_error": false})
    );
    let long = t.translate(&json!({"type": "tool_execution_end", "toolCallId": "c2", "result": {"content": "é".repeat(25_000)}}), 105.5);
    assert_eq!(long[0]["text"].as_str().unwrap().chars().count(), 20_000);
    // A buffered tool contributes to client prefill, but has no reliable decode interval.
    t.translate(&json!({"type": "turn_start"}), 106.0);
    t.translate(&update("toolcall_delta", json!({})), 107.0);
    t.translate(&end(500, 1000, 40, "toolUse"), 108.0);
    assert!(t.translate(&json!({"type": "compaction_start"}), 108.0)[0]["phase"] == "compaction");
    assert_eq!(
        t.translate(
            &json!({"type": "auto_retry_start", "errorMessage": "502"}),
            108.0
        )[0]["text"],
        "Retrying · 502"
    );
    let done = t.translate(&json!({"type": "agent_settled"}), 110.0);
    assert_eq!(kinds(&done), vec!["complete"]);
    let stats = &done[0]["stats"];
    assert_eq!(done[0]["assistant_context"], "Hi");
    assert_eq!(done[0]["stop_reason"], "eos");
    assert_eq!(
        (
            stats["ttft_seconds"].as_f64(),
            stats["prefill_tps"].as_f64(),
            stats["decode_tps"].as_f64()
        ),
        (Some(2.0), Some(500.0), Some(5.0))
    );
    assert_eq!(
        (
            stats["prompt_tokens"].as_i64(),
            stats["generated_tokens"].as_i64(),
            stats["cached_prompt_tokens"].as_i64(),
            stats["evaluated_prompt_tokens"].as_i64()
        ),
        (Some(2524), Some(51), Some(1024), Some(1500))
    );
    assert_eq!(
        (
            stats["tool_rounds"].as_i64(),
            stats["context_used"].as_i64(),
            stats["context_limit"].as_i64(),
            stats["elapsed_seconds"].as_f64()
        ),
        (Some(2), Some(1540), Some(8192), Some(10.0))
    );
    assert!(
        t.finished
            && t.translate(&json!({"type": "turn_start"}), 111.0)
                .is_empty(),
        "nothing after the end"
    );
}

#[test]
fn errors_aborts_and_unfinished_calls_end_the_turn_as_the_app_does() {
    crate::i18n::set_french(false);
    // An error with no answer: the error. Announced calls end as failed with the reason.
    let mut t = Translator::new("r", 0.0, None);
    t.translate(&update("toolcall_start", json!({"contentIndex": 1, "partial": {"content": [{"type": "text"}, {"type": "toolCall", "id": "c9", "name": "edit"}]}})), 1.0);
    let cut = t.translate(&json!({"type": "message_end", "message": {"role": "assistant", "stopReason": "error", "errorMessage": "length"}}), 2.0);
    assert_eq!(
        cut,
        vec![
            json!({"type": "tool_result", "request_id": "r", "tool_call_id": "c9", "text": "The tool call did not finish · length", "is_error": true})
        ]
    );
    assert_eq!(
        t.translate(&json!({"type": "agent_settled"}), 3.0),
        vec![json!({"type": "error", "request_id": "r", "message": "length"})]
    );
    // No context limit: no usage event; no id in the event and no block: a status.
    let mut t = Translator::new("r", 0.0, None);
    assert!(t.translate(&end(10, 0, 1, "stop"), 1.0).is_empty());
    assert_eq!(
        t.translate(&update("toolcall_start", json!({"contentIndex": 0})), 1.0)[0]["phase"],
        "tool_preparation"
    );
    // An abort: the calls still announced fail without a reason, then `cancelled`.
    let mut t = Translator::new("r", 0.0, None);
    t.translate(
        &update("toolcall_start", json!({"id": "c", "toolName": "bash"})),
        1.0,
    );
    let aborted = t.translate(&json!({"type": "agent_settled", "aborted": true}), 2.0);
    assert_eq!(kinds(&aborted), vec!["tool_result", "cancelled"]);
    assert_eq!(aborted[0]["text"], "The tool call did not finish");
    // An abort after an error: the calls still announced fail without its reason.
    let mut t = Translator::new("r", 0.0, None);
    t.translate(&json!({"type": "message_end", "message": {"role": "assistant", "stopReason": "error", "errorMessage": "length"}}), 1.0);
    t.translate(
        &update("toolcall_start", json!({"id": "c", "toolName": "bash"})),
        1.5,
    );
    let aborted = t.translate(&json!({"type": "agent_settled", "aborted": true}), 2.0);
    assert_eq!(
        (aborted[0]["text"].as_str(), kinds(&aborted)),
        (
            Some("The tool call did not finish"),
            vec!["tool_result".to_string(), "cancelled".to_string()]
        )
    );
    // A message whose content is not all blocks names no call (`as? [[String: Any]]`).
    let mut t = Translator::new("r", 0.0, None);
    let mixed = t.translate(&update("toolcall_start", json!({"contentIndex": 0, "partial": {"content": [{"type": "toolCall", "id": "c", "name": "ls"}, "x"]}})), 1.0);
    assert_eq!(
        (kinds(&mixed), mixed[0]["phase"].as_str()),
        (
            vec!["generation_status".to_string()],
            Some("tool_preparation")
        )
    );
    // An answer and an unfinished call: complete.
    let mut t = Translator::new("r", 0.0, None);
    t.translate(&update("text_delta", json!({"delta": "ok"})), 1.0);
    t.translate(
        &update("toolcall_start", json!({"id": "c", "toolName": "bash"})),
        1.0,
    );
    assert_eq!(
        kinds(&t.translate(&json!({"type": "agent_settled"}), 2.0)),
        vec!["tool_result", "complete"]
    );
    // A user message's end is not the assistant's.
    let mut t = Translator::new("r", 0.0, Some(10));
    assert!(
        t.translate(
            &json!({"type": "message_end", "message": {"role": "user", "usage": {"input": 5}}}),
            1.0
        )
        .is_empty()
    );
}

#[test]
fn deltas_join_by_request_and_phase_and_keep_their_order() {
    let mut b = DeltaBuffer::default();
    let d = |r: &str, p: &str, t: &str| json!({"type": "delta", "request_id": r, "phase": p, "text": t});
    // An empty piece is never held, even alone.
    assert!(b.add(d("r", "answer", "")).is_empty());
    assert_eq!(b.flush(), None);
    assert!(b.add(d("r", "answer", "a")).is_empty());
    assert!(b.add(d("r", "answer", "b")).is_empty());
    assert!(b.add(d("r", "answer", "")).is_empty());
    assert_eq!(b.add(d("r", "thinking", "t")), vec![d("r", "answer", "ab")]);
    let status = json!({"type": "generation_status", "request_id": "r"});
    assert_eq!(
        b.add(status.clone()),
        vec![d("r", "thinking", "t"), status.clone()]
    );
    assert_eq!(b.add(status.clone()), vec![status]);
    assert!(b.add(d("r", "answer", "x")).is_empty());
    assert_eq!(b.add(d("s", "answer", "y")), vec![d("r", "answer", "x")]);
    assert_eq!(b.flush(), Some(d("s", "answer", "y")));
    assert_eq!(b.flush(), None);
}

#[test]
fn the_session_configuration_is_the_apps() {
    let c = Configuration {
        port: 51234,
        model_name: "Qwen".into(),
        context_window: 40_000,
        images: true,
        reasoning_levels: vec!["high".into(), "none".into()],
        temperature: Some(0.7),
        top_k: Some(0),
        top_p: Some(0.95),
        min_p: None,
        presence_penalty: None,
        repetition_penalty: Some(1.05),
    };
    let m = c.models_json();
    let model = &m["providers"]["mlxl3"]["models"][0];
    assert_eq!(
        m["providers"]["mlxl3"]["baseUrl"],
        "http://127.0.0.1:51234/v1"
    );
    assert_eq!(m["providers"]["mlxl3"]["apiKey"], "$MLXL3_PI_KEY");
    assert_eq!(
        (model["maxTokens"].as_i64(), model["input"].clone()),
        (Some(20_000), json!(["text", "image"]))
    );
    assert_eq!(
        model["thinkingLevelMap"],
        json!({"off": "none", "minimal": null, "low": null, "medium": null, "high": "high", "xhigh": null, "max": null})
    );
    assert_eq!(
        model["samplingParams"],
        json!({"temperature": 0.7, "top_p": 0.95, "repetition_penalty": 1.05}),
        "top_k 0 and no presence penalty are left out"
    );
    assert_eq!(model["compat"]["supportsReasoningEffort"], true);
    let nano = Configuration {
        min_p: Some(0.005),
        ..c.clone()
    };
    assert_eq!(
        nano.models_json()["providers"]["mlxl3"]["models"][0]["samplingParams"]["min_p"],
        0.005
    );
    let plain = Configuration {
        context_window: 1000,
        images: false,
        reasoning_levels: vec![],
        temperature: None,
        top_p: None,
        repetition_penalty: None,
        ..c.clone()
    };
    let m = plain.models_json();
    let model = &m["providers"]["mlxl3"]["models"][0];
    assert!(
        model.get("reasoning").is_none()
            && model.get("thinkingLevelMap").is_none()
            && model.get("samplingParams").is_none()
    );
    assert_eq!(model["maxTokens"], 1024);
    assert_eq!(
        plain.settings_json()["compaction"],
        json!({"enabled": true, "reserveTokens": 2048, "keepRecentTokens": 4096})
    );
    assert_eq!(
        c.settings_json()["compaction"],
        json!({"enabled": true, "reserveTokens": 10_000, "keepRecentTokens": 10_000})
    );
    let big = Configuration {
        context_window: 262_144,
        ..c.clone()
    };
    assert_eq!(
        big.settings_json()["compaction"],
        json!({"enabled": true, "reserveTokens": 16_384, "keepRecentTokens": 20_000})
    );
    assert_eq!(c.settings_json()["defaultProjectTrust"], "never");
    assert_eq!(
        arguments(
            Path::new("/a"),
            Path::new("/s"),
            "id",
            Some("high"),
            Some(""),
            &[PathBuf::from("/x.js")]
        ),
        [
            "--mode",
            "rpc",
            "--agent-dir",
            "/a",
            "--session-dir",
            "/s",
            "--session-id",
            "id",
            "--provider",
            "mlxl3",
            "--model",
            "local",
            "--no-approve",
            "--offline",
            "--thinking",
            "high",
            "--extension",
            "/x.js"
        ]
    );
    assert_eq!(
        search_path(
            Some("/usr/bin:/custom::/opt/homebrew/bin"),
            "/h",
            &[
                "v18.2.0".into(),
                "v20.10.1".into(),
                "v20.9.0".into(),
                "x".into()
            ]
        ),
        "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:/h/.cargo/bin:/h/.local/bin:/h/.bun/bin:/h/.nvm/versions/node/v20.10.1/bin:/custom"
    );
    assert_eq!(
        (pi_level("none"), pi_level("max"), pi_level("bogus")),
        (Some("off"), Some("max"), None)
    );
}

#[test]
fn capabilities_become_the_ready_engine() {
    let caps = json!({"bridge": {"backend": "mlx", "runtime_version": "2.5.20", "mlx_version": "0.31", "reasoning_effort_template_levels": ["none", "high", "bogus"],
        "mtp_supported": true, "mtp_sampling_supported": false, "context_limit": 32768, "model_context_limit": 262144}, "api": {"reasoning_effort": true, "images": true, "mtp": true}});
    let (limit, info, mtp) = ready_info(&caps, Some("1.8.0"));
    assert_eq!(
        (limit, info.model_context_limit, mtp),
        (Some(32768), Some(262144), true)
    );
    assert_eq!(info.runtime, "mlx · 2.5.20 · MLX 0.31 · MTP · pi 1.8.0");
    assert!(info.reasoning_supported && info.images_supported && !info.agent_loop);
    assert_eq!(info.reasoning_levels.as_ref().map(Vec::len), Some(2));
    assert_eq!(
        (
            info.accel.mtp_supported,
            info.accel.mtp_sampling_supported,
            info.accel.mtp_max_depth,
            info.accel.mtp_tune_supported
        ),
        (Some(true), Some(false), 1, false)
    );
    let (limit, info, mtp) = ready_info(&json!({"api": {"reasoning_effort": true}}), None);
    assert!(limit.is_none() && !info.reasoning_supported && !mtp && info.runtime.is_empty());
    assert_eq!(
        unchunk(b"4\r\nWiki\r\n5;x\r\npedia\r\n0\r\n\r\n").as_deref(),
        Some(&b"Wikipedia"[..])
    );
    assert_eq!(unchunk(b"zz\r\n"), None);
}

// MARK: a session with a fake engine and a fake pi

const ENGINE: &str = r#"#!/bin/sh
read key
echo "$@" >> "$DIR/engine-args"
echo "$MLXL3_NATIVE_QWEN_PROFILE" > "$DIR/engine-profile"
case "$*" in *--mtp-head*) [ -f "$DIR/has-head" ] || { echo 'no head' >&2; exit 3; };; esac
port=$(echo "$@" | sed 's/.*--port \([0-9]*\).*/\1/')
echo '{"type":"ready","port":'$port'}'
if [ -f "$DIR/engine-life" ]; then /bin/sleep "$(cat "$DIR/engine-life")"; exit 9; fi
exec /bin/sleep 30
"#;

const PI: &str = r#"#!/bin/sh
echo "$@" > "$DIR/pi-args"
env | grep -E '^(MLXL3_PI_KEY|PI_OFFLINE|PI_SKIP_VERSION_CHECK|MLXL3_SCREENSHOT_HELPER)=' | sed 's/=.*//' | sort | tr '\n' ' ' > "$DIR/pi-env"
while IFS= read -r line; do
  echo "$line" >> "$DIR/pi-in"
  case "$line" in
  *'"type":"abort"'*) [ -f "$DIR/deaf" ] || echo '{"type":"agent_settled","aborted":true}';;
  *'"type":"prompt"'*)
    case "$line" in
    *crashlong*) head -c 2000 /dev/zero | tr '\0' x >&2; echo 'END' >&2; exit 8;;
    *crash*) echo 'boom' >&2; exit 7;;
    *refuse*) echo '{"type":"response","command":"prompt","success":false,"error":"busy"}';;
    *silent*) ;;
    *)
    echo '{"type":"extension_ui_request","id":"u1","method":"confirm"}'
    echo '{"type":"turn_start"}'
    echo '{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"Hel"}}'
    echo '{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"lo"}}'
    echo '{"type":"tool_execution_start","toolCallId":"t1","toolName":"ls","args":{"path":"."}}'
    echo '{"type":"tool_execution_end","toolCallId":"t1","result":{"content":[{"type":"text","text":"a.txt"}]}}'
    echo '{"type":"message_end","message":{"role":"assistant","stopReason":"stop","usage":{"input":20,"cacheRead":0,"output":3}}}'
    echo '{"type":"agent_settled"}';;
    esac;;
  esac
done
"#;

struct Fixture {
    s: State,
    dir: PathBuf,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        self.s.stop_pi_agent();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, body.replace("$DIR", &dir.to_string_lossy())).unwrap();
    std::fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    p
}

fn fixture() -> Fixture {
    let dir = std::env::temp_dir().join(format!("mlxl3-rune-pi-{}", crate::store::uuid()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = State::default();
    s.inbox = Some(crate::engine::Inbox::new(Arc::new(|| {})));
    s.path = Some(dir.join("history").join("conversations.json"));
    s.bridge_executable = Some(script(&dir, "engine.sh", ENGINE));
    s.pi.executable_override = Some(script(&dir, "pi.sh", PI));
    s.pi.fetch_override = Some(Arc::new(|_, _| {
        Ok(json!({"bridge": {"backend": "mlx", "context_limit": 4096}, "api": {"images": false}}))
    }));
    s.page = Page::Agent;
    s.mode = Page::Agent;
    s.ws.model = Some("Qwen".into());
    s.models = vec![
        serde_json::from_value(
            json!({"name": "Qwen", "path": "/models/Qwen", "model_type": "qwen3"}),
        )
        .unwrap(),
    ];
    Fixture { s, dir }
}

fn pump(s: &mut State, until: impl Fn(&State) -> bool) {
    let start = Instant::now();
    while !until(s) {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "timed out: {:?} {:?}",
            s.engine,
            s.pi.server.error
        );
        s.clock += 0.01;
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        s.pi_tick();
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn read(f: &Fixture, name: &str) -> String {
    std::fs::read_to_string(f.dir.join(name)).unwrap_or_default()
}

fn send(f: &mut Fixture, text: &str) {
    f.s.draft = rune::TextEdit::new(text);
    f.s.send(&mut rune::Tx::default());
}

#[test]
fn an_agent_turn_runs_in_pi_against_the_served_model() {
    let mut f = fixture();
    assert!(f.s.uses_pi());
    f.s.new_chat();
    send(&mut f, "list the files");
    assert!(f.s.pending_send && f.s.pi_agent_active());
    pump(&mut f.s, |s| matches!(s.engine, EngineState::Ready { .. }));
    assert_eq!(f.s.context_limit(), Some(4096));
    pump(&mut f.s, |s| s.active.is_none());
    let reply = f.s.conversation().unwrap().messages[1].clone();
    assert_eq!(
        reply.content,
        "Hello",
        "{:?} {:?}",
        reply.error,
        read(&f, "pi-in")
    );
    assert!(reply.error.is_none() && reply.stats.is_some());
    let args = read(&f, "pi-args");
    let id = f.s.conversation().unwrap().id.to_lowercase();
    assert!(
        args.starts_with("--mode rpc --agent-dir ")
            && args.contains(&format!("--session-id {id}"))
            && args.contains("--provider mlxl3 --model local --no-approve --offline"),
        "{args}"
    );
    assert!(
        args.contains("mlxl3-skills.js") && !args.contains("mlxl3-screenshot.js"),
        "no screenshot tool for a model without images"
    );
    assert_eq!(
        read(&f, "pi-env"),
        "MLXL3_PI_KEY MLXL3_SCREENSHOT_HELPER PI_OFFLINE PI_SKIP_VERSION_CHECK "
    );
    let sent: Vec<Value> = read(&f, "pi-in")
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(sent[0]["type"], "prompt");
    assert_eq!(sent[0]["message"], "list the files");
    assert_eq!(
        (
            sent[1]["type"].as_str(),
            sent[1]["id"].as_str(),
            sent[1]["cancelled"].as_bool()
        ),
        (Some("extension_ui_response"), Some("u1"), Some(true)),
        "the dialog is cancelled"
    );
    assert!(read(&f, "engine-args").starts_with("serve Qwen --host 127.0.0.1 --port "));
    if std::env::var_os(crate::engine::QWEN_PROFILE_VARIABLE).is_none() {
        assert_eq!(read(&f, "engine-profile"), "reference\n")
    }
    let config: Value = serde_json::from_str(
        &std::fs::read_to_string(f.dir.join("history/pi/agent/models.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        config["providers"]["mlxl3"]["models"][0]["contextWindow"],
        4096
    );
    // The next turn reuses the same pi process.
    send(&mut f, "again");
    pump(&mut f.s, |s| s.active.is_none());
    assert_eq!(read(&f, "pi-args").lines().count(), 1);
    assert_eq!(
        read(&f, "pi-in")
            .lines()
            .filter(|l| l.contains("\"prompt\""))
            .count(),
        2
    );
}

#[test]
fn a_refused_prompt_a_crash_and_a_stop_end_the_turn() {
    let mut f = fixture();
    f.s.new_chat();
    send(&mut f, "refuse");
    pump(&mut f.s, |s| s.active.is_none());
    assert_eq!(
        f.s.conversation().unwrap().messages[1].error.as_deref(),
        Some("busy")
    );
    send(&mut f, "crash");
    pump(&mut f.s, |s| s.active.is_none());
    let error = f.s.conversation().unwrap().messages[3]
        .error
        .clone()
        .unwrap();
    assert!(
        error.contains("(7)") && error.ends_with(": boom"),
        "{error}"
    );
    // Stop: pi aborts and the turn is cancelled.
    send(&mut f, "silent");
    pump(&mut f.s, |s| s.pi.translator.is_some());
    f.s.stop();
    pump(&mut f.s, |s| s.active.is_none());
    assert!(read(&f, "pi-in").contains("\"type\":\"abort\""));
    assert!(f.s.conversation().unwrap().messages[5].error.is_none());
}

#[test]
fn agent_mtp_toggle_restarts_the_server_and_unload_releases_it() {
    let mut f = fixture();
    f.s.models[0].model_type = "qwen4_moe".into();
    let d =
        crate::defaults::Defaults::open(&format!("io.mlxl3.rune.test.{}", crate::store::uuid()))
            .unwrap();
    f.s.defaults = crate::defaults::Defaults::open(&d.domain);
    std::fs::write(f.dir.join("has-head"), "").unwrap();
    let args = f.dir.join("engine-args");
    f.s.pi.fetch_override = Some(Arc::new(move |_, _| {
        let args = std::fs::read_to_string(&args).unwrap();
        let mtp = args
            .lines()
            .last()
            .unwrap()
            .ends_with("--mtp-head /models/Qwen");
        Ok(
            json!({"bridge": {"mtp_supported": true, "mtp_sampling_supported": true}, "api": {"mtp": mtp}}),
        )
    }));
    assert!(f.s.load_model());
    for (count, enabled) in [(1, false), (2, true), (3, false)] {
        if count > 1 {
            f.s.set_mtp_enabled(enabled);
            assert!(
                matches!(f.s.engine, EngineState::Loading(_)),
                "the switch must restart the Agent server"
            );
            if enabled {
                assert_eq!(
                    f.s.mtp_status(),
                    crate::i18n::l("Activation en cours…", "Enabling…")
                );
            }
        }
        pump(&mut f.s, |s| matches!(s.engine, EngineState::Ready { .. }));
        assert_eq!(read(&f, "engine-args").lines().count(), count);
        assert_eq!(f.s.accel.mtp_active, Some(enabled));
        assert_eq!(f.s.accel.mtp_enabled, enabled);
        assert!(f.s.accel.mtp_error.is_none());
        assert_eq!(
            d.bool_entry("studio.mtpEnabledByModel", "/models/Qwen"),
            Some(enabled)
        );
    }
    f.s.eject();
    pump(&mut f.s, |s| s.pi_gone());
    assert!(!f.s.can_eject());
    d.remove_domain();
}

#[test]
#[ignore = "requires an Apple GPU, Nano, the packaged engine and pi"]
fn packaged_nano_agent_uses_tools() {
    let bundle = PathBuf::from(std::env::var_os("MLXL3_TEST_DESKTOP_APP").unwrap())
        .join("Contents/Resources");
    let model = std::env::var("MLXL3_TEST_CHECKPOINT").unwrap();
    let mut f = fixture();
    f.s.pi.fetch_override = None;
    f.s.bridge_executable = Some(
        std::env::var_os("MLXL3_TEST_NANO_ENGINE")
            .map(PathBuf::from)
            .unwrap_or_else(|| bundle.join("runtime/mlxl3")),
    );
    f.s.pi.executable_override = Some(bundle.join("pi/pi"));
    f.s.models[0].model_type = "mistral_large5".into();
    f.s.models[0].path = model.clone();
    f.s.models[0].name = model.clone();
    f.s.ws.model = Some(model);
    f.s.refresh_reasoning();
    f.s.sampling.temperature = 0.;
    f.s.sampling.repetition_penalty = 1.;
    let folder = f.dir.join("example");
    std::fs::create_dir(&folder).unwrap();
    let secret = "CEDAR-7264";
    std::fs::write(folder.join("code.txt"), secret).unwrap();
    f.s.new_task_in(Some(folder.to_str().unwrap().to_owned()));
    assert!(f.s.uses_pi() && !f.s.accel.dry_run);
    let start = Instant::now();
    let mut previous = String::new();
    let mut saw_thinking = false;
    for (prompt, tool) in [
        ("salut tu vas bien ?", None),
        ("ça va super ! tu peux faire quoi ?", None),
        (
            "Utilise l’outil read pour lire code.txt et réponds uniquement avec son contenu.",
            Some("read"),
        ),
        (
            "Utilise l’outil edit pour remplacer CEDAR par PINE dans code.txt, sans autre modification. Confirme brièvement.",
            Some("edit"),
        ),
        ("Réponds uniquement OK.", None),
    ] {
        let off = prompt == "Réponds uniquement OK.";
        if off {
            f.s.set_reasoning_level(crate::reasoning::Effort::None);
        }
        send(&mut f, prompt);
        assert!(f.s.pi_agent_active());
        while f.s.active.is_some() && start.elapsed() < Duration::from_secs(240) {
            f.s.clock = start.elapsed().as_secs_f64();
            for event in f.s.inbox.as_ref().unwrap().drain() {
                f.s.apply(event);
            }
            f.s.pi_tick();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(f.s.active.is_none(), "Agent timeout");
        let reply = f.s.conversation().unwrap().messages.last().unwrap();
        assert!(reply.error.is_none(), "{:?}", reply.error);
        assert_eq!(f.s.context_limit(), Some(131072));
        assert_eq!(f.s.accel.mtp_active, Some(false));
        let stats = reply.stats.as_ref().unwrap();
        println!(
            "thinking_chars={} {} {stats}",
            reply.thinking.chars().count(),
            reply.content
        );
        assert_ne!(reply.content.trim(), previous.trim());
        previous.clone_from(&reply.content);
        assert!(!reply.content.contains("[THINK]") && !reply.content.contains("[/THINK]"));
        assert_eq!(
            f.s.request_reasoning_effort(),
            Some(if off { "none" } else { "high" })
        );
        if off {
            assert!(reply.thinking.is_empty());
        } else {
            saw_thinking |= !reply.thinking.trim().is_empty();
        }
        assert!(!reply.content.trim().is_empty() && !reply.was_streaming);
        assert!(!reply.content.contains("[TOOL_CALLS]"));
        assert!(stats["generated_tokens"].as_u64().unwrap() > 0);
        assert_eq!(stats["tool_rounds"].as_u64().unwrap() > 0, tool.is_some());
        if let Some(name) = tool {
            let call = reply.extra["toolActivities"]
                .as_array()
                .unwrap()
                .iter()
                .find(|a| a["toolName"] == name && a["state"] == "complete")
                .expect("missing successful tool activity");
            if name == "read" {
                assert!(reply.content.contains(secret));
                assert!(call["result"].as_str().unwrap().contains(secret));
            } else {
                assert_eq!(
                    std::fs::read_to_string(folder.join("code.txt")).unwrap(),
                    "PINE-7264"
                );
            }
        }
    }
    assert!(saw_thinking, "no thinking delta reached the Agent UI");
    f.s.eject();
    pump(&mut f.s, |s| s.pi_gone());
}

#[test]
#[ignore = "requires an Apple GPU, a Qwen4 checkpoint with MTP and the packaged engine and pi"]
fn packaged_qwen4_agent_turns_with_and_without_mtp() {
    packaged_agent(false);
}

#[test]
#[ignore = "requires an Apple GPU, a Qwen4 checkpoint and the packaged engine and pi"]
fn packaged_qwen4_code_edit_and_restore() {
    packaged_agent(true);
}

fn packaged_agent(edit: bool) {
    let bundle =
        PathBuf::from(std::env::var_os("MLXL3_TEST_DESKTOP_APP").expect("path to the app bundle"))
            .join("Contents/Resources");
    let model =
        PathBuf::from(std::env::var_os("MLXL3_TEST_QWEN4").expect("path to a Qwen4 checkpoint"));
    let mut f = fixture();
    let d =
        crate::defaults::Defaults::open(&format!("io.mlxl3.rune.test.{}", crate::store::uuid()))
            .unwrap();
    f.s.defaults = crate::defaults::Defaults::open(&d.domain);
    f.s.pi.fetch_override = None;
    f.s.bridge_executable = Some(bundle.join("runtime/mlxl3"));
    f.s.pi.executable_override = Some(if edit {
        script(
            &f.dir,
            "edit.sh",
            r#"#!/bin/sh
exec "$MLXL3_TEST_DESKTOP_APP/Contents/Resources/pi/pi" "$@" --no-extensions --no-mcp --no-skills --tools read,edit
"#,
        )
    } else {
        bundle.join("pi/pi")
    });
    f.s.models[0].model_type = "qwen4_moe".into();
    f.s.models[0].path = model.to_str().unwrap().to_owned();
    f.s.models[0].name = f.s.models[0].path.clone();
    f.s.ws.model = Some(f.s.models[0].name.clone());
    f.s.sampling.temperature = if edit { 0.0 } else { 1.0 };
    f.s.sampling.top_p = 0.95;
    f.s.sampling.top_k = 20;
    f.s.sampling.repetition_penalty = 1.0;
    let start = Instant::now();
    let wait = |s: &mut State, until: fn(&State) -> bool| {
        let deadline = Instant::now() + Duration::from_secs(150);
        while !until(s) {
            assert!(
                Instant::now() < deadline,
                "timeout waiting for packaged Agent"
            );
            s.clock = start.elapsed().as_secs_f64();
            for event in s.inbox.as_ref().unwrap().drain() {
                s.apply(event)
            }
            s.pi_tick();
            assert!(
                !matches!(s.engine, EngineState::Failed(_)),
                "{:?}",
                s.engine
            );
            std::thread::sleep(Duration::from_millis(8));
        }
    };
    assert!(f.s.load_model());
    if edit {
        wait(&mut f.s, |s| matches!(s.engine, EngineState::Ready { .. }));
        assert_eq!(f.s.accel.mtp_active, Some(false));
        let folder = f.dir.join("example");
        std::fs::create_dir(&folder).unwrap();
        let original = "def add(a, b):\n    return a - b\n";
        let fixed = "def add(a, b):\n    return a + b\n";
        let file = folder.join("calc.py");
        let witness = folder.join("other.txt");
        std::fs::write(&file, original).unwrap();
        std::fs::write(&witness, "unchanged").unwrap();
        f.s.new_task_in(Some(folder.to_str().unwrap().to_owned()));
        send(
            &mut f,
            "Read calc.py and use edit to fix add so it adds its arguments. Change only the incorrect operator, preserve whitespace, then briefly confirm.",
        );
        wait(&mut f.s, |s| s.active.is_none());
        let messages = &f.s.conversation().unwrap().messages;
        let answer = messages.last().unwrap();
        assert!(answer.error.is_none(), "{:?}", answer.error);
        println!("Agent edit {:?}", answer.stats);
        let store = f.s.agent_store().unwrap();
        let turn = store
            .turn_result(&messages[0].id, &answer.id)
            .unwrap()
            .unwrap();
        assert_eq!(turn.files.len(), 1);
        assert_eq!(turn.files[0].path, "calc.py");
        assert_eq!(
            store.contents("calc.py", &turn.before).unwrap(),
            original.as_bytes()
        );
        assert_eq!(
            store.contents("calc.py", &turn.after).unwrap(),
            fixed.as_bytes()
        );
        assert_eq!(std::fs::read(&file).unwrap(), fixed.as_bytes());
        std::fs::write(&witness, "later change").unwrap();
        store.restore_file(&turn.before, "calc.py").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), original.as_bytes());
        assert_eq!(std::fs::read(&witness).unwrap(), b"later change");
    } else {
        for enabled in [false, true] {
            if enabled {
                f.s.set_mtp_enabled(true)
            }
            wait(&mut f.s, |s| matches!(s.engine, EngineState::Ready { .. }));
            assert_eq!(f.s.accel.mtp_active, Some(enabled));
            f.s.new_chat();
            send(
                &mut f,
                "Without using tools, explain in three sentences why the Moon has phases.",
            );
            wait(&mut f.s, |s| s.active.is_none());
            let msg = f.s.conversation().unwrap().messages.last().unwrap();
            assert!(
                msg.error.is_none() && !msg.content.trim().is_empty(),
                "{:?}",
                msg.error
            );
            assert!(
                msg.extra["parts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|p| p["phase"] == "prefill")
            );
            let stats = msg.stats.as_ref().unwrap();
            assert!(
                stats["generated_tokens"].as_i64().unwrap() > 0
                    && stats["decode_tps"].as_f64().unwrap() > 0.0
            );
            println!("Agent MTP={enabled} {stats}");
            send(
                &mut f,
                "Without tools, name one phase of the Moon in just two words.",
            );
            wait(&mut f.s, |s| s.active.is_none());
            let next = f.s.conversation().unwrap().messages.last().unwrap();
            assert!(
                next.error.is_none() && !next.content.trim().is_empty(),
                "{:?}",
                next.error
            );
            let reuse = next.stats.as_ref().unwrap();
            println!("Follow-up MTP={enabled} {reuse}");
            let cached = reuse["cached_prompt_tokens"].as_u64().unwrap();
            assert!(cached > 0 && reuse["generated_tokens"].as_u64().unwrap() > 0);
            if reuse["tool_rounds"] == 0 {
                assert_eq!(
                    cached + reuse["evaluated_prompt_tokens"].as_u64().unwrap(),
                    reuse["prompt_tokens"].as_u64().unwrap()
                );
            }
        }
    }
    f.s.eject();
    wait(&mut f.s, |s| s.pi_gone());
    assert_eq!(f.s.engine, EngineState::Idle);
    d.remove_domain();
}

#[test]
fn the_server_starts_again_without_its_mtp_head_and_ejecting_stops_it() {
    let mut f = fixture();
    // MTP remembered for the model and its chosen head, in a throwaway domain.
    let domain = format!("io.mlxl3.rune.test.{}.pi-mtp", std::process::id());
    let d = crate::defaults::Defaults::open(&domain).unwrap();
    d.set_bool_entry("studio.mtpEnabledByModel", "/models/Qwen", true);
    d.set_string("studio.mtpHead./models/Qwen", "/heads/q.safetensors");
    f.s.defaults = Some(crate::defaults::Defaults::open(&domain).unwrap());
    assert!(f.s.load_model());
    assert!(f.s.accel.mtp_remembered);
    pump(&mut f.s, |s| {
        matches!(s.engine, EngineState::Ready { .. } | EngineState::Failed(_))
    });
    let args = read(&f, "engine-args");
    assert_eq!(args.lines().count(), 2, "{args}");
    assert!(
        args.lines()
            .next()
            .unwrap()
            .ends_with("--mtp-head /heads/q.safetensors")
            && !args.lines().nth(1).unwrap().contains("--mtp-head")
    );
    assert!(matches!(f.s.engine, EngineState::Ready { .. }));
    assert_eq!(
        f.s.accel.mtp_error.as_deref(),
        Some(crate::i18n::l(
            "Le modèle a démarré sans MTP : sa tête n’a pas pu être chargée.",
            "The model started without MTP: its head could not be loaded."
        ))
    );
    f.s.eject();
    assert!(!f.s.pi_agent_active());
    pump(&mut f.s, |s| s.pi_gone());
    // Capabilities that cannot be read fail the load.
    f.s.pi.fetch_override = Some(Arc::new(|_, _| Err("no capabilities".into())));
    f.s.accel.mtp_remembered = false;
    f.s.load_model();
    pump(&mut f.s, |s| matches!(s.engine, EngineState::Failed(_)));
    assert_eq!(f.s.engine, EngineState::Failed("no capabilities".into()));
    assert!(!f.s.pi_agent_active());
    f.s.defaults = None;
    d.remove_domain();
}

/// JSON as Foundation and serde write it: numbers compare by value (`2` and `2.0`).
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

/// `MLXL3_PI_ORACLE=<dir>`: `cases.jsonl` from `gen.py`, `swift.jsonl` from the Swift driver
/// built on `PiAgent.swift`'s `PiModelConfiguration`, `PiDeltaBuffer` and `PiEventTranslator`.
#[test]
#[ignore]
fn swift_oracle() {
    crate::i18n::set_french(false);
    let dir = PathBuf::from(std::env::var("MLXL3_PI_ORACLE").expect("MLXL3_PI_ORACLE"));
    let cases = std::fs::read_to_string(dir.join("cases.jsonl")).unwrap();
    let swift = std::fs::read_to_string(dir.join("swift.jsonl")).unwrap();
    let (mut n, mut differences) = (0, Vec::new());
    for (line, expected) in cases.lines().zip(swift.lines()) {
        n += 1;
        let c: Value = serde_json::from_str(line).unwrap();
        let expected: Value = serde_json::from_str(expected).unwrap();
        let ours = match c["kind"].as_str().unwrap() {
            "turn" => {
                let mut t = Translator::new(
                    c["request"].as_str().unwrap(),
                    c["t0"].as_f64().unwrap(),
                    c["limit"].as_i64(),
                );
                let mut b = DeltaBuffer::default();
                let mut events = Vec::new();
                for step in c["records"].as_array().unwrap() {
                    if !step[1].is_object() {
                        continue;
                    }
                    for e in t.translate(&step[1], step[0].as_f64().unwrap()) {
                        events.extend(b.add(e))
                    }
                }
                events.extend(b.flush());
                json!({"events": events, "finished": t.finished})
            }
            "config" => {
                let x = &c["config"];
                let cfg = Configuration {
                    port: x["port"].as_u64().unwrap() as u16,
                    model_name: x["model"].as_str().unwrap().into(),
                    context_window: x["context"].as_i64().unwrap(),
                    images: x["images"].as_bool().unwrap(),
                    reasoning_levels: x["levels"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|l| l.as_str().unwrap().to_string())
                        .collect(),
                    temperature: x["temperature"].as_f64(),
                    top_k: x["top_k"].as_i64(),
                    top_p: x["top_p"].as_f64(),
                    min_p: x["min_p"].as_f64(),
                    presence_penalty: x["presence"].as_f64(),
                    repetition_penalty: x["repetition"].as_f64(),
                };
                json!({"models": cfg.models_json(), "settings": cfg.settings_json(), "max": cfg.max_tokens()})
            }
            _ => {
                let mut v: Vec<&str> = c["versions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap())
                    .filter(|v| v.starts_with('v'))
                    .collect();
                v.sort_by(|a, b| numeric_compare(b, a));
                // Swift's sort is not stable: any first that compares equal is the same folder.
                let first = match (v.first(), expected["first"].as_str()) {
                    (Some(a), Some(b)) if numeric_compare(a, b).is_eq() => Value::from(b),
                    (a, _) => json!(a),
                };
                json!({"first": first})
            }
        };
        if !same(&ours, &expected) && differences.len() < 8 {
            differences.push(format!("{line}\n  swift {expected}\n  rust  {ours}"))
        } else if !same(&ours, &expected) {
            differences.push(String::new())
        }
    }
    assert!(n > 0 && n == swift.lines().count(), "{n} cases");
    assert!(
        differences.is_empty(),
        "{} of {n} differ:\n{}",
        differences.len(),
        differences
            .iter()
            .filter(|d| !d.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    eprintln!("{n} cases, 0 differences");
}

#[test]
fn the_screenshot_extension_is_the_apps_and_installs_once() {
    // Swift's multi-line literal: the closing delimiter's indentation is removed from each line.
    let swift = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../MLXL3Studio/Sources/MLXL3Studio/PiScreenshot.swift"
    ))
    .unwrap();
    let body = swift
        .split("static let source = #\"\"\"\n")
        .nth(1)
        .unwrap()
        .split("\n    \"\"\"#")
        .next()
        .unwrap();
    let expected = body
        .lines()
        .map(|l| l.strip_prefix("    ").unwrap_or(l))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(crate::pi_screenshot::SOURCE, expected);
    let dir = std::env::temp_dir().join(format!("mlxl3-rune-pi-shot-{}", crate::store::uuid()));
    let url = crate::pi_screenshot::install(&dir).unwrap();
    assert_eq!(url, dir.join("mlxl3").join("mlxl3-screenshot.js"));
    assert_eq!(
        std::fs::read_to_string(&url).unwrap(),
        crate::pi_screenshot::SOURCE
    );
    // A changed file is written again; an identical one is left alone.
    std::fs::write(&url, "x").unwrap();
    crate::pi_screenshot::install(&dir).unwrap();
    assert_eq!(
        std::fs::read_to_string(&url).unwrap(),
        crate::pi_screenshot::SOURCE
    );
    let before = std::fs::metadata(&url).unwrap().modified().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    crate::pi_screenshot::install(&dir).unwrap();
    assert_eq!(std::fs::metadata(&url).unwrap().modified().unwrap(), before);
    // Other arguments never enter the helper.
    crate::editor::agent_screenshot_mode(&["app".into(), "--agent-screenshot".into()]);
    crate::editor::agent_screenshot_mode(&[
        "app".into(),
        "--other".into(),
        "a".into(),
        "b".into(),
        "c".into(),
        "d".into(),
        "e".into(),
    ]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_model_that_reads_images_gets_the_screenshot_tool_and_its_pictures() {
    let mut f = fixture();
    f.s.pi.fetch_override = Some(Arc::new(|_, _| {
        Ok(json!({"bridge": {"context_limit": 4096}, "api": {"images": true}}))
    }));
    f.s.new_chat();
    let id = f.s.draft_key();
    let image = crate::attachment::ChatAttachment::new(
        "p.png",
        "",
        3,
        Some(crate::attachment::ChatImage {
            mime_type: "image/png".into(),
            data: vec![1, 2, 3],
        }),
    );
    // `send` builds the turn from the draft: give it a picture as the composer would.
    f.s.attach.drafts.insert(id.clone(), vec![image]);
    send(&mut f, "what is this?");
    pump(&mut f.s, |s| s.active.is_none());
    let args = read(&f, "pi-args");
    let extension = f.dir.join("history/pi/agent/mlxl3/mlxl3-screenshot.js");
    assert!(
        args.trim_end()
            .ends_with(&format!("--extension {}", extension.display())),
        "{args}"
    );
    assert_eq!(
        std::fs::read_to_string(&extension).unwrap(),
        crate::pi_screenshot::SOURCE
    );
    let prompt: Value = serde_json::from_str(read(&f, "pi-in").lines().next().unwrap()).unwrap();
    assert_eq!(
        prompt["images"],
        json!([{"type": "image", "data": "AQID", "mimeType": "image/png"}])
    );
    let config: Value = serde_json::from_str(
        &std::fs::read_to_string(f.dir.join("history/pi/agent/models.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        config["providers"]["mlxl3"]["models"][0]["input"],
        json!(["text", "image"])
    );
}

#[test]
fn a_deaf_pi_is_cancelled_after_five_seconds_and_a_long_crash_keeps_its_tail() {
    crate::i18n::set_french(false);
    let mut f = fixture();
    f.s.new_chat();
    send(&mut f, "silent");
    pump(&mut f.s, |s| s.pi.translator.is_some());
    std::fs::write(f.dir.join("deaf"), "").unwrap();
    f.s.stop();
    assert!(f.s.active.is_some(), "waits for pi to settle");
    f.s.clock += 4.9;
    f.s.pi_tick();
    assert!(
        f.s.active.is_some() && f.s.pi.translator.is_some(),
        "not before five seconds"
    );
    f.s.clock += 0.2;
    f.s.pi_tick();
    pump(&mut f.s, |s| s.active.is_none());
    assert!(f.s.pi.process.is_none(), "pi is stopped");
    std::fs::remove_file(f.dir.join("deaf")).unwrap();
    // pi starts again for the next turn; its exit keeps the last 1500 characters it wrote.
    send(&mut f, "crashlong");
    pump(&mut f.s, |s| s.active.is_none());
    let error =
        f.s.conversation()
            .unwrap()
            .messages
            .last()
            .unwrap()
            .error
            .clone()
            .unwrap();
    let detail = error
        .strip_prefix("pi exited (8): ")
        .unwrap_or_else(|| panic!("{error}"));
    assert_eq!(
        (detail.chars().count(), detail.ends_with("xEND")),
        (1500, true)
    );
}

#[test]
fn reading_capabilities_fails_a_waiting_turn_and_a_server_that_dies_fails_the_engine() {
    crate::i18n::set_french(false);
    let mut f = fixture();
    // The model fails to load under a pending send: the turn ends with the load's error.
    f.s.pi.fetch_override = Some(Arc::new(|_, _| Err("no capabilities".into())));
    f.s.new_chat();
    send(&mut f, "hi");
    pump(&mut f.s, |s| s.active.is_none());
    assert_eq!(
        f.s.conversation().unwrap().messages[1].error.as_deref(),
        Some("no capabilities")
    );
    assert!(!f.s.pending_send);
    // A server that exits on its own once ready fails the engine and the turn in flight.
    f.s.pi.fetch_override = Some(Arc::new(|_, _| {
        Ok(json!({"bridge": {"backend": "mlx", "context_limit": 4096}, "api": {"images": false}}))
    }));
    std::fs::write(f.dir.join("engine-life"), "1").unwrap();
    send(&mut f, "silent");
    pump(&mut f.s, |s| s.pi.translator.is_some());
    pump(&mut f.s, |s| matches!(s.engine, EngineState::Failed(_)));
    assert_eq!(f.s.engine, EngineState::Failed("Server exited (9).".into()));
    assert!(f.s.pi.process.is_none());
    pump(&mut f.s, |s| s.active.is_none()); // final checkpoint is asynchronous
    assert!(f.s.active.is_none() && f.s.pi.process.is_none());
    assert_eq!(
        f.s.conversation()
            .unwrap()
            .messages
            .last()
            .unwrap()
            .error
            .as_deref(),
        Some("Server exited (9).")
    );
}

#[test]
fn dry_runs_and_other_modes_use_the_bridge_and_stop_pi() {
    let mut f = fixture();
    assert!(f.s.load_model());
    pump(&mut f.s, |s| matches!(s.engine, EngineState::Ready { .. }));
    assert!(f.s.pi_agent_active());
    // A dry run never serves pi; loading for the bridge stops the Agent model server.
    f.s.accel.dry_run = true;
    assert!(!f.s.uses_pi());
    f.s.load_model();
    assert!(!f.s.pi_agent_active());
    pump(&mut f.s, |s| s.pi_gone());
    f.s.eject();
}

#[test]
fn private_turns_fork_at_the_message_and_restore_one_file() {
    let mut f = fixture();
    f.s.new_chat();
    send(&mut f, "start");
    pump(&mut f.s, |s| s.active.is_none());
    let store = f.s.agent_store().unwrap();
    let file = store.workspace.join("notes.txt");
    std::fs::write(&file, "before").unwrap();
    send(&mut f, "silent");
    pump(&mut f.s, |s| s.pi.translator.is_some());
    std::fs::write(&file, "after").unwrap();
    f.s.stop();
    pump(&mut f.s, |s| s.active.is_none());
    let original = f.s.conversation().unwrap().clone();
    let user = &original.messages[2].id;
    let reply = &original.messages[3].id;
    let result = store.turn_result(user, reply).unwrap().unwrap();
    std::fs::write(&file, "later").unwrap();
    assert!(f.s.branch_at(reply, true), "{:?}", f.s.warning);
    let branch = f.s.task_workspace().unwrap();
    assert_ne!(branch, store.workspace);
    assert_eq!(std::fs::read(branch.join("notes.txt")).unwrap(), b"after");
    assert_eq!(std::fs::read(&file).unwrap(), b"later");
    f.s.select(original.id.clone());
    assert!(f.s.edit_message(user));
    assert_eq!(
        std::fs::read(f.s.task_workspace().unwrap().join("notes.txt")).unwrap(),
        b"before"
    );
    let other = store.workspace.join("other.txt");
    std::fs::write(&other, "keep").unwrap();
    store.restore_file(&result.before, "notes.txt").unwrap();
    assert_eq!(std::fs::read(&file).unwrap(), b"before");
    assert_eq!(std::fs::read(&other).unwrap(), b"keep");
    assert!(store.restore_file(&result.after, "../other.txt").is_err());
    std::fs::remove_file(&file).unwrap();
    std::os::unix::fs::symlink(&other, &file).unwrap();
    assert!(store.restore_file(&result.after, "notes.txt").is_err());
    assert_eq!(std::fs::read(&other).unwrap(), b"keep");
}

#[test]
fn prefill_eta_needs_two_samples_and_expires_at_the_first_token() {
    let mut t = Translator::new("request", 0.0, None);
    assert!(t.prefill_label(20, 100, 1.).is_none());
    t.translate(&json!({"type":"turn_start"}), 2.);
    assert!(
        t.prefill_label(60, 100, 5.)
            .unwrap()
            .ends_with("60 / 100 tokens")
    );
    assert!(t.prefill_label(80, 100, 10.).unwrap().ends_with("≈ 5 s"));
    t.translate(&json!({"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"Hi"}}),11.);
    assert!(t.prefill_label(95, 100, 12.).is_none());
}

#[test]
fn beta12_plan_is_one_tool_free_turn_then_normal_pi_returns() {
    for images in [false, true] {
        let mut f = fixture();
        f.s.pi.fetch_override = Some(Arc::new(move |_, _| {
            Ok(json!({"bridge": {"context_limit": 4096}, "api": {"images": images}}))
        }));
        f.s.new_chat();
        send(&mut f, "hello");
        pump(&mut f.s, |s| s.active.is_none());
        assert!(!read(&f, "pi-args").contains("--tools"));

        f.s.set_plan(true);
        send(&mut f, "inspect the project");
        pump(&mut f.s, |s| s.active.is_none());
        assert!(!f.s.plan_selected());
        let args = read(&f, "pi-args");
        for flag in [
            "--no-tools",
            "--no-extensions",
            "--no-skills",
            "--no-mcp",
            "--append-system-prompt",
        ] {
            assert!(args.contains(flag), "{args}");
        }
        assert!(!args.contains("--extension "));
        send(&mut f, "go");
        pump(&mut f.s, |s| s.active.is_none());
        let args = read(&f, "pi-args");
        assert!(
            args.contains("--no-approve --offline") && !args.contains("--no-tools"),
            "{args}"
        );
        assert!(
            args.contains("--tools +read,+bash,+edit,+write,+grep,+find,+ls"),
            "{args}"
        );
        assert_eq!(args.contains(",+screenshot"), images);
        assert!(args.contains("mlxl3-skills.js"));
        assert_eq!(args.contains("mlxl3-screenshot.js"), images);
    }
}

#[test]
fn buffered_tool_and_text_use_matching_engine_clocks_or_client_fallback() {
    let mut t = Translator::new("probe", 0., None);
    for (time, input, cached, output, kind) in [
        (0., 300, 0, 31, "toolcall_start"),
        (8., 20, 300, 11, "text_delta"),
    ] {
        t.translate(&json!({"type":"turn_start"}), time);
        t.translate(&update(kind, json!({"delta":"hi"})), time + 2.);
        t.translate(&end(input, cached, output, "stop"), time + 3.);
    }
    t.timings = vec![
        json!({"prompt":300,"cached":0,"output":31,"ttft":1.1,"prefill":1.,"decode":0.8}),
        json!({"prompt":320,"cached":300,"output":11,"ttft":0.7,"prefill":0.6,"decode":0.2}),
    ];
    let result = t.completion(12.);
    let s = &result["stats"];
    assert_eq!(s["agent_timing"], "engine");
    assert_eq!(s["ttft_seconds"], 1.1);
    assert_eq!(s["end_to_end_ttft_seconds"], 2.);
    assert_eq!(s["prompt_tokens"], 620);
    assert_eq!(s["context_used"], 331);
    assert_eq!(s["decode_tps"], 40.);
    assert_eq!(s["prefill_tps"], 200.);
    assert_eq!(s["first_prompt_tokens"], 300);
    t.timings.swap(0, 1);
    assert_eq!(t.completion(12.)["stats"]["agent_timing"], "client");
    t.timings.clear();
    assert_eq!(t.completion(12.)["stats"]["prefill_tps"], 80.);
    t.translate(&end(-10, 0, 1, "stop"), 13.);
    t.translate(&end(i64::MAX, 0, 1, "stop"), 13.);
    assert_eq!(t.completion(14.)["stats"]["context_used"], 331);
}
