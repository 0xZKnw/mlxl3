//! Supervisor ↔ real Python worker (fake backend) through the production entry point.
//! Set MLXL3_TEST_PYTHON to choose the interpreter (default: python3, or python on Windows).

use mlxl3_windows_core::protocol::{self, Message, Sampling};
use mlxl3_windows_core::runtime::Command;
use mlxl3_windows_core::supervisor::{self, Engine, EngineMessage};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(20);

fn python() -> String {
    std::env::var("MLXL3_TEST_PYTHON").unwrap_or_else(|_| {
        if cfg!(windows) {
            "python".into()
        } else {
            "python3".into()
        }
    })
}

fn engine_dir() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../engines/exl3")
        .canonicalize()
        .unwrap()
        .display()
        .to_string()
}

fn bridge(extra_env: &[(&str, &str)]) -> Command {
    let mut env = vec![
        ("PYTHONPATH".to_owned(), engine_dir()),
        ("PYTHONUNBUFFERED".to_owned(), "1".to_owned()),
    ];
    env.extend(
        extra_env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned())),
    );
    Command {
        label: "engine".into(),
        program: python(),
        args: [
            "-s",
            "-X",
            "utf8",
            "-m",
            "mlxl3_exl3",
            "bridge",
            "unused",
            "--backend",
            "fake",
        ]
        .map(String::from)
        .to_vec(),
        env,
    }
}

fn start(extra_env: &[(&str, &str)]) -> (Engine, Receiver<EngineMessage>) {
    let (tx, rx) = channel();
    let engine = Engine::spawn(&bridge(extra_env), move |m| {
        let _ = tx.send(m);
    })
    .unwrap();
    (engine, rx)
}

fn until(rx: &Receiver<EngineMessage>, kind: &str) -> Vec<protocol::Event> {
    let mut seen = Vec::new();
    loop {
        match rx.recv_timeout(WAIT).expect("engine went silent") {
            EngineMessage::Event(event) => {
                let done = event.kind == kind;
                seen.push(event);
                if done {
                    return seen;
                }
            }
            EngineMessage::Malformed(line) => panic!("malformed protocol line: {line}"),
            EngineMessage::Incompatible(line) => panic!("incompatible engine: {line}"),
            EngineMessage::Exited { code, stderr_tail } => {
                panic!("engine exited early ({code:?}): {stderr_tail}")
            }
        }
    }
}

fn generate(id: &str, text: &str) -> Vec<u8> {
    let messages = [Message::text("user", text)];
    protocol::generate_request(id, &messages, &Sampling::default()).unwrap()
}

#[test]
fn generate_stream_and_clean_shutdown() {
    let (engine, rx) = start(&[]);
    let ready = until(&rx, "ready").pop().unwrap();
    assert_eq!(ready.payload["backend"], "fake");
    // Requested 0 (automatic): the worker resolves it to min(model limit 4096, 16384) and the
    // app must budget tool results with that, not with 0 (`turn::tool_budget_bytes`).
    assert_eq!(ready.ready_context_limit(), Some(4096));
    assert_eq!(
        mlxl3_windows_core::turn::tool_budget_bytes(4096),
        512 * 4,
        "a 4096-token context keeps 512-token tool results"
    );
    engine.send(&generate("r1", "Bonjour à tous ✓")).unwrap();
    let events = until(&rx, "done");
    let text: String = events
        .iter()
        .filter(|e| e.kind == "delta")
        .map(|e| e.payload["text"].as_str().unwrap())
        .collect();
    assert_eq!(text, "Bonjour à tous ✓");
    assert!(events.last().unwrap().is_terminal_for_request());
    assert_eq!(engine.shutdown(WAIT), Some(0));
    assert!(matches!(
        rx.recv_timeout(WAIT).unwrap(),
        EngineMessage::Exited { code: Some(0), .. }
    ));
}

#[test]
fn cancel_through_stdin() {
    let (engine, rx) = start(&[("MLXL3_FAKE_DELAY", "0.05")]);
    until(&rx, "ready");
    engine.send(&generate("long", &"mot ".repeat(400))).unwrap();
    until(&rx, "delta");
    engine
        .send(&protocol::control_request("cancel", "long").unwrap())
        .unwrap();
    let events = until(&rx, "cancelled");
    assert!(events.iter().filter(|e| e.kind == "delta").count() < 400);
    engine.send(&generate("after", "ok")).unwrap();
    assert_eq!(
        until(&rx, "done").last().unwrap().request_id.as_deref(),
        Some("after")
    );
}

#[test]
fn fatal_load_error_then_exit_with_stderr() {
    let (engine, rx) = start(&[("MLXL3_FAKE_LOAD_ERROR", "torch sees no GPU")]);
    let error = until(&rx, "error").pop().unwrap();
    assert!(error.is_fatal());
    match rx.recv_timeout(WAIT).unwrap() {
        EngineMessage::Exited { code, .. } => assert_eq!(code, Some(1)),
        other => panic!("expected exit, got {other:?}"),
    }
    assert!(engine.send(&generate("x", "y")).is_err());
}

#[test]
fn drop_kills_a_busy_engine() {
    let (engine, rx) = start(&[("MLXL3_FAKE_DELAY", "0.2")]);
    until(&rx, "ready");
    engine.send(&generate("long", &"x ".repeat(1000))).unwrap();
    until(&rx, "delta");
    drop(engine);
    loop {
        if let EngineMessage::Exited { .. } = rx.recv_timeout(WAIT).expect("no exit after drop") {
            break;
        }
    }
}

#[test]
fn missing_program_is_an_error() {
    let mut command = bridge(&[]);
    command.program = "mlxl3-definitely-missing-binary".into();
    assert!(Engine::spawn(&command, |_| {}).is_err());
    assert!(supervisor::run(&command, None, |_| {}).is_err());
}

#[test]
fn run_streams_lines_and_enforces_timeout() {
    use std::sync::{Arc, Mutex};
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let command = Command {
        label: "probe".into(),
        program: python(),
        args: vec![
            "-c".into(),
            "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)".into(),
        ],
        env: vec![],
    };
    let finished = supervisor::run(&command, Some(WAIT), move |l| {
        sink.lock().unwrap().push(l.to_owned())
    })
    .unwrap();
    assert_eq!(finished.code, Some(3));
    assert_eq!(finished.stdout.trim(), "out");
    assert!(finished.stderr_tail.contains("err"));
    let mut seen = lines.lock().unwrap().clone();
    seen.sort();
    assert_eq!(seen, ["err", "out"]);

    let slow = Command {
        args: vec!["-c".into(), "import time; time.sleep(60)".into()],
        ..command
    };
    let started = std::time::Instant::now();
    assert!(supervisor::run(&slow, Some(Duration::from_millis(500)), |_| {}).is_err());
    assert!(started.elapsed() < Duration::from_secs(15));
}

/// A worker announcing another protocol, then idling with its model loaded: the supervisor
/// reports it as incompatible and kills it instead of leaving the app waiting.
#[test]
fn incompatible_ready_is_reported_and_the_worker_killed() {
    for ready in [
        r#"{"type":"ready","bridge_protocol":2}"#,
        r#"{"type":"ready"}"#,
        r#"{"type":"ready","bridge_protocol":"1"}"#,
    ] {
        let script = format!(
            "import sys, time\nsys.stdout.write('{{\"type\":\"loading\"}}\\n'); sys.stdout.write({ready:?} + '\\n'); sys.stdout.flush(); time.sleep(60)"
        );
        let command = Command {
            label: "engine".into(),
            program: python(),
            args: vec!["-c".into(), script],
            env: vec![],
        };
        let (tx, rx) = channel();
        let started = std::time::Instant::now();
        let _engine = Engine::spawn(&command, move |m| {
            let _ = tx.send(m);
        })
        .unwrap();
        let mut incompatible = None;
        loop {
            match rx
                .recv_timeout(WAIT)
                .expect("no exit after an incompatible ready")
            {
                EngineMessage::Event(event) => assert_eq!(event.kind, "loading", "{ready}"),
                EngineMessage::Malformed(line) => panic!("reported as a mere log line: {line}"),
                EngineMessage::Incompatible(message) => incompatible = Some(message),
                EngineMessage::Exited { .. } => break,
            }
        }
        let message = incompatible.expect("no Incompatible before Exited");
        assert!(
            message.contains("bridge protocol") && message.contains("expects 1"),
            "{message}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the worker was not killed"
        );
    }
}

/// The app's request limit is the worker's: a line of exactly `MAX_REQUEST_BYTES` is served,
/// and one byte more, which the app now refuses, would come back with an empty request id.
#[test]
fn request_size_limit_matches_the_worker() {
    let (engine, rx) = start(&[]);
    until(&rx, "ready");
    let messages = |padding: usize| {
        vec![
            Message::text("user", "a".repeat(padding)),
            Message::text("assistant", "x"),
            Message::text("user", "ok"),
        ]
    };
    let sampling = Sampling::default();
    let overhead = protocol::generate_request("big", &messages(0), &sampling)
        .unwrap()
        .len()
        - 1;
    let padding = protocol::MAX_REQUEST_BYTES - overhead;
    let at_limit = protocol::generate_request("big", &messages(padding), &sampling).unwrap();
    engine.send(&at_limit).unwrap();
    let done = until(&rx, "done").pop().unwrap();
    assert_eq!(done.request_id.as_deref(), Some("big"));
    assert!(protocol::generate_request("big", &messages(padding + 1), &sampling).is_err());
    // What the worker does with that longer line if it were sent anyway.
    let mut over = at_limit.clone();
    over.insert(over.windows(4).position(|w| w == b"aaaa").unwrap(), b'a');
    engine.send(&over).unwrap();
    let error = until(&rx, "error").pop().unwrap();
    assert_eq!(
        error.request_id.as_deref(),
        Some(""),
        "uncorrelated: the turn would hang"
    );
    assert!(
        error.payload["message"]
            .as_str()
            .unwrap()
            .contains("16 MiB")
    );
}

/// A worker still loading reads nothing: a request over the pipe buffer must be refused at
/// once instead of blocking the caller (and the app's engine lock) for the whole load.
#[test]
fn requests_before_ready_are_refused_without_blocking() {
    let script = "import sys, time\nsys.stdout.write('{\"type\":\"loading\"}\\n'); sys.stdout.flush(); time.sleep(3)\nsys.stdout.write('{\"type\":\"ready\",\"bridge_protocol\":1}\\n'); sys.stdout.flush()\nfor line in sys.stdin:\n    pass\n";
    let command = Command {
        label: "engine".into(),
        program: python(),
        args: vec!["-c".into(), script.into()],
        env: vec![],
    };
    let (tx, rx) = channel();
    let engine = Engine::spawn(&command, move |m| {
        let _ = tx.send(m);
    })
    .unwrap();
    until(&rx, "loading");
    let large = vec![b'x'; 4 << 20];
    let started = std::time::Instant::now();
    let error = engine.send(&large).unwrap_err().to_string();
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "send blocked"
    );
    assert!(error.contains("still loading"), "{error}");
    until(&rx, "ready");
    engine.send(b"{}\n").unwrap();
    assert!(engine.shutdown(WAIT).is_some());
}
