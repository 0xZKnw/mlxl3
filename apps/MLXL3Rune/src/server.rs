//! `LocalServer` (`StudioModes.swift`): `mlxl3 serve` / `mlxl3 decide-serve` on a local port,
//! with a fresh API key on standard input, readiness from its `ready` line and its output kept
//! as a log. The Decision mode's Server tab and the Server mode (`ServerWorkspaceView`,
//! `StudioModel.startServer`) each have one.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::Value;

use rune::TextEdit;

use crate::engine::{Event, Inbox};
use crate::i18n::{l, ls};
use crate::{Page, State};

/// What the server process sends the window.
#[derive(Clone, Debug, PartialEq)]
pub enum Out {
    Data(Vec<u8>),
    Exited(i32),
}

/// Whose server a message is for: tickets count per server, so they alone cannot tell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Which {
    #[default]
    Decision,
    Chat,
    Pi,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub which: Which,
    pub ticket: u64,
    pub out: Out,
}

struct Process {
    pid: u32,
    exited: Arc<AtomicBool>,
}

const LOG_LIMIT: usize = 16_000;
const PENDING_LIMIT: usize = 65_536;

#[derive(Default)]
pub struct LocalServer {
    pub running: bool,
    pub busy: bool,
    pub port: Option<u16>,
    pub api_key: Option<String>,
    pub error: Option<String>,
    pub log: String,
    pub(crate) prefill: Option<(u32, u32)>,
    pub(crate) timings: Vec<Value>,
    process: Option<Process>,
    stopping: bool,
    ticket: u64,
    pending: Vec<u8>,
    /// When readiness gives up (`watchdog`), and the limit it reports.
    deadline: Option<(f64, u64)>,
    /// A demo scene's server: active, with no process behind it.
    scene: bool,
    pub which: Which,
}

/// `String.suffix(n)`: the last `n` Characters, extended grapheme clusters as Swift counts them
/// (a flag, a family emoji or "\r\n" is one).
fn suffix(s: &str, n: usize) -> String {
    use unicode_segmentation::UnicodeSegmentation;
    match s.grapheme_indices(true).rev().nth(n.saturating_sub(1)) {
        Some((start, _)) if n > 0 => s[start..].to_string(),
        _ if n == 0 => String::new(),
        _ => s.to_string(),
    }
}

impl LocalServer {
    /// `active`: a process runs or is being stopped.
    pub fn active(&self) -> bool {
        self.process.is_some() || self.scene
    }

    /// `start(model:port:context:host:)` for chat: `mlxl3 serve`, 180 s to become ready.
    pub fn start_chat(&mut self, launch: &Launch, exe: Option<PathBuf>, inbox: &Inbox, now: f64) {
        let Launch {
            ref model,
            port,
            context,
            host,
        } = *launch;
        let args = vec![
            "serve".into(),
            model.into(),
            "--host".into(),
            host.into(),
            "--port".into(),
            port.to_string(),
            "--api-key-stdin".into(),
            "--context-length".into(),
            context.to_string(),
        ];
        self.start(port, context, host, exe, args, inbox, now, 180)
    }

    /// `startDecision(modelPath:port:host:executable:)`.
    pub fn start_decision(
        &mut self,
        model: &str,
        port: i64,
        host: &str,
        exe: Option<PathBuf>,
        inbox: &Inbox,
        now: f64,
    ) {
        let args = vec![
            "decide-serve".into(),
            model.into(),
            "--host".into(),
            host.into(),
            "--port".into(),
            port.to_string(),
            "--api-key-stdin".into(),
        ];
        self.start(port, 0, host, exe, args, inbox, now, 180)
    }

    /// `start(...)` then `launch(...)`: `args` are the full command line after the engine.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        &mut self,
        port: i64,
        context: i64,
        host: &str,
        exe: Option<PathBuf>,
        args: Vec<String>,
        inbox: &Inbox,
        now: f64,
        readiness: u64,
    ) {
        if self.active() {
            return;
        }
        self.ticket += 1;
        self.stopping = false;
        self.busy = true;
        self.error = None;
        let valid = (1024..=65535).contains(&port)
            && (0..=i32::MAX as i64).contains(&context)
            && ["127.0.0.1", "0.0.0.0"].contains(&host);
        let (true, Some(exe)) = (valid, exe) else {
            self.busy = false;
            self.error = Some(
                l(
                    "Port invalide (1024–65535) ou moteur absent.",
                    "Invalid port (1024–65535) or missing engine.",
                )
                .into(),
            );
            return;
        };
        let key = crate::store::uuid();
        let spawned = (|| -> std::io::Result<_> {
            let (reader, writer) = std::io::pipe()?;
            let mut command = Command::new(&exe);
            command
                .args(&args)
                .current_dir(crate::engine::working_directory(&exe));
            // The Agent's server runs the app's engine as the bridge does (`QwenRuntimeProfile`).
            if self.which == Which::Pi {
                command.env("MLXL3_DESKTOP_PROGRESS", "1");
                crate::engine::with_qwen_profile(&mut command);
            }
            let mut child = command
                .stdin(Stdio::piped())
                .stdout(writer.try_clone()?)
                .stderr(writer)
                .spawn()?;
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(key.as_bytes());
            }
            Ok((child, reader))
        })();
        let (mut child, mut reader) = match spawned {
            Ok(v) => v,
            Err(e) => {
                self.busy = false;
                self.error = Some(e.to_string());
                return;
            }
        };
        let (which, ticket, exited) = (self.which, self.ticket, Arc::new(AtomicBool::new(false)));
        let (inbox, flag) = (inbox.clone(), exited.clone());
        let pid = child.id();
        std::thread::Builder::new()
            .name("mlxl3-serve".into())
            .spawn(move || {
                let mut buf = vec![0u8; 16 * 1024];
                while let Ok(n) = reader.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    inbox.push(Event::Server(Message {
                        which,
                        ticket,
                        out: Out::Data(buf[..n].to_vec()),
                    }));
                }
                let status = child
                    .wait()
                    .map(|s| {
                        use std::os::unix::process::ExitStatusExt;
                        s.code().or(s.signal()).unwrap_or(-1)
                    })
                    .unwrap_or(-1);
                flag.store(true, Ordering::SeqCst);
                inbox.push(Event::Server(Message {
                    which,
                    ticket,
                    out: Out::Exited(status),
                }));
            })
            .ok();
        self.process = Some(Process { pid, exited });
        self.busy = true;
        self.running = false;
        self.port = None;
        self.api_key = Some(key);
        self.error = None;
        self.log.clear();
        self.pending.clear();
        self.deadline = Some((now + readiness as f64, readiness));
    }

    /// Output or the end of the process.
    pub fn receive(&mut self, m: Message) {
        if m.ticket != self.ticket {
            return;
        }
        match m.out {
            Out::Data(d) => self.consume(&d),
            Out::Exited(status) => self.exited(status),
        }
    }

    /// `consume(_:ticket:)`: lines into the log; `ready` with its port makes it online.
    fn consume(&mut self, data: &[u8]) {
        self.pending.extend_from_slice(data);
        if self.pending.len() > PENDING_LIMIT {
            self.pending.clear();
            if !self.stopping {
                self.error =
                    Some(l("Réponse serveur trop longue.", "Server response too long.").into());
                self.stop();
            }
            return;
        }
        while let Some(end) = self.pending.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=end).take(end).collect();
            self.log = suffix(
                &format!("{}{}\n", self.log, String::from_utf8_lossy(&line)),
                LOG_LIMIT,
            );
            if self.stopping {
                continue;
            }
            // `JSONSerialization.jsonObject(with:) as? [String: Any]`, with its NSNumber bridging.
            let Ok(event) = crate::macos::json::parse(&line, false).map(|o| o.value()) else {
                continue;
            };
            if !event.is_object() {
                continue;
            }
            if self.which == Which::Pi
                && self.running
                && event["type"] == "desktop_prefill"
                && let (Some(done), Some(total)) =
                    (event["completed"].as_u64(), event["total"].as_u64())
                && let Some(counts) = crate::guidance::progress(done, total)
            {
                self.prefill = Some(counts);
            }
            if self.which == Which::Pi
                && self.running
                && event["type"] == "desktop_timing"
                && self.timings.len() < 512
            {
                self.timings.push(event);
                continue;
            }
            let port = event.get("port").and_then(crate::decision::int);
            if event.get("type").and_then(Value::as_str) == Some("ready")
                && let Some(port) = port.filter(|p| (1024..=65535).contains(p))
            {
                self.port = Some(port as u16);
                self.running = true;
                self.busy = false;
                self.deadline = None;
            }
        }
    }

    /// `exited(ticket:status:)`.
    fn exited(&mut self, status: i32) {
        self.deadline = None;
        if !self.pending.is_empty() {
            self.log = suffix(
                &format!("{}{}", self.log, String::from_utf8_lossy(&self.pending)),
                LOG_LIMIT,
            );
            self.pending.clear();
        }
        if !self.stopping && self.error.is_none() {
            let detail = self.log.trim();
            self.error = Some(if self.port.is_none() {
                if detail.is_empty() {
                    ls(
                        format!("Le serveur s’est arrêté avant d’être prêt ({status})."),
                        format!("Server exited before becoming ready ({status})."),
                    )
                } else {
                    suffix(detail, 2000)
                }
            } else {
                ls(
                    format!("Le serveur s’est arrêté ({status})."),
                    format!("Server exited ({status})."),
                )
            });
        }
        self.process = None;
        self.running = false;
        self.busy = false;
        self.port = None;
        self.api_key = None;
    }

    /// `stop()`: SIGTERM, SIGKILL after 3 s; `active` until the process has gone.
    pub fn stop(&mut self) {
        self.scene = false;
        self.stopping = true;
        if self.process.is_none() {
            self.ticket += 1
        }
        self.deadline = None;
        self.running = false;
        let Some(p) = &self.process else {
            self.busy = false;
            return;
        };
        self.busy = true;
        if p.exited.load(Ordering::SeqCst) {
            return;
        }
        let (pid, exited) = (p.pid, p.exited.clone());
        // SAFETY: a child not yet reaped (its reader thread waits for it).
        unsafe { libc::kill(pid as i32, libc::SIGTERM) };
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(3));
            if !exited.load(Ordering::SeqCst) {
                unsafe { libc::kill(pid as i32, libc::SIGKILL) };
            }
        });
    }

    /// The readiness limit (`watchdog`); the time left.
    pub fn tick(&mut self, now: f64) -> Option<f64> {
        let (deadline, seconds) = self.deadline?;
        if self.running {
            self.deadline = None;
            return None;
        }
        if now < deadline {
            return Some(deadline - now);
        }
        self.error = Some(ls(
            format!("Le serveur n’a pas répondu dans les {seconds} s."),
            format!("Server readiness timed out after {seconds} s."),
        ));
        self.stop();
        None
    }
}

impl LocalServer {
    /// A running server for the demo scenes (no process behind it).
    pub fn demo(port: u16, key: &str, log: &str) -> LocalServer {
        LocalServer {
            running: true,
            port: Some(port),
            api_key: Some(key.into()),
            log: log.into(),
            scene: true,
            ..LocalServer::default()
        }
    }
}

// MARK: The Server mode (`ServerWorkspaceView`, `StudioModel.startServer`)

pub mod key {
    pub const PORT: &str = "studio.server.port";
    pub const NETWORK: &str = "studio.server.network";
    pub const CONTEXT: &str = "studio.server.context";
}

/// What `startServer` launches once the chat engine has gone (`modeTransition`).
#[derive(Clone, Debug, PartialEq)]
pub struct Launch {
    pub model: String,
    pub port: i64,
    pub context: i64,
    pub host: &'static str,
}

/// The Server page and its server.
pub struct Mode {
    pub server: LocalServer,
    /// `@AppStorage("studio.server.port")`, `.network`, `.context`.
    pub port: TextEdit,
    pub network: bool,
    pub context: TextEdit,
    /// The engine; none: the app's (`CLIResolver.executable`). Tests give a fake.
    pub executable: Option<PathBuf>,
    pub show_log: bool,
    pub key_revealed: bool,
    /// Starting: waits for the chat engine to stop, then launches.
    pub starting: Option<Launch>,
    /// Leaving for Agent: the page stays until the server has stopped, then the model loads.
    pub leaving: bool,
}

impl Default for Mode {
    fn default() -> Self {
        Mode {
            server: LocalServer {
                which: Which::Chat,
                ..LocalServer::default()
            },
            port: TextEdit::new("8000"),
            network: false,
            context: TextEdit::new(""),
            executable: None,
            show_log: false,
            key_revealed: false,
            starting: None,
            leaving: false,
        }
    }
}

/// Swift's `Int(_:)`: ASCII digits after an optional sign, nothing else, within 64 bits.
pub fn int(text: &str) -> Option<i64> {
    text.parse::<i64>().ok()
}

impl Mode {
    /// `validPort`.
    pub fn valid_port(&self) -> Option<i64> {
        int(&self.port.text).filter(|p| (1024..=65535).contains(p))
    }

    /// `modeTransition != nil` for the server: starting or leaving.
    pub fn transition(&self) -> bool {
        self.starting.is_some() || self.leaving
    }

    /// `statusText`.
    pub fn status(&self) -> &'static str {
        if self.server.running {
            if self.network {
                l(
                    "En ligne sur le réseau local",
                    "Online on the local network",
                )
            } else {
                l("En ligne sur ce Mac", "Online on this Mac")
            }
        } else if self.server.busy {
            l("Chargement / arrêt…", "Loading / stopping…")
        } else {
            l("Arrêté", "Stopped")
        }
    }
}

impl State {
    /// The loaded model's own limit (`modelContextLimit`, cleared when it is ejected).
    pub fn model_context_limit(&self) -> Option<i64> {
        self.ready_info()
            .and_then(|i| i.model_context_limit)
            .map(|l| l.min(i64::MAX as u64) as i64)
    }

    /// `localServer.active || modeTransition != nil`: chat, model choice and loading wait.
    pub fn server_holds_model(&self) -> bool {
        self.serve.server.active() || self.serve.transition()
    }

    /// `validContext`: empty is the model's saved length, else 0 up to the model's limit.
    pub fn server_valid_context(&self) -> Option<i64> {
        let text = &self.serve.context.text;
        if text.is_empty() {
            return Some(self.saved_context_length());
        }
        let limit = self.model_context_limit().unwrap_or(i32::MAX as i64);
        int(text).filter(|c| (0..=limit).contains(c))
    }

    /// `canStart`.
    pub fn server_can_start(&self) -> bool {
        !(self.generating()
            || self.selected_model().is_none()
            || self.serve.valid_port().is_none()
            || self.server_valid_context().is_none())
    }

    /// The Start / Stop button.
    pub fn server_toggle(&mut self) {
        if self.serve.server.active() {
            self.serve.server.stop()
        } else {
            let host = if self.serve.network {
                "0.0.0.0"
            } else {
                "127.0.0.1"
            };
            self.server_start(
                self.serve.valid_port().unwrap_or(0),
                host,
                self.server_valid_context(),
            );
        }
    }

    /// `startServer(port:host:context:)`: the chat model leaves memory, then `serve` starts.
    pub fn server_start(&mut self, port: i64, host: &'static str, context: Option<i64>) {
        let limit = self.model_context_limit().unwrap_or(i32::MAX as i64);
        let context = context.unwrap_or_else(|| self.saved_context_length());
        let model = self.ws.model.clone();
        let (false, false, false, Some(model), true, true, true) = (
            self.generating(),
            self.serve.transition(),
            self.serve.server.active(),
            model,
            (1024..=65535).contains(&port),
            ["127.0.0.1", "0.0.0.0"].contains(&host),
            (0..=limit).contains(&context),
        ) else {
            self.warning = Some(
                l(
                    "Vérifiez le modèle et les réglages du serveur.",
                    "Check the model and server settings.",
                )
                .into(),
            );
            return;
        };
        self.page = Page::Server;
        self.mode = Page::Server;
        self.eject();
        self.serve.starting = Some(Launch {
            model,
            port,
            context,
            host,
        });
        self.server_launch_when_ready();
    }

    /// The launch once the stopped bridge has gone; true when it happened.
    fn server_launch_when_ready(&mut self) -> bool {
        if self.serve.starting.is_none() || !self.bridges_gone() {
            return false;
        }
        let Some(launch) = self.serve.starting.take() else {
            return false;
        };
        let exe = self
            .serve
            .executable
            .clone()
            .or_else(crate::engine::executable);
        let (inbox, now) = (self.inbox.clone(), self.clock);
        if let Some(inbox) = inbox {
            self.serve.server.start_chat(&launch, exe, &inbox, now)
        }
        true
    }

    /// `selectMode`: while a transition runs the page stays; Agent with a server running stops
    /// it first (the decision model leaves too), then loads the chat model.
    pub fn server_follow_page(&mut self) {
        let mode = crate::decision::is_mode(self.page);
        if self.serve.transition() && mode && self.page != self.mode {
            self.page = self.mode
        }
        if self.serve.leaving && !self.serve.server.active() {
            self.serve.leaving = false;
            self.page = Page::Agent;
            self.decision_follow_page();
            self.load_model();
            return;
        }
        if mode
            && self.page == Page::Agent
            && self.mode != Page::Agent
            && self.serve.server.active()
            && !self.serve.transition()
        {
            if self.mode == Page::Decision
                || self.decision.active()
                || self.decision.server.active()
            {
                self.decision_shutdown()
            }
            self.serve.server.stop();
            self.serve.leaving = true;
            self.page = self.mode;
        }
    }

    /// The readiness limit, the wait for the chat engine and for a stopping server; the time
    /// until the next check.
    pub fn server_tick(&mut self) -> Option<f64> {
        let mut left = self.serve.server.tick(self.clock);
        self.server_launch_when_ready();
        self.decision_after_release();
        if self.serve.starting.is_some() || self.serve.leaving || self.decision.deferred_waiting() {
            left = Some(left.map_or(0.05, |l: f64| l.min(0.05)))
        }
        left
    }

    pub fn server_set_network(&mut self, on: bool) {
        self.serve.network = on;
        if let Some(d) = &self.defaults {
            d.set_bool(key::NETWORK, on)
        }
    }

    /// The saved Server settings (`@AppStorage`).
    pub fn server_load_preferences(&mut self, d: &crate::defaults::Defaults) {
        self.serve.port = TextEdit::new(d.string(key::PORT).unwrap_or_else(|| "8000".into()));
        self.serve.context = TextEdit::new(d.string(key::CONTEXT).unwrap_or_default());
        self.serve.network = d.bool(key::NETWORK).unwrap_or(false);
    }

    /// Writes the port and context when they changed.
    pub fn server_sync_preferences(&mut self) {
        let Some(d) = &self.defaults else { return };
        for (k, value, default) in [
            (key::PORT, &self.serve.port.text, "8000"),
            (key::CONTEXT, &self.serve.context.text, ""),
        ] {
            if d.string(k).as_deref() != Some(value.as_str()) && !(value == default && !d.has(k)) {
                d.set_string(k, value)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::engine::{Bridge, LocalModel, ReadyInfo};
    use crate::{EngineState, Page, State};

    fn fake() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fake-mode-engine.py")
            .canonicalize()
            .unwrap()
    }
    /// A port nothing listens on now.
    fn free_port() -> i64 {
        std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port() as i64
    }
    /// A bridge that ignores SIGTERM: it goes only with the SIGKILL 2 s later.
    fn stubborn(inbox: &Inbox) -> Bridge {
        let mark =
            std::env::temp_dir().join(format!("mlxl3-rune-stubborn-{}", crate::store::uuid()));
        let b = Bridge::launch(
            Path::new("/bin/sh"),
            &[
                "-c".into(),
                "trap '' TERM; : > \"$0\"; exec /bin/sleep 30".into(),
                mark.display().to_string(),
            ],
            inbox,
        )
        .unwrap();
        // The trap is set once the mark exists.
        let t = Instant::now();
        while !mark.exists() && t.elapsed() < Duration::from_secs(3) {
            std::thread::sleep(Duration::from_millis(2))
        }
        assert!(mark.exists(), "the stand-in did not start");
        let _ = std::fs::remove_file(mark);
        b
    }
    fn model(name: &str) -> LocalModel {
        serde_json::from_value(serde_json::json!({"name": name, "path": format!("/fake/{name}")}))
            .unwrap()
    }
    /// The Server page with `name` loaded (a stand-in bridge), limit 32 768 tokens.
    fn state(name: &str) -> State {
        let mut s = State::default();
        s.accel.dry_run = true;
        let inbox = Inbox::new(Arc::new(|| {}));
        s.inbox = Some(inbox.clone());
        s.page = Page::Server;
        s.mode = Page::Server;
        s.models = vec![model(name)];
        s.ws.model = Some(name.into());
        s.serve.executable = Some(fake());
        s.serve.port = TextEdit::new(free_port().to_string());
        s.bridge = Some(Bridge::launch(Path::new("/bin/sleep"), &["30".into()], &inbox).unwrap());
        s.engine = EngineState::Ready {
            model: name.into(),
            context_limit: Some(8192),
            info: Box::new(ReadyInfo {
                model_context_limit: Some(32_768),
                ..ReadyInfo::default()
            }),
        };
        s
    }
    /// What the window does each frame, until `done` holds; fails after 10 s.
    fn pump(s: &mut State, done: impl Fn(&State) -> bool) {
        let start = Instant::now();
        while !done(s) {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "timed out: server {:?} {:?}, page {:?}",
                s.serve.server.error,
                s.serve.server.log,
                s.page
            );
            for e in s.inbox.as_ref().unwrap().drain() {
                s.apply(e)
            }
            s.server_follow_page();
            s.decision_follow_page();
            s.decision_tick();
            s.server_tick();
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    fn get(port: u16, key: Option<&str>) -> String {
        let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        let auth = key
            .map(|k| format!("Authorization: Bearer {k}\r\n"))
            .unwrap_or_default();
        write!(c, "GET /v1/models HTTP/1.0\r\nHost: x\r\n{auth}\r\n").unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        out
    }

    fn unbase64(text: &str) -> Vec<u8> {
        let value = |c: u8| match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            _ => 63,
        };
        let mut out = Vec::new();
        for q in text.as_bytes().chunks(4) {
            let n = q
                .iter()
                .take_while(|&&c| c != b'=')
                .fold((0u32, 0usize), |(a, k), &c| {
                    (a | (value(c) as u32) << (18 - 6 * k), k + 1)
                });
            let bytes = [(n.0 >> 16) as u8, (n.0 >> 8) as u8, n.0 as u8];
            out.extend_from_slice(&bytes[..n.1.saturating_sub(1)]);
        }
        out
    }

    /// `consume` and `exited` against the app's own, compiled with a stand-in process:
    /// `MLXL3_SERVER_STREAM=<cases.jsonl>` (chunks, when Stop is pressed, the exit status, and
    /// the Swift state after each step).
    #[test]
    #[ignore = "needs the Swift stream oracle's output"]
    fn stream_oracle() {
        let path = std::env::var("MLXL3_SERVER_STREAM").expect("set MLXL3_SERVER_STREAM");
        let (mut steps, mut failures) = (0, Vec::new());
        for line in std::fs::read_to_string(path).unwrap().lines() {
            let case: Value = serde_json::from_str(line).unwrap();
            // A process that already exited: `stop()` flags and never signals.
            let mut h = LocalServer {
                busy: true,
                api_key: Some("K".into()),
                ticket: 1,
                which: Which::Chat,
                process: Some(Process {
                    pid: 0,
                    exited: Arc::new(AtomicBool::new(true)),
                }),
                ..LocalServer::default()
            };
            let chunks: Vec<Vec<u8>> = case["chunks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| unbase64(c.as_str().unwrap()))
                .collect();
            let stop = case["stop"].as_i64().unwrap();
            let states = case["states"].as_array().unwrap();
            let check = |h: &LocalServer, want: &Value, at: usize, failures: &mut Vec<String>| {
                let got = serde_json::json!({"running": h.running, "busy": h.busy, "port": h.port, "error": h.error, "log": h.log, "key": h.api_key});
                for k in ["running", "busy", "port", "error", "log", "key"] {
                    if got[k] != want[k] {
                        let short = |v: &Value| {
                            let t = v.to_string();
                            if t.chars().count() > 160 {
                                format!(
                                    "…{}",
                                    t.chars().skip(t.chars().count() - 160).collect::<String>()
                                )
                            } else {
                                t
                            }
                        };
                        failures.push(format!(
                            "case {} step {at} {k}: rust {} swift {}",
                            case["i"],
                            short(&got[k]),
                            short(&want[k])
                        ));
                    }
                }
            };
            for (j, c) in chunks.iter().enumerate() {
                if j as i64 == stop {
                    h.stop()
                }
                h.receive(Message {
                    which: Which::Chat,
                    ticket: 1,
                    out: Out::Data(c.clone()),
                });
                check(&h, &states[j], j, &mut failures);
                steps += 1;
            }
            if stop == chunks.len() as i64 {
                h.stop()
            }
            h.receive(Message {
                which: Which::Chat,
                ticket: 1,
                out: Out::Exited(case["status"].as_i64().unwrap() as i32),
            });
            check(&h, states.last().unwrap(), chunks.len(), &mut failures);
            steps += 1;
        }
        eprintln!(
            "stream oracle: {steps} steps, {} differences",
            failures.len()
        );
        for f in failures.iter().take(12) {
            eprintln!("{f}")
        }
        assert!(failures.is_empty());
    }

    /// `int` against Swift's `Int(_:)`: `MLXL3_SERVER_INTS=<text TAB value-or-nil per line>`.
    #[test]
    #[ignore = "needs the Swift integer oracle's output"]
    fn int_oracle() {
        let path = std::env::var("MLXL3_SERVER_INTS").expect("set MLXL3_SERVER_INTS");
        let (mut n, mut parsed) = (0, 0);
        for line in std::fs::read_to_string(path).unwrap().split('\n') {
            let (text, want) = line.rsplit_once('\t').unwrap();
            let want = if want == "nil" {
                None
            } else {
                Some(want.parse::<i64>().unwrap())
            };
            assert_eq!(int(text), want, "{text:?}");
            n += 1;
            parsed += usize::from(want.is_some());
        }
        eprintln!("int oracle: {n} strings, {parsed} numbers, identical");
    }

    #[test]
    fn ports_and_contexts_read_as_swift_int() {
        for (text, want) in [
            ("8000", Some(8000)),
            ("+8000", Some(8000)),
            ("-0", Some(0)),
            ("08000", Some(8000)),
            (" 8000", None),
            ("8000 ", None),
            ("", None),
            ("+", None),
            ("-", None),
            ("8 000", None),
            ("٨٠٠٠", None),
            ("9223372036854775807", Some(i64::MAX)),
            ("9223372036854775808", None),
            ("0x10", None),
        ] {
            assert_eq!(int(text), want, "{text:?}");
        }
        let mut s = state("Qwen-test");
        for (port, ok) in [
            ("1023", false),
            ("1024", true),
            ("65535", true),
            ("65536", false),
            ("-8000", false),
        ] {
            s.serve.port = TextEdit::new(port);
            assert_eq!(s.serve.valid_port().is_some(), ok, "{port}");
        }
        // Empty: the model's saved length, as is (`validContext` does not check it).
        s.context_lengths.insert("Qwen-test".into(), 40_000);
        assert_eq!(s.server_valid_context(), Some(40_000));
        for (context, want) in [
            ("0", Some(0)),
            ("32768", Some(32_768)),
            ("32769", None),
            ("-1", None),
        ] {
            s.serve.context = TextEdit::new(context);
            assert_eq!(s.server_valid_context(), want, "{context}");
        }
        // No model loaded: up to Int32.max.
        s.engine = EngineState::Idle;
        s.serve.context = TextEdit::new("2147483647");
        assert_eq!(s.server_valid_context(), Some(i32::MAX as i64));
        s.serve.context = TextEdit::new("2147483648");
        assert_eq!(s.server_valid_context(), None);
        if let Some(b) = s.bridge.take() {
            b.stop();
        }
    }

    #[test]
    fn start_needs_a_model_a_port_a_context_and_no_reply() {
        let mut s = state("Qwen-test");
        assert!(s.server_can_start());
        s.serve.port = TextEdit::new("80");
        assert!(!s.server_can_start());
        s.server_toggle();
        assert_eq!(
            s.warning.as_deref(),
            Some(l(
                "Vérifiez le modèle et les réglages du serveur.",
                "Check the model and server settings."
            ))
        );
        assert!(
            s.bridge.is_some() && s.serve.starting.is_none(),
            "nothing stopped, nothing started"
        );
        s.serve.port = TextEdit::new("8000");
        s.serve.context = TextEdit::new("40000");
        assert!(!s.server_can_start(), "past the model's limit");
        s.serve.context = TextEdit::new("");
        s.ws.model = Some("gone".into());
        assert!(!s.server_can_start(), "a model the library no longer lists");
        s.ws.model = Some("Qwen-test".into());
        s.active = Some(crate::Active {
            request_id: "r".into(),
            conversation: "c".into(),
            message: "m".into(),
            started: 0.0,
        });
        assert!(!s.server_can_start(), "during a reply");
        s.active = None;
        assert!(s.server_can_start());
        if let Some(b) = s.bridge.take() {
            b.stop();
        }
    }

    #[test]
    fn start_waits_for_the_chat_engine_then_serves_with_a_fresh_key() {
        let mut s = state("Qwen-test");
        let inbox = s.inbox.clone().unwrap();
        s.bridge = Some(stubborn(&inbox));
        s.serve.context = TextEdit::new("4096");
        s.serve.network = false;
        s.page = Page::Server;
        s.server_toggle();
        assert!(
            s.bridge.is_none() && matches!(s.engine, EngineState::Idle),
            "the chat model is ejected"
        );
        assert!(
            s.serve.starting.is_some() && !s.serve.server.active(),
            "serve waits for the bridge to go"
        );
        // Meanwhile the chat side is held, and the page stays (`modeTransition`).
        assert!(s.server_holds_model() && !s.load_model());
        s.page = Page::Agent;
        s.server_follow_page();
        assert_eq!(s.page, Page::Server);
        let asked = Instant::now();
        pump(&mut s, |s| s.serve.server.active());
        assert!(
            asked.elapsed() > Duration::from_millis(1500),
            "launched only once the bridge was killed: {:?}",
            asked.elapsed()
        );
        pump(&mut s, |s| s.serve.server.running);
        let (port, key) = (
            s.serve.server.port.unwrap(),
            s.serve.server.api_key.clone().unwrap(),
        );
        assert_eq!(key.len(), 36, "a UUID, given on standard input only");
        let ready: Value =
            serde_json::from_str(s.serve.server.log.lines().next().unwrap()).unwrap();
        assert_eq!(
            (
                ready["model"].as_str(),
                ready["host"].as_str(),
                ready["context"].as_i64()
            ),
            (Some("Qwen-test"), Some("127.0.0.1"), Some(4096))
        );
        assert_eq!(
            s.serve.status(),
            l("En ligne sur ce Mac", "Online on this Mac")
        );
        assert!(
            get(port, Some(&key)).starts_with("HTTP/1.0 200"),
            "the key opens the API"
        );
        assert!(
            get(port, Some("nope")).contains(" 401 "),
            "another key does not"
        );
        assert!(
            s.storage_has_active_work() && s.removal_blocked(),
            "no removal while it serves"
        );
        // While it serves: no reply, no model change, no load, no task change.
        s.draft = TextEdit::new("hello");
        let before = s.ws.conversations.len();
        s.choose_model("Qwen-test");
        assert!(matches!(s.engine, EngineState::Idle) && s.bridge.is_none());
        s.new_chat();
        assert_eq!(
            (s.page, s.ws.conversations.len()),
            (Page::Server, before),
            "a new task keeps the Server mode"
        );
        s.serve.server.stop();
        pump(&mut s, |s| !s.serve.server.active());
        assert_eq!(
            (
                s.serve.server.error.as_deref(),
                s.serve.server.port,
                s.serve.server.api_key.as_deref()
            ),
            (None, None, None),
            "a stop asked for is no error"
        );
    }

    #[test]
    fn leaving_for_agent_stops_the_server_then_loads_the_chat_model() {
        let mut s = state("Qwen-test");
        let log =
            std::env::temp_dir().join(format!("mlxl3-rune-bridge-{}.log", crate::store::uuid()));
        let script =
            std::env::temp_dir().join(format!("mlxl3-rune-bridge-{}.sh", crate::store::uuid()));
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\necho \"$@\" >> '{}'\nexec /bin/sleep 30\n",
                log.display()
            ),
        )
        .unwrap();
        std::os::unix::fs::PermissionsExt::set_mode(
            &mut std::fs::metadata(&script).unwrap().permissions(),
            0o755,
        );
        std::fs::set_permissions(&script, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .unwrap();
        s.bridge_executable = Some(script.clone());
        s.context_lengths.insert("Qwen-test".into(), 8192);
        s.server_toggle();
        pump(&mut s, |s| s.serve.server.running);
        // Decision keeps it running.
        s.page = Page::Decision;
        pump(&mut s, |s| s.mode == Page::Decision);
        assert!(s.serve.server.running);
        // Agent stops it first; the page waits, then the chat model loads.
        s.page = Page::Agent;
        s.server_follow_page();
        assert!(s.serve.leaving && s.page == Page::Decision);
        pump(&mut s, |s| s.page == Page::Agent);
        assert_eq!(s.mode, Page::Agent);
        assert!(!s.serve.server.active() && s.serve.server.error.is_none());
        assert!(
            matches!(s.engine, EngineState::Loading(ref m) if m == "Qwen-test"),
            "{:?}",
            s.engine
        );
        let t = Instant::now();
        while !log.exists() && t.elapsed() < Duration::from_secs(3) {
            std::thread::sleep(Duration::from_millis(5))
        }
        assert_eq!(
            std::fs::read_to_string(&log).unwrap().trim(),
            "bridge Qwen-test --context-length 8192"
        );
        if let Some(b) = s.bridge.take() {
            b.stop();
        }
        let _ = std::fs::remove_file(log);
        let _ = std::fs::remove_file(script);
    }

    #[test]
    fn a_server_that_fails_reports_its_output_and_a_silent_one_times_out() {
        let mut s = state("serve-fail");
        s.server_toggle();
        pump(&mut s, |s| {
            s.serve.starting.is_none() && !s.serve.server.active()
        });
        assert_eq!(
            s.serve.server.error.as_deref(),
            Some("fixture bind failure"),
            "the output before readiness"
        );
        let mut s = state("serve-silent");
        s.server_toggle();
        pump(&mut s, |s| s.serve.server.active());
        assert_eq!(
            s.serve.status(),
            l("Chargement / arrêt…", "Loading / stopping…")
        );
        s.clock += 179.0;
        assert!(s.server_tick().is_some() && s.serve.server.error.is_none());
        s.clock += 1.0;
        s.server_tick();
        assert_eq!(
            s.serve.server.error.as_deref(),
            Some(l(
                "Le serveur n’a pas répondu dans les 180 s.",
                "Server readiness timed out after 180 s."
            ))
        );
        pump(&mut s, |s| !s.serve.server.active());
        assert_eq!(
            s.serve.server.error.as_deref(),
            Some(l(
                "Le serveur n’a pas répondu dans les 180 s.",
                "Server readiness timed out after 180 s."
            )),
            "the stop keeps the reason"
        );
    }

    #[test]
    fn decision_stops_the_chat_server_before_its_model_loads() {
        let mut s = state("Qwen-test");
        s.server_toggle();
        pump(&mut s, |s| s.serve.server.running);
        let decision = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fake-decision-engine.py")
            .canonicalize()
            .unwrap();
        s.decision.executable = Some(decision);
        s.decision.media_dir =
            std::env::temp_dir().join(format!("mlxl3-rune-server-decision-{}", std::process::id()));
        s.page = Page::Decision;
        pump(&mut s, |s| s.mode == Page::Decision);
        // Entering the mode lists the library's decision models; this one is the test's.
        s.decision.models = vec![crate::decision::Entry {
            name: "d1-test".into(),
            path: "/fake/d1-test".into(),
            audio: false,
            custom: false,
        }];
        s.decision.selected = Some("/fake/d1-test".into());
        s.decision_run();
        assert!(
            s.decision.deferred_waiting() && !s.decision.active(),
            "the decision model waits: {:?} {:?} {}",
            s.decision.error,
            s.decision.engine,
            s.serve.server.active()
        );
        pump(&mut s, |s| s.decision.active());
        assert!(!s.serve.server.active(), "the chat server had gone first");
        pump(&mut s, |s| !s.decision.running);
        assert_eq!(s.decision.error, None);
        assert!(s.decision.outcome.is_some());
        s.decision_shutdown();
        let _ = std::fs::remove_dir_all(&s.decision.media_dir);
    }

    #[test]
    fn the_settings_are_saved_in_the_apps_keys() {
        let domain = format!("io.mlxl3.rune.test.{}.server", std::process::id());
        let d = crate::defaults::Defaults::open(&domain).unwrap();
        let mut s = state("Qwen-test");
        s.server_load_preferences(&d);
        assert_eq!(
            (
                s.serve.port.text.as_str(),
                s.serve.context.text.as_str(),
                s.serve.network
            ),
            ("8000", "", false)
        );
        s.defaults = Some(d);
        s.server_sync_preferences();
        let d = s.defaults.as_ref().unwrap();
        assert!(
            !d.has(key::PORT) && !d.has(key::CONTEXT) && !d.has(key::NETWORK),
            "nothing changed, nothing written"
        );
        s.serve.port = TextEdit::new("8123");
        s.serve.context = TextEdit::new("16384");
        s.server_sync_preferences();
        s.server_set_network(true);
        let d = s.defaults.take().unwrap();
        let mut again = State::default();
        again.server_load_preferences(&d);
        assert_eq!(
            (
                again.serve.port.text.as_str(),
                again.serve.context.text.as_str(),
                again.serve.network
            ),
            ("8123", "16384", true)
        );
        d.remove_domain();
        if let Some(b) = s.bridge.take() {
            b.stop();
        }
    }
}

#[test]
fn desktop_counts_require_a_live_server_and_a_complete_line() {
    let mut s = LocalServer {
        which: Which::Pi,
        running: true,
        ..Default::default()
    };
    s.consume(b"{\"type\":\"desktop_prefill\",\"completed\":32,");
    assert_eq!(s.prefill, None);
    s.consume(b"\"total\":128}\n");
    assert_eq!(s.prefill.take(), Some((32, 128)));
    s.consume(b"{\"type\":\"desktop_timing\",\"prompt\":123,\"ttft\":0.2}\n");
    assert_eq!(s.timings[0]["prompt"].as_i64(), Some(123));
    s.consume(b"{\"type\":\"desktop_prefill\",\"completed\":99,\"total\":1}\n");
    assert_eq!(s.prefill, None);
}
