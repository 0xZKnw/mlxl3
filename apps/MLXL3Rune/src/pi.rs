//! The Agent runtime (`PiAgent.swift`, AGENT-2026-12-05-PI-HARNESS): Agent tasks run the pi
//! coding agent (https://github.com/earendil-works/pi, MIT) over its RPC protocol. The model is
//! the app's own engine served by `mlxl3 serve` on 127.0.0.1 with a private key; pi owns the agent
//! loop, its tools, compaction and sessions, and its events become the bridge events the chat
//! already shows.

type FetchCapabilities = Arc<dyn Fn(u16, &str) -> Result<Value, String> + Send + Sync>;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};

use serde_json::{Map, Value, json};

use crate::engine::{Event, Inbox};
use crate::i18n::{l, ls};
use crate::{EngineState, Page, State};

/// The pi release `scripts/fetch-pi.sh` puts in the app.
pub const BUNDLED_VERSION: &str = "1.8.0";
pub const PROVIDER: &str = "mlxl3";
pub const MODEL_ID: &str = "local";
/// The app's reasoning levels and pi's thinking levels.
pub const LEVELS: [(&str, &str); 7] = [
    ("none", "off"),
    ("minimal", "minimal"),
    ("low", "low"),
    ("medium", "medium"),
    ("high", "high"),
    ("xhigh", "xhigh"),
    ("max", "max"),
];

pub fn pi_level(app: &str) -> Option<&'static str> {
    LEVELS.iter().find(|(a, _)| *a == app).map(|(_, p)| *p)
}

/// `PiRuntime.root`: the app's own pi folder, never the user's `~/.pi`.
pub fn root() -> PathBuf {
    crate::image_store::app_support("pi")
}
pub fn agent_directory() -> PathBuf {
    root().join("agent")
}

/// `PiRuntime.executable()`: the pi the app bundles (`Resources/pi/pi`).
pub fn executable() -> Option<(PathBuf, &'static str)> {
    if let Some(p) = std::env::var_os("MLXL3_PI_EXECUTABLE").map(PathBuf::from) {
        return is_executable(&p).then_some((p, BUNDLED_VERSION));
    }
    let resources = crate::macos::bundle_path()?.join("Contents/Resources");
    let p = resources.join("pi/pi");
    is_executable(&p).then_some((p, BUNDLED_VERSION))
}

fn is_executable(p: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(p)
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

/// `freeLoopbackPort`: a port the system just gave out on 127.0.0.1.
pub fn free_loopback_port() -> Option<u16> {
    let socket = std::net::TcpListener::bind("127.0.0.1:0").ok()?;
    let port = socket.local_addr().ok()?.port();
    (1024..=65535).contains(&port).then_some(port)
}

/// `PiModelConfiguration`: one Agent session's settings in pi's private configuration folder.
#[derive(Clone, Debug, PartialEq)]
pub struct Configuration {
    pub port: u16,
    pub model_name: String,
    pub context_window: i64,
    pub images: bool,
    pub reasoning_levels: Vec<String>,
    pub temperature: Option<f64>,
    pub top_k: Option<i64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub repetition_penalty: Option<f64>,
}

impl Configuration {
    /// A reply may use half the window (a whole file in one `write` went past a 32k cap).
    pub fn max_tokens(&self) -> i64 {
        (self.context_window / 2).max(1024)
    }

    pub fn models_json(&self) -> Value {
        let level_map: Map<String, Value> = LEVELS
            .iter()
            .map(|(app, pi)| {
                (
                    pi.to_string(),
                    if self.reasoning_levels.iter().any(|r| r == app) {
                        json!(app)
                    } else {
                        Value::Null
                    },
                )
            })
            .collect();
        let mut sampling = Map::new();
        if let Some(t) = self.temperature {
            sampling.insert("temperature".into(), json!(t));
        }
        if let Some(k) = self.top_k.filter(|k| *k > 0) {
            sampling.insert("top_k".into(), json!(k));
        }
        if let Some(p) = self.top_p {
            sampling.insert("top_p".into(), json!(p));
        }
        if let Some(p) = self.min_p {
            sampling.insert("min_p".into(), json!(p));
        }
        if let Some(p) = self.presence_penalty {
            sampling.insert("presence_penalty".into(), json!(p));
        }
        if let Some(p) = self.repetition_penalty {
            sampling.insert("repetition_penalty".into(), json!(p));
        }
        let mut model = json!({
            "id": MODEL_ID, "name": self.model_name, "contextWindow": self.context_window, "maxTokens": self.max_tokens(),
            "input": if self.images { json!(["text", "image"]) } else { json!(["text"]) },
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "compat": {"supportsDeveloperRole": false, "supportsStore": false, "maxTokensField": "max_completion_tokens",
                "supportsReasoningEffort": !self.reasoning_levels.is_empty(), "thinkingFormat": "openai"},
        });
        if !self.reasoning_levels.is_empty() {
            model["reasoning"] = json!(true);
            model["thinkingLevelMap"] = Value::Object(level_map);
        }
        if !sampling.is_empty() {
            model["samplingParams"] = Value::Object(sampling)
        }
        json!({"providers": {PROVIDER: {
            "name": "Trellis", "baseUrl": format!("http://127.0.0.1:{}/v1", self.port), "api": "openai-completions",
            "apiKey": "$MLXL3_PI_KEY", "authHeader": true, "models": [model],
        }}})
    }

    pub fn settings_json(&self) -> Value {
        // Compaction leaves room for one answer; small windows keep proportionally less.
        let reserve = (self.context_window / 4).clamp(2_048, 16_384);
        json!({
            "defaultProvider": PROVIDER, "defaultModel": MODEL_ID,
            "defaultTools": ["+grep", "+find", "+ls"],
            "cacheWarming": "off", "httpIdleTimeoutMs": "disabled",
            "retry": {"enabled": true, "maxRetries": 1},
            "compaction": {"enabled": true, "reserveTokens": reserve, "keepRecentTokens": (self.context_window / 4).clamp(4_096, 20_000)},
            "quietStartup": true, "enableAnalytics": false, "defaultProjectTrust": "never",
        })
    }

    pub fn write(&self, directory: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(directory)?;
        for (name, value) in [
            ("models.json", self.models_json()),
            ("settings.json", self.settings_json()),
        ] {
            let text = serde_json::to_vec_pretty(&sorted(&value)).map_err(std::io::Error::other)?;
            crate::store::atomic_write(&directory.join(name), &text)?;
        }
        Ok(())
    }
}

/// `.sortedKeys`.
fn sorted(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|k| (k.clone(), sorted(&m[k])))
                    .collect(),
            )
        }
        Value::Array(a) => Value::Array(a.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

/// `PiDeltaBuffer`: consecutive `delta`s of one request and phase become one, as the bridge's
/// frame batching does; anything else first releases the text held before it.
#[derive(Default, Debug)]
pub struct DeltaBuffer {
    pub pending: Option<Value>,
}

impl DeltaBuffer {
    pub fn add(&mut self, event: Value) -> Vec<Value> {
        let text = event
            .get("text")
            .and_then(Value::as_str)
            .map(str::to_string);
        let (true, Some(text)) = (
            event.get("type").and_then(Value::as_str) == Some("delta"),
            text,
        ) else {
            return self.flush().into_iter().chain([event]).collect();
        };
        if text.is_empty() {
            return vec![];
        }
        if let Some(held) = &mut self.pending
            && held.get("request_id").and_then(Value::as_str)
                == event.get("request_id").and_then(Value::as_str)
            && held.get("phase").and_then(Value::as_str)
                == event.get("phase").and_then(Value::as_str)
        {
            let joined = held
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
                + &text;
            held["text"] = json!(joined);
            return vec![];
        }
        let released = self.flush();
        self.pending = Some(event);
        released.into_iter().collect()
    }

    pub fn flush(&mut self) -> Option<Value> {
        self.pending.take()
    }
}

/// `as? Int` on a `JSONSerialization` value: an `NSNumber` that holds an integer exactly,
/// booleans included (`true` is 1).
fn int(v: Option<&Value>) -> Option<i64> {
    match v? {
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64()
                .filter(|x| x.fract() == 0.0 && x.abs() < 9.0e15)
                .map(|x| x as i64)
        }),
        _ => None,
    }
}

/// `as? Bool` on a `JSONSerialization` value: a boolean, or a number that is exactly 0 or 1.
fn boolean(v: Option<&Value>) -> Option<bool> {
    match v? {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => match n.as_f64()? {
            0.0 => Some(false),
            1.0 => Some(true),
            _ => None,
        },
        _ => None,
    }
}
fn string<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

/// `PiEventTranslator`: pi's RPC events as the bridge events the chat shows. Pure: the clock comes in.
#[derive(Clone, Debug, Default)]
pub struct Translator {
    pub request_id: String,
    pub started_at: f64,
    pub context_limit: Option<i64>,
    pub finished: bool,
    answer: String,
    first_output: Option<f64>,
    request_start: Option<f64>,
    progress_sample: Option<(u32, u32, f64)>,
    request_first_piece: Option<f64>,
    request_timed: bool,
    usage: crate::agent_usage::Usage,
    calls: Vec<crate::agent_usage::Usage>,
    timings: Vec<Value>,
    last_context: i64,
    prefill_seconds: f64,
    decode_seconds: f64,
    timed_output_tokens: i64,
    timed_requests: i64,
    last_error: Option<String>,
    tool_calls: i64,
    announced_calls: Vec<String>,
}

fn rate(tokens: i64, seconds: f64) -> f64 {
    let value = tokens as f64 / seconds;
    if value.is_finite() && value > 0. {
        value
    } else {
        0.
    }
}

impl Translator {
    pub fn new(request_id: &str, started_at: f64, context_limit: Option<i64>) -> Translator {
        Translator {
            request_id: request_id.into(),
            started_at,
            context_limit,
            ..Translator::default()
        }
    }

    fn event(&self, kind: &str, fields: Value) -> Value {
        let mut v = if fields.is_object() {
            fields
        } else {
            json!({})
        };
        v["type"] = json!(kind);
        v["request_id"] = json!(self.request_id);
        v
    }

    fn status(&self, text: &str, phase: &str) -> Value {
        self.event("generation_status", json!({"text": text, "phase": phase}))
    }

    /// `text(of:)`: a string, or the text and image blocks of a content list.
    pub fn text_of(content: Option<&Value>) -> String {
        match content {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(blocks)) if blocks.iter().all(Value::is_object) => blocks
                .iter()
                .filter_map(|b| match string(b, "type") {
                    Some("text") => string(b, "text").map(str::to_string),
                    Some("image") => Some("[image]".into()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        }
    }

    /// `arguments(_:)`: an object, a list or a string; anything else is null.
    fn arguments(v: Option<&Value>) -> Value {
        match v {
            Some(v @ (Value::Object(_) | Value::Array(_) | Value::String(_))) => v.clone(),
            _ => Value::Null,
        }
    }

    fn prefill_label(&mut self, done: u32, total: u32, now: f64) -> Option<String> {
        if self.request_start.is_none() || self.request_first_piece.is_some() || self.finished {
            return None;
        }
        let mut label = format!(
            "{} · {done} / {total} tokens",
            l("Lecture du contexte", "Reading context")
        );
        // Only estimate from two different counters on this same request. The
        // first count may already include a long cached prefix.
        if let Some((before, previous_total, time)) = self.progress_sample
            && previous_total == total
            && done > before
            && done < total
            && now - time >= 1.0
        {
            let left = f64::from(total - done) * (now - time) / f64::from(done - before);
            if (1.0..3600.0).contains(&left) {
                label.push_str(&format!(" · ≈ {}", crate::timeline::duration(left)));
            }
        }
        self.progress_sample = Some((done, total, now));
        Some(label)
    }

    pub fn translate(&mut self, record: &Value, now: f64) -> Vec<Value> {
        let Some(kind) = string(record, "type").filter(|_| !self.finished) else {
            return vec![];
        };
        match kind {
            "turn_start" => {
                self.request_start = Some(now);
                self.progress_sample = None;
                self.request_first_piece = None;
                vec![self.status(l("Lecture du contexte", "Reading context"), "prefill")]
            }
            "message_update" => {
                let Some(update) = record
                    .get("assistantMessageEvent")
                    .filter(|u| u.is_object())
                else {
                    return vec![];
                };
                let Some(k) = string(update, "type") else {
                    return vec![];
                };
                if [
                    "thinking_delta",
                    "text_delta",
                    "toolcall_start",
                    "toolcall_delta",
                ]
                .contains(&k)
                    && self.request_first_piece.is_none()
                {
                    self.request_first_piece = Some(now);
                    self.request_timed = k == "thinking_delta" || k == "text_delta";
                    if self.first_output.is_none() {
                        self.first_output = Some(now)
                    }
                }
                match k {
                    "thinking_delta" | "text_delta" => {
                        let Some(delta) = string(update, "delta").filter(|d| !d.is_empty()) else {
                            return vec![];
                        };
                        if k == "text_delta" {
                            self.answer.push_str(delta)
                        }
                        vec![self.event("delta", json!({"text": delta, "phase": if k == "thinking_delta" { "thinking" } else { "answer" }}))]
                    }
                    "toolcall_start" => {
                        if let Some((id, name)) = Self::streamed_call(record, update)
                            && !id.is_empty()
                            && !name.is_empty()
                        {
                            if self.announced_calls.contains(&id) {
                                return vec![];
                            }
                            self.announced_calls.push(id.clone());
                            return vec![self.event("tool_start", json!({"tool_call_id": id, "tool_name": name, "server_name": "pi", "arguments": null}))];
                        }
                        vec![self.status(
                            l("Préparation de l’appel d’outil", "Preparing tool call"),
                            "tool_preparation",
                        )]
                    }
                    _ => vec![],
                }
            }
            "message_end" => {
                let Some(message) = record
                    .get("message")
                    .filter(|m| string(m, "role") == Some("assistant"))
                else {
                    return vec![];
                };
                let measured = self.request_start.is_some()
                    && self.request_first_piece.is_some()
                    && self.request_timed;
                if let (Some(start), Some(first)) = (self.request_start, self.request_first_piece) {
                    self.prefill_seconds += first - start;
                    if measured {
                        self.decode_seconds += now - first;
                    }
                }
                self.request_start = None;
                self.request_first_piece = None;
                let mut unfinished = vec![];
                if matches!(string(message, "stopReason"), Some("error" | "aborted")) {
                    if let Some(e) = string(message, "errorMessage").filter(|e| !e.is_empty()) {
                        self.last_error = Some(e.to_string())
                    }
                    unfinished = self.close_announced_calls(self.last_error.clone());
                }
                let Some(usage) = message.get("usage").filter(|u| u.is_object()) else {
                    return unfinished;
                };
                let (input, cached, output) = (
                    int(usage.get("input")).unwrap_or(0),
                    int(usage.get("cacheRead")).unwrap_or(0),
                    int(usage.get("output")).unwrap_or(0),
                );
                let Some(call) = crate::agent_usage::Usage::from_counts(input, cached, output)
                else {
                    return unfinished;
                };
                let Some(total) = self.usage.add(call) else {
                    return unfinished;
                };
                self.usage = total;
                self.last_context = call.context();
                self.calls.push(call);
                if measured && output > 0 {
                    self.timed_output_tokens += output;
                    self.timed_requests += 1
                }
                let Some(limit) = self.context_limit.filter(|c| *c > 0) else {
                    return unfinished;
                };
                if self.last_context <= 0 {
                    return unfinished;
                }
                unfinished.push(self.event(
                    "context_usage",
                    json!({"used_tokens": self.last_context, "context_limit": limit}),
                ));
                unfinished
            }
            "tool_execution_start" => {
                let (Some(id), Some(name)) =
                    (string(record, "toolCallId"), string(record, "toolName"))
                else {
                    return vec![];
                };
                self.announced_calls.retain(|c| c != id);
                self.tool_calls += 1;
                vec![self.event("tool_start", json!({"tool_call_id": id, "tool_name": name, "server_name": "pi", "arguments": Self::arguments(record.get("args"))}))]
            }
            "tool_execution_end" => {
                let Some(id) = string(record, "toolCallId") else {
                    return vec![];
                };
                let text = Self::text_of(
                    record
                        .get("result")
                        .filter(|r| r.is_object())
                        .and_then(|r| r.get("content")),
                );
                // `String(text.prefix(20_000))`: Characters, a letter and its accents are one.
                let text: String =
                    unicode_segmentation::UnicodeSegmentation::graphemes(text.as_str(), true)
                        .take(20_000)
                        .collect();
                vec![self.event("tool_result", json!({"tool_call_id": id, "text": text, "is_error": boolean(record.get("isError")).unwrap_or(false)}))]
            }
            "compaction_start" => {
                vec![self.status(l("Résumé du contexte", "Compacting context"), "compaction")]
            }
            "auto_retry_start" => {
                let reason = string(record, "errorMessage").unwrap_or("");
                let text = format!(
                    "{}{}",
                    l("Nouvel essai", "Retrying"),
                    if reason.is_empty() {
                        String::new()
                    } else {
                        format!(" · {reason}")
                    }
                );
                vec![self.status(&text, "retry")]
            }
            "agent_settled" => {
                self.finished = true;
                let aborted = boolean(record.get("aborted")) == Some(true);
                let mut out = self.close_announced_calls(if aborted {
                    None
                } else {
                    self.last_error.clone()
                });
                if aborted {
                    out.push(self.event("cancelled", json!({})));
                    return out;
                }
                let blank = self.answer.trim().is_empty();
                if !out.is_empty() {
                    out.push(match (&self.last_error, blank) {
                        (Some(e), true) => self.event("error", json!({"message": e})),
                        _ => self.event("complete", self.completion(now)),
                    });
                    return out;
                }
                if blank && let Some(e) = &self.last_error {
                    return vec![self.event("error", json!({"message": e}))];
                }
                vec![self.event("complete", self.completion(now))]
            }
            _ => vec![],
        }
    }

    /// The call pi is streaming: `id` and `toolName` on the event, else its block in the message.
    fn streamed_call(record: &Value, update: &Value) -> Option<(String, String)> {
        if let (Some(id), Some(name)) = (string(update, "id"), string(update, "toolName")) {
            return Some((id.into(), name.into()));
        }
        let index = int(update.get("contentIndex")).filter(|i| *i >= 0)? as usize;
        for message in [record.get("message"), update.get("partial")] {
            let Some(content) = message
                .and_then(|m| m.get("content"))
                .and_then(Value::as_array)
            else {
                continue;
            };
            if !content.iter().all(Value::is_object) {
                continue;
            }
            if let Some(block) = content.get(index)
                && string(block, "type") == Some("toolCall")
            {
                let (id, name) = (
                    string(block, "id").unwrap_or(""),
                    string(block, "name").unwrap_or(""),
                );
                return (!id.is_empty() && !name.is_empty()).then(|| (id.into(), name.into()));
            }
        }
        None
    }

    fn close_announced_calls(&mut self, reason: Option<String>) -> Vec<Value> {
        let text = format!(
            "{}{}",
            l(
                "L’appel d’outil n’a pas abouti",
                "The tool call did not finish"
            ),
            reason.map(|r| format!(" · {r}")).unwrap_or_default()
        );
        let calls = std::mem::take(&mut self.announced_calls);
        calls
            .iter()
            .map(|id| {
                self.event(
                    "tool_result",
                    json!({"tool_call_id": id, "text": text, "is_error": true}),
                )
            })
            .collect()
    }

    // Independent pipes can race, or an older engine may not emit measurements.
    // Accept only a complete ordered match. Never combine clocks across calls.
    fn engine_rates(&self) -> Option<(f64, f64, f64)> {
        if self.calls.is_empty() || self.calls.len() != self.timings.len() {
            return None;
        }
        let (mut prefill, mut decode, mut tokens) = (0., 0., 0);
        for (u, t) in self.calls.iter().zip(&self.timings) {
            if t["prompt"].as_i64()? != u.prompt()
                || t["cached"].as_i64()? != u.cached
                || t["output"].as_i64()? != u.output
            {
                return None;
            }
            let p = t["prefill"].as_f64()?;
            let d = t["decode"].as_f64()?;
            if p < 0. || d < 0. || (u.input > 0 && p == 0.) || (u.output > 1 && d == 0.) {
                return None;
            }
            prefill += p;
            decode += d;
            tokens += (u.output - 1).max(0);
        }
        let ttft = self.timings[0]["ttft"].as_f64()?;
        (ttft >= 0.).then(|| (ttft, rate(self.usage.input, prefill), rate(tokens, decode)))
    }

    pub fn completion(&self, now: f64) -> Value {
        let client = self.first_output.map(|f| f - self.started_at).unwrap_or(0.);
        let engine = self.engine_rates();
        let (ttft, prefill, decode) = engine.unwrap_or_else(|| {
            (
                client,
                rate(self.usage.input, self.prefill_seconds),
                rate(
                    self.timed_output_tokens - self.timed_requests,
                    self.decode_seconds,
                ),
            )
        });
        let mut stats = json!({
            "ttft_seconds":ttft, "prefill_tps":prefill, "decode_tps":decode,
            "agent_timing":if engine.is_some() {"engine"} else {"client"},
            "prompt_tokens":self.usage.prompt(), "generated_tokens":self.usage.output,
            "cached_prompt_tokens": self.usage.cached, "evaluated_prompt_tokens": self.usage.input,
            "elapsed_seconds": now - self.started_at, "tool_rounds": self.tool_calls,
            "context_used": self.last_context,
        });
        if engine.is_some() {
            stats["end_to_end_ttft_seconds"] = json!(client);
        }
        if let Some(first) = self.calls.first() {
            stats["first_prompt_tokens"] = json!(first.prompt());
            stats["first_cached_tokens"] = json!(first.cached);
        }
        if let Some(c) = self.context_limit {
            stats["context_limit"] = json!(c)
        }
        json!({"stats": stats, "stop_reason": "eos", "assistant_context": self.answer})
    }
}

/// `compare(_:options: .numeric)`: runs of digits compare as numbers, the rest as written.
fn numeric_compare(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let (mut x, mut y) = (a.chars().peekable(), b.chars().peekable());
    loop {
        match (x.peek().copied(), y.peek().copied()) {
            (None, None) => return Ordering::Equal,
            (None, _) => return Ordering::Less,
            (_, None) => return Ordering::Greater,
            (Some(c), Some(d)) if c.is_ascii_digit() && d.is_ascii_digit() => {
                let run = |it: &mut std::iter::Peekable<std::str::Chars>| {
                    let mut n = String::new();
                    while let Some(c) = it.peek().copied().filter(char::is_ascii_digit) {
                        n.push(c);
                        it.next();
                    }
                    n
                };
                let (m, n) = (run(&mut x), run(&mut y));
                let (m, n) = (m.trim_start_matches('0'), n.trim_start_matches('0'));
                let order = m.len().cmp(&n.len()).then_with(|| m.cmp(n));
                if order != Ordering::Equal {
                    return order;
                }
            }
            (Some(c), Some(d)) => {
                if c != d {
                    return c.cmp(&d);
                }
                x.next();
                y.next();
            }
        }
    }
}

/// `PiProcess.searchPath`: commands find the user's toolchains as in a terminal.
pub fn search_path(inherited: Option<&str>, home: &str, nvm_versions: &[String]) -> String {
    let mut folders: Vec<String> = [
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/usr/bin",
        "/bin",
        "/usr/sbin",
        "/sbin",
    ]
    .map(String::from)
    .to_vec();
    folders.extend([
        format!("{home}/.cargo/bin"),
        format!("{home}/.local/bin"),
        format!("{home}/.bun/bin"),
    ]);
    let mut versions: Vec<&String> = nvm_versions.iter().filter(|v| v.starts_with('v')).collect();
    versions.sort_by(|a, b| numeric_compare(b, a));
    if let Some(newest) = versions.first() {
        folders.push(format!("{home}/.nvm/versions/node/{newest}/bin"))
    }
    for f in inherited.unwrap_or("").split(':').filter(|f| !f.is_empty()) {
        if !folders.iter().any(|x| x == f) {
            folders.push(f.to_string())
        }
    }
    folders.join(":")
}

/// `PiProcess.init`'s command line.
#[allow(clippy::too_many_arguments)]
pub fn arguments(
    agent_directory: &Path,
    session_directory: &Path,
    session_id: &str,
    thinking: Option<&str>,
    append_system_prompt: Option<&str>,
    extensions: &[PathBuf],
) -> Vec<String> {
    let mut a: Vec<String> = ["--mode", "rpc", "--agent-dir"].map(String::from).to_vec();
    a.push(agent_directory.to_string_lossy().into());
    a.extend([
        "--session-dir".into(),
        session_directory.to_string_lossy().into(),
        "--session-id".into(),
        session_id.into(),
        "--provider".into(),
        PROVIDER.into(),
        "--model".into(),
        MODEL_ID.into(),
        "--no-approve".into(),
        "--offline".into(),
    ]);
    if let Some(t) = thinking {
        a.extend(["--thinking".into(), t.into()])
    }
    if let Some(p) = append_system_prompt.filter(|p| !p.is_empty()) {
        a.extend(["--append-system-prompt".into(), p.into()])
    }
    for e in extensions {
        a.extend(["--extension".into(), e.to_string_lossy().into()])
    }
    a
}

/// What a pi process sends the window: one JSONL record, or its end with the tail of stderr.
#[derive(Clone, Debug, PartialEq)]
pub enum Msg {
    Snapshot {
        request: String,
        starting: bool,
        result: Result<Option<i64>, String>,
    },
    Record {
        process: u64,
        record: Value,
    },
    Exited {
        process: u64,
        status: i32,
        stderr: String,
    },
}

/// `PiProcess`: one `pi --mode rpc` process, JSONL commands in, JSONL records out (split on LF only).
pub struct Process {
    pub id: u64,
    pid: u32,
    stdin: Mutex<Option<ChildStdin>>,
    exited: Arc<std::sync::atomic::AtomicBool>,
}

pub struct Spawn<'a> {
    pub executable: &'a Path,
    pub working_directory: &'a Path,
    pub arguments: Vec<String>,
    pub key: &'a str,
    pub screenshot_helper: Option<PathBuf>,
}

impl Process {
    pub fn start(id: u64, spec: Spawn, inbox: &Inbox) -> std::io::Result<Process> {
        let home = std::env::var("HOME").unwrap_or_default();
        let nvm: Vec<String> = std::fs::read_dir(format!("{home}/.nvm/versions/node"))
            .map(|d| {
                d.flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        let mut command = Command::new(spec.executable);
        command
            .args(&spec.arguments)
            .current_dir(spec.working_directory)
            .env("PI_OFFLINE", "1")
            .env("PI_SKIP_VERSION_CHECK", "1")
            .env("MLXL3_PI_KEY", spec.key)
            .env(
                "PATH",
                search_path(std::env::var("PATH").ok().as_deref(), &home, &nvm),
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(helper) = &spec.screenshot_helper {
            command.env(SCREENSHOT_HELPER_VARIABLE, helper);
        }
        let mut child: Child = command.spawn()?;
        let (stdout, stderr, stdin) =
            (child.stdout.take(), child.stderr.take(), child.stdin.take());
        let tail = Arc::new(Mutex::new(String::new()));
        let exited = Arc::new(std::sync::atomic::AtomicBool::new(false));
        if let Some(mut out) = stdout {
            let inbox = inbox.clone();
            std::thread::Builder::new()
                .name("mlxl3-pi-out".into())
                .spawn(move || {
                    let (mut pending, mut buf) = (Vec::<u8>::new(), vec![0u8; 64 * 1024]);
                    while let Ok(n) = out.read(&mut buf) {
                        if n == 0 {
                            break;
                        }
                        pending.extend_from_slice(&buf[..n]);
                        while let Some(end) = pending.iter().position(|b| *b == b'\n') {
                            let mut line: Vec<u8> = pending.drain(..=end).collect();
                            line.pop();
                            if line.last() == Some(&b'\r') {
                                line.pop();
                            }
                            if let Ok(record @ Value::Object(_)) =
                                serde_json::from_slice::<Value>(&line)
                            {
                                inbox.push(Event::Pi(Msg::Record {
                                    process: id,
                                    record,
                                }));
                            }
                        }
                        // A record larger than 64 MiB is not one pi sends.
                        if pending.len() > 64 << 20 {
                            pending.clear()
                        }
                    }
                })?;
        }
        if let Some(mut err) = stderr {
            let tail = tail.clone();
            std::thread::Builder::new()
                .name("mlxl3-pi-err".into())
                .spawn(move || {
                    let mut buf = vec![0u8; 8 * 1024];
                    while let Ok(n) = err.read(&mut buf) {
                        if n == 0 {
                            break;
                        }
                        let mut t = tail.lock().unwrap();
                        t.push_str(&String::from_utf8_lossy(&buf[..n]));
                        let count = t.chars().count();
                        if count > 4000 {
                            *t = t.chars().skip(count - 4000).collect()
                        }
                    }
                })?;
        }
        let pid = child.id();
        let (inbox, flag) = (inbox.clone(), exited.clone());
        std::thread::Builder::new()
            .name("mlxl3-pi-wait".into())
            .spawn(move || {
                let status = child
                    .wait()
                    .map(|s| {
                        use std::os::unix::process::ExitStatusExt;
                        s.code().or(s.signal()).unwrap_or(-1)
                    })
                    .unwrap_or(-1);
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
                // Records read just before the exit go first.
                std::thread::sleep(std::time::Duration::from_millis(100));
                let stderr = tail.lock().unwrap().clone();
                inbox.push(Event::Pi(Msg::Exited {
                    process: id,
                    status,
                    stderr,
                }));
            })?;
        Ok(Process {
            id,
            pid,
            stdin: Mutex::new(stdin),
            exited,
        })
    }

    pub fn is_running(&self) -> bool {
        !self.exited.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn send(&self, command: &Value) -> bool {
        if !self.is_running() {
            return false;
        }
        let mut guard = self.stdin.lock().unwrap();
        let Some(stdin) = guard.as_mut() else {
            return false;
        };
        let mut line = serde_json::to_vec(command).unwrap_or_default();
        line.push(b'\n');
        stdin.write_all(&line).and_then(|_| stdin.flush()).is_ok()
    }

    /// Closing stdin asks pi to leave; one that stays is killed 3 s later.
    pub fn stop(&self) {
        self.stdin.lock().unwrap().take();
        if !self.is_running() {
            return;
        }
        let pid = self.pid as i32;
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
        let exited = self.exited.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(3));
            if !exited.load(std::sync::atomic::Ordering::SeqCst) {
                unsafe {
                    libc::kill(pid, libc::SIGKILL);
                }
            }
        });
    }
}

pub const SCREENSHOT_HELPER_VARIABLE: &str = "MLXL3_SCREENSHOT_HELPER";

// MARK: the Agent session (`StudioModel`'s pi extension)

/// Where an Agent model load stands (`startPiModel`).
#[derive(Clone, Debug, PartialEq)]
pub enum LoadPhase {
    /// The bridge or a previous server is leaving memory first.
    Waiting,
    /// `mlxl3 serve` is starting with `attempts[0]`; the rest are the fallbacks (without MTP).
    Starting,
    /// Ready: `/v1/capabilities` is being read.
    Capabilities,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Load {
    pub op: u64,
    pub model: String,
    pub context: i64,
    pub attempts: Vec<Vec<String>>,
    pub requested_mtp: bool,
    pub phase: LoadPhase,
}

/// What the capabilities request answered.
#[derive(Clone, Debug, PartialEq)]
pub enum Fetched {
    Capabilities {
        op: u64,
        result: Result<Value, String>,
    },
}

#[derive(Default)]
pub struct Pi {
    boundary: Option<(String, crate::agent_store::Store)>,
    pub(crate) saving: bool,
    completing: Option<(Option<Value>, Option<String>)>,
    /// `piAgentActive`: the loaded model is served for pi rather than in the bridge.
    pub active: bool,
    pub server: crate::server::LocalServer,
    pub process: Option<Process>,
    next_process: u64,
    signature: Option<String>,
    pub translator: Option<Translator>,
    deltas: DeltaBuffer,
    last_delta: Option<f64>,
    /// `cancellationFallback`: when a Stop that pi did not answer ends pi itself.
    cancel_due: Option<(f64, String)>,
    pub load: Option<Load>,
    op: u64,
    /// Tests: the executable instead of the bundled one, and no capabilities request.
    pub executable_override: Option<PathBuf>,
    pub fetch_override: Option<FetchCapabilities>,
}

fn not_ready_history() -> String {
    l(
        "Impossible de sauvegarder les fichiers de la tâche.",
        "Could not save the task files.",
    )
    .into()
}

impl Pi {
    pub fn executable(&self) -> Option<(PathBuf, &'static str)> {
        match &self.executable_override {
            Some(p) => Some((p.clone(), BUNDLED_VERSION)),
            None => executable(),
        }
    }
}

/// `piCapabilities`: `GET /v1/capabilities` with the server's key, 30 s.
pub fn fetch_capabilities(port: u16, key: &str) -> Result<Value, String> {
    use std::net::TcpStream;
    use std::time::Duration;
    let refused = || {
        l(
            "Le serveur du modèle ne décrit pas ses capacités.",
            "The model server did not describe its capabilities.",
        )
        .to_string()
    };
    let mut stream =
        TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_secs(30))
            .map_err(|e| e.to_string())?;
    stream.set_read_timeout(Some(Duration::from_secs(30))).ok();
    stream.set_write_timeout(Some(Duration::from_secs(30))).ok();
    write!(stream, "GET /v1/capabilities HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nAccept: application/json\r\nConnection: close\r\n\r\n").map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    stream
        .take(8 << 20)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(refused)?;
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let mut body = raw[split + 4..].to_vec();
    if !head
        .lines()
        .next()
        .is_some_and(|status| status.split(' ').nth(1) == Some("200"))
    {
        return Err(refused());
    }
    if head.lines().any(|h| {
        h.to_ascii_lowercase().starts_with("transfer-encoding:")
            && h.to_ascii_lowercase().contains("chunked")
    }) {
        body = unchunk(&body).ok_or_else(refused)?
    }
    match serde_json::from_slice::<Value>(&body) {
        Ok(v @ Value::Object(_)) => Ok(v),
        _ => Err(refused()),
    }
}

fn unchunk(mut data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let end = data.windows(2).position(|w| w == b"\r\n")?;
        let size = usize::from_str_radix(
            std::str::from_utf8(&data[..end])
                .ok()?
                .split(';')
                .next()?
                .trim(),
            16,
        )
        .ok()?;
        data = &data[end + 2..];
        if size == 0 {
            return Some(out);
        }
        out.extend_from_slice(data.get(..size)?);
        data = data.get(size + 2..)?;
    }
}

/// `applyPiCapabilities`: the server's capabilities as the bridge's `ready`.
pub fn ready_info(
    capabilities: &Value,
    pi_version: Option<&str>,
) -> (Option<u64>, crate::engine::ReadyInfo, bool) {
    let empty = json!({});
    let bridge = capabilities
        .get("bridge")
        .filter(|b| b.is_object())
        .unwrap_or(&empty);
    let api = capabilities
        .get("api")
        .filter(|a| a.is_object())
        .unwrap_or(&empty);
    let levels: Vec<crate::reasoning::Effort> = bridge
        .get("reasoning_effort_template_levels")
        .and_then(Value::as_array)
        // `as? [String]`: one entry that is not a string drops the list.
        .and_then(|a| a.iter().map(Value::as_str).collect::<Option<Vec<_>>>())
        .unwrap_or_default()
        .into_iter()
        .filter_map(crate::reasoning::Effort::parse)
        .collect();
    let mtp_served = boolean(api.get("mtp")) == Some(true);
    let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
    let accel = crate::accel::Caps {
        mtp_supported: boolean(bridge.get("mtp_supported")),
        mtp_builtin: boolean(bridge.get("mtp_builtin")) == Some(true),
        mtp_sampling_supported: boolean(bridge.get("mtp_sampling_supported")),
        mtp_max_depth: 1,
        mtp_tune_supported: false,
        mtp_tuning_key: None,
        ..crate::accel::Caps::default()
    };
    let info = crate::engine::ReadyInfo {
        version: None,
        agent_loop: false,
        model_context_limit: int(bridge.get("model_context_limit"))
            .and_then(|c| u64::try_from(c).ok()),
        resident_gb: Some(0.0),
        modules: Some(0),
        runtime: [
            s(bridge, "backend"),
            s(bridge, "runtime_version"),
            s(bridge, "mlx_version").map(|m| format!("MLX {m}")),
            mtp_served.then(|| "MTP".to_string()),
            pi_version.map(|p| format!("pi {p}")),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" · "),
        context_memory: None,
        reasoning_supported: boolean(api.get("reasoning_effort")) == Some(true)
            && !levels.is_empty(),
        reasoning_levels: (!levels.is_empty()).then_some(levels),
        memory_saver_supported: false,
        images_supported: boolean(api.get("images")) == Some(true),
        accel,
    };
    (
        int(bridge.get("context_limit")).and_then(|c| u64::try_from(c).ok()),
        info,
        mtp_served,
    )
}

impl State {
    /// `piAgentActive`.
    pub fn pi_agent_active(&self) -> bool {
        self.pi.active
    }

    /// The model load goes to pi: the Agent page (or the Lab opened from it) with pi bundled.
    pub fn uses_pi(&self) -> bool {
        let agent = self.page == Page::Agent
            || (self.page == Page::Lab && self.mode == Page::Agent)
            || self.mode == Page::Agent;
        agent && !self.accel.dry_run && self.pi.executable().is_some()
    }

    /// `startPiModel`: the bridge and any previous server leave memory, then `mlxl3 serve` starts
    /// on a free loopback port (with the MTP head, then without it when that fails).
    pub fn start_pi_model(&mut self, model: String, context: i64) {
        self.retire_bridge();
        self.stop_pi_process();
        self.pi.op += 1;
        let mut speculation = Vec::new();
        if self.accel.mtp_remembered {
            let head = self.mtp_effective_head();
            if !head.is_empty() {
                speculation = vec!["--mtp-head".to_string(), head]
            }
        }
        let attempts = if speculation.is_empty() {
            vec![speculation]
        } else {
            vec![speculation, vec![]]
        };
        self.pi.load = Some(Load {
            op: self.pi.op,
            requested_mtp: attempts.len() == 2,
            model: model.clone(),
            context,
            attempts,
            phase: LoadPhase::Waiting,
        });
        self.pi.active = true;
        self.engine = EngineState::Loading(model);
        if self.pi.server.active() {
            self.pi.server.stop()
        }
        self.pi_advance();
    }

    /// The next step of the load once what it waits for is done.
    fn pi_advance(&mut self) {
        let Some(load) = self.pi.load.clone() else {
            return;
        };
        match load.phase {
            LoadPhase::Waiting if self.pi.server.active() || !self.bridges_gone() => {}
            LoadPhase::Waiting => self.pi_start_server(),
            LoadPhase::Starting if self.pi.server.running => {
                let (Some(port), Some(key), Some(inbox)) = (
                    self.pi.server.port,
                    self.pi.server.api_key.clone(),
                    self.inbox.clone(),
                ) else {
                    return;
                };
                if let Some(l) = &mut self.pi.load {
                    l.phase = LoadPhase::Capabilities
                }
                let fetch = self.pi.fetch_override.clone();
                let op = load.op;
                std::thread::spawn(move || {
                    let result = match fetch {
                        Some(f) => f(port, &key),
                        None => fetch_capabilities(port, &key),
                    };
                    inbox.push(Event::PiFetched(Fetched::Capabilities { op, result }));
                });
            }
            LoadPhase::Starting if !self.pi.server.active() => {
                // The attempt failed: the next one (without MTP), else the load fails.
                let mut load = load;
                load.attempts.remove(0);
                if load.attempts.is_empty() {
                    let error = self.pi.server.error.clone().unwrap_or_else(|| {
                        l("Le modèle n’a pas démarré.", "The model did not start.").into()
                    });
                    self.pi_load_failed(error);
                } else {
                    load.phase = LoadPhase::Waiting;
                    self.pi.load = Some(load);
                    self.pi_start_server();
                }
            }
            _ => {}
        }
    }

    fn pi_start_server(&mut self) {
        let Some(load) = self.pi.load.clone() else {
            return;
        };
        let Some(port) = free_loopback_port() else {
            return self.pi_load_failed(
                l(
                    "Aucun port local libre pour le modèle.",
                    "No free local port for the model.",
                )
                .into(),
            );
        };
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let mut args = vec![
            "serve".into(),
            load.model.clone(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            port.to_string(),
            "--api-key-stdin".into(),
            "--context-length".into(),
            load.context.to_string(),
        ];
        args.extend(load.attempts[0].iter().cloned());
        let exe = self
            .bridge_executable
            .clone()
            .or_else(crate::engine::executable);
        self.pi.server.which = crate::server::Which::Pi;
        let now = self.clock;
        self.pi.server.start(
            port as i64,
            load.context,
            "127.0.0.1",
            exe,
            args,
            &inbox,
            now,
            900,
        );
        if let Some(l) = &mut self.pi.load {
            l.phase = LoadPhase::Starting
        }
        if !self.pi.server.active() {
            self.pi_advance()
        }
    }

    fn pi_load_failed(&mut self, error: String) {
        self.pi.load = None;
        if self.pi.server.active() {
            self.pi.server.stop()
        }
        self.pi.active = false;
        self.engine = EngineState::Failed(error);
        if self.pending_send {
            self.pending_send = false;
            self.fail_active(self.engine_error())
        }
    }

    pub fn pi_fetched(&mut self, f: Fetched) {
        let Fetched::Capabilities { op, result } = f;
        let Some(load) = self
            .pi
            .load
            .clone()
            .filter(|l| l.op == op && l.phase == LoadPhase::Capabilities)
        else {
            return;
        };
        self.pi.load = None;
        let capabilities = match result {
            Ok(c) => c,
            Err(e) => {
                self.pi.server.stop();
                self.pi_load_failed(e);
                return;
            }
        };
        let pi_version = self.pi.executable().map(|(_, v)| v);
        let (context_limit, info, mtp_served) = ready_info(&capabilities, pi_version);
        // The server takes its head at start: what it reports runs until the next load.
        self.accel.mtp_active = Some(mtp_served);
        self.accel.mtp_enabled = mtp_served;
        if load.requested_mtp && !mtp_served {
            self.accel.mtp_error = Some(
                l(
                    "Le modèle a démarré sans MTP : sa tête n’a pas pu être chargée.",
                    "The model started without MTP: its head could not be loaded.",
                )
                .into(),
            );
        }
        self.apply(Event::Ready {
            model: load.model,
            load_seconds: 0.0,
            context_limit,
            info,
        });
    }

    /// Output or the end of the Agent model server.
    pub fn pi_server_receive(&mut self, m: crate::server::Message) {
        let was_running = self.pi.server.running;
        self.pi.server.receive(m);
        if let Some((done, total)) = self.pi.server.prefill.take()
            && let Some(t) = self.pi.translator.as_mut()
            && let Some(text) = t.prefill_label(done, total, self.clock)
        {
            let request_id = t.request_id.clone();
            self.apply(Event::Status {
                request_id,
                text,
                phase: Some("prefill".into()),
            });
        }
        if self.pi.load.is_some() {
            return self.pi_advance();
        }
        // `piServerFailed`: the server stopped on its own after it was ready.
        if was_running
            && !self.pi.server.running
            && self.pi.active
            && let Some(error) = self.pi.server.error.clone()
        {
            self.stop_pi_process();
            if self.pi.translator.take().is_some() {
                self.pi_flush();
                self.fail_active(error.clone())
            }
            self.engine = EngineState::Failed(error);
        }
    }

    /// `stopPiAgent`: pi and its model server, without waiting for them.
    pub fn stop_pi_agent(&mut self) {
        self.stop_pi_process();
        self.pi.translator = None;
        self.pi_flush();
        self.pi.load = None;
        self.pi.op += 1;
        if self.pi.server.active() {
            self.pi.server.stop()
        }
        self.pi.active = false;
    }

    fn stop_pi_process(&mut self) {
        if let Some(p) = self.pi.process.take() {
            p.stop()
        }
        self.pi.signature = None;
    }

    /// Nothing of the Agent model is left in memory.
    pub fn pi_gone(&self) -> bool {
        !self.pi.server.active()
    }

    /// `sendToPi`: the task's pi session (started or reused) receives the prompt.
    pub fn send_to_pi(&mut self) {
        let Some(a) = self.active.clone() else { return };
        let Some(c) = self
            .ws
            .conversations
            .iter()
            .find(|c| c.id == a.conversation)
        else {
            return self.finish_active(None, None);
        };
        let Some(dir) = self.agent_task_directory(&c.id) else {
            return self.fail_active(not_ready_history());
        };
        let store = match &c.agent_folder {
            Some(folder) => {
                crate::agent_store::Store::new(Path::new(folder), Some(&dir.join("studio")))
            }
            None => crate::agent_store::Store::new(&dir.join("files"), None),
        };
        let Some(question) = self.pi_question(&a) else {
            return self.fail_active(not_ready_history());
        };
        let id = question.id.clone();
        self.pi.boundary = Some((a.request_id, store));
        self.snapshot_boundary(id, true);
    }

    fn snapshot_boundary(&mut self, message: String, starting: bool) {
        let (Some((request, store)), Some(inbox)) = (self.pi.boundary.clone(), self.inbox.clone())
        else {
            self.pi.boundary = None;
            self.pi.completing = None;
            return self.fail_active(not_ready_history());
        };
        self.pi.saving = true;
        std::thread::spawn(move || {
            let result = if store.direct && !store.workspace.is_dir() {
                Err(not_ready_history())
            } else {
                store.checkpoint_message(&message, starting)
            };
            inbox.push(Event::Pi(Msg::Snapshot {
                request,
                starting,
                result,
            }));
        });
    }

    pub(crate) fn snapshot_reply(
        &mut self,
        stats: &Option<Value>,
        answer: &Option<String>,
    ) -> bool {
        let Some(a) = self.active.as_ref() else {
            return false;
        };
        if !self
            .pi
            .boundary
            .as_ref()
            .is_some_and(|(id, _)| id == &a.request_id)
        {
            return false;
        }
        if self.pi.completing.is_none() {
            self.pi.completing = Some((stats.clone(), answer.clone()));
            if !self.pi.saving {
                self.snapshot_boundary(a.message.clone(), false)
            }
        }
        true
    }

    fn dispatch_snapshot(
        &mut self,
        request: String,
        starting: bool,
        result: Result<Option<i64>, String>,
    ) {
        if !self
            .pi
            .boundary
            .as_ref()
            .is_some_and(|(id, _)| *id == request)
        {
            return;
        }
        self.pi.saving = false;
        let Some(a) = self.active.clone().filter(|a| a.request_id == request) else {
            self.pi.boundary = None;
            self.pi.completing = None;
            return;
        };
        if let Ok(Some(n)) = result {
            self.warning = Some(crate::agent_store::unversioned_notice(n))
        }
        if self.pi.completing.is_some() && starting {
            return self.snapshot_boundary(a.message, false);
        }
        if let Some((stats, answer)) = self.pi.completing.take() {
            self.pi.boundary = None;
            if let Err(e) = result {
                self.warning = Some(format!("{} {e}", not_ready_history()))
            }
            return self.finish_active(stats, answer);
        }
        if let Err(e) = result {
            self.pi.boundary = None;
            return self.fail_active(format!("{} {e}", not_ready_history()));
        }
        if let Err(e) = self.try_send_to_pi(&a) {
            self.pi.translator = None;
            self.fail_active(e);
        }
    }

    fn try_send_to_pi(&mut self, a: &crate::Active) -> Result<(), String> {
        let not_ready = || {
            l(
                "pi ou le modèle n’est pas prêt.",
                "pi or the model is not ready.",
            )
            .to_string()
        };
        let (true, Some(port), Some(key)) = (
            self.pi.server.running,
            self.pi.server.port,
            self.pi.server.api_key.clone(),
        ) else {
            return Err(not_ready());
        };
        let workspace = self
            .pi
            .boundary
            .as_ref()
            .map(|(_, store)| store.workspace.clone());
        let ((runtime, _), Some(workspace), Some(model), Some(task)) = (
            self.pi.executable().ok_or_else(not_ready)?,
            workspace,
            self.ws.model.clone(),
            self.agent_task_directory(&a.conversation),
        ) else {
            return Err(not_ready());
        };
        let sessions = task.join("pi-sessions");
        std::fs::create_dir_all(&workspace).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(&sessions).map_err(|e| e.to_string())?;
        let reasoning = self.ready_info().is_some_and(|i| i.reasoning_supported);
        let levels: Vec<String> = if reasoning {
            let mut v: Vec<String> = self
                .reasoning_levels()
                .iter()
                .map(|e| e.raw().to_string())
                .collect();
            v.sort();
            v
        } else {
            vec![]
        };
        let s = &self.sampling;
        let configuration = Configuration {
            port,
            model_name: model,
            context_window: self
                .context_limit()
                .map(|c| c as i64)
                .or(self
                    .ready_info()
                    .and_then(|i| i.model_context_limit)
                    .map(|c| c as i64))
                .unwrap_or(32_768),
            images: self.ready_info().is_some_and(|i| i.images_supported),
            reasoning_levels: levels,
            temperature: Some(s.temperature),
            top_k: Some(s.top_k),
            top_p: Some(s.top_p),
            min_p: self.sampling_min_p(),
            presence_penalty: Some(s.presence_penalty),
            repetition_penalty: Some(s.repetition_penalty),
        };
        let thinking = if reasoning {
            self.request_reasoning_effort().and_then(pi_level)
        } else {
            None
        };
        let instructions = [
            self.ws.system_prompt.clone(),
            self.memory_block(&a.conversation),
            self.project_instructions(&a.conversation),
            self.plan_instruction(a),
        ]
        .into_iter()
        .filter(|x| !x.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
        let signature = [
            runtime.to_string_lossy().to_string(),
            workspace.to_string_lossy().to_string(),
            a.conversation.clone(),
            port.to_string(),
            key.clone(),
            instructions.clone(),
            format!("{configuration:?}"),
        ]
        .join("\u{1}");
        if !self.pi.process.as_ref().is_some_and(Process::is_running)
            || self.pi.signature.as_deref() != Some(signature.as_str())
        {
            self.stop_pi_process();
            let agent_dir = self.pi_agent_directory();
            configuration.write(&agent_dir).map_err(|e| e.to_string())?;
            let instructions_file = sessions.join("instructions.md");
            if instructions.is_empty() {
                let _ = std::fs::remove_file(&instructions_file);
            } else {
                crate::store::atomic_write(&instructions_file, instructions.as_bytes())
                    .map_err(|e| e.to_string())?
            }
            let mut extensions = Vec::new();
            if !self.planning(a) {
                extensions.push(
                    crate::pi_screenshot::install_skills(&agent_dir).map_err(|e| e.to_string())?,
                );
                if configuration.images {
                    extensions.push(
                        crate::pi_screenshot::install(&agent_dir).map_err(|e| e.to_string())?,
                    );
                }
            }
            let mut arguments = arguments(
                &agent_dir,
                &sessions,
                &a.conversation.to_lowercase(),
                thinking,
                (!instructions.is_empty())
                    .then(|| instructions_file.to_string_lossy().to_string())
                    .as_deref(),
                &extensions,
            );
            if self.planning(a) {
                arguments.extend(
                    ["--no-tools", "--no-extensions", "--no-skills", "--no-mcp"].map(String::from),
                );
            } else if self
                .ws
                .conversations
                .iter()
                .find(|c| c.id == a.conversation)
                .and_then(|c| c.messages.iter().rev().filter(|m| m.user()).nth(1))
                .is_some_and(crate::store::Message::is_plan)
            {
                // pi 1.8 records toolsRemoved in the session even for --no-tools.
                // Re-add Trellis defaults only when leaving Plan. Additive selection
                // leaves pi in charge of extensions and configured MCP exposure.
                let mut defaults = "+read,+bash,+edit,+write,+grep,+find,+ls".to_owned();
                if configuration.images {
                    defaults.push_str(",+screenshot");
                }
                arguments.extend(["--tools".into(), defaults]);
            }
            self.pi.next_process += 1;
            let inbox = self.inbox.clone().ok_or_else(not_ready)?;
            let process = Process::start(
                self.pi.next_process,
                Spawn {
                    executable: &runtime,
                    working_directory: &workspace,
                    arguments,
                    key: &key,
                    screenshot_helper: std::env::current_exe().ok(),
                },
                &inbox,
            )
            .map_err(|e| e.to_string())?;
            self.pi.process = Some(process);
            self.pi.signature = Some(signature);
        }
        let process = self
            .pi
            .process
            .as_ref()
            .ok_or_else(|| l("pi n’a pas démarré.", "pi did not start.").to_string())?;
        self.pi.server.timings.clear();
        self.pi.server.prefill = None;
        self.pi.translator = Some(Translator::new(
            &a.request_id,
            self.clock,
            self.context_limit().map(|c| c as i64),
        ));
        if let Some(t) = thinking {
            process.send(&json!({"type": "set_thinking_level", "level": t}));
        }
        let mut command =
            json!({"id": a.request_id, "type": "prompt", "message": self.pi_prompt(a)});
        let images = self.pi_images(a);
        if !images.is_empty() {
            command["images"] = json!(images)
        }
        if !process.send(&command) {
            return Err(l("pi ne répond pas.", "pi is not responding.").into());
        }
        Ok(())
    }

    /// pi's private configuration folder; tests keep theirs beside the history.
    fn pi_agent_directory(&self) -> PathBuf {
        if (cfg!(test) || self.pi.executable_override.is_some())
            && let Some(p) = &self.path
        {
            return p.with_file_name("pi").join("agent");
        }
        agent_directory()
    }

    /// One pi record of the open process.
    pub fn pi_receive(&mut self, m: Msg) {
        match m {
            Msg::Snapshot {
                request,
                starting,
                result,
            } => self.dispatch_snapshot(request, starting, result),
            Msg::Record { process, record } => {
                let Some(p) = self.pi.process.as_ref().filter(|p| p.id == process) else {
                    return;
                };
                let kind = record.get("type").and_then(Value::as_str);
                // No dialog can be answered here: pi gets a cancellation rather than waiting forever.
                if kind == Some("extension_ui_request")
                    && let Some(id) = record.get("id").and_then(Value::as_str)
                    && ["select", "confirm", "input", "editor"]
                        .contains(&record.get("method").and_then(Value::as_str).unwrap_or(""))
                {
                    p.send(&json!({"type": "extension_ui_response", "id": id, "cancelled": true}));
                    return;
                }
                if kind == Some("response")
                    && record.get("command").and_then(Value::as_str) == Some("prompt")
                    && boolean(record.get("success")) == Some(false)
                    && let Some(t) = self.pi.translator.take()
                {
                    let message = record
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or(l("pi a refusé la demande.", "pi rejected the request."))
                        .to_string();
                    self.pi_dispatch(
                        json!({"type": "error", "request_id": t.request_id, "message": message}),
                    );
                    return;
                }
                let Some(mut t) = self.pi.translator.take() else {
                    return;
                };
                if kind == Some("agent_settled") {
                    t.timings = std::mem::take(&mut self.pi.server.timings);
                }
                let events = t.translate(&record, self.clock);
                if !t.finished {
                    self.pi.translator = Some(t)
                }
                for e in events {
                    self.pi_dispatch(e)
                }
            }
            Msg::Exited {
                process,
                status,
                stderr,
            } => {
                if !self.pi.process.as_ref().is_some_and(|p| p.id == process) {
                    return;
                }
                self.pi.process = None;
                self.pi.signature = None;
                let Some(t) = self.pi.translator.take() else {
                    return;
                };
                let detail = stderr.trim();
                let tail: String = {
                    let n = detail.chars().count();
                    detail.chars().skip(n.saturating_sub(1500)).collect()
                };
                let message = ls(
                    format!("pi s’est arrêté ({status})"),
                    format!("pi exited ({status})"),
                ) + &if detail.is_empty() {
                    String::new()
                } else {
                    format!(": {tail}")
                };
                self.pi_dispatch(
                    json!({"type": "error", "request_id": t.request_id, "message": message}),
                );
            }
        }
    }

    /// `stopPiTurn`: Stop asks pi to abort; a second Stop, or no answer within 5 s, ends pi.
    pub fn stop_pi_turn(&mut self, request: &str) {
        self.pi_flush();
        let asked = self.pi.cancel_due.is_none()
            && self
                .pi
                .process
                .as_ref()
                .is_some_and(|p| p.send(&json!({"type": "abort"})));
        if !asked {
            return self.force_pi_cancel(request);
        }
        let (clock, wall) = (self.clock, crate::store::now_iso8601());
        if let Some(m) = self.active_message() {
            crate::live_parts::processing(
                m,
                l("Arrêt de la génération…", "Stopping generation…"),
                Some("stopping"),
                true,
                clock,
                &wall,
            )
        }
        self.pi.cancel_due = Some((self.clock + 5.0, request.to_string()));
    }

    fn force_pi_cancel(&mut self, request: &str) {
        self.pi.cancel_due = None;
        self.pi.translator = None;
        self.stop_pi_process();
        self.pi_dispatch(json!({"type": "cancelled", "request_id": request}));
    }

    /// pi's events reach the chat in order, text joined for display like the bridge's.
    fn pi_dispatch(&mut self, value: Value) {
        for e in self.pi.deltas.add(value) {
            // Phase changes and tool/terminal events bypass the frame gate.
            self.pi.last_delta = None;
            self.pi_deliver(e);
        }
    }

    fn pi_flush(&mut self) {
        self.pi.last_delta = None;
        if let Some(e) = self.pi.deltas.flush() {
            self.pi_deliver(e)
        }
    }

    fn pi_deliver(&mut self, value: Value) {
        if let Some(e) = crate::engine::parse(&value.to_string()) {
            self.apply(e)
        }
    }

    /// A deadline can deliver the final chunk in an otherwise empty poll.
    pub fn poll_pi(&mut self, tx: &mut rune::Tx) -> bool {
        let before = self.revision;
        if let Some(left) = self.pi_tick() {
            tx.wake_after(std::time::Duration::from_secs_f64(left.clamp(0.001, 60.0)));
        }
        self.revision != before
    }

    /// The delta flush, the Stop fallback and the load's waits; the time left.
    pub fn pi_tick(&mut self) -> Option<f64> {
        let now = self.clock;
        let mut left = self.pi.server.tick(now);
        use crate::streaming::{Step, step};
        match step(self.pi.deltas.pending.is_some(), now, self.pi.last_delta) {
            Step::Idle => {}
            Step::Publish => {
                self.pi_flush();
                self.pi.last_delta = Some(now);
            }
            Step::Wait(delay) => left = Some(left.map_or(delay, |l| l.min(delay))),
        }
        if let Some((due, request)) = self.pi.cancel_due.clone()
            && now >= due
        {
            self.pi.cancel_due = None;
            if self
                .active
                .as_ref()
                .is_some_and(|a| a.request_id == request)
            {
                self.force_pi_cancel(&request)
            }
        }
        if self
            .pi
            .load
            .as_ref()
            .is_some_and(|l| l.phase == LoadPhase::Waiting)
        {
            self.pi_advance()
        }
        if let Some((due, _)) = &self.pi.cancel_due {
            left = Some(left.map_or(due - now, |l| l.min(due - now)));
        }
        if self
            .pi
            .load
            .as_ref()
            .is_some_and(|l| l.phase == LoadPhase::Waiting)
        {
            left = Some(left.map_or(0.05, |l: f64| l.min(0.05)))
        }
        left
    }
}

#[cfg(test)]
#[path = "pi_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "streaming_tests.rs"]
mod streaming_tests;
