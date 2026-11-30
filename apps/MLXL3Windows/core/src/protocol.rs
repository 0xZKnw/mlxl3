//! Bridge protocol v1 as seen from the app (requests out, events in).

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const BRIDGE_PROTOCOL: u64 = 1;

/// A `ready` event from a worker that does not speak [`BRIDGE_PROTOCOL`]: the app cannot use
/// this engine at all, unlike an isolated malformed line.
#[derive(Debug)]
pub struct IncompatibleEngine(pub String);

impl std::fmt::Display for IncompatibleEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for IncompatibleEngine {}

/// One event line from the engine. The payload is kept whole so the UI sees
/// every field the worker reports (statistics, device, versions).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Event {
    #[serde(rename = "type")]
    pub kind: String,
    pub request_id: Option<String>,
    pub payload: Value,
}

impl Event {
    /// Context size the worker actually allocated, from its `ready` event: it resolves a
    /// requested 0 ("automatic") to min(model limit, 16384) and rounds to whole pages, so the
    /// size the app asked for is not the one in use.
    pub fn ready_context_limit(&self) -> Option<u32> {
        if self.kind != "ready" {
            return None;
        }
        self.payload
            .get("context_limit")
            .and_then(Value::as_u64)
            .filter(|&tokens| tokens > 0)
            .and_then(|tokens| u32::try_from(tokens).ok())
    }

    pub fn is_terminal_for_request(&self) -> bool {
        matches!(self.kind.as_str(), "done" | "cancelled" | "error")
            && self.request_id.as_deref().is_some_and(|id| !id.is_empty())
    }

    pub fn is_fatal(&self) -> bool {
        self.kind == "error" && self.payload.get("fatal").and_then(Value::as_bool) == Some(true)
    }
}

pub fn parse_event(line: &[u8]) -> Result<Event> {
    let text = std::str::from_utf8(line).context("engine event is not UTF-8")?;
    let payload: Value = serde_json::from_str(text).context("engine event is not JSON")?;
    let object = payload
        .as_object()
        .context("engine event is not a JSON object")?;
    let kind = object
        .get("type")
        .and_then(Value::as_str)
        .context("engine event has no string type")?
        .to_owned();
    let request_id = match object.get("request_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(id)) => Some(id.clone()),
        Some(_) => bail!("engine event request_id is not a string"),
    };
    if kind == "ready" {
        let protocol = object.get("bridge_protocol");
        if protocol.and_then(Value::as_u64) != Some(BRIDGE_PROTOCOL) {
            let found = protocol.map_or_else(|| "none".to_owned(), Value::to_string);
            return Err(IncompatibleEngine(format!(
                "this engine speaks bridge protocol {found}, the app expects {BRIDGE_PROTOCOL}: reinstall the engine runtime or update MLXL3 Desktop"
            ))
            .into());
        }
    }
    Ok(Event {
        kind,
        request_id,
        payload,
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// Base64 PNG/JPEG/WebP images attached to a user message (vision models only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    /// OpenAI-style `{"type":"function","function":{"name","arguments"}}` calls made by an
    /// assistant message (tool loop history).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<Value>,
    /// Tool name of a `tool` result message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Message {
    pub fn text(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            images: vec![],
            tool_calls: vec![],
            name: None,
        }
    }
}

/// User-tunable sampling settings. Validated here so a bad value fails in the
/// UI before reaching the engine (the worker validates again).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Sampling {
    pub max_tokens: i64,
    pub temperature: f64,
    pub top_k: u32,
    pub top_p: f64,
    pub min_p: f64,
    pub repetition_penalty: f64,
    pub enable_thinking: Option<bool>,
    pub seed: Option<u64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            max_tokens: -1,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            enable_thinking: None,
            seed: None,
        }
    }
}

impl Sampling {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.max_tokens == -1 || self.max_tokens > 0,
            "max tokens must be -1 or positive"
        );
        ensure!(
            (0.0..=5.0).contains(&self.temperature),
            "temperature must be between 0 and 5"
        );
        ensure!(
            self.top_p > 0.0 && self.top_p <= 1.0,
            "top-p must be in (0, 1]"
        );
        ensure!((0.0..1.0).contains(&self.min_p), "min-p must be in [0, 1)");
        ensure!(
            (0.5..=3.0).contains(&self.repetition_penalty),
            "repetition penalty must be between 0.5 and 3"
        );
        ensure!(
            self.seed.is_none_or(|seed| seed < 1 << 63),
            "seed must be a non-negative 63-bit integer"
        );
        Ok(())
    }
}

pub fn generate_request(
    request_id: &str,
    messages: &[Message],
    sampling: &Sampling,
) -> Result<Vec<u8>> {
    generate_request_with_tools(request_id, messages, sampling, &[])
}

/// Longest request line the worker reads, newline excluded (`MAX_REQUEST_BYTES` in
/// `engines/exl3/mlxl3_exl3/protocol.py`). It refuses a longer line before parsing it, so its
/// error carries no request id and the turn waiting for that id would only end on its idle
/// timeout: refuse it here, where the error reaches the turn.
pub const MAX_REQUEST_BYTES: usize = 16 * 1024 * 1024;

/// Tools are OpenAI function definitions handed to the model's chat template.
pub const MAX_TOOLS: usize = 256;

pub fn generate_request_with_tools(
    request_id: &str,
    messages: &[Message],
    sampling: &Sampling,
    tools: &[Value],
) -> Result<Vec<u8>> {
    ensure!(tools.len() <= MAX_TOOLS, "at most {MAX_TOOLS} tools");
    ensure!(
        tools.iter().all(|tool| tool["function"]["name"]
            .as_str()
            .is_some_and(|n| !n.is_empty())),
        "every tool needs a function name"
    );
    ensure!(!request_id.is_empty(), "request id is empty");
    ensure!(!messages.is_empty(), "conversation is empty");
    ensure!(
        messages.last().is_some_and(|m| m.role != "assistant"),
        "the last message must not be from the assistant"
    );
    sampling.validate()?;
    let mut value = serde_json::to_value(sampling)?;
    let object = value
        .as_object_mut()
        .expect("sampling serializes to an object");
    if sampling.enable_thinking.is_none() {
        object.remove("enable_thinking");
    }
    if sampling.seed.is_none() {
        object.remove("seed");
    }
    object.insert("type".into(), "generate".into());
    object.insert("request_id".into(), request_id.into());
    object.insert("messages".into(), serde_json::to_value(messages)?);
    if !tools.is_empty() {
        object.insert("tools".into(), Value::Array(tools.to_vec()));
    }
    line(&value)
}

pub fn control_request(kind: &str, request_id: &str) -> Result<Vec<u8>> {
    ensure!(
        matches!(kind, "ping" | "cancel" | "shutdown"),
        "unknown control request {kind}"
    );
    line(&serde_json::json!({"type": kind, "request_id": request_id}))
}

fn line(value: &Value) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(value)?;
    debug_assert!(!bytes.contains(&b'\n'), "serde_json escapes newlines");
    ensure!(
        bytes.len() <= MAX_REQUEST_BYTES,
        "this request is {:.1} MiB and the engine accepts at most 16 MiB: remove large images or attached documents, or start a new conversation",
        bytes.len() as f64 / (1024.0 * 1024.0)
    );
    bytes.push(b'\n');
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_events() {
        let event = parse_event(br#"{"type":"delta","request_id":"r","text":"a\nb"}"#).unwrap();
        assert_eq!(
            (event.kind.as_str(), event.request_id.as_deref()),
            ("delta", Some("r"))
        );
        assert!(!event.is_terminal_for_request());
        assert!(
            parse_event(br#"{"type":"done","request_id":"r"}"#)
                .unwrap()
                .is_terminal_for_request()
        );
        assert!(
            !parse_event(br#"{"type":"error","request_id":""}"#)
                .unwrap()
                .is_terminal_for_request()
        );
        assert!(
            parse_event(br#"{"type":"error","fatal":true,"message":"x"}"#)
                .unwrap()
                .is_fatal()
        );
        assert!(parse_event(br#"{"type":"ready","bridge_protocol":1}"#).is_ok());
    }

    #[test]
    fn ready_reports_the_context_the_worker_allocated() {
        let limit = |line: &[u8]| parse_event(line).unwrap().ready_context_limit();
        assert_eq!(
            limit(br#"{"type":"ready","bridge_protocol":1,"context_limit":16384}"#),
            Some(16384)
        );
        assert_eq!(
            limit(br#"{"type":"ready","bridge_protocol":1,"context_limit":4294967295}"#),
            Some(u32::MAX)
        );
        for line in [
            &br#"{"type":"ready","bridge_protocol":1}"#[..],
            br#"{"type":"ready","bridge_protocol":1,"context_limit":0}"#,
            br#"{"type":"ready","bridge_protocol":1,"context_limit":-5}"#,
            br#"{"type":"ready","bridge_protocol":1,"context_limit":"8192"}"#,
            br#"{"type":"ready","bridge_protocol":1,"context_limit":4294967296}"#,
            br#"{"type":"done","request_id":"r","context_limit":8192}"#,
        ] {
            assert_eq!(limit(line), None, "{line:?}");
        }
    }

    #[test]
    fn request_lines_stop_at_the_worker_limit() {
        let messages = |padding: usize| {
            vec![
                Message::text("user", "a".repeat(padding)),
                Message::text("assistant", "x"),
                Message::text("user", "ok"),
            ]
        };
        let overhead = generate_request("r", &messages(0), &Sampling::default())
            .unwrap()
            .len()
            - 1;
        let fits = generate_request(
            "r",
            &messages(MAX_REQUEST_BYTES - overhead),
            &Sampling::default(),
        )
        .unwrap();
        assert_eq!(
            fits.len(),
            MAX_REQUEST_BYTES + 1,
            "body at the limit, plus the newline"
        );
        let error = generate_request(
            "r",
            &messages(MAX_REQUEST_BYTES - overhead + 1),
            &Sampling::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("16 MiB"), "{error}");
        // Escaped characters count as the worker sees them (JSON bytes, not text length).
        let quotes = generate_request(
            "r",
            &[Message::text("user", "\"".repeat(MAX_REQUEST_BYTES / 2))],
            &Sampling::default(),
        );
        assert!(quotes.is_err());
    }

    #[test]
    fn rejects_bad_events() {
        for line in [
            &b"not json"[..],
            b"[1]",
            b"{}",
            br#"{"type":3}"#,
            br#"{"type":"delta","request_id":1}"#,
            br#"{"type":"ready","bridge_protocol":2}"#,
            br#"{"type":"ready"}"#,
            b"\xff",
        ] {
            assert!(parse_event(line).is_err(), "{line:?}");
        }
    }

    #[test]
    fn only_a_bad_ready_is_an_incompatible_engine() {
        for line in [
            &br#"{"type":"ready","bridge_protocol":2}"#[..],
            br#"{"type":"ready"}"#,
            br#"{"type":"ready","bridge_protocol":"1"}"#,
            br#"{"type":"ready","bridge_protocol":1.5}"#,
            br#"{"type":"ready","bridge_protocol":null}"#,
        ] {
            let error = parse_event(line).unwrap_err();
            assert!(error.is::<IncompatibleEngine>(), "{line:?}");
        }
        for line in [
            &b"not json"[..],
            b"{}",
            br#"{"type":"delta","request_id":1}"#,
        ] {
            assert!(
                !parse_event(line).unwrap_err().is::<IncompatibleEngine>(),
                "{line:?}"
            );
        }
    }

    #[test]
    fn generate_request_shape() {
        let messages = vec![Message::text("user", "a\nb")];
        let bytes = generate_request("r1", &messages, &Sampling::default()).unwrap();
        assert_eq!(bytes.iter().filter(|b| **b == b'\n').count(), 1);
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["type"], "generate");
        assert_eq!(value["messages"][0]["content"], "a\nb");
        assert_eq!(value["max_tokens"], -1);
        assert!(value.get("enable_thinking").is_none());
        assert!(value.get("seed").is_none());
        assert!(value["messages"][0].get("images").is_none());
        let pictured = vec![Message {
            images: vec!["AAAA".into()],
            ..Message::text("user", "see")
        }];
        let seeded = Sampling {
            seed: Some(7),
            ..Sampling::default()
        };
        let value: Value =
            serde_json::from_slice(&generate_request("r", &pictured, &seeded).unwrap()).unwrap();
        assert_eq!(
            (
                value["seed"].as_u64(),
                value["messages"][0]["images"][0].as_str()
            ),
            (Some(7), Some("AAAA"))
        );
        let thinking = Sampling {
            enable_thinking: Some(false),
            ..Sampling::default()
        };
        let value: Value =
            serde_json::from_slice(&generate_request("r", &messages, &thinking).unwrap()).unwrap();
        assert_eq!(value["enable_thinking"], false);
        assert!(value.get("tools").is_none());
        let tool = serde_json::json!({"type":"function","function":{"name":"a.b","parameters":{}}});
        let history = vec![
            Message::text("user", "x"),
            Message {
                tool_calls: vec![
                    serde_json::json!({"type":"function","function":{"name":"a.b","arguments":{}}}),
                ],
                ..Message::text("assistant", "")
            },
            Message {
                name: Some("a.b".into()),
                ..Message::text("tool", "result")
            },
        ];
        let value: Value = serde_json::from_slice(
            &generate_request_with_tools("r", &history, &Sampling::default(), &[tool]).unwrap(),
        )
        .unwrap();
        assert_eq!(value["tools"][0]["function"]["name"], "a.b");
        assert_eq!(
            value["messages"][1]["tool_calls"][0]["function"]["name"],
            "a.b"
        );
        assert_eq!(value["messages"][2]["name"], "a.b");
        assert!(value["messages"][0].get("name").is_none());
        let unnamed = serde_json::json!({"type":"function","function":{}});
        assert!(
            generate_request_with_tools("r", &history, &Sampling::default(), &[unnamed]).is_err()
        );
    }

    #[test]
    fn generate_request_validation() {
        let user = vec![Message::text("user", "x")];
        let assistant = vec![Message::text("assistant", "x")];
        assert!(generate_request("", &user, &Sampling::default()).is_err());
        assert!(generate_request("r", &[], &Sampling::default()).is_err());
        assert!(generate_request("r", &assistant, &Sampling::default()).is_err());
        for bad in [
            Sampling {
                max_tokens: 0,
                ..Sampling::default()
            },
            Sampling {
                temperature: f64::NAN,
                ..Sampling::default()
            },
            Sampling {
                temperature: 5.5,
                ..Sampling::default()
            },
            Sampling {
                top_p: 0.0,
                ..Sampling::default()
            },
            Sampling {
                seed: Some(1 << 63),
                ..Sampling::default()
            },
            Sampling {
                min_p: 1.0,
                ..Sampling::default()
            },
            Sampling {
                repetition_penalty: f64::INFINITY,
                ..Sampling::default()
            },
        ] {
            assert!(generate_request("r", &user, &bad).is_err(), "{bad:?}");
        }
        assert!(control_request("pause", "r").is_err());
        assert_eq!(
            control_request("cancel", "r").unwrap(),
            b"{\"request_id\":\"r\",\"type\":\"cancel\"}\n"
        );
    }
}
