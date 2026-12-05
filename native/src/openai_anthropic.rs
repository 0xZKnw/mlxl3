//! SERVER-2026-12-03-ANTHROPIC: the Anthropic Messages API (`POST /v1/messages`) over the same
//! resident bridge, so tools written for it (Claude Code with `ANTHROPIC_BASE_URL`, the Anthropic
//! SDKs) can use a local model. Requests are translated to the Chat Completions shape and go
//! through the same validation (`bridge_request`); answers are encoded back.

use super::{Ctx, Output};
use mlxl3_native::GenerationStopReason;
use serde_json::{Map, Value, json};

/// Top-level request fields this endpoint reads, or knows to have no effect on the answer.
const KNOWN: &[&str] = &[
    "model",
    "messages",
    "system",
    "max_tokens",
    "stop_sequences",
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "tools",
    "tool_choice",
    "thinking",
    "metadata",
    "service_tier",
    "context_management",
    "output_config",
];

/// Whether the request asks for thinking blocks without their text (`thinking.display:
/// "omitted"`, as Claude Code sends): the blocks are kept, empty.
pub(super) fn omits_thinking(input: &Value) -> bool {
    input["thinking"]["display"] == "omitted"
}

/// The Chat Completions request equivalent to an Anthropic Messages request. Fields outside
/// [`KNOWN`] are rejected, as is any content this server cannot honour.
pub(super) fn translate(input: &Value, model: &str) -> Result<Value, String> {
    let object = input.as_object().ok_or("request must be an object")?;
    if let Some(key) = object.keys().find(|key| !KNOWN.contains(&key.as_str())) {
        return Err(format!("{key} is not supported by MLXL3"));
    }
    if object
        .get("model")
        .is_some_and(|value| !value.is_null() && !value.is_string())
    {
        return Err("model must be a string".into());
    }
    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    let mut messages = Vec::new();
    match object.get("system") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => {
            if !text.is_empty() {
                messages.push(json!({"role":"system","content":text}));
            }
        }
        Some(Value::Array(blocks)) => {
            let text = blocks
                .iter()
                .map(
                    |block| match (block["type"].as_str(), block["text"].as_str()) {
                        (Some("text"), Some(text)) => Ok(text),
                        _ => Err("system blocks must be text".to_string()),
                    },
                )
                .collect::<Result<Vec<_>, _>>()?
                .join("\n\n");
            if !text.is_empty() {
                messages.push(json!({"role":"system","content":text}));
            }
        }
        Some(_) => return Err("system must be a string or an array of text blocks".into()),
    }
    let raw = object
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("messages must be an array")?;
    for message in raw {
        match message["role"].as_str() {
            Some("user") => user_message(&message["content"], &mut messages)?,
            Some("assistant") => messages.push(assistant_message(&message["content"])?),
            Some("system") => system_message(&message["content"], &mut messages)?,
            _ => return Err("message role must be user, assistant or system".into()),
        }
    }
    out.insert("messages".into(), Value::Array(messages));
    for (from, to) in [
        ("max_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("stream", "stream"),
    ] {
        if let Some(value) = object.get(from).filter(|value| !value.is_null()) {
            out.insert(to.into(), value.clone());
        }
    }
    match object.get("stop_sequences") {
        None | Some(Value::Null) => {}
        Some(Value::Array(stops)) => {
            out.insert("stop".into(), Value::Array(stops.clone()));
        }
        Some(_) => return Err("stop_sequences must be an array of strings".into()),
    }
    if let Some(tools) = object.get("tools").filter(|value| !value.is_null()) {
        let tools = tools.as_array().ok_or("tools must be an array")?;
        let mut functions = Vec::new();
        for tool in tools {
            // Server tools (web search, code execution…) run on Anthropic's side: none here.
            if tool.get("input_schema").is_none() {
                let name = tool["name"].as_str().unwrap_or("?");
                eprintln!("MLXL3 /v1/messages: server tool {name:?} is not available; skipped");
                continue;
            }
            if tool
                .get("type")
                .is_some_and(|kind| !kind.is_null() && kind != "custom")
            {
                return Err("only custom tools are supported by MLXL3".into());
            }
            let mut function = json!({
                "name": tool["name"].clone(),
                "parameters": tool["input_schema"].clone(),
            });
            if let Some(description) = tool.get("description").filter(|value| !value.is_null()) {
                function["description"] = description.clone();
            }
            functions.push(json!({"type":"function","function":function}));
        }
        if !functions.is_empty() {
            out.insert("tools".into(), Value::Array(functions));
        }
    }
    if let Some(choice) = object.get("tool_choice").filter(|value| !value.is_null()) {
        match choice["type"].as_str() {
            Some("auto") => {}
            Some("none") => {
                out.insert("tool_choice".into(), json!("none"));
            }
            // Nothing in the engine can force a call: the model is offered the tools and decides.
            Some("any" | "tool") => {
                eprintln!(
                    "MLXL3 /v1/messages: tool_choice {:?} cannot be forced; the model chooses",
                    choice["type"]
                );
            }
            _ => return Err("Invalid tool_choice".into()),
        }
        match choice.get("disable_parallel_tool_use") {
            None | Some(Value::Null) => {}
            Some(Value::Bool(disabled)) => {
                out.insert("parallel_tool_calls".into(), json!(!disabled));
            }
            Some(_) => return Err("disable_parallel_tool_use must be a boolean".into()),
        }
    }
    if let Some(thinking) = object.get("thinking").filter(|value| !value.is_null()) {
        match thinking["type"].as_str() {
            Some("disabled") => {
                out.insert("reasoning_effort".into(), json!("none"));
            }
            // The model thinks as its chat template does by default; budgets are not enforced.
            Some("enabled" | "adaptive") => {}
            _ => return Err("Invalid thinking configuration".into()),
        }
        if !matches!(thinking.get("display"), None | Some(Value::Null))
            && !matches!(thinking["display"].as_str(), Some("summarized" | "omitted"))
        {
            return Err("thinking.display must be \"summarized\" or \"omitted\"".into());
        }
    }
    if let Some(config) = object.get("output_config").filter(|value| !value.is_null()) {
        let config = config
            .as_object()
            .ok_or("output_config must be an object")?;
        for (key, value) in config {
            match (key.as_str(), value) {
                (_, Value::Null) => {}
                // Effort levels are Claude's; the local model thinks as its template does.
                ("effort", Value::String(level))
                    if matches!(level.as_str(), "low" | "medium" | "high" | "xhigh" | "max") => {}
                ("effort", _) => return Err("Invalid output_config.effort".into()),
                ("format", format) => {
                    if format["type"] != "json_schema" || !format["schema"].is_object() {
                        return Err(
                            "output_config.format must be {\"type\":\"json_schema\",\"schema\":{…}}"
                                .into(),
                        );
                    }
                    out.insert(
                        "response_format".into(),
                        json!({"type":"json_schema",
                            "json_schema":{"name":"output","schema":format["schema"],"strict":true}}),
                    );
                }
                (key, _) => return Err(format!("output_config.{key} is not supported by MLXL3")),
            }
        }
    }
    Ok(Value::Object(out))
}

/// A system message inside `messages` (Claude Code sends them between turns). Chat templates
/// take a system message only first, so one at the start joins the system prompt and a later
/// one joins the user turn it follows, or starts one.
fn system_message(content: &Value, messages: &mut Vec<Value>) -> Result<(), String> {
    let text = plain_text(content, "system message")?;
    if text.is_empty() {
        return Ok(());
    }
    if messages.iter().all(|message| message["role"] == "system") {
        match messages.first_mut() {
            Some(first) => {
                let joined = format!("{}\n\n{text}", first["content"].as_str().unwrap_or(""));
                first["content"] = json!(joined);
            }
            None => messages.push(json!({"role":"system","content":text})),
        }
        return Ok(());
    }
    match messages.last_mut() {
        Some(last) if last["role"] == "user" => match &mut last["content"] {
            Value::String(existing) => {
                existing.push_str("\n\n");
                existing.push_str(&text);
            }
            Value::Array(parts) => parts.push(json!({"type":"text","text":text})),
            other => *other = json!(text),
        },
        _ => messages.push(json!({"role":"user","content":text})),
    }
    Ok(())
}

/// The text of a content value: a string, or text blocks (other blocks are refused).
fn plain_text(content: &Value, what: &str) -> Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(blocks) => blocks
            .iter()
            .map(|block| match block["type"].as_str() {
                Some("text") => block["text"]
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("{what} text block without text")),
                // A picture in a tool result: the bridge carries tool results as text.
                Some("image") => Ok("[image omitted]".into()),
                _ => Err(format!("unsupported block in {what}")),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|parts| parts.join("\n")),
        _ => Err(format!("{what} must be a string or an array of blocks")),
    }
}

/// An Anthropic image block as a Chat Completions `image_url` part (local data only).
fn image_part(block: &Value) -> Result<Value, String> {
    let source = &block["source"];
    match source["type"].as_str() {
        Some("base64") => {
            let media = source["media_type"]
                .as_str()
                .filter(|media| media.starts_with("image/"))
                .ok_or("image media_type must be an image type")?;
            let data = source["data"].as_str().ok_or("image data is missing")?;
            Ok(
                json!({"type":"image_url","image_url":{"url":format!("data:{media};base64,{data}")}}),
            )
        }
        _ => Err("only base64 images are supported by MLXL3".into()),
    }
}

/// A user turn: its tool results become `tool` messages (in order), the rest one user message.
fn user_message(content: &Value, messages: &mut Vec<Value>) -> Result<(), String> {
    let blocks = match content {
        Value::String(text) => {
            messages.push(json!({"role":"user","content":text}));
            return Ok(());
        }
        Value::Array(blocks) => blocks,
        _ => return Err("message content must be a string or an array of blocks".into()),
    };
    let mut parts = Vec::new();
    for block in blocks {
        match block["type"].as_str() {
            Some("text") => parts.push(json!({"type":"text","text":block["text"]
                .as_str().ok_or("text block without text")?})),
            Some("image") => parts.push(image_part(block)?),
            Some("document") => match block["source"]["type"].as_str() {
                Some("text") => parts.push(json!({"type":"text","text":block["source"]["data"]
                    .as_str().ok_or("document without text")?})),
                _ => return Err("only text documents are supported by MLXL3".into()),
            },
            Some("tool_result") => {
                let id = block["tool_use_id"]
                    .as_str()
                    .ok_or("tool_result requires tool_use_id")?;
                let mut text = plain_text(&block["content"], "tool_result")?;
                if block["is_error"] == true {
                    text = format!("Error: {text}");
                }
                messages.push(json!({"role":"tool","tool_call_id":id,"content":text}));
            }
            _ => return Err("unsupported content block in a user message".into()),
        }
    }
    if parts.is_empty() {
        return Ok(());
    }
    let content = if parts.iter().all(|part| part["type"] == "text") {
        json!(
            parts
                .iter()
                .filter_map(|part| part["text"].as_str())
                .collect::<Vec<_>>()
                .join("\n")
        )
    } else {
        Value::Array(parts)
    };
    messages.push(json!({"role":"user","content":content}));
    Ok(())
}

/// An assistant turn: its text, its thinking (as `reasoning_content`) and its tool calls.
fn assistant_message(content: &Value) -> Result<Value, String> {
    let blocks = match content {
        Value::String(text) => return Ok(json!({"role":"assistant","content":text})),
        Value::Array(blocks) => blocks,
        _ => return Err("message content must be a string or an array of blocks".into()),
    };
    let mut text = String::new();
    let mut thinking = String::new();
    let mut calls = Vec::new();
    for block in blocks {
        match block["type"].as_str() {
            Some("text") => text.push_str(block["text"].as_str().ok_or("text block without text")?),
            Some("thinking") => {
                thinking.push_str(block["thinking"].as_str().unwrap_or_default());
            }
            Some("redacted_thinking") => {}
            Some("tool_use") => {
                let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                calls.push(json!({"id":block["id"].clone(),"type":"function",
                    "function":{"name":block["name"].clone(),"arguments":input}}));
            }
            _ => return Err("unsupported content block in an assistant message".into()),
        }
    }
    let mut message = json!({"role":"assistant","content":text});
    if !thinking.is_empty() {
        message["reasoning_content"] = json!(thinking);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    Ok(message)
}

/// Anthropic tool-use ids for the bridge's calls.
fn tool_id(call: &Value) -> String {
    let id = call["id"].as_str().unwrap_or_default();
    format!("toolu_{}", id.strip_prefix("call_").unwrap_or(id))
}

fn tool_input(call: &Value) -> Value {
    call["function"]["arguments"]
        .as_str()
        .and_then(|text| serde_json::from_str(text).ok())
        .unwrap_or_else(|| json!({}))
}

pub(super) fn stop_reason(output: &Output) -> &'static str {
    if !output.tool_calls.is_empty() {
        "tool_use"
    } else if output.stop_sequence.is_some() {
        "stop_sequence"
    } else {
        match output.reason {
            GenerationStopReason::Eos => "end_turn",
            GenerationStopReason::MaxTokens | GenerationStopReason::ContextFull => "max_tokens",
        }
    }
}

fn usage(output: &Output) -> Value {
    json!({"input_tokens":output.stats.prompt.saturating_sub(output.stats.cached),
        "cache_read_input_tokens":output.stats.cached,
        "cache_creation_input_tokens":0,
        "output_tokens":output.stats.completion})
}

/// The non-streamed response.
pub(super) fn message(ctx: &Ctx, output: &Output, omit_thinking: bool) -> Value {
    let mut content = Vec::new();
    if !output.thinking.is_empty() {
        let thinking = if omit_thinking { "" } else { &output.thinking };
        content.push(json!({"type":"thinking","thinking":thinking,"signature":""}));
    }
    if !output.answer.is_empty() || output.tool_calls.is_empty() {
        content.push(json!({"type":"text","text":output.answer}));
    }
    for call in &output.tool_calls {
        content.push(json!({"type":"tool_use","id":tool_id(call),
            "name":call["function"]["name"],"input":tool_input(call)}));
    }
    json!({"id":ctx.id,"type":"message","role":"assistant","model":ctx.model,
        "content":content,"stop_reason":stop_reason(output),
        "stop_sequence":output.stop_sequence,"usage":usage(output)})
}

/// The error body of this API.
pub(super) fn error_body(status: hyper::StatusCode, message: &str) -> Value {
    let kind = match status.as_u16() {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 => "overloaded_error",
        400..=499 => "invalid_request_error",
        _ => "api_error",
    };
    json!({"type":"error","error":{"type":kind,"message":message}})
}

/// Server-sent events of one streamed message: blocks open and close as the phase changes.
#[derive(Default)]
pub(super) struct Stream {
    /// The open block: its index and whether it holds thinking.
    open: Option<(usize, bool)>,
    next: usize,
    /// Thinking blocks are sent empty (`thinking.display: "omitted"`).
    pub(super) omit_thinking: bool,
}

fn event(kind: &str, data: Value) -> String {
    format!("event: {kind}\ndata: {data}\n\n")
}

impl Stream {
    pub(super) fn new(omit_thinking: bool) -> Self {
        Self {
            omit_thinking,
            ..Self::default()
        }
    }

    pub(super) fn start(&mut self, ctx: &Ctx) -> String {
        event(
            "message_start",
            json!({"type":"message_start","message":{"id":ctx.id,"type":"message","role":"assistant",
                "model":ctx.model,"content":[],"stop_reason":null,"stop_sequence":null,
                "usage":{"input_tokens":0,"output_tokens":0}}}),
        )
    }

    fn close(&mut self) -> String {
        match self.open.take() {
            Some((index, _)) => event(
                "content_block_stop",
                json!({"type":"content_block_stop","index":index}),
            ),
            None => String::new(),
        }
    }

    fn open(&mut self, block: Value, thinking: bool) -> String {
        let index = self.next;
        self.next += 1;
        self.open = Some((index, thinking));
        event(
            "content_block_start",
            json!({"type":"content_block_start","index":index,"content_block":block}),
        )
    }

    pub(super) fn delta(&mut self, text: &str, thinking: bool) -> String {
        if text.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        if self.open.is_none_or(|(_, open)| open != thinking) {
            out += &self.close();
            out += &self.open(
                if thinking {
                    json!({"type":"thinking","thinking":"","signature":""})
                } else {
                    json!({"type":"text","text":""})
                },
                thinking,
            );
        }
        if thinking && self.omit_thinking {
            return out;
        }
        let index = self.open.map_or(0, |(index, _)| index);
        let delta = if thinking {
            json!({"type":"thinking_delta","thinking":text})
        } else {
            json!({"type":"text_delta","text":text})
        };
        out += &event(
            "content_block_delta",
            json!({"type":"content_block_delta","index":index,"delta":delta}),
        );
        out
    }

    /// AGENT-2026-12-05-PI-TOOLCALL-TIMEOUT: a sign of life while the engine reads the prompt
    /// or writes a call (Anthropic streams carry `ping` events; clients ignore them).
    pub(super) fn ping() -> String {
        event("ping", json!({"type":"ping"}))
    }

    pub(super) fn tool_calls(&mut self, calls: &[Value]) -> String {
        let mut out = self.close();
        for call in calls {
            out += &self.open(
                json!({"type":"tool_use","id":tool_id(call),"name":call["function"]["name"],"input":{}}),
                false,
            );
            let index = self.open.map_or(0, |(index, _)| index);
            out += &event(
                "content_block_delta",
                json!({"type":"content_block_delta","index":index,
                "delta":{"type":"input_json_delta","partial_json":tool_input(call).to_string()}}),
            );
            out += &self.close();
        }
        out
    }

    pub(super) fn finish(&mut self, output: &Output) -> String {
        let mut out = self.close();
        if self.next == 0 {
            // Every message has at least one block, even an empty answer.
            out += &self.open(json!({"type":"text","text":""}), false);
            out += &self.close();
        }
        out += &event(
            "message_delta",
            json!({"type":"message_delta","delta":{"stop_reason":stop_reason(output),
                "stop_sequence":output.stop_sequence},"usage":usage(output)}),
        );
        out += &event("message_stop", json!({"type":"message_stop"}));
        out
    }

    pub(super) fn failure(&mut self, message: &str) -> String {
        event(
            "error",
            error_body(hyper::StatusCode::INTERNAL_SERVER_ERROR, message),
        )
    }
}

#[cfg(test)]
mod system_message_tests {
    use super::*;

    fn roles_and_contents(input: Value) -> Vec<(String, Value)> {
        translate(&input, "m").unwrap()["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| (m["role"].as_str().unwrap().to_owned(), m["content"].clone()))
            .collect()
    }

    #[test]
    fn system_messages_join_the_system_prompt_or_the_neighbouring_user_turn() {
        // leading: joins the system prompt, or becomes it
        assert_eq!(
            roles_and_contents(json!({"system":"S","messages":[
                {"role":"system","content":"T"},{"role":"user","content":"u"}]})),
            [
                ("system".into(), json!("S\n\nT")),
                ("user".into(), json!("u"))
            ]
        );
        assert_eq!(
            roles_and_contents(json!({"messages":[{"role":"system","content":"T"},
                {"role":"user","content":"u"}]})),
            [("system".into(), json!("T")), ("user".into(), json!("u"))]
        );
        // after a string user turn: appended to it
        assert_eq!(
            roles_and_contents(json!({"messages":[{"role":"user","content":"u"},
                {"role":"system","content":[{"type":"text","text":"T"}]}]})),
            [("user".into(), json!("u\n\nT"))]
        );
        // after an assistant turn: a user turn of its own; empty ones vanish
        assert_eq!(
            roles_and_contents(json!({"messages":[{"role":"user","content":"u"},
                {"role":"assistant","content":"a"},{"role":"system","content":"T"},
                {"role":"system","content":""}]}))
            .iter()
            .map(|(role, _)| role.as_str())
            .collect::<Vec<_>>(),
            ["user", "assistant", "user"]
        );
        // still only text
        assert!(
            translate(
                &json!({"messages":[{"role":"system","content":[{"type":"tool_use"}]}]}),
                "m"
            )
            .is_err()
        );
        assert!(
            translate(
                &json!({"messages":[{"role":"developer","content":"x"}]}),
                "m"
            )
            .is_err()
        );
    }
}
