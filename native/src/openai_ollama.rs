//! SERVER-2026-12-03-OLLAMA: the Ollama HTTP API (`/api/chat`, `/api/generate`, `/api/tags`,
//! `/api/show`, `/api/ps`, `/api/version`) over the same resident bridge, so apps that only speak
//! to Ollama (Open WebUI, editor and note plugins…) can use the served model. Requests are
//! translated to the Chat Completions shape and go through the same validation.

use super::{Ctx, Output};
use mlxl3_native::GenerationStopReason;
use serde_json::{Map, Value, json};

/// The Ollama API level these endpoints follow; clients compare it before using newer fields.
pub(super) const API_VERSION: &str = "0.13.0";

/// Runtime knobs of Ollama's own scheduler and loader: no effect on the answer here.
const IGNORED_OPTIONS: &[&str] = &[
    "num_ctx",
    "num_batch",
    "num_gpu",
    "main_gpu",
    "num_thread",
    "num_keep",
    "use_mmap",
    "use_mlock",
    "numa",
    "low_vram",
    "vocab_only",
    "f16_kv",
    "logits_all",
    "repeat_last_n",
    "penalize_newline",
    "mirostat_tau",
    "mirostat_eta",
];

/// Sampling options MLXL3 does not have, accepted only at the value that turns them off.
const NEUTRAL_OPTIONS: &[(&str, f64)] = &[
    ("min_p", 0.0),
    ("typical_p", 1.0),
    ("tfs_z", 1.0),
    ("mirostat", 0.0),
];

const CHAT_FIELDS: &[&str] = &[
    "model",
    "messages",
    "tools",
    "format",
    "options",
    "stream",
    "think",
    "keep_alive",
];

const GENERATE_FIELDS: &[&str] = &[
    "model",
    "prompt",
    "suffix",
    "system",
    "images",
    "format",
    "options",
    "stream",
    "think",
    "keep_alive",
    "raw",
    "context",
    "template",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Endpoint {
    Chat,
    Generate,
}

fn check_fields(object: &Map<String, Value>, known: &[&str]) -> Result<(), String> {
    match object.keys().find(|key| !known.contains(&key.as_str())) {
        Some(key) => Err(format!("{key} is not supported by MLXL3")),
        None => Ok(()),
    }
}

/// The media type of base64 image data, from its first bytes.
fn image_media(data: &str) -> &'static str {
    if data.starts_with("/9j/") {
        "image/jpeg"
    } else if data.starts_with("R0lGOD") {
        "image/gif"
    } else if data.starts_with("UklGR") {
        "image/webp"
    } else {
        "image/png"
    }
}

/// A message's content with its base64 `images` as Chat Completions parts.
fn content_with_images(text: &str, images: Option<&Value>) -> Result<Value, String> {
    let images = match images {
        None | Some(Value::Null) => return Ok(json!(text)),
        Some(Value::Array(images)) if images.is_empty() => return Ok(json!(text)),
        Some(Value::Array(images)) => images,
        Some(_) => return Err("images must be an array of base64 strings".into()),
    };
    let mut parts = vec![json!({"type":"text","text":text})];
    for image in images {
        let data = image.as_str().ok_or("images must be base64 strings")?;
        let data = data
            .split_once("base64,")
            .map_or(data, |(_, data)| data)
            .trim();
        parts.push(json!({"type":"image_url",
            "image_url":{"url":format!("data:{};base64,{data}", image_media(data))}}));
    }
    Ok(Value::Array(parts))
}

fn chat_messages(raw: &Value) -> Result<Vec<Value>, String> {
    let raw = raw.as_array().ok_or("messages must be an array")?;
    let mut call = 0usize;
    raw.iter()
        .map(|message| {
            let role = message["role"].as_str().ok_or("message role is missing")?;
            let text = match &message["content"] {
                Value::Null => "",
                Value::String(text) => text,
                _ => return Err("message content must be a string".to_string()),
            };
            let mut converted = json!({"role":role,
                "content":content_with_images(text, message.get("images"))?});
            match role {
                "system" | "user" => {}
                "assistant" => {
                    if let Some(thinking) = message["thinking"].as_str().filter(|t| !t.is_empty()) {
                        converted["reasoning_content"] = json!(thinking);
                    }
                    if let Some(calls) = message["tool_calls"].as_array().filter(|c| !c.is_empty())
                    {
                        let calls = calls
                            .iter()
                            .map(|entry| {
                                call += 1;
                                let id = entry["id"]
                                    .as_str()
                                    .map_or_else(|| format!("call_ollama_{call}"), str::to_owned);
                                json!({"id":id,"type":"function","function":{
                                    "name":entry["function"]["name"].clone(),
                                    "arguments":entry["function"]["arguments"].clone()}})
                            })
                            .collect();
                        converted["tool_calls"] = Value::Array(calls);
                    }
                }
                "tool" => {
                    if let Some(name) = message["tool_name"]
                        .as_str()
                        .or_else(|| message["name"].as_str())
                    {
                        converted["name"] = json!(name);
                    }
                    if let Some(id) = message["tool_call_id"].as_str() {
                        converted["tool_call_id"] = json!(id);
                    }
                }
                _ => return Err(format!("unsupported message role {role:?}")),
            }
            Ok(converted)
        })
        .collect()
}

/// Copies Ollama `options` into a Chat Completions request.
fn apply_options(options: Option<&Value>, out: &mut Map<String, Value>) -> Result<(), String> {
    let options = match options {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Object(options)) => options,
        Some(_) => return Err("options must be an object".into()),
    };
    for (key, value) in options {
        if value.is_null() || IGNORED_OPTIONS.contains(&key.as_str()) {
            continue;
        }
        if let Some((_, neutral)) = NEUTRAL_OPTIONS.iter().find(|(name, _)| name == key) {
            if value.as_f64() != Some(*neutral) {
                return Err(format!("options.{key} is not supported by MLXL3"));
            }
            continue;
        }
        match key.as_str() {
            "temperature" | "top_k" | "top_p" | "presence_penalty" | "frequency_penalty"
            | "seed" => {
                out.insert(key.clone(), value.clone());
            }
            "repeat_penalty" => {
                out.insert("repetition_penalty".into(), value.clone());
            }
            "stop" => {
                out.insert("stop".into(), value.clone());
            }
            "num_predict" => match value.as_i64() {
                // -1: until the end; -2: until the context is full. Both are the default here.
                Some(-1 | -2) => {}
                Some(n) if n > 0 => {
                    out.insert("max_tokens".into(), json!(n));
                }
                _ => return Err("options.num_predict must be positive, -1 or -2".into()),
            },
            _ => return Err(format!("options.{key} is not supported by MLXL3")),
        }
    }
    Ok(())
}

fn apply_common(object: &Map<String, Value>, out: &mut Map<String, Value>) -> Result<(), String> {
    // Ollama streams unless told not to.
    let stream = match object.get("stream") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(stream)) => *stream,
        Some(_) => return Err("stream must be a boolean".into()),
    };
    out.insert("stream".into(), json!(stream));
    match object.get("format") {
        None | Some(Value::Null) => {}
        Some(Value::String(format)) if format.is_empty() => {}
        Some(Value::String(format)) if format == "json" => {
            out.insert("response_format".into(), json!({"type":"json_object"}));
        }
        Some(schema @ Value::Object(_)) => {
            out.insert(
                "response_format".into(),
                json!({"type":"json_schema","json_schema":{"schema":schema}}),
            );
        }
        Some(_) => return Err("format must be \"json\" or a JSON schema".into()),
    }
    match object.get("think") {
        None | Some(Value::Null) | Some(Value::Bool(true)) => {}
        Some(Value::Bool(false)) => {
            out.insert("reasoning_effort".into(), json!("none"));
        }
        Some(Value::String(level)) => {
            out.insert("reasoning_effort".into(), json!(level));
        }
        Some(_) => return Err("think must be a boolean or a level".into()),
    }
    apply_options(object.get("options"), out)
}

/// The Chat Completions request equivalent to `/api/chat`.
pub(super) fn translate_chat(input: &Value, model: &str) -> Result<Value, String> {
    let object = input.as_object().ok_or("request must be an object")?;
    check_fields(object, CHAT_FIELDS)?;
    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    out.insert(
        "messages".into(),
        Value::Array(chat_messages(
            object.get("messages").unwrap_or(&Value::Null),
        )?),
    );
    if let Some(tools) = object.get("tools").filter(|value| !value.is_null()) {
        out.insert("tools".into(), tools.clone());
    }
    apply_common(object, &mut out)?;
    Ok(Value::Object(out))
}

/// The Chat Completions request equivalent to `/api/generate`, or None for the empty prompt
/// Ollama clients send to load a model (it is already loaded).
pub(super) fn translate_generate(input: &Value, model: &str) -> Result<Option<Value>, String> {
    let object = input.as_object().ok_or("request must be an object")?;
    check_fields(object, GENERATE_FIELDS)?;
    if object.get("raw") == Some(&json!(true)) {
        return Err("raw prompts are not supported by MLXL3".into());
    }
    for key in ["suffix", "template"] {
        if object
            .get(key)
            .is_some_and(|value| !value.is_null() && value != "")
        {
            return Err(format!("{key} is not supported by MLXL3"));
        }
    }
    if object
        .get("context")
        .is_some_and(|value| !value.is_null() && value != &json!([]))
    {
        return Err("context is not supported by MLXL3; use /api/chat".into());
    }
    let prompt = match object.get("prompt") {
        None | Some(Value::Null) => "",
        Some(Value::String(prompt)) => prompt,
        Some(_) => return Err("prompt must be a string".into()),
    };
    let images = object.get("images");
    if prompt.is_empty() && images.is_none_or(|images| images.as_array().is_none_or(Vec::is_empty))
    {
        return Ok(None);
    }
    let mut messages = Vec::new();
    if let Some(system) = object
        .get("system")
        .and_then(Value::as_str)
        .filter(|system| !system.is_empty())
    {
        messages.push(json!({"role":"system","content":system}));
    }
    messages.push(json!({"role":"user","content":content_with_images(prompt, images)?}));
    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    out.insert("messages".into(), Value::Array(messages));
    apply_common(object, &mut out)?;
    Ok(Some(Value::Object(out)))
}

/// RFC 3339 time of `created` (Unix seconds).
pub(super) fn timestamp(created: u64) -> String {
    time::OffsetDateTime::from_unix_timestamp(created as i64)
        .ok()
        .and_then(|time| {
            time.format(&time::format_description::well_known::Rfc3339)
                .ok()
        })
        .unwrap_or_else(|| "1970-01-01T00:00:00Z".into())
}

fn nanos(seconds: f64) -> u64 {
    if seconds.is_finite() && seconds > 0.0 {
        (seconds * 1e9).min(u64::MAX as f64) as u64
    } else {
        0
    }
}

pub(super) fn done_reason(output: &Output) -> &'static str {
    match output.reason {
        _ if !output.tool_calls.is_empty() || output.stop_sequence.is_some() => "stop",
        GenerationStopReason::Eos => "stop",
        GenerationStopReason::MaxTokens | GenerationStopReason::ContextFull => "length",
    }
}

fn ollama_calls(calls: &[Value]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|call| {
                let arguments = call["function"]["arguments"]
                    .as_str()
                    .and_then(|text| serde_json::from_str(text).ok())
                    .unwrap_or_else(|| json!({}));
                json!({"function":{"name":call["function"]["name"],"arguments":arguments}})
            })
            .collect(),
    )
}

/// The final object of a reply, streamed or not, with its counters and durations.
fn done(ctx: &Ctx, endpoint: Endpoint, output: &Output, whole: bool) -> Value {
    let mut value = json!({"model":ctx.model,"created_at":timestamp(ctx.created),"done":true,
        "done_reason":done_reason(output),
        "total_duration":nanos(ctx.started.elapsed().as_secs_f64()),
        "load_duration":0,
        "prompt_eval_count":output.stats.prompt,
        "prompt_eval_duration":nanos(output.stats.prefill_seconds),
        "eval_count":output.stats.completion,
        "eval_duration":nanos(output.stats.decode_seconds)});
    let (answer, thinking) = if whole {
        (output.answer.as_str(), output.thinking.as_str())
    } else {
        ("", "")
    };
    match endpoint {
        Endpoint::Chat => {
            let mut message = json!({"role":"assistant","content":answer});
            if !thinking.is_empty() {
                message["thinking"] = json!(thinking);
            }
            if whole && !output.tool_calls.is_empty() {
                message["tool_calls"] = ollama_calls(&output.tool_calls);
            }
            value["message"] = message;
        }
        Endpoint::Generate => {
            value["response"] = json!(answer);
            if !thinking.is_empty() {
                value["thinking"] = json!(thinking);
            }
        }
    }
    value
}

/// The non-streamed reply.
pub(super) fn reply(ctx: &Ctx, endpoint: Endpoint, output: &Output) -> Value {
    done(ctx, endpoint, output, true)
}

/// The reply to the empty `/api/generate` that loads a model.
pub(super) fn loaded(ctx: &Ctx) -> Value {
    json!({"model":ctx.model,"created_at":timestamp(ctx.created),"response":"","done":true,
        "done_reason":"load"})
}

/// Newline-delimited JSON objects of one streamed reply.
pub(super) struct Stream {
    pub(super) endpoint: Endpoint,
}

impl Stream {
    pub(super) fn delta(&mut self, ctx: &Ctx, text: &str, thinking: bool) -> String {
        if text.is_empty() {
            return String::new();
        }
        let field = if thinking { "thinking" } else { "content" };
        let value = match self.endpoint {
            Endpoint::Chat => json!({"model":ctx.model,"created_at":timestamp(ctx.created),
                "message":{"role":"assistant","content":"",field:text},"done":false}),
            Endpoint::Generate => {
                let field = if thinking { "thinking" } else { "response" };
                json!({"model":ctx.model,"created_at":timestamp(ctx.created),
                    "response":"",field:text,"done":false})
            }
        };
        format!("{value}\n")
    }

    pub(super) fn tool_calls(&mut self, ctx: &Ctx, calls: &[Value]) -> String {
        match self.endpoint {
            Endpoint::Chat => format!(
                "{}\n",
                json!({"model":ctx.model,"created_at":timestamp(ctx.created),
                "message":{"role":"assistant","content":"","tool_calls":ollama_calls(calls)},"done":false})
            ),
            Endpoint::Generate => String::new(),
        }
    }

    pub(super) fn finish(&mut self, ctx: &Ctx, output: &Output) -> String {
        format!("{}\n", done(ctx, self.endpoint, output, false))
    }

    pub(super) fn failure(&mut self, message: &str) -> String {
        format!("{}\n", json!({"error":message}))
    }
}

/// `GET /api/tags` and `GET /api/ps`: the one model this server runs.
pub(super) fn model_list(model: &str, bridge: &Value, running: bool) -> Value {
    let mut entry = json!({"name":model,"model":model,"size":0,
        "digest":"","details":details(bridge)});
    if running {
        entry["expires_at"] = json!("2999-01-01T00:00:00Z");
        entry["size_vram"] = json!(0);
    } else {
        entry["modified_at"] = json!(timestamp(0));
    }
    json!({"models":[entry]})
}

fn details(bridge: &Value) -> Value {
    json!({"format":"exl3","family":bridge["backend"].as_str().unwrap_or("mlxl3"),
        "families":null,"parameter_size":"","quantization_level":"EXL3"})
}

/// `POST /api/show`: what clients read to decide what they may send.
pub(super) fn show(model: &str, bridge: &Value) -> Value {
    if bridge["chat_supported"] == false {
        let context = bridge["context_limit"].as_u64();
        return json!({"modelfile":"","parameters":"","template":"","license":"",
            "details":details(bridge),
            "model_info":{"general.architecture":"mlxl3","general.name":model,
                "mlxl3.context_length":context,
                "mlxl3.embedding_length":bridge["embedding_dimensions"]},
            "capabilities":["embedding"],
            "modified_at":timestamp(0)});
    }
    let mut capabilities = vec!["completion", "tools"];
    if bridge["images_supported"] == true {
        capabilities.push("vision");
    }
    if bridge[super::REASONING_EFFORT_TEMPLATE_LEVELS]
        .as_array()
        .is_some_and(|levels| !levels.is_empty())
    {
        capabilities.push("thinking");
    }
    let context = bridge["context_limit"]
        .as_u64()
        .or_else(|| bridge["model_context_limit"].as_u64());
    json!({"modelfile":"","parameters":"","template":"","license":"",
        "details":details(bridge),
        "model_info":{"general.architecture":"mlxl3","general.name":model,
            "mlxl3.context_length":context},
        "capabilities":capabilities,
        "modified_at":timestamp(0)})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_translation_maps_options_images_tools_and_thinking() {
        let input = json!({"model":"llama3","stream":false,"think":false,"format":"json",
            "options":{"temperature":0.2,"num_ctx":8192,"num_predict":64,"repeat_penalty":1.1,
                "seed":7,"stop":["\n\n"],"min_p":0.0},
            "messages":[{"role":"system","content":"Be brief."},
                {"role":"user","content":"What is this?","images":["/9j/AAAA"]},
                {"role":"assistant","content":"","thinking":"hm","tool_calls":[{"function":{"name":"look","arguments":{"x":1}}}]},
                {"role":"tool","tool_name":"look","content":"a cat"}],
            "tools":[{"type":"function","function":{"name":"look","parameters":{"type":"object"}}}]});
        let out = translate_chat(&input, "served").unwrap();
        assert_eq!(out["model"], "served");
        assert_eq!(out["stream"], false);
        assert_eq!(out["reasoning_effort"], "none");
        assert_eq!(out["response_format"]["type"], "json_object");
        assert_eq!(out["temperature"], 0.2);
        assert_eq!(out["max_tokens"], 64);
        assert_eq!(out["repetition_penalty"], 1.1);
        assert_eq!(out["seed"], 7);
        assert_eq!(out["stop"], json!(["\n\n"]));
        assert!(out.get("num_ctx").is_none());
        let messages = out["messages"].as_array().unwrap();
        assert_eq!(
            messages[1]["content"][1]["image_url"]["url"],
            "data:image/jpeg;base64,/9j/AAAA"
        );
        assert_eq!(messages[2]["reasoning_content"], "hm");
        assert_eq!(
            messages[2]["tool_calls"][0]["function"]["arguments"],
            json!({"x":1})
        );
        assert_eq!(messages[3]["name"], "look");
        // streaming is Ollama's default
        let streamed = translate_chat(&json!({"messages":[]}), "served").unwrap();
        assert_eq!(streamed["stream"], true);
    }

    #[test]
    fn options_that_would_change_the_answer_are_refused() {
        for options in [
            json!({"min_p":0.05}),
            json!({"mirostat":2}),
            json!({"typical_p":0.9}),
            json!({"num_predict":0}),
            json!({"invented":1}),
        ] {
            let input = json!({"messages":[],"options":options});
            assert!(translate_chat(&input, "m").is_err(), "accepted {options}");
        }
        assert!(translate_chat(&json!({"messages":[],"unknown":1}), "m").is_err());
        assert!(translate_chat(&json!({"messages":[],"think":3}), "m").is_err());
    }

    #[test]
    fn generate_translation_and_load_requests() {
        assert_eq!(
            translate_generate(&json!({"model":"m"}), "s").unwrap(),
            None
        );
        let out = translate_generate(
            &json!({"prompt":"Hi","system":"Short.","think":"high","stream":false}),
            "s",
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            out["messages"][0],
            json!({"role":"system","content":"Short."})
        );
        assert_eq!(out["messages"][1], json!({"role":"user","content":"Hi"}));
        assert_eq!(out["reasoning_effort"], "high");
        for refused in [
            json!({"prompt":"x","raw":true}),
            json!({"prompt":"x","suffix":"y"}),
            json!({"prompt":"x","context":[1,2]}),
        ] {
            assert!(
                translate_generate(&refused, "s").is_err(),
                "accepted {refused}"
            );
        }
    }

    #[test]
    fn timestamps_are_rfc3339_utc() {
        assert_eq!(timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(timestamp(1_764_720_000), "2025-12-03T00:00:00Z");
    }
}
