//! A streaming reply's parts, kept as `ChatMessage` keeps them (`append`, `processing`,
//! `startTool`, `finishTool`, `finish`, `fail`) and saved in the message as the app saves them
//! (`parts`, `toolActivities`), so a reply reads the same here, after a restart and in the app.
//! Clocks are the caller's seconds (`State::clock`); `startedAt` is written as ISO 8601.

use serde_json::{Map, Value, json};

use crate::store::Message;

fn parts(m: &mut Message) -> &mut Vec<Value> {
    if !matches!(m.extra.get("parts"), Some(Value::Array(_))) {
        // An older reply continued here: its parts as the app rebuilds them.
        let rebuilt: Vec<Value> = crate::timeline::parts(m, None).into_iter().map(|p| json!({
            "id": crate::macos::uuid(), "kind": kind_name(p.kind), "text": p.text, "toolID": p.tool_id,
        })).collect();
        m.extra.insert("parts".into(), Value::Array(rebuilt));
    }
    match m.extra.get_mut("parts") {
        Some(Value::Array(a)) => a,
        _ => unreachable!(),
    }
}

fn tools(m: &mut Message) -> &mut Vec<Value> {
    if !matches!(m.extra.get("toolActivities"), Some(Value::Array(_))) {
        m.extra
            .insert("toolActivities".into(), Value::Array(vec![]));
    }
    match m.extra.get_mut("toolActivities") {
        Some(Value::Array(a)) => a,
        _ => unreachable!(),
    }
}

fn kind_name(k: crate::timeline::PartKind) -> &'static str {
    use crate::timeline::PartKind::*;
    match k {
        Thinking => "thinking",
        Answer => "answer",
        Tool => "tool",
        Processing => "processing",
    }
}

/// `AssistantPart.init`: answers need no clock; the others start one.
fn part(kind: &str, text: &str, tool: Option<&str>, now: f64, wall: &str) -> Value {
    let mut o = Map::new();
    o.insert("id".into(), json!(crate::macos::uuid()));
    o.insert("kind".into(), json!(kind));
    o.insert("text".into(), json!(text));
    if let Some(t) = tool {
        o.insert("toolID".into(), json!(t));
    }
    if kind != "answer" {
        o.insert("startedAt".into(), json!(wall));
        o.insert("_clock".into(), json!(now));
    }
    Value::Object(o)
}

fn last_is(p: &[Value], kind: &str) -> bool {
    p.last().and_then(|l| l["kind"].as_str()) == Some(kind)
}
fn open(v: &Value) -> bool {
    v.get("elapsed").is_none_or(Value::is_null)
}

fn close(v: &mut Value, now: f64) {
    if let Some(start) = v.get("_clock").and_then(Value::as_f64) {
        v["elapsed"] = json!((now - start).max(0.0))
    }
}

fn end_processing(m: &mut Message, now: f64, interrupted: bool) {
    let p = parts(m);
    if let Some(last) = p.last_mut()
        && last["kind"] == "processing"
        && open(last)
        && last.get("_clock").is_some()
    {
        close(last, now);
        last["interrupted"] = json!(interrupted);
    }
}

fn end_thinking(m: &mut Message, now: f64) {
    let p = parts(m);
    if let Some(last) = p.last_mut()
        && last["kind"] == "thinking"
        && open(last)
        && last.get("_clock").is_some()
    {
        close(last, now)
    }
}

/// `append(_:phase:)`.
pub fn append(m: &mut Message, text: &str, thinking: bool, now: f64, wall: &str) {
    if text.is_empty() {
        return;
    }
    end_processing(m, now, false);
    let kind = if thinking { "thinking" } else { "answer" };
    if !last_is(parts(m), kind) {
        end_thinking(m, now);
        parts(m).push(part(kind, "", None, now, wall));
    }
    let p = parts(m);
    let last = p.last_mut().unwrap();
    let t = format!("{}{text}", last["text"].as_str().unwrap_or(""));
    last["text"] = json!(t);
    if thinking {
        m.thinking.push_str(text)
    } else {
        m.content.push_str(text)
    }
}

/// `processing(_:phase:interrupting:)`.
pub fn processing(
    m: &mut Message,
    label: &str,
    phase: Option<&str>,
    interrupting: bool,
    now: f64,
    wall: &str,
) {
    end_thinking(m, now);
    let p = parts(m);
    if let Some(last) = p.last()
        && last["kind"] == "processing"
        && open(last)
        && last.get("phase").and_then(Value::as_str) != phase
    {
        end_processing(m, now, interrupting);
    }
    let p = parts(m);
    if !last_is(p, "processing") || !open(p.last().unwrap()) {
        p.push(part("processing", "", None, now, wall))
    }
    let last = p.last_mut().unwrap();
    last["text"] = json!(label);
    last["phase"] = phase.map_or(Value::Null, |s| json!(s));
}

/// `startTool(id:serverName:toolName:arguments:)`.
pub fn start_tool(
    m: &mut Message,
    id: &str,
    server: Option<&str>,
    name: &str,
    arguments: Option<&str>,
    now: f64,
    wall: &str,
) {
    let t = tools(m);
    if let Some(existing) = t.iter_mut().find(|a| a["id"] == id) {
        let args = arguments
            .map(String::from)
            .or_else(|| existing["arguments"].as_str().map(String::from));
        *existing = activity(id, server, name, "running", None, args.as_deref());
        return;
    }
    end_processing(m, now, false);
    end_thinking(m, now);
    parts(m).push(part("tool", "", Some(id), now, wall));
    tools(m).push(activity(id, server, name, "running", None, arguments));
}

fn activity(
    id: &str,
    server: Option<&str>,
    name: &str,
    state: &str,
    result: Option<&str>,
    arguments: Option<&str>,
) -> Value {
    let mut o = Map::new();
    o.insert("id".into(), json!(id));
    if let Some(s) = server {
        o.insert("serverName".into(), json!(s));
    }
    o.insert("toolName".into(), json!(name));
    o.insert("state".into(), json!(state));
    if let Some(r) = result {
        o.insert("result".into(), json!(r));
    }
    if let Some(a) = arguments {
        o.insert("arguments".into(), json!(a));
    }
    Value::Object(o)
}

/// `finishTool(id:result:isError:)`.
pub fn finish_tool(m: &mut Message, id: &str, result: Option<&str>, error: bool, now: f64) {
    let t = tools(m);
    let Some(a) = t.iter_mut().find(|a| a["id"] == id) else {
        return;
    };
    a["state"] = json!(if error { "failed" } else { "complete" });
    match result {
        Some(r) => a["result"] = json!(r),
        None => {
            a.as_object_mut().unwrap().remove("result");
        }
    }
    let p = parts(m);
    if let Some(part) = p
        .iter_mut()
        .rev()
        .find(|p| p["kind"] == "tool" && p["toolID"] == id)
        && open(part)
    {
        close(part, now)
    }
}

/// `finish(stats:fallbackAnswer:cacheContext:)`: the clocks stop; an empty answer takes the fallback.
pub fn finish(m: &mut Message, fallback: Option<&str>, now: f64) {
    end_processing(m, now, false);
    end_thinking(m, now);
    if m.content.trim().is_empty()
        && let Some(f) = fallback
    {
        m.content = f.to_string();
        if !f.is_empty() {
            parts(m).push(json!({"id": crate::macos::uuid(), "kind": "answer", "text": f}))
        }
    }
    strip_clocks(m);
}

/// `fail(_:)`: the reading ends interrupted, running tools fail.
pub fn fail(m: &mut Message, now: f64) {
    end_processing(m, now, true);
    end_thinking(m, now);
    for a in tools(m).iter_mut().filter(|a| a["state"] == "running") {
        a["state"] = json!("failed")
    }
    strip_clocks(m);
}

/// The monotonic clocks are this session's only; the saved parts keep `startedAt` and `elapsed`.
pub fn strip_clocks(m: &mut Message) {
    if let Some(Value::Array(p)) = m.extra.get_mut("parts") {
        for v in p {
            if let Some(o) = v.as_object_mut() {
                o.remove("_clock");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::{PartKind, parts as read};

    fn kinds(m: &Message) -> Vec<(PartKind, String)> {
        read(m, None)
            .into_iter()
            .map(|p| (p.kind, p.text))
            .collect()
    }

    #[test]
    fn a_reply_keeps_its_steps_in_order() {
        let mut m = Message::new("assistant", "");
        processing(
            &mut m,
            "Lecture du contexte · 10 / 90",
            Some("prefill"),
            false,
            0.0,
            "w",
        );
        processing(
            &mut m,
            "Lecture du contexte · 50 / 90",
            Some("prefill"),
            false,
            0.5,
            "w",
        );
        append(&mut m, "plan", true, 2.0, "w");
        append(&mut m, " more", true, 3.0, "w");
        start_tool(
            &mut m,
            "t1",
            Some("exa"),
            "web_search_exa",
            Some("{\"query\":\"x\"}"),
            6.0,
            "w",
        );
        start_tool(&mut m, "t1", Some("exa"), "web_search_exa", None, 6.1, "w");
        finish_tool(&mut m, "t1", Some("found"), false, 8.5);
        append(&mut m, "answer", false, 9.0, "w");
        finish(&mut m, Some("unused"), 10.0);
        assert_eq!(
            kinds(&m),
            [
                (PartKind::Processing, "Lecture du contexte · 50 / 90".into()),
                (PartKind::Thinking, "plan more".into()),
                (PartKind::Tool, String::new()),
                (PartKind::Answer, "answer".into())
            ]
        );
        let p = read(&m, None);
        assert_eq!(
            (p[0].elapsed, p[1].elapsed, p[2].elapsed, p[3].elapsed),
            (Some(2.0), Some(4.0), Some(2.5), None)
        );
        assert_eq!(
            (m.thinking.as_str(), m.content.as_str()),
            ("plan more", "answer")
        );
        let a = crate::timeline::activities(&m);
        assert_eq!(
            (a.len(), a[0].arguments.as_deref(), a[0].result.as_deref()),
            (1, Some("{\"query\":\"x\"}"), Some("found")),
            "a second start keeps the row"
        );
        assert!(
            !serde_json::to_string(&m.extra).unwrap().contains("_clock"),
            "clocks are not saved"
        );
    }

    #[test]
    fn a_new_phase_closes_the_reading_and_a_failure_interrupts_it() {
        let mut m = Message::new("assistant", "");
        processing(&mut m, "a", Some("prefill"), false, 0.0, "w");
        processing(&mut m, "b", Some("mcp"), false, 1.0, "w");
        start_tool(&mut m, "t", None, "bash", None, 1.5, "w");
        processing(&mut m, "c", Some("prefill"), false, 2.0, "w");
        fail(&mut m, 3.0);
        let p = read(&m, None);
        assert_eq!(
            p.iter()
                .map(|p| (p.kind, p.interrupted))
                .collect::<Vec<_>>(),
            [
                (PartKind::Processing, false),
                (PartKind::Processing, false),
                (PartKind::Tool, false),
                (PartKind::Processing, true)
            ]
        );
        assert_eq!(
            crate::timeline::activities(&m)[0].state,
            crate::tool_call::ToolState::Failed
        );
        let mut empty = Message::new("assistant", "");
        finish(&mut empty, Some("fallback"), 1.0);
        assert_eq!(
            (empty.content.as_str(), kinds(&empty)),
            ("fallback", vec![(PartKind::Answer, "fallback".into())])
        );
    }
}
