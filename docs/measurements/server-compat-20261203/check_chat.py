# E1(b): chat APIs against a real model. Records every reply; exit 1 if a check fails.
import json, sys, time, urllib.request, urllib.error
base, key, out = sys.argv[1], sys.argv[2], sys.argv[3]
log = {"checks": {}, "replies": {}}
def call(path, body, headers=None, raw=False):
    h = {"Content-Type": "application/json", **(headers or {"Authorization": "Bearer " + key})}
    req = urllib.request.Request(base + path, json.dumps(body).encode(), h)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read().decode()
            return r.status, data if raw else json.loads(data)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
c = log["checks"]
ANT = {"x-api-key": key, "anthropic-version": "2023-06-01"}
off = {"type": "disabled"}
# Anthropic whole
st, m = call("/v1/messages", {"model": "claude-sonnet-4-5", "max_tokens": 200, "thinking": off,
    "system": "Answer in one short sentence.", "messages": [{"role": "user", "content": "What is the capital of France?"}]}, ANT)
log["replies"]["anthropic_whole"] = m
c["anthropic_whole"] = st == 200 and m["type"] == "message" and "Paris" in "".join(b.get("text", "") for b in m["content"]) and m["stop_reason"] == "end_turn"
# Anthropic stream
st, s = call("/v1/messages", {"model": "x", "max_tokens": 200, "thinking": off, "stream": True,
    "messages": [{"role": "user", "content": "Count from 1 to 5, separated by spaces."}]}, ANT, raw=True)
events = [e.split("\n")[0][7:] for e in s.split("\n\n") if e.startswith("event: ")]
text = "".join(json.loads(e.split("\n", 1)[1][6:])["delta"].get("text", "") for e in s.split("\n\n") if e.startswith("event: content_block_delta"))
log["replies"]["anthropic_stream_text"] = text
c["anthropic_stream"] = st == 200 and events[0] == "message_start" and events[-1] == "message_stop" and "3" in text
# Anthropic tool round trip
tools = [{"name": "get_weather", "description": "Current weather in a city",
          "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
msgs = [{"role": "user", "content": "What is the weather in Lyon? Use the tool."}]
st, m = call("/v1/messages", {"model": "x", "max_tokens": 1024, "tools": tools, "messages": msgs}, ANT)
log["replies"]["anthropic_tool_call"] = m
uses = [b for b in m.get("content", []) if b["type"] == "tool_use"] if st == 200 else []
c["anthropic_tool_use"] = st == 200 and m["stop_reason"] == "tool_use" and len(uses) >= 1 and uses[0]["name"] == "get_weather" and "lyon" in json.dumps(uses[0]["input"]).lower()
if uses:
    msgs += [{"role": "assistant", "content": m["content"]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": uses[0]["id"], "content": "Sunny, 21 degrees C"}]}]
    st, m2 = call("/v1/messages", {"model": "x", "max_tokens": 1024, "tools": tools, "messages": msgs}, ANT)
    log["replies"]["anthropic_tool_followup"] = m2
    c["anthropic_tool_followup"] = st == 200 and "21" in "".join(b.get("text", "") for b in m2["content"])
# Ollama chat
st, o = call("/api/chat", {"model": "qwen", "stream": False, "think": False,
    "messages": [{"role": "user", "content": "Say hello in French, one word."}], "options": {"num_predict": 50}})
log["replies"]["ollama_chat"] = o
c["ollama_chat"] = st == 200 and o["done"] and "bonjour" in o["message"]["content"].lower()
# stop sequence (Anthropic and OpenAI)
st, m = call("/v1/messages", {"model": "x", "max_tokens": 200, "thinking": off, "stop_sequences": ["5"],
    "messages": [{"role": "user", "content": "Count from 1 to 10, separated by spaces. Only the numbers."}]}, ANT)
log["replies"]["anthropic_stop"] = m
t = "".join(b.get("text", "") for b in m.get("content", []))
c["anthropic_stop"] = st == 200 and m["stop_reason"] == "stop_sequence" and m["stop_sequence"] == "5" and "4" in t and "5" not in t
st, r = call("/v1/chat/completions", {"model": "x", "max_tokens": 200, "reasoning_effort": "none", "stop": ["5"], "stream": True,
    "messages": [{"role": "user", "content": "Count from 1 to 10, separated by spaces. Only the numbers."}]}, raw=True)
chunks = [json.loads(l[6:]) for l in r.split("\n") if l.startswith("data: {")]
t = "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunks if ch.get("choices"))
log["replies"]["openai_stop_stream"] = t
c["openai_stop_stream"] = st == 200 and "4" in t and "5" not in t and chunks[-1]["choices"][0]["finish_reason"] == "stop"
# seed reproducibility
def sample(seed):
    st, r = call("/v1/chat/completions", {"model": "x", "max_tokens": 60, "reasoning_effort": "none", "temperature": 0.9, "seed": seed,
        "messages": [{"role": "user", "content": "Invent a name for a cat and describe it in one sentence."}]})
    return r["choices"][0]["message"]["content"] if st == 200 else f"HTTP {st}: {r}"
a, b = sample(42), sample(42)
others = [sample(s) for s in (7, 8, 9)]
log["replies"]["seed"] = {"42a": a, "42b": b, "others": others}
c["seed_same"] = a == b and not a.startswith("HTTP")
c["seed_differs"] = any(o != a for o in others)
log["ok"] = all(c.values())
json.dump(log, open(out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(c))
sys.exit(0 if log["ok"] else 1)
