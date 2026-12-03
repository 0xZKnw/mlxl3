# Client-side decode rate over OpenAI SSE: tokens / (end - first delta). Same prompts for both engines.
import json, sys, time, urllib.request
port = sys.argv[1]
def run(prompt, n):
    body = {"model": "qwen3.6-35b-a3b", "stream": True, "stream_options": {"include_usage": True}, "max_tokens": n, "temperature": 0,
            "reasoning_effort": "none", "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
        {"Authorization": "Bearer e1key", "Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: {"): continue
            d = json.loads(line[6:])
            if d.get("choices") and d["choices"][0]["delta"].get("content") and first is None: first = time.time()
            if d.get("usage"): usage = d["usage"]
    end = time.time()
    gen = usage["completion_tokens"]
    return {"prompt": usage["prompt_tokens"], "ttft_s": round(first - t0, 2), "gen": gen, "decode_tps": round((gen - 1) / (end - first), 1)}
long = " ".join(f"Line {i}: the quick brown fox jumps over the lazy dog near the river bank." for i in range(600))
for name, prompt in [("short", "Write a long story about a lighthouse keeper."), ("long", long + "\n\nSummarize the text above in a long paragraph."), ("short2", "Write a long story about a lighthouse keeper.")]:
    print(name, run(prompt, 200), flush=True)
