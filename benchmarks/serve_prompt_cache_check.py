"""SPEED-2026-12-05-SERVE-PCACHE: does `mlxl3 serve` resume the bridge's prompt cache, exactly?

Usage: serve_prompt_cache_check.py ENGINE MODEL OUT.json [--cold] [--mtp-head PATH]

Starts `ENGINE serve MODEL` on a free loopback port (key on stdin), sends a greedy request A
(long system prompt), then B = A + A's answer + a new question, both streamed with usage.
`--cold` sets MLXL3_QWEN4_PROMPT_CACHE=0 for the server (the reference). Writes B's text, its
usage (cached tokens) and the time to its first streamed byte. The server is always stopped,
also on error; a missing usage, an empty answer or a server that does not get ready is a
failure recorded in OUT.json with "ok": false.
"""

import http.client
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time

engine, model, out_path = sys.argv[1:4]
cold = "--cold" in sys.argv
mtp_head = sys.argv[sys.argv.index("--mtp-head") + 1] if "--mtp-head" in sys.argv else None

with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
key = secrets.token_hex(16)
env = dict(os.environ)
if cold:
    env["MLXL3_QWEN4_PROMPT_CACHE"] = "0"
command = [engine, "serve", model, "--host", "127.0.0.1", "--port", str(port), "--api-key-stdin", "--context-length", "32768"]
if mtp_head:
    command += ["--mtp-head", mtp_head]
server = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
server.stdin.write(key.encode())
server.stdin.close()
log = []
ready = threading.Event()


def drain():
    for raw in server.stdout:
        line = raw.decode(errors="replace").rstrip("\n")
        log.append(line)
        if '"type":"ready"' in line.replace(" ", ""):
            ready.set()


threading.Thread(target=drain, daemon=True).start()
report = {"engine": engine, "model": model, "cold": cold, "mtp_head": mtp_head, "ok": False}

SYSTEM = ("You are a careful assistant. " + " ".join(
    f"Rule {i}: keep answers short, precise and in English; never invent facts about item {i}." for i in range(1, 160)))


def chat(messages):
    body = json.dumps({"model": "m", "messages": messages, "temperature": 0, "max_tokens": 96, "stream": True,
                       "stream_options": {"include_usage": True}, "reasoning_effort": "none"})
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    started = time.monotonic()
    connection.request("POST", "/v1/chat/completions", body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {response.read()[:500]!r}")
    text, usage, first = "", None, None
    for raw in response:
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        chunk = json.loads(line[6:])
        for choice in chunk.get("choices", []):
            piece = choice.get("delta", {}).get("content") or ""
            if piece and first is None:
                first = time.monotonic() - started
            text += piece
        if chunk.get("usage"):
            usage = chunk["usage"]
    connection.close()
    if usage is None or not text:
        raise RuntimeError(f"incomplete answer: text={text!r} usage={usage}")
    return {"text": text, "usage": usage, "first_content_seconds": first, "seconds": time.monotonic() - started}


try:
    if not ready.wait(900):
        raise RuntimeError("server not ready in 900 s: " + "\n".join(log[-20:]))
    a_messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Name three prime numbers above 100."}]
    a = chat(a_messages)
    b_messages = a_messages + [{"role": "assistant", "content": a["text"]},
                               {"role": "user", "content": "Now give their sum, with one line of working."}]
    b = chat(b_messages)
    report.update({"a": a, "b": b, "ok": True})
except Exception as error:  # recorded, never reported as a pass
    report["error"] = str(error)
finally:
    server.terminate()
    try:
        server.wait(30)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
    report["log_tail"] = log[-15:]
    with open(out_path, "w") as handle:
        json.dump(report, handle, indent=2)
print(json.dumps({k: report.get(k) for k in ("ok", "cold", "error")}))
sys.exit(0 if report["ok"] else 1)
