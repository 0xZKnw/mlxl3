#!/usr/bin/env python3
"""Deterministic stand-in for the `mlxl3` engine, for UI measurements: no model, no GPU.

Speaks the subset of the CLI and bridge protocol both MLXL3 Desktop (SwiftUI) and the Rune
prototype use for a chat turn: `list --json`, `hub pending`, and `bridge <model>` (a `ready`
event, then one `delta` event per token, reasoning then answer, and a `complete` event with
statistics; SIGUSR1 cancels). Every reply is the same text at the same rate, so two apps
driven with it do the same work.

`serve <model> --host H --port P --api-key-stdin` is the OpenAI-compatible server MLXL3 Desktop 2.5
uses for its unified Agent/Chat path: a `{"type": "ready", "port": P}` line, then `GET /v1/models`
and `POST /v1/chat/completions` (SSE when `stream` is true) with the same tokens at the same rate.

Environment: FAKE_TPS (tokens per second, default 60), FAKE_REPEAT (answer body repeats,
default 1), FAKE_ENGINE_LOG (append received requests and emitted counts, JSON lines).
"""
import json, os, signal, sys, threading, time

MODEL = {"name": "Qwen3.6-35B-A3B-EXL3-4bpw", "path": "/nonexistent/fake-model", "model_type": "qwen3_5_moe",
         "format": "exl3", "bits": 4.0, "size_bytes": 19_600_000_000, "modules": 452,
         "added_at": "2026-12-01T10:00:00Z", "size": "19.6 GB"}

THINKING = ("The user wants a comparison of UI frameworks for a local inference app. I should cover rendering, "
            "text, memory and the cost of keeping two native front ends. Start with the summary, then a table, "
            "then a short code sample showing how the window talks to the engine, and end with the risks.")

BODY = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "answer.md"), encoding="utf-8").read()

def tokens(text):
    # About four characters a token, split on word boundaries when possible.
    out, word = [], ""
    for ch in text:
        word += ch
        if len(word) >= 4 and (ch in " \n" or len(word) >= 7):
            out.append(word); word = ""
    if word: out.append(word)
    return out

def log(entry):
    path = os.environ.get("FAKE_ENGINE_LOG")
    if path:
        with open(path, "a") as f: f.write(json.dumps(entry) + "\n")

lock = threading.Lock()
def emit(event):
    with lock:
        sys.stdout.write(json.dumps(event) + "\n"); sys.stdout.flush()

cancel = threading.Event()
signal.signal(signal.SIGUSR1, lambda *_: cancel.set())
signal.signal(signal.SIGUSR2, lambda *_: None)

def generate(request):
    rid = request.get("request_id")
    tps = float(os.environ.get("FAKE_TPS", "60"))
    repeat = int(os.environ.get("FAKE_REPEAT", "1"))
    plan = [("thinking", t) for t in tokens(THINKING)] + [("answer", t) for t in tokens(BODY * repeat)]
    cancel.clear()
    start = time.monotonic()
    time.sleep(0.12)  # time to first token
    first = time.monotonic()
    for i, (phase, text) in enumerate(plan):
        if cancel.is_set():
            emit({"type": "cancelled", "request_id": rid}); log({"cancelled": rid, "tokens": i}); return
        delay = first + i / tps - time.monotonic()
        if delay > 0: time.sleep(delay)
        emit({"type": "delta", "request_id": rid, "phase": phase, "text": text})
    elapsed = time.monotonic() - start
    answer = "".join(t for p, t in plan if p == "answer")
    n = len(plan)
    prompt = sum(len(m.get("content", "")) for m in request.get("messages", [])) // 4 + 20
    emit({"type": "complete", "request_id": rid, "assistant_context": answer, "cache_context": answer,
          "stop_reason": "stop", "context_full": False,
          "stats": {"ttft_seconds": first - start, "prefill_tps": 2400.0, "decode_tps": n / max(1e-6, time.monotonic() - first),
                    "prompt_tokens": prompt, "generated_tokens": n, "model_size_gb": 19.6, "cached_prompt_tokens": 0,
                    "evaluated_prompt_tokens": prompt, "context_used": prompt + n, "context_limit": 32768,
                    "elapsed_seconds": elapsed}})
    log({"complete": rid, "tokens": n, "seconds": round(elapsed, 3)})

def bridge(model):
    emit({"type": "loading", "model": model})
    time.sleep(0.3)
    emit({"type": "ready", "model": model, "modules": MODEL["modules"], "load_seconds": 0.3, "resident_gb": 19.6,
          "backend": "fake", "runtime_version": "fake", "context_limit": 32768, "model_context_limit": 262144,
          "reasoning_effort_supported": True, "reasoning_effort_levels": ["low", "medium", "high"],
          "mcp_servers": 0, "mcp_tools": 0, "mcp_errors": {}})
    worker = None
    for line in sys.stdin:
        line = line.strip()
        if not line: continue
        try: request = json.loads(line)
        except ValueError: emit({"type": "error", "message": "invalid JSON"}); continue
        kind = request.get("type")
        log({"request": kind, "request_id": request.get("request_id"),
             "messages": [[m.get("role"), m.get("content", "")[:80]] for m in request.get("messages", [])],
             "temperature": request.get("temperature"), "max_tokens": request.get("max_tokens")})
        if kind == "generate":
            if worker and worker.is_alive(): cancel.set(); worker.join()
            worker = threading.Thread(target=generate, args=(request,), daemon=True); worker.start()
        elif kind == "set_mcp":
            emit({"type": "mcp_status", "request_id": request.get("request_id"), "mcp_servers": 0, "mcp_tools": 0, "mcp_errors": {}})
    if worker: cancel.set(); worker.join()

def plan_for(repeat):
    return [("thinking", t) for t in tokens(THINKING)] + [("answer", t) for t in tokens(BODY * repeat)]

def serve(model, args):
    import http.server, socketserver
    host = args[args.index("--host") + 1] if "--host" in args else "127.0.0.1"
    port = int(args[args.index("--port") + 1]) if "--port" in args else 0
    key = sys.stdin.readline().strip() if "--api-key-stdin" in args else ""
    tps = float(os.environ.get("FAKE_TPS", "60"))
    repeat = int(os.environ.get("FAKE_REPEAT", "1"))

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def authorized(self):
            if key and self.headers.get("Authorization", "") != f"Bearer {key}":
                self.reply(401, {"error": {"message": "unauthorized"}}); return False
            return True
        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            log({"http": "GET", "path": self.path})
            if not self.authorized(): return
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self.reply(200, {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "mlxl3"}]})
            elif self.path.rstrip("/") == "/v1/capabilities":
                self.reply(200, {"api": {"reasoning_effort": True, "images": False, "mtp": False},
                                 "bridge": {"reasoning_effort_template_levels": ["low", "medium", "high"], "mtp_supported": False,
                                            "context_limit": 32768, "model_context_limit": 262144}})
            elif self.path.startswith("/health"):
                self.reply(200, {"status": "ok"})
            else:
                self.reply(404, {"error": {"message": "not found"}})
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0") or 0)) or b"{}")
            if not self.path.rstrip("/").endswith("/chat/completions"):
                log({"http": "POST", "path": self.path}); self.reply(404, {"error": {"message": "not found"}}); return
            if not self.authorized(): return
            rid = f"chatcmpl-{time.monotonic_ns()}"
            log({"request": "generate", "request_id": rid, "stream": body.get("stream"),
                 "messages": [[m.get("role"), str(m.get("content", ""))[:80]] for m in body.get("messages", [])]})
            plan = plan_for(repeat)
            start = time.monotonic()
            if not body.get("stream"):
                time.sleep(0.12 + len(plan) / tps)
                answer = "".join(t for p, t in plan if p == "answer")
                self.reply(200, {"id": rid, "object": "chat.completion", "created": int(time.time()), "model": model,
                                 "choices": [{"index": 0, "message": {"role": "assistant", "content": answer,
                                              "reasoning_content": THINKING}, "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 100, "completion_tokens": len(plan), "total_tokens": 100 + len(plan)}})
                log({"complete": rid, "tokens": len(plan), "seconds": round(time.monotonic() - start, 3)}); return
            self.send_response(200); self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers()
            self.close_connection = True
            def chunk(delta, finish=None, usage=None):
                c = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if usage: c["usage"] = usage
                self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n"); self.wfile.flush()
            try:
                time.sleep(0.12)
                first = time.monotonic()
                chunk({"role": "assistant", "content": ""})
                for i, (phase, text) in enumerate(plan):
                    delay = first + i / tps - time.monotonic()
                    if delay > 0: time.sleep(delay)
                    chunk({"reasoning_content": text} if phase == "thinking" else {"content": text})
                chunk({}, "stop", {"prompt_tokens": 100, "completion_tokens": len(plan), "total_tokens": 100 + len(plan)})
                self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                log({"complete": rid, "tokens": len(plan), "seconds": round(time.monotonic() - start, 3)})
            except (BrokenPipeError, ConnectionResetError):
                log({"cancelled": rid})

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True
    httpd = Server((host, port), Handler)
    time.sleep(0.3)
    emit({"type": "ready", "port": httpd.server_address[1], "model": model, "context_limit": 32768})
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    httpd.serve_forever()

def main(argv):
    args = list(argv)
    if args[:1] == ["--registry"]: args = args[2:]
    log({"argv": argv})
    if args[:1] == ["list"]: print(json.dumps([MODEL])); return 0
    if args[:2] == ["hub", "pending"]: print("[]"); return 0
    if args[:2] == ["mcp", "check"]: print("[]"); return 0
    if args[:1] == ["bridge"] and len(args) > 1: bridge(args[1]); return 0
    if args[:1] == ["serve"] and len(args) > 1: serve(args[1], args); return 0
    if args[:1] in (["--version"], ["version"]): print("mlxl3 fake"); return 0
    print(json.dumps({"error": "unsupported in the fake engine", "argv": argv}), file=sys.stderr)
    return 2

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
