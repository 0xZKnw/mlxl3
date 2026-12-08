"""Fake OpenAI-compatible server for tests/pi-agent-check.swift.

Usage: pi-fake-openai.py PORT_FILE LOG_FILE
Listens on 127.0.0.1 (port chosen by the system, written to PORT_FILE), logs each request as
one JSON line, and streams two replies: first reasoning plus a bash tool call writing a.txt,
then a final answer. Any further request gets an HTTP 500 so an unexpected extra call fails
the check instead of passing silently.
"""

import http.server
import json
import os
import socketserver
import sys
import threading

port_file, log_path = sys.argv[1], sys.argv[2]
lock = threading.Lock()
state = {"posts": 0}
log = open(log_path, "a", encoding="utf-8")


def record(entry):
    with lock:
        log.write(json.dumps(entry) + "\n")
        log.flush()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        record({"GET": self.path, "auth": self.headers.get("Authorization")})
        body = json.dumps({"object": "list", "data": [{"id": "local", "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length))
        record({"POST": self.path, "auth": self.headers.get("Authorization"), "body": request})
        with lock:
            state["posts"] += 1
            step = state["posts"]
        if step > 2:
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        base = {"id": f"c{step}", "object": "chat.completion.chunk", "created": 0, "model": "local"}

        def send(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        def chunk(delta, finish=None):
            return dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": finish}])

        if step == 1:
            send(chunk({"role": "assistant", "reasoning_content": "I should write the file."}))
            call = {"command": "echo hello > a.txt && ls"}
            name = "bash"
            # PI_FAKE_CALL='{"name": …, "arguments": {…}}' asks for another tool.
            if os.environ.get("PI_FAKE_CALL"):
                wanted = json.loads(os.environ["PI_FAKE_CALL"])
                name, call = wanted["name"], wanted["arguments"]
            # As `mlxl3 serve` streams a call (AGENT-2026-12-05-PI-TOOLCALL-TIMEOUT): announced by
            # its name while written, a sign of life, an SSE comment, then its arguments only.
            send(chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                        "function": {"name": name, "arguments": ""}}]}))
            send(chunk({"tool_calls": [{"index": 0, "function": {"arguments": ""}}]}))
            self.wfile.write(b": working\n\n")
            self.wfile.flush()
            send(chunk({"tool_calls": [{"index": 0, "function": {"arguments": json.dumps(call)}}]}))
            send(chunk({}, "tool_calls"))
            usage = {"prompt_tokens": 1200, "completion_tokens": 30, "total_tokens": 1230}
        else:
            send(chunk({"role": "assistant", "content": "Done: a.txt written."}))
            send(chunk({}, "stop"))
            usage = {"prompt_tokens": 1300, "completion_tokens": 8, "total_tokens": 1308,
                     "prompt_tokens_details": {"cached_tokens": 1200}}
        send(dict(base, choices=[], usage=usage))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


class Server(http.server.ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer.server_bind resolves socket.getfqdn(host), a reverse lookup that can
        # outlast the check's 20 s port wait on hosted macOS runners (as in
        # fake-mode-engine.py). The fake never uses server_name.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


server = Server(("127.0.0.1", 0), Handler)
with open(port_file + ".tmp", "w") as handle:
    handle.write(str(server.server_address[1]))
os.replace(port_file + ".tmp", port_file)
server.serve_forever()
