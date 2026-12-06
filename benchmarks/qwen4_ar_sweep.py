"""ENGINE-2026-12-04-QWEN4-MOE: autoregressive speed and memory of one bridge process.

Loads the model once (load time, process RSS sampled every 100 ms, lifetime peak), then runs
greedy generations: a code prompt (warmup + repeats) and prompts of growing context. Every
request must finish with a `complete` event within its deadline; any error, silence, early exit
or divergence of repeated greedy texts is written to the report with `status: failed`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

# The on-disk Qwen4 prefix store is on by default and persists across bridges: these cold
# measurements keep it off unless the caller sets it (SPEED-2026-12-06-QWEN4-PREFIX-STORE).
os.environ.setdefault("MLXL3_QWEN4_PREFIX_STORE", "0")

CODE_PROMPT = (
    "Write a complete, well-commented Python module implementing a thread-safe LRU cache with "
    "per-entry TTL, a decorator for memoizing functions with it, and pytest unit tests covering "
    "eviction order, expiry and concurrent access. Output only the code."
)


class BridgeError(RuntimeError):
    pass


class RssSampler(threading.Thread):
    """Peak resident set size of one pid (ps, kilobytes), until stopped."""

    def __init__(self, pid: int) -> None:
        super().__init__(daemon=True)
        self.pid = pid
        self.peak_bytes = 0
        self.last_bytes = 0
        self.stopped = threading.Event()

    def run(self) -> None:
        while not self.stopped.is_set():
            out = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(self.pid)], capture_output=True, text=True
            ).stdout.strip()
            if out:
                self.last_bytes = int(out) * 1024
                self.peak_bytes = max(self.peak_bytes, self.last_bytes)
            self.stopped.wait(0.1)

    def take_peak(self) -> int:
        """Peak since the previous call, then restart the window from the current value."""
        peak, self.peak_bytes = self.peak_bytes, self.last_bytes
        return peak


def swap_used() -> str:
    return subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()


def event_lines(process: subprocess.Popen[str]) -> queue.Queue:
    """The bridge's stdout lines, read by one thread; `None` marks the end of the stream.

    `select` on the pipe followed by a buffered `readline` can wait forever: when the bridge
    writes several events at once, the later ones sit in Python's buffer, not in the pipe.
    """
    lines = getattr(process, "mlxl3_lines", None)
    if lines is None:
        lines = queue.Queue()

        def pump() -> None:
            try:
                for line in process.stdout:
                    lines.put(line)
            finally:
                lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        process.mlxl3_lines = lines
    return lines


def read_event(process: subprocess.Popen[str], deadline: float) -> dict:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise BridgeError("deadline exceeded while waiting for a bridge event")
    try:
        line = event_lines(process).get(timeout=remaining)
    except queue.Empty:
        raise BridgeError("bridge was silent until the deadline") from None
    if line is None:
        raise BridgeError(f"bridge exited (code {process.poll()})")
    try:
        return json.loads(line)
    except json.JSONDecodeError as error:
        raise BridgeError(f"invalid bridge line: {line[:200]!r}") from error


def generate(process, prompt: str, max_tokens: int, number: int, timeout: float) -> dict:
    request_id = f"q4-{number}"
    process.stdin.write(
        json.dumps(
            {
                "type": "generate",
                "request_id": request_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_k": 0,
                "repetition_penalty": 1.0,
            }
        )
        + "\n"
    )
    process.stdin.flush()
    deadline = time.monotonic() + timeout
    text = ""
    while True:
        event = read_event(process, deadline)
        if event.get("type") == "error":
            raise BridgeError(event.get("message", "error event"))
        if event.get("request_id") != request_id:
            continue
        if event["type"] == "delta":
            text += event.get("text", "")
        elif event["type"] == "complete":
            stats = event["stats"]
            if stats.get("generated_tokens", 0) <= 0:
                raise BridgeError("complete event with no generated token")
            return {"stats": stats, "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text}


def context_prompt(source_text: str, chars: int) -> str:
    body = (source_text * (chars // max(1, len(source_text)) + 1))[:chars]
    return (
        "Here is a large Rust source file.\n\n```rust\n"
        + body
        + "\n```\n\nIn three sentences, explain what this file implements."
    )


def summary(stats: dict) -> dict:
    memory = stats.get("memory") or {}
    keys = ["prompt_tokens", "generated_tokens", "cached_prompt_tokens", "prefill_tps", "decode_tps",
            "ttft_seconds", "prefill_seconds", "decode_seconds", "context_used"]
    out = {key: stats.get(key) for key in keys}
    for key in ["mlx_active_bytes", "mlx_peak_bytes", "mlx_cache_bytes", "process_footprint_bytes",
                "process_lifetime_peak_bytes", "process_compressed_logical_bytes",
                "process_compressed_peak_logical_bytes", "process_decompressions"]:
        out[key] = memory.get(key)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--contexts", default="2000,8000,30000,60000,120000",
                        help="source characters per context prompt (~3.3 chars/token)")
    parser.add_argument("--context-tokens", type=int, default=64)
    parser.add_argument("--source", type=Path, default=Path("native/src/qwen35.rs"))
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    report: dict = {
        "status": "running", "model": str(args.model), "binary": str(args.binary),
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "swap_before": swap_used(), "code": [], "contexts": [],
        "env": {k: v for k, v in os.environ.items() if k.startswith("MLXL3_")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        args.out.write_text(json.dumps(report, indent=2))

    started = time.monotonic()
    process = subprocess.Popen(
        [str(args.binary), "bridge", str(args.model)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    stderr_lines: list[str] = []
    threading.Thread(target=lambda: stderr_lines.extend(process.stderr), daemon=True).start()
    sampler = RssSampler(process.pid)
    sampler.start()
    try:
        deadline = time.monotonic() + args.timeout
        while True:
            event = read_event(process, deadline)
            if event.get("type") == "error":
                raise BridgeError(event.get("message"))
            if event.get("type") == "ready":
                break
        report["load"] = {
            "wall_seconds": time.monotonic() - started, "bridge_load_seconds": event.get("load_seconds"),
            "rss_peak_bytes": sampler.take_peak(), "context_limit": event.get("context_limit"),
        }
        print("load", report["load"], flush=True)
        save()

        number = 0
        for repeat in range(args.repeats + 1):
            number += 1
            result = generate(process, CODE_PROMPT, args.code_tokens, number, args.timeout)
            row = {"repeat": repeat, "warmup": repeat == 0, **summary(result["stats"]),
                   "rss_peak_bytes": sampler.take_peak(), "text_sha256": result["text_sha256"]}
            if repeat == 0:
                report["code_text"] = result["text"]
            report["code"].append(row)
            print("code", row, flush=True)
            save()
        hashes = {row["text_sha256"] for row in report["code"]}
        report["code_greedy_identical"] = len(hashes) == 1
        if len(hashes) != 1:
            raise BridgeError("repeated greedy code generations diverged")

        source = args.source.read_text()
        for chars in [int(c) for c in args.contexts.split(",") if c]:
            number += 1
            result = generate(process, context_prompt(source, chars), args.context_tokens, number, args.timeout)
            row = {"chars": chars, **summary(result["stats"]), "rss_peak_bytes": sampler.take_peak(),
                   "text_prefix": result["text"][:160]}
            report["contexts"].append(row)
            print("context", row, flush=True)
            save()
        report["status"] = "complete"
    except (BridgeError, OSError) as error:
        report["status"] = "failed"
        report["error"] = str(error)
        print("FAILED", error, file=sys.stderr, flush=True)
    finally:
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        sampler.stopped.set()
        report["swap_after"] = swap_used()
        report["rss_peak_tail_bytes"] = sampler.peak_bytes
        report["stderr_tail"] = "".join(stderr_lines[-40:])
        save()
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
