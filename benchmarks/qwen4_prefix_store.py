"""SPEED-2026-12-06-QWEN4-PREFIX-STORE: prompt prefixes kept on disk, through the real bridge.

The same greedy requests go through two runs: the reference (`MLXL3_QWEN4_PREFIX_STORE=0`) and the store run
(`MLXL3_QWEN4_PREFIX_STORE=1` on a throwaway folder). Requests, in order:

    A1  conversation A, first turn (system prompt + a long user message of its own)
    B1  conversation B, first turn (same system prompt, another long message): nothing stored
        is a whole prefix of it, and the store run writes the shared system prefix
    A2  conversation A, second turn        -> the store run must resume A from disk
    C1  conversation C, first turn         -> the store run must resume the shared system prefix
    -- bridge shutdown, new bridge --
    A3  conversation A, third turn         -> the store run must resume A written before the stop

The store run must give the text of the reference for every request (greedy), with the cached
token counts above; the reference must report no cached token where the store is the only
source. An error, silence, an early exit, a different text or a missing cache hit is written
with `status: failed`; the report never says `parity: true` after a divergence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_ar_sweep import BridgeError, read_event, summary, swap_used

FOLLOW_UPS = [
    "Name three functions of this file and what each one does, in one line each.",
    "Summarize the whole discussion in one sentence.",
]
QUESTIONS = {
    "A": "In three sentences, explain what this file implements.",
    "B": "List the public types this file defines, one per line.",
    "C": "Which part of this file would you test first? Two sentences.",
}


class Bridge:
    def __init__(self, binary: Path, model: Path, env: dict, timeout: float):
        self.process = subprocess.Popen(
            [str(binary), "bridge", str(model)], env=env, text=True, bufsize=1,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.stderr: list[str] = []
        threading.Thread(target=lambda: self.stderr.extend(self.process.stderr),
                         daemon=True).start()
        self.count = 0
        deadline = time.monotonic() + timeout
        while True:
            event = read_event(self.process, deadline)
            if event.get("type") == "error":
                raise BridgeError(event.get("message"))
            if event.get("type") == "ready":
                break

    def generate(self, messages: list[dict], conversation: str, max_tokens: int, mtp: bool,
                 timeout: float) -> dict:
        self.count += 1
        request_id = f"q4s-{self.count}"
        request = {
            "type": "generate", "request_id": request_id, "conversation_id": conversation,
            "reuse_prompt_cache": True, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.0, "top_k": 0, "repetition_penalty": 1.0,
        }
        if mtp:
            request.update({"mtp": True, "mtp_depth": 2})
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        deadline = time.monotonic() + timeout
        text = ""
        while True:
            event = read_event(self.process, deadline)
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
                return {"stats": stats, "text": text}

    def stop(self, graceful: bool) -> float:
        """Stops the bridge; returns the seconds a graceful stop took (it writes the cache)."""
        started = time.monotonic()
        try:
            if graceful:
                self.process.stdin.write(json.dumps({"type": "shutdown", "request_id": "bye"}) + "\n")
                self.process.stdin.flush()
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise BridgeError("the bridge did not stop within 120 s")
        if graceful and self.process.returncode != 0:
            raise BridgeError(f"the bridge exited with {self.process.returncode}")
        return time.monotonic() - started


def run(args, env: dict, label: str, report: dict, save) -> list[dict]:
    """The five requests on two bridges. Rows are appended to the report as they complete."""
    rows: list[dict] = []
    report[label] = {"rows": rows}
    system = ("You are a careful code reviewer. The file under review follows.\n\n```rust\n"
              + (args.source.read_text() * 8)[: args.system_chars] + "\n```")
    source = args.source.read_text() * 8
    bodies = {name: source[args.system_chars + i * args.user_chars:][: args.user_chars]
              for i, name in enumerate(QUESTIONS)}
    history: dict[str, list[dict]] = {}

    def turn(bridge: Bridge, name: str, conversation: str) -> None:
        messages = history.get(conversation)
        if messages is None:
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": "```rust\n" + bodies[conversation]
                         + "\n```\n\n" + QUESTIONS[conversation]}]
        result = bridge.generate(messages, f"store-{conversation}", args.max_tokens, args.mtp,
                                 args.timeout)
        follow = FOLLOW_UPS[sum(m["role"] == "assistant" for m in messages) % len(FOLLOW_UPS)]
        history[conversation] = messages + [
            {"role": "assistant", "content": result["text"]},
            {"role": "user", "content": follow},
        ]
        row = {"request": name, **summary(result["stats"]),
               "text_sha256": hashlib.sha256(result["text"].encode()).hexdigest(),
               "text_prefix": result["text"][:100]}
        rows.append(row)
        print(label, row, flush=True)
        save()

    bridge = Bridge(args.binary, args.model, env, args.timeout)
    try:
        for name in ("A1", "B1", "A2", "C1"):
            turn(bridge, name, name[0])
    finally:
        report[label]["stop_seconds"] = bridge.stop(graceful=True)
        report[label]["stderr_first"] = "".join(bridge.stderr[-60:])
        report[label]["store_trace"] = [line.strip() for line in bridge.stderr
                                        if "Prefix store" in line or "prefix" in line.lower()]
    bridge = Bridge(args.binary, args.model, env, args.timeout)
    try:
        turn(bridge, "A3", "A")
    finally:
        bridge.stop(graceful=True)
        report[label]["stderr_second"] = "".join(bridge.stderr[-60:])
        report[label]["store_trace"] += [line.strip() for line in bridge.stderr
                                         if "Prefix store" in line or "prefix" in line.lower()]
    save()
    return rows


def check(reference: list[dict], stored: list[dict], chunk: int) -> list[str]:
    """Every way the store run fails its contract; empty when it holds."""
    problems = []
    if [row["request"] for row in reference] != ["A1", "B1", "A2", "C1", "A3"] or len(stored) != 5:
        return ["a run did not complete its five requests"]
    for ref, got in zip(reference, stored):
        name = ref["request"]
        if ref["text_sha256"] != got["text_sha256"]:
            problems.append(f"{name}: text differs from the reference")
        if ref["prompt_tokens"] != got["prompt_tokens"]:
            problems.append(f"{name}: prompt tokens differ from the reference")
    by_name = {row["request"]: row for row in stored}
    ref_by_name = {row["request"]: row for row in reference}
    for name in ("A1", "B1"):
        if by_name[name].get("cached_prompt_tokens"):
            problems.append(f"{name}: a first turn on an empty store reported cached tokens")
    for name in ("A2", "C1", "A3"):
        cached = by_name[name].get("cached_prompt_tokens") or 0
        if cached < chunk or cached % chunk:
            problems.append(f"{name}: {cached} cached tokens, expected whole chunks from the store")
        if ref_by_name[name].get("cached_prompt_tokens"):
            problems.append(f"{name}: the reference resumed without a store (not a store test)")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system-chars", type=int, default=5000)
    parser.add_argument("--user-chars", type=int, default=4500)
    parser.add_argument("--max-tokens", type=int, default=40)
    parser.add_argument("--mtp", action="store_true", help="requests use the integrated MTP head")
    parser.add_argument("--source", type=Path, default=Path("native/src/qwen35.rs"))
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--chunk", type=int, default=512)
    args = parser.parse_args()

    report: dict = {
        "status": "running", "parity": None, "model": str(args.model), "binary": str(args.binary),
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(), "mtp": args.mtp,
        "system_chars": args.system_chars, "swap_before": swap_used(),
        "env": {k: v for k, v in os.environ.items() if k.startswith("MLXL3_")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        args.out.write_text(json.dumps(report, indent=2))

    base = {k: v for k, v in os.environ.items() if not k.startswith("MLXL3_QWEN4_PREFIX_STORE")}
    base["MLXL3_PROMPT_CACHE_TRACE"] = "1"
    # the store is on by default: the reference turns it off
    try:
        with tempfile.TemporaryDirectory(prefix="q4-prefix-store-") as folder:
            reference = run(args, {**base, "MLXL3_QWEN4_PREFIX_STORE": "0"}, "reference", report,
                            save)
            stored = run(args, {**base, "MLXL3_QWEN4_PREFIX_STORE": "1",
                                "MLXL3_QWEN4_PREFIX_STORE_DIR": folder}, "store", report, save)
            files = sorted(Path(folder).glob("*.q4p"))
            report["store"]["files"] = [{"name": f.name, "bytes": f.stat().st_size} for f in files]
            report["store"]["leftovers"] = [f.name for f in Path(folder).iterdir()
                                            if f.suffix != ".q4p"]
        problems = check(reference, stored, args.chunk)
        if not report["store"]["files"]:
            problems.append("the store folder holds no entry")
        if report["store"]["leftovers"]:
            problems.append("the store folder holds temporary files")
        report["problems"] = problems
        report["parity"] = not problems
        report["status"] = "complete" if not problems else "failed"
    except (BridgeError, OSError, KeyError) as error:
        report["status"] = "failed"
        report["parity"] = False
        report["error"] = f"{type(error).__name__}: {error}"
        print("FAILED", error, file=sys.stderr, flush=True)
    finally:
        report["swap_after"] = swap_used()
        save()
    print(json.dumps({k: report.get(k) for k in ("status", "parity", "problems", "error")}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
