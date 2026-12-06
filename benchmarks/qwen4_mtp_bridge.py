"""ENGINE-2026-12-04-QWEN4-MTP: the built-in MTP head of Qwen4-35B-A3B through the real bridge.

`check`: the `ready` fields; greedy MTP1/2/3 emit the token ids, history and budget of the plain
greedy decode (budgets 1 to 64); depths 0 and 4 are refused and the bridge keeps serving;
cancelling an MTP request leaves the next one exact; two turns with the prompt cache reuse
cached tokens and keep the greedy ids; a seeded sampled request is reproducible at each depth.
`bench`: decode throughput of AR and MTP1/2/3 (greedy and the Qwen4 sampled preset), warmup,
then repeats in rotating order. One bridge process, one model. Every request has a deadline;
an error, a silent or exited bridge, or a divergence writes `status: failed` to the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import signal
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
GREEDY = {"temperature": 0.0, "top_k": 1, "repetition_penalty": 1.0}
SAMPLED = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "repetition_penalty": 1.0}


class BridgeError(RuntimeError):
    pass


class Bridge:
    def __init__(self, binary: Path, model: Path, log: list[dict]) -> None:
        self.process = subprocess.Popen(
            [str(binary), "bridge", str(model)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        self.lines: queue.Queue = queue.Queue()
        self.stderr: list[str] = []
        self.log = log
        self.count = 0
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=lambda: self.stderr.extend(self.process.stderr), daemon=True).start()

    def _pump(self) -> None:
        try:
            for line in self.process.stdout:
                self.lines.put(line)
        finally:
            self.lines.put(None)

    def event(self, deadline: float) -> dict:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BridgeError("deadline exceeded while waiting for a bridge event")
        try:
            line = self.lines.get(timeout=remaining)
        except queue.Empty:
            raise BridgeError("bridge was silent until the deadline") from None
        if line is None:
            raise BridgeError(f"bridge exited (code {self.process.poll()})")
        try:
            return json.loads(line)
        except json.JSONDecodeError as error:
            raise BridgeError(f"invalid bridge line: {line[:200]!r}") from error

    def ready(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            event = self.event(deadline)
            if event.get("type") == "error":
                raise BridgeError(event.get("message", "error before ready"))
            if event.get("type") == "ready":
                return event

    def generate(self, timeout: float, depth: int, budget: int, sampling: dict, *,
                 messages: list[dict] | None = None, conversation: str = "q4-mtp",
                 reuse: bool = False, cancel_at: str | None = None, expect_error: bool = False,
                 **extra) -> dict:
        self.count += 1
        request = f"q4mtp-{self.count}"
        body = {
            "type": "generate", "request_id": request, "conversation_id": conversation,
            "messages": messages or [{"role": "user", "content": CODE_PROMPT}],
            "max_tokens": budget, "reuse_prompt_cache": reuse, "mtp": depth > 0,
            "mtp_depth": max(depth, 1), **sampling, **extra,
        }
        self.process.stdin.write(json.dumps(body) + "\n")
        self.process.stdin.flush()
        deadline = time.monotonic() + timeout
        text, cancelled = "", False
        while True:
            event = self.event(deadline)
            if event.get("request_id") not in (None, request):
                continue
            kind = event.get("type")
            if kind == "error":
                if expect_error:
                    return event
                raise BridgeError(f"{request}: {event.get('message')}")
            if cancel_at == kind and not cancelled:
                self.process.send_signal(signal.SIGUSR1)
                cancelled = True
            if kind == "delta":
                text += event.get("text", "")
            elif kind == "cancelled" and cancel_at:
                return event
            elif kind == "complete":
                if expect_error:
                    raise BridgeError(f"{request}: accepted an invalid request {extra}")
                if cancel_at:
                    raise BridgeError(f"{request}: finished without being cancelled")
                stats = event["stats"]
                if stats.get("generated_tokens", 0) <= 0:
                    raise BridgeError(f"{request}: complete event with no generated token")
                result = {"depth": depth, "budget": budget, "text": text,
                          "token_hash": event["token_hash"], "cache_context": event["cache_context"],
                          "stats": stats}
                self.log.append({k: v for k, v in result.items() if k != "cache_context"})
                return result

    def close(self) -> None:
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def acceptance(stats: dict) -> dict:
    proposed, accepted = stats.get("mtp_proposed_tokens"), stats.get("mtp_accepted_tokens")
    return {"proposed": proposed, "accepted": accepted, "blocks": stats.get("mtp_blocks"),
            "rate": accepted / proposed if proposed else None,
            "decode_tps": stats.get("decode_tps"), "generated": stats.get("generated_tokens")}


def same(a: dict, b: dict, label: str) -> None:
    if a["token_hash"] != b["token_hash"]:
        raise BridgeError(f"{label}: token ids changed")
    if a["cache_context"] != b["cache_context"]:
        raise BridgeError(f"{label}: history changed")
    if a["stats"]["generated_tokens"] != b["stats"]["generated_tokens"]:
        raise BridgeError(f"{label}: budget changed")


def check(bridge: Bridge, ready: dict, report: dict, timeout: float, save) -> None:
    fields = {k: ready.get(k) for k in ("mtp_supported", "mtp_builtin", "mtp_max_depth",
                                        "mtp_tune_supported")}
    report["ready_fields"] = fields
    expected = {"mtp_supported": True, "mtp_builtin": True, "mtp_max_depth": 3,
                "mtp_tune_supported": True}  # PRODUCT-2026-12-06-QWEN4-MTP-TUNE
    if fields != expected:
        raise BridgeError(f"ready fields {fields}, expected {expected}")
    rows = report.setdefault("greedy_budgets", [])
    for budget in (1, 2, 3, 4, 17, 64):
        baseline = bridge.generate(timeout, 0, budget, GREEDY)
        if baseline["stats"].get("mtp_proposed_tokens") is not None:
            raise BridgeError("plain request reported MTP drafts")
        for depth in (1, 2, 3):
            actual = bridge.generate(timeout, depth, budget, GREEDY)
            same(baseline, actual, f"budget {budget} depth {depth}")
            if budget >= 17 and not actual["stats"].get("mtp_proposed_tokens"):
                raise BridgeError(f"budget {budget} depth {depth}: the head drafted nothing")
            rows.append({"budget": budget, "depth": depth, **acceptance(actual["stats"])})
        save()
    for depth in (0, 4):
        event = bridge.generate(timeout, 1, 8, GREEDY, expect_error=True, mtp_depth=depth)
        report.setdefault("refused_depths", []).append({"depth": depth, "message": event.get("message")})
    golden = bridge.generate(timeout, 0, 17, GREEDY)
    for depth in (2, 3):
        for phase in ("context_usage", "delta"):
            bridge.generate(timeout, depth, 256, GREEDY, cancel_at=phase)
            same(golden, bridge.generate(timeout, depth, 17, GREEDY), f"after cancel {phase} d{depth}")
            report.setdefault("cancellations", []).append({"depth": depth, "phase": phase})
    save()
    # two turns with the prompt cache: MTP2 against AR, each in its own conversation
    turns = {}
    # the bridge saves a Qwen4 prefix at a multiple of 512 tokens: the first turn is longer
    source = Path(__file__).resolve().parent.parent / "native/src/qwen35.rs"
    long_prompt = ("Here is a Rust source file.\n\n```rust\n" + source.read_text()[:6000]
                   + "\n```\n\nIn three sentences, explain what this file implements.")
    for depth, conversation in ((2, "q4-mtp-cache-mtp"), (0, "q4-mtp-cache-ar")):
        messages = [{"role": "user", "content": long_prompt}]
        first = bridge.generate(timeout, depth, 64, GREEDY, messages=messages,
                                conversation=conversation, reuse=True)
        messages = messages + [{"role": "assistant", "content": first["text"]},
                               {"role": "user", "content": "Now add type hints everywhere."}]
        second = bridge.generate(timeout, depth, 64, GREEDY, messages=messages,
                                 conversation=conversation, reuse=True)
        turns[depth] = (first, second)
        report.setdefault("cache_turns", []).append({
            "depth": depth, "second_cached_prompt_tokens": second["stats"].get("cached_prompt_tokens"),
            "second_prompt_tokens": second["stats"].get("prompt_tokens"), **acceptance(second["stats"])})
    for turn in (0, 1):
        same(turns[0][turn], turns[2][turn], f"cache turn {turn + 1}")
    for depth in (2, 0):
        if not turns[depth][1]["stats"].get("cached_prompt_tokens"):
            raise BridgeError(f"second turn at depth {depth} reused no cached prompt token")
    save()
    # seeded sampling: reproducible at each depth, acceptance recorded
    for depth in (0, 1, 2, 3):
        runs = [bridge.generate(timeout, depth, 128, SAMPLED, seed=20261204) for _ in range(2)]
        if runs[0]["token_hash"] != runs[1]["token_hash"]:
            raise BridgeError(f"sampled depth {depth}: same seed, different tokens")
        report.setdefault("sampled_seeded", []).append(
            {"depth": depth, "token_hash": runs[0]["token_hash"], **acceptance(runs[0]["stats"])})
        save()


def bench(bridge: Bridge, report: dict, timeout: float, repeats: int, tokens: int, save) -> None:
    modes = [0, 1, 2, 3]
    for name, sampling in (("greedy", GREEDY), ("sampled", SAMPLED)):
        rows = report.setdefault(f"bench_{name}", [])
        for depth in modes:  # warmup of every mode, not recorded as a measure
            bridge.generate(timeout, depth, tokens, sampling, seed=7)
        for repeat in range(repeats):
            order = modes[repeat % len(modes):] + modes[:repeat % len(modes)]
            hashes = {}
            for depth in order:
                result = bridge.generate(timeout, depth, tokens, sampling, seed=1000 + repeat)
                hashes[depth] = result["token_hash"]
                rows.append({"repeat": repeat, "order": order, "depth": depth,
                             "token_hash": result["token_hash"], **acceptance(result["stats"])})
                save()
            if name == "greedy" and len(set(hashes.values())) != 1:
                raise BridgeError(f"greedy repeat {repeat}: MTP changed the tokens {hashes}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("check", "bench"), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    report: dict = {"status": "running", "phase": args.phase, "model": str(args.model),
                    "binary": str(args.binary),
                    "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                    "requests": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        args.out.write_text(json.dumps(report, indent=2))

    bridge = Bridge(args.binary, args.model, report["requests"])
    try:
        ready = bridge.ready(args.timeout)
        report["context_limit"] = ready.get("context_limit")
        if args.phase == "check":
            check(bridge, ready, report, args.timeout, save)
        else:
            bench(bridge, report, args.timeout, args.repeats, args.tokens, save)
        report["status"] = "complete"
    except (BridgeError, OSError, KeyError) as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        print("FAILED", report["error"], file=sys.stderr, flush=True)
    finally:
        bridge.close()
        report["stderr_tail"] = "".join(bridge.stderr[-40:])
        save()
    print(json.dumps({k: v for k, v in report.items() if k not in ("requests", "stderr_tail")})[:4000])
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
