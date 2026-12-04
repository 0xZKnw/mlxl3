"""SPEED-2026-12-04-QWEN4-PCACHE: time to first token of the next turns of one conversation.

One bridge process. Each case is a conversation of `--turns` greedy turns: a long first user
message (the source file at `chars` characters), then short follow-ups that keep the whole
history, all under the same `conversation_id`. The bridge reports how many prompt tokens came
from the prompt cache. Every request must complete within its deadline; an error, silence, early
exit or a cache count that the run asked for and did not get is written with `status: failed`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_ar_sweep import BridgeError, context_prompt, read_event, summary, swap_used  # noqa: E402

FOLLOW_UPS = [
    "Name three functions of this file and what each one does, in one line each.",
    "Which of them would you test first, and why? Two sentences.",
    "Summarize the whole discussion in one sentence.",
]


def generate(process, messages: list[dict], conversation: str, max_tokens: int, number: int,
             timeout: float) -> dict:
    request_id = f"q4c-{number}"
    process.stdin.write(
        json.dumps(
            {
                "type": "generate",
                "request_id": request_id,
                "conversation_id": conversation,
                "reuse_prompt_cache": True,
                "messages": messages,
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
            return {"stats": stats, "text": text,
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contexts", default="8000,30000,60000")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--source", type=Path, default=Path("native/src/qwen35.rs"))
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--expect-cache", action="store_true",
                        help="fail when a follow-up turn reuses no cached prompt token")
    args = parser.parse_args()
    if not 2 <= args.turns <= len(FOLLOW_UPS) + 1:
        parser.error(f"--turns must be in 2..={len(FOLLOW_UPS) + 1}")

    report: dict = {
        "status": "running", "model": str(args.model), "binary": str(args.binary),
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "swap_before": swap_used(), "cases": [],
        "env": {k: v for k, v in os.environ.items() if k.startswith("MLXL3_")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        args.out.write_text(json.dumps(report, indent=2))

    process = subprocess.Popen(
        [str(args.binary), "bridge", str(args.model)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    stderr_lines: list[str] = []
    threading.Thread(target=lambda: stderr_lines.extend(process.stderr), daemon=True).start()
    try:
        deadline = time.monotonic() + args.timeout
        while True:
            event = read_event(process, deadline)
            if event.get("type") == "error":
                raise BridgeError(event.get("message"))
            if event.get("type") == "ready":
                break
        save()
        source = args.source.read_text()
        number = 0
        for chars in [int(c) for c in args.contexts.split(",") if c]:
            conversation = f"cache-{chars}"
            messages = [{"role": "user", "content": context_prompt(source, chars)}]
            case = {"chars": chars, "turns": []}
            report["cases"].append(case)
            for turn in range(args.turns):
                number += 1
                result = generate(process, messages, conversation, args.max_tokens, number,
                                  args.timeout)
                row = {"turn": turn, **summary(result["stats"]),
                       "text_sha256": result["text_sha256"], "text_prefix": result["text"][:120]}
                case["turns"].append(row)
                print("turn", chars, row, flush=True)
                save()
                if args.expect_cache and turn > 0 and not row.get("cached_prompt_tokens"):
                    raise BridgeError(f"turn {turn} of {chars} chars reused no cached token")
                if turn + 1 < args.turns:
                    messages = messages + [
                        {"role": "assistant", "content": result["text"]},
                        {"role": "user", "content": FOLLOW_UPS[turn]},
                    ]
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
        report["swap_after"] = swap_used()
        report["stderr_tail"] = "".join(stderr_lines[-40:])
        save()
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
