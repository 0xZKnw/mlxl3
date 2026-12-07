"""SPEED-2026-12-07-QWEN4-IMAGE-PCACHE: an Agent-like conversation that reads document pages.

One bridge process, one conversation with the prompt cache: a long text turn, then turns that
add page images (PNG files), then a text question about them. Each turn is greedy with the MTP
head (`--depth`, as the Agent runs it), with a small budget, so that its time is mostly the
prompt read. The report keeps, per turn: wall time, prompt tokens, tokens from the cache and the
hash of the generated ids (two binaries with the same numeric contract must give the same
hashes). An error, a silent or exited bridge, or a turn that generated nothing writes
`status: failed`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_ar_sweep import context_prompt, swap_used  # noqa: E402
from qwen4_mtp_bridge import GREEDY, Bridge, BridgeError  # noqa: E402


def image_part(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


def turns(pages: list[Path], source: str, chars: int) -> list[list[dict] | str]:
    """User contents of the conversation, in order."""
    if len(pages) < 5:
        raise ValueError("five page images are needed")
    return [
        context_prompt(source, chars) + "\n\nI will send you the pages of a document next.",
        [image_part(pages[0]), image_part(pages[1]),
         {"type": "text", "text": "Here are pages 1 and 2. Summarize them in one sentence."}],
        [image_part(pages[2]), image_part(pages[3]), image_part(pages[4]),
         {"type": "text", "text": "Here are pages 3 to 5. Summarize them in one sentence."}],
        "Which Git branches appear on page 3? List their names only.",
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pages", type=Path, nargs="+", required=True)
    parser.add_argument("--source", type=Path, default=Path("native/src/qwen35.rs"))
    parser.add_argument("--chars", type=int, default=10000)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    report: dict = {
        "status": "running", "model": str(args.model), "binary": str(args.binary),
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "pages": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in args.pages],
        "depth": args.depth, "max_tokens": args.max_tokens, "chars": args.chars,
        "swap_before": swap_used(), "turns": [],
        "env": {k: v for k, v in os.environ.items() if k.startswith("MLXL3_")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        args.out.write_text(json.dumps(report, indent=2))

    log: list[dict] = []
    bridge = Bridge(args.binary, args.model, log)
    try:
        started = time.monotonic()
        ready = bridge.ready(args.timeout)
        report["load_seconds"] = round(time.monotonic() - started, 2)
        if ready.get("images_supported") is not True:
            raise BridgeError(f"ready says images_supported={ready.get('images_supported')}")
        messages: list[dict] = []
        for number, content in enumerate(turns(args.pages, args.source.read_text(), args.chars)):
            messages.append({"role": "user", "content": content})
            started = time.monotonic()
            result = bridge.generate(args.timeout, args.depth, args.max_tokens, GREEDY,
                                     messages=messages, conversation="image-cache", reuse=True)
            seconds = time.monotonic() - started
            stats = result["stats"]
            row = {
                "turn": number, "seconds": round(seconds, 3),
                "prompt_tokens": stats.get("prompt_tokens"),
                "cached_prompt_tokens": stats.get("cached_prompt_tokens"),
                "generated": stats.get("generated_tokens"),
                "ttft_seconds": stats.get("ttft_seconds"),
                "prefill_tps": stats.get("prefill_tps"),
                "decode_tps": stats.get("decode_tps"),
                "token_hash": result["token_hash"],
            }
            report["turns"].append(row)
            print("turn", row, flush=True)
            save()
            messages.append({"role": "assistant", "content": result["text"]})
        report["total_seconds"] = round(sum(t["seconds"] for t in report["turns"]), 3)
        report["status"] = "complete"
    except (BridgeError, OSError, ValueError, KeyError) as error:
        report["status"] = "failed"
        report["error"] = str(error)
        print("FAILED", error, file=sys.stderr, flush=True)
    finally:
        bridge.close()
        report["swap_after"] = swap_used()
        report["stderr_tail"] = "".join(bridge.stderr[-40:])
        save()
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
