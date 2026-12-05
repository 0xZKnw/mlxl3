"""ENGINE-2026-12-05-QWEN4-VISION: Qwen4 image input through the real bridge.

`text`: greedy token hashes of text-only prompts (AR and MTP1), to compare two binaries: a
prompt without an image must keep the exact output of the engine before vision.
`vision`: the `ready` image flag, then synthetic pictures the model must read (dominant colour,
the number 42, a square on the left or the right of a wide picture, AR and MTP1), and a text
prompt after them that must keep its hash.
`recall` (ENGINE-2026-12-05-QWEN4-INDEX-ROPE): a synthetic document of about 12k tokens with 16
facts spread through it, 8 greedy questions; the report counts the exact answers, to compare two
binaries past the indexer's 2,048-token budget. One bridge process, one model. Every request has a
deadline; an error, a silent or exited bridge, or a wrong answer writes `status: failed`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_mtp_bridge import CODE_PROMPT, GREEDY, Bridge, BridgeError  # noqa: E402

TEXT_PROMPTS = [
    CODE_PROMPT,
    "Explain in two short paragraphs why the sky is blue, then list three related phenomena.",
]


def picture(kind: str) -> str:
    from PIL import Image, ImageDraw, ImageFont

    if kind in ("red", "green", "blue"):
        image = Image.new("RGB", (320, 256), kind)
    elif kind == "number":
        image = Image.new("RGB", (384, 256), "white")
        font = ImageFont.load_default(size=180)
        ImageDraw.Draw(image).text((70, 20), "42", fill="black", font=font)
    elif kind in ("left", "right"):
        image = Image.new("RGB", (640, 256), "white")
        x = 60 if kind == "left" else 460
        ImageDraw.Draw(image).rectangle((x, 68, x + 120, 188), fill="red")
    else:
        raise ValueError(kind)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


CASES = [
    ("red", "What is the main colour of this picture? Answer with one word.", ["red"]),
    ("green", "What is the main colour of this picture? Answer with one word.", ["green"]),
    ("blue", "What is the main colour of this picture? Answer with one word.", ["blue"]),
    ("number", "What number is written in this picture? Answer with the number only.", ["42"]),
    ("left", "Is the red square in the left half or the right half of the picture? "
             "Answer with one word: left or right.", ["left"]),
    ("right", "Is the red square in the left half or the right half of the picture? "
              "Answer with one word: left or right.", ["right"]),
]


def answer(text: str) -> str:
    """The reply after the reasoning, lower case."""
    return text.rsplit("</think>", 1)[-1].strip().lower()


def text_hashes(bridge: Bridge, timeout: float, rows: list) -> None:
    for index, prompt in enumerate(TEXT_PROMPTS):
        for depth in (0, 1):
            result = bridge.generate(timeout, depth, 96, GREEDY, conversation=f"text-{index}",
                                     messages=[{"role": "user", "content": prompt}])
            rows.append({"prompt": index, "depth": depth, "token_hash": result["token_hash"],
                         "generated": result["stats"]["generated_tokens"]})


def vision(bridge: Bridge, ready: dict, report: dict, timeout: float, save) -> None:
    report["images_supported"] = ready.get("images_supported")
    if ready.get("images_supported") is not True:
        raise BridgeError(f"ready says images_supported={ready.get('images_supported')}")
    rows = report.setdefault("cases", [])
    failures = []
    for kind, question, expected in CASES:
        url = picture(kind)
        for depth in (0, 1):
            messages = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": question}]}]
            started = time.monotonic()
            result = bridge.generate(timeout, depth, 512, GREEDY, messages=messages,
                                     conversation=f"vision-{kind}", reasoning_effort="low")
            reply = answer(result["text"])
            passed = any(word in reply for word in expected)
            if kind in ("left", "right"):
                other = "right" if kind == "left" else "left"
                passed = passed and other not in reply
            rows.append({"kind": kind, "depth": depth, "reply": reply[:200], "passed": passed,
                         "seconds": round(time.monotonic() - started, 2),
                         "prompt_tokens": result["stats"].get("prompt_tokens"),
                         "generated": result["stats"]["generated_tokens"]})
            if not passed:
                failures.append(f"{kind} d{depth}: {reply[:80]!r}")
            save()
    after = report.setdefault("text_after_images", [])
    text_hashes(bridge, timeout, after)
    if failures:
        raise BridgeError("wrong answers: " + "; ".join(failures))


VAULTS = ["Amber", "Basalt", "Cobalt", "Dune", "Ember", "Fjord", "Garnet", "Heron", "Indigo",
          "Juniper", "Krypton", "Lichen", "Marrow", "Nimbus", "Onyx", "Pewter"]
WORDS = ("river lantern copper meadow signal harbor quiet orbit timber falcon granite velvet "
         "compass ladder thunder pocket mirror canyon saddle beacon window marble hollow "
         "ribbon cellar frost willow anchor ember shadow").split()


def recall_document(seed: int = 7) -> tuple[str, dict[str, int]]:
    state = seed

    def draw(n: int) -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return (state >> 33) % n

    codes = {name: 1000 + draw(9000) for name in VAULTS}
    lines = []
    for index in range(720):
        words = [WORDS[draw(len(WORDS))] for _ in range(9)]
        lines.append(f"Entry {index}: the {words[0]} near the {words[1]} kept its {words[2]}, "
                     f"while a {words[3]} {words[4]} crossed the {words[5]} {words[6]} "
                     f"by the {words[7]} {words[8]}.")
        if index % 45 == 20:
            name = VAULTS[index // 45]
            lines.append(f"Note: the access code of the {name} vault is {codes[name]}.")
    return "\n".join(lines), codes


def recall(bridge: Bridge, report: dict, timeout: float, save) -> None:
    document, codes = recall_document()
    rows = report.setdefault("recall", [])
    for name in VAULTS[::2]:
        question = (f"{document}\n\nAccording to the notes above, what is the access code of the "
                    f"{name} vault? Answer with the number only.")
        result = bridge.generate(timeout, 0, 256, GREEDY, conversation=f"recall-{name}",
                                 messages=[{"role": "user", "content": question}],
                                 reasoning_effort="low")
        reply = answer(result["text"])
        rows.append({"vault": name, "expected": codes[name], "reply": reply[-120:],
                     "passed": str(codes[name]) in reply,
                     "prompt_tokens": result["stats"].get("prompt_tokens"),
                     "token_hash": result["token_hash"]})
        save()
    report["recall_passed"] = sum(row["passed"] for row in rows)
    if any((row["prompt_tokens"] or 0) <= 2048 for row in rows):
        raise BridgeError("the recall prompt does not exceed the indexer budget")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("text", "vision", "recall"))
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    log: list[dict] = []
    report: dict = {"phase": args.phase, "binary": str(args.binary), "model": str(args.model),
                    "status": "running"}

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    bridge = Bridge(args.binary, args.model, log)
    try:
        ready = bridge.ready(args.timeout)
        if args.phase == "text":
            text_hashes(bridge, args.timeout, report.setdefault("text", []))
        elif args.phase == "recall":
            recall(bridge, report, args.timeout, save)
        else:
            vision(bridge, ready, report, args.timeout, save)
        report["status"] = "passed"
    except (BridgeError, OSError, KeyError, ValueError) as error:
        report["status"] = "failed"
        report["error"] = str(error)
    finally:
        bridge.close()
        report["stderr_tail"] = bridge.stderr[-20:]
        save()
    print(json.dumps({k: report.get(k) for k in ("status", "error")}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
