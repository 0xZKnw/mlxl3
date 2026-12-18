"""One fresh Nano bridge per passage. Usage: python3 bench.py [--exact-control] A B requests.jsonl NEW_DIR."""

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

MODEL = "NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw"
ORDER = "ABABBAAB"
TIMEOUT = 900


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def fits_context(prompt: int, generated: int) -> bool:
    """post: __return__ == (1 <= generated <= 12 and 1 <= prompt < 2048 - generated)"""
    return prompt > 0 and 0 < generated <= 12 and prompt + generated < 2048


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_input(data, expected):
    requests = [json.loads(line) for line in data.splitlines()]
    check(type(expected) is list and expected, "empty oracle")
    check(len(requests) == 2 * len(expected) + 1 and requests[-1] == {"type": "shutdown"}, "requests")
    seen: set[str] = set()
    for i, ref in enumerate(expected):
        req, ping = requests[2 * i : 2 * i + 2]
        key, n, k = ref["request_id"], ref["prompt_tokens"], ref["generated_tokens"]
        check(type(key) is str and key and key not in seen and key + "-mem" not in seen, "id")
        seen.update((key, key + "-mem"))
        check(type(n) is type(k) is int and fits_context(n, k), "oracle counts")
        check(isinstance(ref["assistant_context"], str) and ref["assistant_context"].strip(), "oracle answer")
        check(req["type"] == "generate" and req["request_id"] == key, "request order")
        check(req["temperature"] == 0 and req["seed"] == 42 and req["max_tokens"] == 12, "sampling")
        check(
            len(req["messages"]) == 1
            and req["messages"][0]["role"] == "user"
            and req["messages"][0]["content"].strip(),
            "prompt",
        )
        check(ping == {"type": "ping", "request_id": key + "-mem"}, "ping order")


def memory(event):
    mem = event["memory"]
    for field in (
        "mlx_active_bytes",
        "mlx_cache_bytes",
        "mlx_peak_bytes",
        "process_footprint_bytes",
        "process_lifetime_peak_bytes",
    ):
        check(type(mem[field]) is int and mem[field] >= int(field != "mlx_cache_bytes"), field)
    check(mem["process_lifetime_peak_bytes"] >= mem["process_footprint_bytes"], "process peak")
    check(mem["mlx_peak_bytes"] >= mem["mlx_active_bytes"], "MLX peak")
    check(type(mem["process_id"]) is int and mem["process_id"] > 0, "pid")
    return mem


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def validate_output(path, expected, *, mode=None):
    data = path.read_bytes()
    check(data.endswith(b"\n"), "truncated output")
    events = iter(json.loads(line) for line in data.splitlines())

    def take(kind, key=None):
        e = next(events, None)
        check(e and e["type"] == kind and e.get("request_id") == key, f"expected {kind} {key}, saw {e}")
        return e

    check(take("loading")["model"] == MODEL, "loading")
    ready = take("ready")
    check(
        ready["bridge_protocol"] == 1
        and ready["model"] == MODEL
        and ready["modules"] == 28985
        and ready["context_limit"] == 2048
        and ready["mlx_version"] == "0.32.2"
        and positive(ready["load_seconds"]),
        "ready",
    )
    initial = memory(ready)
    records = []
    for ref in expected:
        key, n, k = ref["request_id"], ref["prompt_tokens"], ref["generated_tokens"]
        take("generation_mode", key)
        usage = take("context_usage", key)
        check(usage["context_limit"] == 2048 and usage["used_tokens"] == n, "context usage")
        text = ""
        while len(text) < len(ref["assistant_context"]):
            delta = take("delta", key)
            check(delta["phase"] == "answer" and delta["text"], "answer delta")
            text += delta["text"]
        ev = take("complete", key)
        stats = ev["stats"]
        if mode is not None:
            check(mode in ("0", "exact"), "invalid requested mode")
            check(
                stats.get("prefill_mode", "sequential") == ("exact" if mode == "exact" else "sequential"),
                "unexpected prefill implementation",
            )
        check(text == ev["assistant_context"] == ref["assistant_context"], "answer")
        check(ev["context_full"] is False and ev["stop_reason"] == "stop", "incomplete")
        for field, value in (
            ("prompt_tokens", n),
            ("generated_tokens", k),
            ("context_used", n + k),
            ("context_limit", 2048),
        ):
            check(type(stats[field]) is int and stats[field] == value, field)
        for field in ("ttft_seconds", "elapsed_seconds", "prefill_tps"):
            check(positive(stats[field]), field)
        check(stats["ttft_seconds"] <= stats["elapsed_seconds"] <= TIMEOUT, "timing")
        check(
            math.isclose(stats["prefill_tps"] * stats["ttft_seconds"], n, rel_tol=1e-8), "prefill accounting"
        )
        current = memory(take("pong", key + "-mem"))
        check(current["process_id"] == initial["process_id"], "pid")
        records.append(
            dict(
                request_id=key,
                answer=text,
                ready_memory=initial,
                memory=current,
                load_seconds=ready["load_seconds"],
                **stats,
            )
        )
    end = object()
    check(next(events, end) is end, "extra event")
    return records


def run(a, b, requests, out, *, exact_control: bool = False):
    modes = {"A": "exact" if exact_control else "0", "B": "exact"}
    out.mkdir()
    status: dict = {"order": ORDER, "completed": 0, "sessions": []}

    def save(state):
        tmp = out / "status.tmp"
        tmp.write_text(json.dumps(dict(status, status=state), indent=2, allow_nan=False) + "\n")
        tmp.replace(out / "status.json")

    try:
        save("running")
        env = {k: v for k, v in os.environ.items() if not k.startswith("TRELLIS_NANO_")}
        binaries = {"A": a.resolve(), "B": b.resolve()}
        for name, source in [
            ("requests.jsonl", requests),
            ("expected.json", requests.with_name("expected.json")),
        ]:
            (out / name).write_bytes(source.read_bytes())
        payload = (out / "requests.jsonl").read_bytes()
        expected = json.loads((out / "expected.json").read_bytes())
        validate_input(payload, expected)
        hashes = {key: digest(path) for key, path in binaries.items()}
        check(hashes["A"] != hashes["B"], "identical binaries")
        status.update(
            sha256=hashes,
            requests=digest(out / "requests.jsonl"),
            oracle=digest(out / "expected.json"),
            driver=digest(Path(__file__)),
            python=sys.version,
            modes=modes,
        )
        with (out / "runs.jsonl").open("x") as raw:
            for index, engine in enumerate(ORDER):
                env["TRELLIS_NANO_BLOCK"] = modes[engine]
                exe = binaries[engine]
                cmd = [str(exe), "bridge", MODEL, "--context-length", "2048"]
                tag = f"run-{index}"
                session = {"index": index, "engine": engine, "warmup": index < 2}
                entry = dict(session, command=cmd, returncode=None)
                status["sessions"].append(entry)
                save("running")
                check(digest(exe) == hashes[engine], "binary changed")
                stdout = out / (tag + ".out")
                with stdout.open("xb") as stream, (out / (tag + ".err")).open("xb") as err:
                    proc = subprocess.run(
                        cmd, check=False, input=payload, stdout=stream, stderr=err, timeout=TIMEOUT, env=env
                    )
                entry["returncode"] = proc.returncode
                proc.check_returncode()
                diagnostics = (out / (tag + ".err")).read_bytes()
                check(
                    not any(
                        x in diagnostics
                        for x in [
                            b"FIRST ",
                            b"LOGITS ",
                            b"EXPERT ",
                            b"PHASE ",
                            b"PROJECT ",
                            b"LAYER ",
                            b"SUBMIT ",
                        ]
                    ),
                    "instrumented bridge",
                )
                records = validate_output(stdout, expected, mode=modes[engine])
                for rec in records:
                    print(json.dumps(dict(session, **rec), allow_nan=False), file=raw, flush=True)
                status["completed"] += 1
                save("running")
                print(index, engine, *[r["ttft_seconds"] for r in records], flush=True)
        save("complete")
    except BaseException as exc:
        status["error"] = repr(exc)
        save("failed")
        raise


def interrupt(signum, frame):
    raise SystemExit(128 + signum)


def scores(path, expected):
    import re

    lines = [line for line in path.read_text().splitlines() if line.startswith("LOGITS")]
    keys = [(r["prompt_tokens"], i) for r in expected for i in range(r["generated_tokens"] + 1)]
    check(keys and len(lines) == len(keys), "incomplete logits")
    hashes = []
    for line, (n, i) in zip(lines, keys):
        match = re.fullmatch(rf"LOGITS {n} {i} 262144 ([a-f0-9]{{64}})", line)
        if not match:
            raise ValueError("invalid digest")
        hashes.append(match.group(1))
    return hashes


def verify(reference, trial, expected):
    a = scores(reference, expected)
    b = scores(trial, expected)
    check(a == b, "different logits")
    return len(a)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exact-control", action="store_true", help="require the exact path in the first engine too"
    )
    for arg in ("a", "b", "requests", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.a, args.b, args.requests, args.out, exact_control=args.exact_control)
