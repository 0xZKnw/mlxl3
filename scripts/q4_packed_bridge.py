"""Cold Qwen4 bridge smoke, differential qualification and sequential paired timings."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import selectors
import signal
import statistics
import subprocess
import time
from pathlib import Path

MASK = 2**64 - 1
INITIAL = 0xCBF29CE484222325
PRIME = 0x100000001B3
LIMIT = 16 * 1024**2
HEAD_BASELINES = ("gen", "full")
DECODE_BASELINES = ("p1", *HEAD_BASELINES)


def digest_file(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
        return h.hexdigest()


def dump(path, obj):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    temp.replace(path)


def fnv_step(h, token):
    for b in token.to_bytes(4, "little"):
        h = ((h ^ b) * PRIME) & MASK
    return h


def fingerprint(ids):
    h = INITIAL
    for token in ids:
        h = fnv_step(h, token)
    return f"{h:016x}"


def ids_for_byte_pieces(tokenizer, symbols, n, goal):
    options = {}
    explored = 0

    def visit(pos, path, h):
        nonlocal explored
        explored += 1
        if explored > 150000:
            return None
        if len(path) == n:
            return path if pos == len(symbols) and f"{h:016x}" == goal else None
        if len(symbols) - pos < n - len(path):
            return None
        if pos not in options:
            options[pos] = []
            for end in range(len(symbols), pos, -1):
                token = tokenizer.token_to_id(symbols[pos:end])
                if token is not None:
                    options[pos].append((end, token))
        for end, token in options[pos]:
            answer = visit(end, path + [token], fnv_step(h, token))
            if answer is not None:
                return answer
            if explored > 150000:
                break
        return None

    return visit(0, [], INITIAL)


def ordered_hash(event):
    goal = event.get("token_hash")
    if not isinstance(goal, str) or re.fullmatch("[a-f0-9]{16}", goal) is None:
        raise ValueError(f"bad ordered-token hash {goal!r}")
    return goal


def ids_for(tokenizer, event, fragments):
    n = event["stats"]["generated_tokens"]
    goal = ordered_hash(event)
    texts = dict.fromkeys(
        x
        for x in [
            event.get("cache_context"),
            "".join(t for _, t in fragments),
            event.get("assistant_context"),
        ]
        if isinstance(x, str) and x
    )
    candidates = [tokenizer.encode(t, add_special_tokens=False).ids for t in texts]
    candidates.append(
        [i for _, t in fragments for i in tokenizer.encode(t, add_special_tokens=False).ids]
    )
    for ids in candidates:
        if len(ids) == n and fingerprint(ids) == goal:
            return ids
    # The model can generate an alternative BPE segmentation of the exact same bytes.
    # Check only byte pieces present in this tokenizer and verify the engine's hash.
    if tokenizer.token_to_id("Ġ") is None:
        raise ValueError("cannot verify generated ids: unexpected tokenizer")
    natural = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    coded = {b: chr(b) for b in natural}
    for index, b in enumerate(i for i in range(256) if i not in natural):
        coded[b] = chr(256 + index)
    for string in texts:
        raw = string.encode()
        if not raw or len(raw) > 1024:
            continue
        symbols = "".join(coded[b] for b in raw)
        result = ids_for_byte_pieces(tokenizer, symbols, n, goal)
        if result is not None:
            return result
    raise ValueError(
        f"cannot reconstruct and verify {n} generated IDs from available bridge text, hash={goal}"
    )


def prompt(tokenizer, target, kind, pair, decode=False):
    intro = f"Archive {pair + 1:02d}, {kind}. "
    if kind == "smoke":
        end = "Using ordinary geography, what is the capital city of France? Reply with just the city name."
    elif decode:
        end = (
            "Write a complete Python module implementing a thread-safe LRU cache with per-entry "
            "expiration. Include type hints, detailed docstrings, and ten pytest tests covering "
            "eviction, expiration and concurrency. Output only the full code."
        )
    else:
        end = "Write twelve different English words describing the archive in one sentence. Start with The archive and continue."
    # The published Qwen4 non-thinking template adds 23 tokens around this one-message frame.
    # The complete event independently supplies the actual engine-tokenized size.
    text = "".join(
        f"Record {i}: The museum preserves letters, maps and photographs from the region.\n"
        for i in range(max(16, target // 6))
    )

    def message(k):
        return intro + text[:k] + "\n" + end

    lo, hi = 0, len(text)
    desired = max(1, target - 23)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tokenizer.encode(message(mid), add_special_tokens=False).ids) <= desired:
            lo = mid
        else:
            hi = mid - 1
    return message(lo)


def positive(stats, name):
    value = stats.get(name)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def check_memory(memory, location):
    for field in ("mlx_active_bytes", "process_footprint_bytes", "process_lifetime_peak_bytes"):
        value = memory.get(field) if isinstance(memory, dict) else None
        if type(value) is not int or value <= 0:
            raise ValueError(f"{location}.memory.{field} must be a positive integer, got {value!r}")


def check(event, target, budget, smoke):
    s = event.get("stats")
    if not isinstance(s, dict):
        # Invalid wire data is a protocol value error, including a non-object field.
        raise ValueError("missing completion stats")  # noqa: TRY004
    for k in (
        "prompt_tokens",
        "evaluated_prompt_tokens",
        "cached_prompt_tokens",
        "generated_tokens",
        "decode_tokens",
    ):
        if type(s.get(k)) is not int:
            raise ValueError(f"missing/invalid {k}")
    if s["cached_prompt_tokens"] != 0 or s["evaluated_prompt_tokens"] != s["prompt_tokens"]:
        raise ValueError("prompt was cached or only partly evaluated")
    if abs(s["prompt_tokens"] - target) > max(18, target * 0.08):
        raise ValueError(f"prompt length mismatch: {s['prompt_tokens']} vs target {target}")
    if not 0 < s["generated_tokens"] <= budget or (not smoke and s["generated_tokens"] != budget):
        raise ValueError(f"generation length mismatch: {s['generated_tokens']} vs budget {budget}")
    if s["decode_tokens"] != s["generated_tokens"] - 1:
        raise ValueError("unexpected decode token count")
    if event.get("context_full") is not False or event.get("stop_reason") not in (
        "max_tokens",
        "eos",
    ):
        raise ValueError(
            f"bad generation termination: {event.get('stop_reason')!r}, context_full={event.get('context_full')!r}"
        )
    for k in ("prefill_seconds", "ttft_seconds", "prefill_tps"):
        positive(s, k)
    if s["decode_tokens"] > 0:
        positive(s, "decode_seconds")
        positive(s, "decode_tps")
    for k in (
        "mtp_proposed_tokens",
        "dflash_proposed_tokens",
        "dspark_proposed_tokens",
        "lookup_proposed_tokens",
        "mtp_accepted_tokens",
        "dflash_accepted_tokens",
        "dspark_accepted_tokens",
        "lookup_accepted_tokens",
        "cached_prompt_tokens",
    ):
        if s.get(k) is not None and (type(s[k]) is not int or s[k] != 0):
            raise ValueError(f"unexpected {k}={s[k]}")
    return s


class Wire:
    def __init__(self, process, raw):
        self.p, self.raw, self.buffer = process, raw, bytearray()
        for f in (process.stdout, process.stdin):
            os.set_blocking(f.fileno(), False)

    def wait(self, f, events, deadline):
        with selectors.DefaultSelector() as sel:
            sel.register(f, events)
            if not sel.select(max(0, deadline - time.monotonic())):
                raise TimeoutError("bridge deadline expired")

    def record(self, direction, data):
        self.raw.write(
            json.dumps(
                {"t": time.monotonic(), "direction": direction, "data": data}, ensure_ascii=False
            )
            + "\n"
        )
        self.raw.flush()

    def send(self, payload, deadline):
        data = memoryview((json.dumps(payload, ensure_ascii=False) + "\n").encode())
        self.record("request", payload)
        while data:
            self.wait(self.p.stdin, selectors.EVENT_WRITE, deadline)
            try:
                k = os.write(self.p.stdin.fileno(), data)
            except BlockingIOError:
                continue
            if k <= 0:
                raise BrokenPipeError("bridge refused request")
            data = data[k:]

    def read(self, deadline):
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("bridge event timeout")
            nl = self.buffer.find(b"\n")
            if nl >= 0:
                line = bytes(self.buffer[:nl])
                del self.buffer[: nl + 1]
                try:
                    obj = json.loads(
                        line, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v))
                    )
                except (ValueError, UnicodeDecodeError):
                    self.record("invalid", line[:4096].decode(errors="replace"))
                    raise
                self.record("response", obj)
                if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
                    raise ValueError("invalid bridge event")
                if obj["type"] in ("error", "cancelled"):
                    raise RuntimeError(obj)
                return obj
            self.wait(self.p.stdout, selectors.EVENT_READ, deadline)
            try:
                data = os.read(self.p.stdout.fileno(), 65536)
            except BlockingIOError:
                continue
            if not data:
                raise EOFError(
                    f"bridge closed early: exit={self.p.poll()}, buffered={len(self.buffer)}"
                )
            self.buffer.extend(data)
            if len(self.buffer) > LIMIT:
                raise ValueError("bridge event exceeds limit")


def request(wire, tokenizer, req_id, body, target, budget, smoke, timeout, decode=False):
    payload = {
        "type": "generate",
        "request_id": req_id,
        "conversation_id": req_id,
        "messages": [{"role": "user", "content": body}],
        "max_tokens": budget,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "seed": 37,
        "repetition_penalty": 1.0,
        "reasoning_effort": "none",
        "mtp": False,
        "dspark": False,
        "dflash2": False,
        "lookup": False,
        "reuse_prompt_cache": False,
        "live_prompt_cache": False,
        "mcp_enabled": False,
    }
    start = time.monotonic()
    deadline = start + timeout
    wire.send(payload, deadline)
    fragments = []
    mode_seen = False
    context = None
    while True:
        event = wire.read(deadline)
        kind = event["type"]
        if event.get("request_id") != req_id:
            raise ValueError(f"wrong request ID in {kind}: {event.get('request_id')!r}")
        if kind == "complete":
            break
        if kind == "delta":
            if not isinstance(event.get("text"), str) or not isinstance(event.get("phase"), str):
                raise ValueError("malformed delta")
            fragments.append((event["phase"], event["text"]))
        elif kind == "generation_mode":
            if mode_seen or any(
                event.get(k) is not False
                for k in ("mtp_requested", "mtp_active", "dflash_requested", "dflash_active")
            ):
                raise ValueError(f"wrong or duplicate generation mode: {event}")
            mode_seen = True
        elif kind == "context_usage":
            if context is not None or type(event.get("used_tokens")) is not int:
                raise ValueError("bad context telemetry")
            context = event["used_tokens"]
        elif kind not in ("generation_status",):
            raise ValueError(f"unexpected event {kind}")
    elapsed = time.monotonic() - start
    stats = check(event, target, budget, smoke)
    if not mode_seen or context != stats["prompt_tokens"]:
        raise ValueError("missing or inconsistent runtime mode/context")
    if decode:
        token_hash = ordered_hash(event)
        if token_hash == f"{INITIAL:016x}" or event["stop_reason"] != "max_tokens":
            raise ValueError("expected a full decode budget and a non-empty ordered-token hash")
        for count, seconds, rate in (
            ("decode_tokens", "decode_seconds", "decode_tps"),
            ("evaluated_prompt_tokens", "prefill_seconds", "prefill_tps"),
        ):
            if not math.isclose(stats[count] / stats[seconds], stats[rate], rel_tol=1e-6):
                raise ValueError(f"inconsistent {rate}")
        # elapsed_seconds includes bridge finalization beyond the timed generation round.
        if stats["ttft_seconds"] + 1e-6 < stats["prefill_seconds"]:
            raise ValueError("prefill exceeds first-token latency")
        if (
            positive(stats, "elapsed_seconds") + 1e-6
            < stats["ttft_seconds"] + stats["decode_seconds"]
        ):
            raise ValueError("generation times exceed elapsed_seconds")
        ids = {}
    else:
        ids = {"generated_ids": ids_for(tokenizer, event, fragments)}
    answer = "".join(t for phase, t in fragments if phase == "answer")
    if not answer.strip():
        raise ValueError("empty visible answer")
    if (
        smoke
        and re.fullmatch(
            r"(?is)(?:the capital(?: city)? of france is\s+)?(?:\*\*)?paris(?:\*\*)?[.!\s]*",
            answer.strip(),
        )
        is None
    ):
        raise ValueError(f"capital-of-France smoke answer is not Paris: {answer!r}")
    return {
        "request_id": req_id,
        "target": target,
        "prompt_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "elapsed_wall": elapsed,
        "stats": stats,
        "token_hash": event["token_hash"],
        **ids,
        "answer": answer,
        "stop_reason": event["stop_reason"],
    }


def conditions():
    data = {}
    for key, cmd in {
        "battery": ["pmset", "-g", "batt"],
        "thermal": ["pmset", "-g", "therm"],
        "swap": ["sysctl", "-n", "vm.swapusage"],
    }.items():
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3, check=False)
            data[key] = (
                r.stdout.strip()
                if r.returncode == 0 and r.stdout.strip()
                else {"unavailable": r.stderr.strip()}
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            data[key] = {"unavailable": str(exc)}
    return data


def arm_flags(baseline, arm):
    """Set all optimization switches explicitly for this comparison."""
    decode = baseline in DECODE_BASELINES
    candidate = arm == "B"
    return {
        "TRELLIS_Q4_REFERENCE": "1" if baseline == "reference" and arm == "A" else "0",
        "TRELLIS_Q4_P0": "1"
        if decode or baseline == "p0" or (baseline == "packed" and candidate)
        else "0",
        "TRELLIS_Q4_P1": "1" if decode or (baseline == "p0" and candidate) else "0",
        "TRELLIS_Q4_DECODE": "1" if baseline == "gen" or (decode and candidate) else "0",
        "TRELLIS_Q4_HEAD": "1" if baseline in HEAD_BASELINES and candidate else "0",
    }


def run_arm(args, tokenizer, arm, serial, pair, run, reference, persist):
    env = {
        **os.environ,
        **run["flags"],
        "MLXL3_QWEN4_PREFIX_STORE": "0",
    }
    name = f"{serial:02d}-{arm}"
    run["conditions_before"] = conditions()
    start = time.monotonic()
    log = args.out / f"{name}.jsonl"
    with log.open("x") as raw, (args.out / f"{name}.stderr").open("xb") as err:
        proc = subprocess.Popen(
            [str(args.binary), "bridge", str(args.model)],
            env=env,
            stdout=subprocess.PIPE,
            stdin=subprocess.PIPE,
            stderr=err,
            start_new_session=True,
            bufsize=0,
        )
        try:
            wire = Wire(proc, raw)
            while True:
                event = wire.read(start + args.load_timeout)
                if event["type"] == "ready":
                    break
                if event["type"] not in ("loading", "load_progress", "progress", "status"):
                    raise ValueError(f"unexpected event before ready: {event}")
            if not isinstance(event.get("model"), str) or not event["model"]:
                raise ValueError("invalid ready model")
            run.update(ready=event, load_wall_seconds=time.monotonic() - start)
            if args.baseline in HEAD_BASELINES:
                check_memory(event.get("memory"), "ready")
            persist()
            todo = (
                [("smoke", 96)]
                if args.mode == "smoke"
                else [("warmup", max(args.lengths)), ("smoke", 96)]
                + [("timed", n) for n in args.lengths] * args.repeat
            )
            for i, (kind, target) in enumerate(todo):
                repetition = (i - 2) // len(args.lengths) if kind == "timed" else 0
                decode = args.baseline in DECODE_BASELINES and kind != "smoke"
                body = prompt(tokenizer, target, kind, pair * args.repeat + repetition, decode)
                budget = 12 if kind == "smoke" else args.tokens
                if decode and kind == "warmup":
                    budget = 8
                req_id = f"{name}-{kind}-{target}-{i}"
                wire.record("begin", {"request_id": req_id, "kind": kind, "target": target})
                row = request(
                    wire,
                    tokenizer,
                    req_id,
                    body,
                    target,
                    budget,
                    kind == "smoke",
                    args.timeout,
                    decode,
                )
                row["kind"] = kind
                run["requests"].append(row)
                if args.baseline in HEAD_BASELINES and kind == "timed":
                    check_memory(row["stats"].get("memory"), "timed.stats")
                persist()
                key = (pair, kind, target, repetition)
                s = row["stats"]
                identity = (
                    row["prompt_sha256"],
                    s["prompt_tokens"],
                    s["generated_tokens"],
                    row["token_hash"],
                    row.get("generated_ids"),
                    row["answer"],
                    row["stop_reason"],
                )
                other = reference.setdefault(key, identity)
                if other != identity:
                    raise ValueError(
                        f"paired A/B disagreement at {req_id}: expected {other!r}, got {identity!r}"
                    )
            proc.stdin.close()
            if proc.wait(timeout=15) != 0:
                raise RuntimeError(f"bridge exit {proc.returncode}")
            # Unsolicited output after final completion would be lost between runs.
            tail = proc.stdout.read()
            if tail is None:
                raise RuntimeError("bridge stdout remained open after process exit")
            residue = bytes(wire.buffer) + tail
            if residue.strip():
                wire.record("trailing", residue[:4096].decode(errors="replace"))
                raise ValueError("unexpected trailing bridge events")
            run["finished"] = True
        finally:
            if not run["finished"]:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait(timeout=10)
            proc.stdin.close()
            proc.stdout.close()
            run["exit"] = proc.returncode
            run["conditions_after"] = conditions()
            persist()


def change_pct(baseline, candidate, metric):
    return 100 * (candidate[metric] / baseline[metric] - 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--mode", choices=("smoke", "qualify", "time"), required=True)
    p.add_argument(
        "--baseline",
        choices=("reference", "packed", "p0", *DECODE_BASELINES),
        default="reference",
        help="reference: scalar vs packed, packed: packed vs P0, p0: P0 vs P1, "
        "p1: P1 vs G6, gen: G6 vs final, full: P1 vs final",
    )
    p.add_argument(
        "--order", help="A=baseline, B=candidate; each consecutive pair must be AB or BA"
    )
    p.add_argument(
        "--lengths",
        help="comma-separated target prompt lengths; actual count recorded",
    )
    p.add_argument(
        "--repeat",
        type=int,
        choices=range(1, 17),
        help="consecutive prompt sets per process, with distinct text and a single warm-up",
    )
    p.add_argument("--tokens", type=int, help="128 for decode comparisons; 4 to 12 for prefill")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--load-timeout", type=float, default=600)
    a = p.parse_args()
    a.binary = a.binary.expanduser().resolve()
    a.model = a.model.expanduser().resolve()
    a.out = a.out.expanduser().resolve()
    if not a.binary.is_file() or not os.access(a.binary, os.X_OK) or not a.model.is_dir():
        p.error("executable and model folder required")
    if not all(math.isfinite(x) and x > 0 for x in (a.timeout, a.load_timeout)):
        p.error("timeouts must be finite and positive")
    decode = a.baseline in DECODE_BASELINES
    if a.tokens is None:
        a.tokens = 128 if decode else 8
    if (decode and a.tokens != 128) or (not decode and not 4 <= a.tokens <= 12):
        p.error("--tokens must be 128 for p1, gen and full, or in [4,12] for prefill comparisons")
    if a.repeat is None:
        a.repeat = 2 if decode and a.mode == "time" else 1
    a.order = (
        a.order or {"smoke": "B", "qualify": "AB", "time": "ABBA" if decode else "ABBABAAB"}[a.mode]
    ).upper()
    if a.lengths is None:
        a.lengths = "128" if decode else "128,512"
    try:
        a.lengths = [int(x) for x in a.lengths.split(",")]
    except ValueError:
        p.error("invalid --lengths")
    if (
        not a.lengths
        or len(set(a.lengths)) != len(a.lengths)
        or not all(48 <= x <= 131072 for x in a.lengths)
    ):
        p.error("--lengths must be unique integers in [48,131072]")
    if a.mode == "smoke":
        if a.repeat != 1:
            p.error("smoke does not contain measured prompts")
        if a.order not in ("A", "B", "AB", "BA"):
            p.error("smoke order must be A, B, AB or BA")
    elif re.fullmatch("(?:AB|BA)+", a.order) is None or (
        a.mode == "time" and len(a.order) not in ((4, 8) if decode else (8,))
    ):
        p.error("use complete AB/BA pairs (four pairs for time mode; decode also accepts two)")
    a.out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "parity": None if len(a.order) == 1 else False,
        "mode": a.mode,
        "baseline": a.baseline,
        "repeat": a.repeat,
        "order": a.order,
        "target_prompt_lengths": a.lengths,
        "max_tokens": a.tokens,
        "timed_identity": "engine_token_hash_and_text" if decode else "verified_token_ids_and_text",
        "binary": str(a.binary),
        "model": str(a.model),
        "runs": [],
        "preset": {
            "mtp": False,
            "dspark": False,
            "dflash2": False,
            "lookup": False,
            "prefix_store": False,
            "prompt_reuse": False,
            "thinking": False,
            "temperature": 0,
            "top_k": 1,
            "repetition_penalty": 1,
            "seed": 37,
            **{
                f"arm_{arm}_{name}": value
                for arm in "AB"
                for name, value in arm_flags(a.baseline, arm).items()
            },
        },
        "environment": {
            key: os.environ[key]
            for key in (
                "MLXL3_MLX_ROOT",
                "MLXL3_QWEN4_PREFIX_STORE",
                "DYLD_LIBRARY_PATH",
                "TRELLIS_Q4_REFERENCE",
                "TRELLIS_Q4_P0",
                "TRELLIS_Q4_P1",
                "TRELLIS_Q4_DECODE",
                "TRELLIS_Q4_HEAD",
            )
            if key in os.environ
        },
    }

    def persist():
        dump(a.out / "report.json", report)

    def interrupt(sig, frame):
        raise InterruptedError(f"interrupted by signal {sig}")

    signal.signal(signal.SIGTERM, interrupt)
    persist()
    try:
        from tokenizers import Tokenizer

        path = next(
            (
                f
                for f in (a.model / "tokenizer-compat/tokenizer.json", a.model / "tokenizer.json")
                if f.is_file()
            ),
            None,
        )
        if path is None:
            raise ValueError(
                "model tokenizer JSON required for prompt construction and verified IDs"
            )
        tok = Tokenizer.from_file(str(path))
        report["tokenizer_sha256"] = digest_file(path)
        report["binary_sha256"] = digest_file(a.binary)
        sums = a.model / "SHA256SUMS"
        if sums.is_file():
            report["model_manifest_sha256"] = digest_file(sums)
        reference = {}
        for i, arm in enumerate(a.order):
            run = {
                "arm": arm,
                "flags": arm_flags(a.baseline, arm),
                "pair": i // 2,
                "serial": i + 1,
                "requests": [],
                "finished": False,
            }
            report["runs"].append(run)
            persist()
            run_arm(a, tok, arm, i + 1, i // 2, run, reference, persist)
            print("finished", i + 1, arm, flush=True)
        if a.mode != "smoke":
            summary = {}
            for target in a.lengths:
                pairs = []
                for i in range(0, len(a.order), 2):
                    rows = {
                        r["arm"]: [
                            q["stats"]
                            for q in r["requests"]
                            if q["kind"] == "timed" and q["target"] == target
                        ]
                        for r in report["runs"][i : i + 2]
                    }
                    if len(rows["A"]) != a.repeat or len(rows["B"]) != a.repeat:
                        raise ValueError(f"incomplete comparison at {target}")
                    for j, (baseline, candidate) in enumerate(
                        zip(rows["A"], rows["B"], strict=True)
                    ):
                        pairs.append(
                            {
                                "pair": i // 2,
                                "repetition": j,
                                "prompt_tokens": baseline["prompt_tokens"],
                                "prefill_tps_gain_pct": change_pct(
                                    baseline, candidate, "prefill_tps"
                                ),
                                "decode_tps_gain_pct": change_pct(
                                    baseline, candidate, "decode_tps"
                                ),
                                "ttft_change_pct": change_pct(baseline, candidate, "ttft_seconds"),
                            }
                        )
                summary[str(target)] = {
                    "pairs": pairs,
                    **{
                        f"median_{k}": statistics.median(r[k] for r in pairs)
                        for k in ("prefill_tps_gain_pct", "decode_tps_gain_pct", "ttft_change_pct")
                    },
                }
                if decode:
                    summary[str(target)]["decode_by_arm"] = {}
                    for arm in "AB":
                        timed = [
                            q["stats"]
                            for run in report["runs"]
                            if run["arm"] == arm
                            for q in run["requests"]
                            if q["kind"] == "timed" and q["target"] == target
                        ]
                        count = sum(s["decode_tokens"] for s in timed)
                        seconds = sum(s["decode_seconds"] for s in timed)
                        summary[str(target)]["decode_by_arm"][arm] = {
                            "requests": len(timed),
                            "decode_tokens": count,
                            "decode_seconds": seconds,
                            "median_decode_tps": statistics.median(s["decode_tps"] for s in timed),
                            "weighted_decode_tps": count / seconds,
                        }
            report["summary"] = summary
        report.update(status="complete", parity=True if len(a.order) > 1 else None)
    # Third-party tokenizer/bridge failures must also leave a failed, persisted report.
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001
        report.update(status="failed", parity=False, error=f"{type(exc).__name__}: {exc}")
    persist()
    print(report["status"], a.out / "report.json", report.get("error", ""), flush=True)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
