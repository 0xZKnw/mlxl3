"""Qualify Qwen4 MTP policies against AR before timing isolated, ordered runs."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.native_json_process import JsonProcess, positive_seconds
from scripts.q4_packed_bridge import INITIAL, conditions, digest_file, dump, positive

CONTEXT = 4096
SAMPLED = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}
SEED = 20261212

ARMS = ("base", "vocab", "lookup", "copy", "both")
CITIES = (
    "lima kyoto oslo vienna cairo dublin lyon porto geneva tokyo denver prague rome sofia "
    "nice milan seoul oxford venice naples turin miami bristol berlin lisbon malaga "
    "brussels madrid valencia beijing reims nantes london riga perth athens sydney oslo_north "
    "dallas chicago boston montreal atlanta nairobi brisbane"
)
SOURCE = "\n".join(f"{city} = {i * 3 + 7}" for i, city in enumerate(CITIES.split()))
PROMPTS = {
    "fr": (
        "Explique en français à une classe de collège comment les abeilles se repèrent entre "
        "la ruche et les fleurs. Décris en six paragraphes leur danse, la lumière du soleil, "
        "les odeurs et les expériences permettant de vérifier chaque hypothèse."
    ),
    "python": (
        "Write a complete Python module with type annotations and docstrings that parses "
        "an inventory CSV file, groups items by warehouse, and reports missing, duplicate "
        "and invalid rows. Include eight pytest tests. Return only Python code."
    ),
    "exact": "Copy this Python file verbatim. Return only the file, without fences.\n\n" + SOURCE,
    "edit": (
        "Return the entire Python file below verbatim except change dublin to 101 and "
        "rome to 102. Keep all other values, names and line breaks. No fences.\n\n" + SOURCE
    ),
    "f_fr": (
        "Explique en français, en six paragraphes détaillés, comment les marées se forment et "
        "pourquoi leur amplitude varie selon la côte. Donne plusieurs exemples concrets."
    ),
    "f_code": (
        "Write a complete Python module implementing a thread-safe LRU cache with per-entry "
        "expiration, type hints, detailed docstrings and ten pytest tests. Output only the code."
    ),
}


def environment(arm):
    require(arm in ("ar", *ARMS), "unknown policy")
    return {
        "MLXL3_QWEN4_PREFIX_STORE": "0",
        "MLXL3_QWEN4_MTP_COMPACT": "1",
        "MLXL3_QWEN4_MTP_EVICT": "1",
        "MLXL3_QWEN4_MTP_VOCAB": "balanced" if arm in ("vocab", "both") else "legacy",
        "MLXL3_MTP_ADAPTIVE": "0",
        "MLXL3_MTP_LOOKUP": str(int(arm in ("lookup", "copy", "both"))),
        "MLXL3_QWEN4_MTP_COPY": str(int(arm in ("copy", "both"))),
    }


def tuning_key(run, references):
    arm, env = run["arm"], run["environment"]
    require(env == environment(arm), "wrong policy flags")
    key = run["ready"].get("mtp_tuning_key")
    require(isinstance(key, str), "missing tuning key")

    def value(name):
        values = [part.split("=", 1)[1] for part in key.split(":") if part.startswith(name + "=")]
        require(len(values) == 1, f"invalid tuning key for {name}")
        return values[0]

    for name, flag in (
        ("adaptive", "MLXL3_MTP_ADAPTIVE"),
        ("lookup", "MLXL3_MTP_LOOKUP"),
        ("q4mtpcopy-v1", "MLXL3_QWEN4_MTP_COPY"),
        ("q4mtpcompact", "MLXL3_QWEN4_MTP_COMPACT"),
        ("q4mtpevict-v1", "MLXL3_QWEN4_MTP_EVICT"),
    ):
        require(value(name) == env[flag], f"inactive or unexpected {name}")
    vocab = value("q4mtpvocab-v1")
    expected = {
        "legacy": "a3f4f224f806e16e1a14b3b732114868ee2757bcd67a3300ca0016315a03a7ac",
        "balanced": "478140ef33568b8443112c52333e7086234e112a0f2c59ffeb88d412d53970f5",
    }
    require(vocab == expected[env["MLXL3_QWEN4_MTP_VOCAB"]], "unexpected vocabulary digest")
    require(key == references.setdefault(("key", arm), key), "runtime changed")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(obj, **expected):
    for key, value in expected.items():
        actual = obj.get(key)
        require(type(actual) is type(value) and actual == value, f"{key}: {actual!r} != {value!r}")


def count(obj, key):
    value = obj.get(key)
    require(type(value) is int and value >= 0, f"invalid {key}: {value!r}")
    return value


def check_memory(memory):
    require(isinstance(memory, dict), "missing memory")
    for key in ("mlx_active_bytes", "process_footprint_bytes", "process_lifetime_peak_bytes"):
        require(count(memory, key) > 0, f"empty {key}")


def validate_ready(event, model):
    fields(
        event,
        type="ready",
        context_limit=CONTEXT,
        mtp_supported=True,
        mtp_builtin=True,
        mtp_max_depth=3,
        mtp_sampling_supported=True,
        model=str(model),
        runtime_profile="release",
    )
    check_memory(event.get("memory"))


class PolicyBridge:
    """One deadline per request, including all streamed events."""

    def __init__(self, process, raw, args, report):
        self.process, self.raw, self.args, self.report = process, raw, args, report
        self.request_id = None

    def log(self, direction, payload):
        try:
            row = json.dumps([time.monotonic(), direction, payload], allow_nan=False)
        except ValueError:
            self.raw.write(json.dumps([time.monotonic(), "invalid", repr(payload)]) + "\n")
            self.raw.flush()
            raise
        self.raw.write(row + "\n")
        self.raw.flush()

    def send(self, **payload):
        self.deadline = time.monotonic() + self.args.timeout
        self.request_id = payload["request_id"] = f"q4-{len(self.report['requests']) + 1}"
        self.log("request", payload)
        self.process.send(payload, self.deadline)

    def receive(self):
        event = self.process.receive(self.deadline)
        self.log("response", event)
        if self.request_id is not None:
            fields(event, request_id=self.request_id)
        return event

    def ready(self):
        self.deadline = time.monotonic() + self.args.timeout
        while True:
            event = self.receive()
            if event["type"] not in ("loading", "load_progress", "status", "progress"):
                break
        self.report["ready"] = event
        validate_ready(event, self.args.model)

    def request(self, arm, budget, kind, prompt):
        active = arm != "ar"
        sampled = kind == "sampled"
        policy = SAMPLED if sampled else {"temperature": 0.0, "top_k": 1, "top_p": 1.0}
        self.send(
            type="generate",
            messages=[{"role": "user", "content": PROMPTS[prompt]}],
            reasoning_effort="none",
            max_tokens=budget,
            repetition_penalty=1.0,
            presence_penalty=0.0,
            seed=SEED,
            mtp=active,
            mtp_depth=1,
            dflash2=False,
            dflash_mode=1,
            dflash_draft_path="",
            reuse_prompt_cache=False,
            live_prompt_cache=False,
            lookup=False,
            dspark=False,
            **policy,
        )
        fields(
            self.receive(),
            type="generation_mode",
            mtp_requested=active,
            mtp_active=active,
            mtp_depth=int(active),
            mtp_sampling=sampled,
            dflash_requested=False,
            dflash_active=False,
            dflash_mode=0,
        )
        text, context = [], None
        while True:
            event = self.receive()
            tag = event["type"]
            if tag == "context_usage":
                require(context is None, "duplicate context")
                fields(event, context_limit=CONTEXT)
                context = count(event, "used_tokens")
            elif tag == "delta":
                require(isinstance(event.get("text"), str), "invalid delta")
                text.append(event["text"])
            elif tag == "complete":
                return event, context, "".join(text)
            else:
                require(tag == "generation_status", f"unexpected event: {event}")


def validate(event, budget):
    context, text = event["context"], event["text"]
    fields(event, stop_reason="max_tokens", context_full=False)
    history, token_hash = event.get("cache_context"), event.get("token_hash")
    require(
        isinstance(text, str) and text.strip() and isinstance(history, str) and history.strip(),
        "empty text or history",
    )
    require(
        isinstance(token_hash, str)
        and re.fullmatch("[a-f0-9]{16}", token_hash)
        and token_hash != f"{INITIAL:016x}",
        "invalid ordered-token hash",
    )
    require(type(context) is int and 0 < context <= CONTEXT - budget, "invalid prompt")
    stats = event.get("stats")
    require(isinstance(stats, dict), "missing completion stats")
    fields(
        stats,
        generated_tokens=budget,
        decode_tokens=budget - 1,
        prompt_tokens=context,
        evaluated_prompt_tokens=context,
        cached_prompt_tokens=0,
        context_limit=CONTEXT,
        context_used=context + budget,
    )
    check_memory(stats.get("memory"))
    for name in ("ttft_seconds", "elapsed_seconds", "prefill_seconds", "prefill_tps"):
        positive(stats, name)
    if budget > 1:
        rate = (budget - 1) / positive(stats, "decode_seconds")
        require(
            math.isclose(positive(stats, "decode_tps"), rate, rel_tol=1e-6),
            "inconsistent decode rate",
        )
    else:
        seconds = stats.get("decode_seconds")
        require(
            type(seconds) in (float, int) and math.isfinite(seconds) and seconds >= 0,
            "invalid single-token timing",
        )
        require(
            type(stats["decode_tps"]) in (int, float) and stats["decode_tps"] == 0,
            "unexpected decode rate",
        )
    return token_hash, text, history, context, budget


def valid_cycles(budget: int, blocks: int, accepted: int, singles: int) -> bool:
    """One prefill token, then one target per block, plus at most one final target.

    post: not __return__ or 0 <= accepted < budget
    post: not __return__ or 0 <= blocks <= budget - 1
    post: not __return__ or (blocks > 0) == (budget >= 3)
    post: not __return__ or budget - accepted - blocks in (1, 2)
    post: not __return__ or budget != 2 or singles == 1
    """
    return (
        blocks >= 0
        and 0 <= accepted <= 3 * blocks
        and singles in (0, 1)
        and budget == 1 + accepted + blocks + singles
        and (blocks == 0 or accepted > 0 or singles == 1)
    )


def counters(stats, arm, budget):
    """Only prompt copies may issue two or three proposals. The neural head stays at one."""
    for name in ("dflash", "dspark", "mtp"):
        if name != "mtp" or arm == "ar":
            for suffix in ("blocks", "accepted_tokens", "proposed_tokens"):
                require(stats.get(f"{name}_{suffix}") is None, f"unexpected {name} counters")
    if arm == "ar":
        for key in ("depth_blocks", "lookup_blocks", "accept_histogram", "lookup_accept_histogram"):
            require(stats.get("mtp_" + key) is None, f"AR reported {key}")
        return None
    max_copy = {"base": 0, "vocab": 0, "lookup": 1, "copy": 3, "both": 3}[arm]
    selected = stats["mtp_depth_blocks"]
    head, lookup = stats["mtp_accept_histogram"], stats["mtp_lookup_accept_histogram"]
    for row in (selected, *head, *lookup):
        require(
            type(row) is list and len(row) == 4 and all(type(n) is int and n >= 0 for n in row),
            "invalid depth or histogram row",
        )
    proposed = accepted = 0
    for hist, limit in ((head, 1), (lookup, max_copy)):
        require(type(hist) is list and len(hist) == 4, "invalid histogram")
        for width, row in enumerate(hist):
            for kept, n in enumerate(row):
                require(not n or kept <= width <= limit, "impossible histogram bin")
                proposed += n * width
                accepted += n * kept
    h, c = [list(map(sum, hist)) for hist in (head, lookup)]
    require(c[0] == 0 and selected == [0, h[0] + h[1] + c[1], c[2], c[3]], "invalid depth counts")
    # Necessary conditions only. Aggregate histograms cannot establish event order.
    for width in (2, 3):
        require(not c[width] or lookup[width - 1][width - 1], "copy widened too early")
    blocks = sum(h[1:]) + sum(c)
    require(valid_cycles(budget, blocks, accepted, h[0]), "invalid cycle count")
    fields(
        stats,
        mtp_proposed_tokens=proposed,
        mtp_accepted_tokens=accepted,
        mtp_lookup_blocks=sum(c),
        mtp_blocks=blocks,
    )
    return proposed, accepted, blocks, selected, head, lookup


def schedule(plan, arm, reverse):
    prompts, budget = plan["prompts"], plan["tokens"]
    if plan["phase"] == "check":
        for n in (1, 2, 3):
            yield "greedy", prompts[0], n
    yield "warmup", "python", 8
    kinds = ("greedy", "sampled") if plan["sampled"] and arm != "ar" else ("greedy",)
    measured = [(kind, p, budget) for kind in kinds for p in prompts]
    yield from reversed(measured) if reverse else measured
    if plan["phase"] == "check" and arm != "ar":
        for _ in range(2):
            yield "sampled", prompts[0], 17


def verify(row, index, spec, arm, references, timed):
    kind, prompt, budget = spec
    fields(
        row,
        id=f"q4-{index + 1}",
        kind=kind,
        prompt=prompt,
        budget=budget,
        mode="AR" if arm == "ar" else "MTP1",
    )
    identity = validate(row, budget)
    stats = row["stats"]
    if arm != "ar" and not index:
        positive(stats, "draft_load_seconds")
    else:
        fields(stats, draft_load_seconds=0.0)
    accounting = counters(stats, arm, budget)
    if kind != "sampled" and arm != "ar":
        require(identity == references["ar", spec][0], f"{arm} diverged from AR on {spec}")
    key = (arm, spec)
    if timed:
        require(key in references, "unqualified measurement")
    result = (identity, accounting)
    require(
        result == references.setdefault(key, result), f"{arm} output or counters changed on {spec}"
    )


def coverage(run):
    arm = run["arm"]
    if arm == "ar":
        return {}
    rows = [r["stats"] for r in run["requests"] if r["kind"] == "greedy" and r["budget"] >= 96]
    lookup = sum(s["mtp_lookup_blocks"] for s in rows)
    copies = [sum(sum(s["mtp_lookup_accept_histogram"][i]) for s in rows) for i in range(4)]
    if arm in ("lookup", "copy", "both"):
        for r in run["requests"]:
            if r["prompt"] not in ("exact", "edit") or r["kind"] != "greedy" or r["budget"] < 96:
                continue
            stats = r["stats"]
            require(stats["mtp_lookup_blocks"] > 0, f"{arm} lookup never used on {r['prompt']}")
            if arm != "lookup":
                require(
                    any(sum(hist) for hist in stats["mtp_lookup_accept_histogram"][2:]),
                    f"{arm} copy never widened on {r['prompt']}",
                )
    return {"lookup_blocks": lookup, "lookup_widths": copies}


def qualify(args, report, references):
    require(args.qualification is not None, "bench needs --qualification")
    data = json.loads(args.qualification.read_text())
    fields(
        data,
        phase="check",
        status="complete",
        parity=True,
        reaped=True,
        model=report["model"],
        binary_sha256=report["binary_sha256"],
        driver_sha256=report["driver_sha256"],
        tokens=args.tokens,
        seed=SEED,
    )
    require(
        isinstance(data["arms"], list)
        and data["arms"]
        and len(set(data["arms"])) == len(data["arms"])
        and all(arm in ARMS for arm in data["arms"]),
        "invalid qualification arms",
    )
    require(
        isinstance(data["prompts"], list)
        and data["prompts"]
        and len(set(data["prompts"])) == len(data["prompts"])
        and all(p in PROMPTS for p in data["prompts"])
        and type(data["sampled"]) is bool,
        "invalid qualification prompts or sampling",
    )
    require(
        set(args.arms) <= set(data["arms"]) and set(args.prompts) <= set(data["prompts"]),
        "unqualified arm or prompt",
    )
    require(not args.sampled or data["sampled"] is True, "unqualified sampling")
    for arm, run in zip(["ar", *data["arms"]], data["runs"], strict=True):
        fields(run, arm=arm, exit=0, reaped=True, compact=True)
        validate_ready(run["ready"], args.model)
        tuning_key(run, references)
        expected = schedule(data, arm, False)
        for i, (row, spec) in enumerate(zip(run["requests"], expected, strict=True)):
            verify(row, i, spec, arm, references, False)
        require(coverage(run) == run["coverage"], "qualification coverage changed")
    report.update(
        qualification=str(args.qualification), qualification_sha256=digest_file(args.qualification)
    )


def launch(args, report, run, index, references):
    arm = run["arm"]
    directory = args.out / f"{index}-{arm}"
    directory.mkdir()
    cmd = [
        str(args.binary),
        "--registry",
        str(directory / "models.json"),
        "bridge",
        str(args.model),
        "--context-length",
        str(CONTEXT),
    ]
    run.update(command=cmd, conditions_before=conditions())
    timed = args.phase == "bench"
    reverse = timed and index * 2 >= len(args.arms)
    err = directory / "stderr.log"
    proc = None
    try:
        with (
            (directory / "wire.jsonl").open("x") as raw,
            err.open("xb") as stderr,
            JsonProcess(cmd, stderr=stderr, env={**os.environ, **run["environment"]}) as proc,
        ):
            bridge = PolicyBridge(proc, raw, args, run)
            bridge.ready()
            tuning_key(run, references)
            for i, spec in enumerate(schedule(report, arm, reverse)):
                kind, prompt, budget = spec
                event, context, text = bridge.request(arm, budget, kind, prompt)
                row = {
                    k: event[k]
                    for k in ("stop_reason", "context_full", "cache_context", "token_hash", "stats")
                }
                row.update(
                    id=bridge.request_id,
                    context=context,
                    text=text,
                    kind=kind,
                    prompt=prompt,
                    budget=budget,
                    mode="AR" if arm == "ar" else "MTP1",
                )
                run["requests"].append(row)
                verify(row, i, spec, arm, references, timed)
            bridge.send(type="shutdown")
            require(proc.process.wait(timeout=min(args.timeout, 20)) == 0, "bridge exit failure")
            require(
                proc.process.stdout.read() == b"" and not proc.buffer.strip(), "trailing output"
            )
        run["compact"] = b"Compact Qwen4 MTP projection unavailable" not in err.read_bytes()
        require(run["compact"], "compact projection unavailable")
        run["coverage"] = coverage(run)
    finally:
        if proc is not None:
            run.update(exit=proc.process.poll(), reaped=proc.process.returncode is not None)
        run["conditions_after"] = conditions()


def decode_rate(rows):
    return sum(s["decode_tokens"] for s in rows) / sum(s["decode_seconds"] for s in rows)


def summary(report):
    result = {}
    for arm in dict.fromkeys(report["arms"]):
        result[arm] = {}
        for kind in ("greedy", "sampled") if report["sampled"] else ("greedy",):
            passes = [
                [r["stats"] for r in run["requests"] if r["kind"] == kind]
                for run in report["runs"]
                if run["arm"] == arm
            ]
            require(
                len(passes) == report["arms"].count(arm)
                and all(len(p) == len(report["prompts"]) for p in passes),
                "incomplete measurements",
            )
            rows = [s for p in passes for s in p]
            result[arm][kind] = {
                "decode_tps": decode_rate(rows),
                "pass_tps": [decode_rate(p) for p in passes],
                "accepted": sum(s["mtp_accepted_tokens"] for s in rows),
                "proposed": sum(s["mtp_proposed_tokens"] for s in rows),
            }
    return result


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "report.json"
    report = {
        "phase": args.phase,
        "arms": args.arms,
        "prompts": args.prompts,
        "tokens": args.tokens,
        "sampled": args.sampled,
        "seed": SEED,
        "model": str(args.model),
        "runs": [],
        "parity": False,
        "status": "running",
        "reaped": False,
        "timeout": args.timeout,
    }
    dump(path, report)
    try:
        report.update(
            binary_sha256=digest_file(args.binary),
            driver_sha256=digest_file(Path(__file__)),
        )
        references = {}
        arms = args.arms
        if args.phase == "bench":
            qualify(args, report, references)
        else:
            require(args.phase == "check" and len(set(arms)) == len(arms), "invalid check arms")
            arms = ["ar", *arms]
        require(
            args.arms and args.prompts and len(set(args.prompts)) == len(args.prompts),
            "invalid plan",
        )
        for index, arm in enumerate(arms):
            current = {"arm": arm, "environment": environment(arm), "requests": [], "reaped": False}
            report["runs"].append(current)
            launch(args, report, current, index, references)
            require(
                current["reaped"] and digest_file(args.binary) == report["binary_sha256"],
                "process still active or binary changed",
            )
            dump(path, report)
        if args.phase == "bench":
            report["summary"] = summary(report)
        report.update(status="complete", parity=True)
    except BaseException as error:
        report.pop("summary", None)
        report.update(status="failed", parity=False, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["reaped"] = bool(report["runs"]) and all(r["reaped"] for r in report["runs"])
        dump(path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "out"):
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--phase", choices=("check", "bench"), required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--prompts", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    parser.add_argument("--tokens", type=int, choices=(96, 128), default=96)
    parser.add_argument("--timeout", type=positive_seconds, default=180)
    parser.add_argument(
        "--sampled", action="store_true", help="also qualify/time full-length sampling"
    )
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()

    def interrupt(signum, _frame):
        message = f"received signal {signum}"
        raise InterruptedError(message)

    signal.signal(signal.SIGTERM, interrupt)
    report = run(args)
    print(report["status"], report.get("summary", {}))


if __name__ == "__main__":
    main()
