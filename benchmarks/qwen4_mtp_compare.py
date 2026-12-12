"""Qualify two Qwen4 MTP executables, then compare warm MTP1 runs in ABBA order."""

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
PROMPTS = {
    "fr": (
        "Explique en français, en six paragraphes détaillés, comment les marées se forment et "
        "pourquoi leur amplitude varie selon la côte. Donne plusieurs exemples concrets."
    ),
    "code": (
        "Write a complete Python module implementing a thread-safe LRU cache with per-entry "
        "expiration, type hints, detailed docstrings and ten pytest tests. Output only the code."
    ),
}
ENV = {
    "MLXL3_QWEN4_PREFIX_STORE": "0",
    "MLXL3_QWEN4_MTP_COMPACT": "1",
    "MLXL3_QWEN4_MTP_EVICT": "1",
    "MLXL3_MTP_LOOKUP": "0",
    "MLXL3_MTP_ADAPTIVE": "0",
}
SAMPLED = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}
SEED = 20261212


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


class Bridge:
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
        fields(
            event,
            type="ready",
            context_limit=CONTEXT,
            mtp_supported=True,
            mtp_builtin=True,
            mtp_max_depth=3,
            mtp_sampling_supported=True,
            model=str(self.args.model),
            runtime_profile="release",
        )
        check_memory(event.get("memory"))

    def request(self, depth, budget, kind, prompt):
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
            mtp=bool(depth),
            mtp_depth=depth or 1,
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
            mtp_requested=bool(depth),
            mtp_active=bool(depth),
            mtp_depth=depth,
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


def validate(event, context, text, budget):
    fields(event, stop_reason="max_tokens", context_full=False)
    history, token_hash = event.get("cache_context"), event.get("token_hash")
    require(text.strip() and isinstance(history, str) and history.strip(), "empty text or history")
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


def counters(stats, depth, budget):
    """Check all four widths, including shortened chains and the zero-width target step."""
    for name in ("dflash", "dspark", "mtp"):
        if name != "mtp" or depth == 0:
            for suffix in ("proposed_tokens", "accepted_tokens", "blocks"):
                require(stats.get(f"{name}_{suffix}") is None, f"unexpected {name} counters")
    if depth == 0:
        for key in ("depth_blocks", "lookup_blocks", "accept_histogram", "lookup_accept_histogram"):
            require(stats.get("mtp_" + key) is None, f"AR reported {key}")
        return None
    fields(stats, mtp_lookup_blocks=0)
    proposed, accepted, blocks = (
        count(stats, "mtp_" + key) for key in ("proposed_tokens", "accepted_tokens", "blocks")
    )
    histogram = stats["mtp_accept_histogram"]
    empty = stats["mtp_lookup_accept_histogram"]
    for matrix in (histogram, empty):
        require(type(matrix) is list and len(matrix) == 4, "invalid histogram")
        for width, row in enumerate(matrix):
            require(type(row) is list and len(row) == 4, "invalid histogram row")
            for n, value in enumerate(row):
                require(type(value) is int and value >= 0, "invalid histogram count")
                if matrix is empty or n > width or width > depth:
                    require(value == 0, "unexpected acceptance bin")
    singles = histogram[0][0]
    require(valid_cycles(budget, blocks, accepted, singles), "invalid MTP output length")
    require(sum(sum(row) for row in histogram[1:]) == blocks, "invalid block count")
    require(sum(i * sum(row) for i, row in enumerate(histogram)) == proposed, "invalid proposals")
    require(
        sum(i * sum(col) for i, col in enumerate(zip(*histogram, strict=True))) == accepted,
        "invalid acceptance",
    )
    depths = stats["mtp_depth_blocks"]
    expected = [0] * 4
    expected[depth] = blocks + singles
    require(depths == expected and all(type(v) is int for v in depths), "invalid depth counters")
    return proposed, accepted, blocks, depths, histogram


def generate(bridge, reference, depth, budget, kind="greedy", prompt="code"):
    mode = f"MTP{depth}" if depth else "AR"
    rows = bridge.report["requests"]
    cold = depth and (not rows or rows[-1]["mode"] == "AR")
    event, context, text = bridge.request(depth, budget, kind, prompt)
    identity = validate(event, context, text, budget)
    stats = event["stats"]
    rows.append(
        {
            "id": bridge.request_id,
            "mode": mode,
            "kind": kind,
            "prompt": prompt,
            "text": text,
            "token_hash": event["token_hash"],
            "stats": stats,
        }
    )
    if cold:
        positive(stats, "draft_load_seconds")
    else:
        fields(stats, draft_load_seconds=0.0)
    result = identity, counters(stats, depth, budget)
    key = (kind, prompt, budget, mode)
    if kind == "greedy" and depth and bridge.args.phase == "check":
        require(identity == reference[(kind, prompt, budget, "AR")][0], f"{key} diverged from AR")
    # Sampling consumes different random draws at different depths.
    require(result == reference.setdefault(key, result), f"output or counters diverged for {key}")
    return stats


def check(bridge, reference):
    for budget in (1, 2, 3, 17, 64):
        for depth in (0, 1, 2, 1, 3):
            generate(bridge, reference, depth, budget)
        for depth in (1, 2):
            generate(bridge, reference, depth, budget, "sampled")
    require(len(bridge.report["requests"]) == 35, "incomplete qualification")


def decode_rate(rows):
    return sum(s["decode_tokens"] for s in rows) / sum(s["decode_seconds"] for s in rows)


def bench(bridge, reference, reverse):
    cold = generate(bridge, reference, 1, 8, "warmup")
    bridge.report["cold"] = {
        "draft_load_seconds": cold["draft_load_seconds"],
        "mlx_active_bytes": cold["memory"]["mlx_active_bytes"],
        "process_footprint_bytes": cold["memory"]["process_footprint_bytes"],
    }
    order = [(kind, prompt) for kind in ("greedy", "sampled") for prompt in PROMPTS]
    for kind, prompt in reversed(order) if reverse else order:
        generate(bridge, reference, 1, 80, kind, prompt)
    require(len(bridge.report["requests"]) == 5, "incomplete measurements")


def summary(runs):
    require([r["arm"] for r in runs] == list("ABBA"), "incomplete ABBA sequence")
    result = {}
    for kind in ("greedy", "sampled"):
        rates, drift = {}, {}
        for arm in "AB":
            pairs = [
                [row["stats"] for row in run["requests"] if row["kind"] == kind]
                for run in runs
                if run["arm"] == arm
            ]
            require(all(len(p) == 2 for p in pairs), "incomplete pair")
            rates[arm] = decode_rate(pairs[0] + pairs[1])
            drift[arm] = 100 * (decode_rate(pairs[1]) / decode_rate(pairs[0]) - 1)
        result[kind] = {
            "decode_tps": rates,
            "change_percent": 100 * (rates["B"] / rates["A"] - 1),
            "drift_percent": drift,
        }
    return result


def launch(args, binary, run, reference, index):
    directory = args.out / f"{index}-{run['arm']}"
    directory.mkdir()
    cmd = [
        str(binary),
        "--registry",
        str(directory / "models.json"),
        "bridge",
        str(args.model),
        "--context-length",
        str(CONTEXT),
    ]
    run.update(command=cmd, conditions_before=conditions())
    proc = None
    try:
        with (
            (directory / "wire.jsonl").open("x") as raw,
            (directory / "stderr.log").open("xb") as err,
            JsonProcess(cmd, stderr=err, env={**os.environ, **ENV}) as proc,
        ):
            bridge = Bridge(proc, raw, args, run)
            bridge.ready()
            if args.phase == "check":
                check(bridge, reference)
            else:
                bench(bridge, reference, reverse=index >= 2)
            bridge.send(type="shutdown")
            require(proc.process.wait(timeout=min(args.timeout, 20)) == 0, "bridge exit failure")
            require(
                proc.process.stdout.read() == b"" and not proc.buffer.strip(), "trailing output"
            )
    finally:
        if proc is not None:
            run.update(exit=proc.process.poll(), reaped=proc.process.returncode is not None)
        run["conditions_after"] = conditions()


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "report.json"
    binaries = {"A": args.baseline, "B": args.candidate}
    report = {
        "phase": args.phase,
        "status": "running",
        "parity": False,
        "reaped": False,
        "runs": [],
        "model": str(args.model),
        "timeout": args.timeout,
        "environment": ENV,
        "sampled": SAMPLED,
        "seed": SEED,
    }
    dump(path, report)
    try:
        require(args.phase in ("check", "bench"), "unknown phase")
        hashes = report["binary_sha256"] = {k: digest_file(v) for k, v in binaries.items()}
        reference = {}
        for index, arm in enumerate("AB" if args.phase == "check" else "ABBA"):
            item = {"arm": arm, "requests": [], "reaped": False}
            report["runs"].append(item)
            launch(args, binaries[arm], item, reference, index)
            require(item["reaped"], "bridge process still running")
            require(digest_file(binaries[arm]) == hashes[arm], "executable changed")
            dump(path, report)
        require(len(reference) == (30 if args.phase == "check" else 5), "incomplete comparison")
        if args.phase == "bench":
            report["summary"] = summary(report["runs"])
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
    for key in ("baseline", "candidate", "model", "out"):
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--phase", choices=("check", "bench"), required=True)
    parser.add_argument("--timeout", type=positive_seconds, default=180)
    args = parser.parse_args()

    def interrupt(signum, _frame):
        message = f"received signal {signum}"
        raise InterruptedError(message)

    signal.signal(signal.SIGTERM, interrupt)
    report = run(args)
    print(report["status"], report.get("summary", {}))


if __name__ == "__main__":
    main()
