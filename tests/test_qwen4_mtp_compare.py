"""Drive the MTP comparison CLI through disposable JSON-line executables."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import qwen4_mtp_compare as driver

CHILD = """
import hashlib, json, os, sys, time
_, registry, bridge, model, context, limit = sys.argv[1:]
assert sys.argv[1] == "--registry" and bridge == "bridge"
assert context == "--context-length" and limit == "4096"
assert os.environ["MLXL3_QWEN4_PREFIX_STORE"] == os.environ["MLXL3_MTP_LOOKUP"] == "0"
assert os.environ["MLXL3_MTP_ADAPTIVE"] == "0"
assert os.environ["MLXL3_QWEN4_MTP_EVICT"] == os.environ["MLXL3_QWEN4_MTP_COMPACT"] == "1"
run = int(os.path.basename(os.path.dirname(registry))[0])
def emit(kind, **kwargs):
    print(json.dumps(dict(type=kind, **kwargs)), flush=True)
if fault == "silent":
    time.sleep(20)
if fault == "malformed":
    print("{", flush=True)
if fault == "crash":
    sys.exit(3)
memory = dict(mlx_active_bytes=100 if arm == "A" else 80,
              process_footprint_bytes=128, process_lifetime_peak_bytes=130)
emit("ready", model=model, runtime_profile="release", context_limit=4096,
     mtp_supported=True, mtp_builtin=True, mtp_max_depth=3, mtp_sampling_supported=fault!="ready",
     dflash_supported=False, dflash_family=None, dflash_sampling_supported=False,
     dflash_tune_supported=False, memory=memory)
loaded = False
for i, line in enumerate(sys.stdin):
    r = json.loads(line)
    if r["type"] == "shutdown":
        if fault == "tail":
            emit("complete")
        if fault == "exit":
            sys.exit(4)
        break
    assert r["type"] == "generate" and not r["dflash2"] and not r["lookup"]
    assert not r["reuse_prompt_cache"] and not r["live_prompt_cache"]
    assert r["dspark"] is False
    assert r["seed"] == 20261212 and r["reasoning_effort"] == "none"
    assert r["repetition_penalty"] == 1 and r["presence_penalty"] == 0
    policy = r["temperature"], r["top_k"], r["top_p"]
    assert policy in [(0, 1, 1), (1, 20, .95)]
    sampled = policy[0] == 1
    n = r["max_tokens"]
    depth = r["mtp_depth"] if r["mtp"] else 0
    def reply(kind, **kw):
        emit(kind, request_id="other" if fault=="caller" else r["request_id"], **kw)
    reply("generation_mode", mtp_requested=bool(depth),
          mtp_active=bool(depth) and fault!="fallback",
          mtp_sampling=sampled and fault!="sampling",
          mtp_depth=depth, dflash_requested=False, dflash_active=fault=="dflash", dflash_mode=0)
    if fault == "waiting":
        time.sleep(20)
    if fault == "error":
        reply("error", message="aborted")
    if fault != "context":
        reply("context_usage", context_limit=4096, used_tokens=30)
    if fault == "duplicate":
        reply("context_usage", context_limit=4096, used_tokens=30)
    answer = str((n, r["messages"][0]["content"][:5], depth if sampled else 0))
    token_hash = hashlib.sha256(answer.encode()).hexdigest()[:16]
    if fault == "greedy" and depth == 3 or fault == "sampled" and sampled and depth == 2:
        token_hash = "6d3572669b2cde42"
    if fault == "repeat" and i == 3 or fault == "reverse" and run == 2 and sampled:
        answer = "different"
    if fault == "hash":
        token_hash = "cbf29ce484222325"
    if fault == "format":
        token_hash = "z" * 16
    reply("delta", text="" if fault=="empty" else answer)
    rate = [20, 40, 20, 10][run] if n == 80 else 1
    load = 0.5 if depth and not loaded and fault != "load" else 0.0
    loaded = bool(depth)
    stats = dict(prompt_tokens=30, evaluated_prompt_tokens=30, cached_prompt_tokens=0,
                 generated_tokens=n, decode_tokens=n-1, decode_seconds=(n-1)/rate,
                 decode_tps=rate if n>1 else 0, ttft_seconds=1, elapsed_seconds=4,
                 prefill_seconds=.5, prefill_tps=60, context_limit=4096, context_used=30+n,
                 memory=memory, draft_load_seconds=load)
    if depth:
        blocks = accepted = (n-1)//2
        singles = (n-1)%2
        width = 2 if depth == 2 and n == 17 else 1
        hist = [[0]*4 for _ in range(4)]
        hist[0][0] = singles
        hist[width][1] = blocks
        if fault == "histogram" and sampled and depth == 2 and n == 17:
            hist[2] = [4,0,4,0]
        if fault == "counts" and sampled and n == 80:
            blocks += 1
            accepted -= 1
            hist[1] = [2,accepted,0,0]
        depths = [0]*4
        depths[depth] = blocks + singles
        stats.update(mtp_blocks=blocks, mtp_proposed_tokens=width*blocks,
                     mtp_accepted_tokens=accepted, mtp_lookup_blocks=0, mtp_depth_blocks=depths,
                     mtp_accept_histogram=hist,
                     mtp_lookup_accept_histogram=[[0]*4 for _ in range(4)])
        if fault == "lookup": stats["mtp_lookup_blocks"] = True
        if fault == "depth": depths[0] = 1
        if fault == "shape": hist.pop()
        if fault == "invalid": hist[3][0] = 1
        if fault == "budget": stats["mtp_blocks"] += 1
        if fault == "memory": memory["mlx_active_bytes"] = False
        if fault == "nan": stats["decode_tps"] = float("nan")
        if fault == "missing": del stats["draft_load_seconds"]
    if fault == "rate": stats["decode_tps"] = 99
    if fault == "cached": stats["cached_prompt_tokens"] = 1
    if fault == "wrong_length": stats["generated_tokens"] = n-1
    if fault == "ar_counts": stats["mtp_blocks"] = 0
    if fault == "stats": stats = None
    if fault == "short":
        sys.exit(0)
    reply("complete", stats=stats, stop_reason="eos" if fault=="eos" else "max_tokens",
          context_full=False,
          cache_context="other" if fault == "history" else answer, token_hash=token_hash)
"""


class ComparisonTests(unittest.TestCase):
    def exercise(self, phase, fault=""):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for arm in "AB":
                script = root / arm
                bad = fault if arm == "B" else ""
                script.write_text(f"#!{sys.executable}\narm={arm!r}\nfault={bad!r}\n" + CHILD)
                script.chmod(0o700)
            out = root / "comparison"
            args = [
                "compare",
                "--baseline",
                str(root / "A"),
                "--candidate",
                str(root / "B"),
                "--model",
                str(root),
                "--phase",
                phase,
                "--out",
                str(out),
                "--timeout",
                "0.5" if fault in ("silent", "waiting") else "3",
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(driver, "conditions", dict),
                patch.object(driver.signal, "signal"),
                patch.object(sys, "stdout", io.StringIO()),
            ):
                if fault:
                    with self.assertRaises((ValueError, KeyError, RuntimeError, TimeoutError)):
                        driver.main()
                else:
                    driver.main()
            data = json.loads((out / "report.json").read_text())
            self.assertTrue(data["reaped"])
            self.assertTrue(all(item["reaped"] for item in data["runs"]))
            self.assertEqual(data["parity"], not fault)
            self.assertEqual(data["status"], "failed" if fault else "complete")
            if fault:
                self.assertNotIn("summary", data)
                self.assertEqual(data["runs"][-1]["arm"], "B")
                self.assertTrue(data["error"])
            return data

    def test_check_boundaries_and_transitions(self):
        data = self.exercise("check")
        self.assertNotEqual(data["binary_sha256"]["A"], data["binary_sha256"]["B"])
        self.assertEqual([run["arm"] for run in data["runs"]], ["A", "B"])
        for run in data["runs"]:
            self.assertEqual(
                [(r["stats"]["generated_tokens"], r["mode"], r["kind"]) for r in run["requests"]],
                [
                    (n, mode, "sampled" if i >= 5 else "greedy")
                    for n in (1, 2, 3, 17, 64)
                    for i, mode in enumerate(("AR", "MTP1", "MTP2", "MTP1", "MTP3", "MTP1", "MTP2"))
                ],
            )

    def test_bench_balances_order_and_excludes_cold_load(self):
        data = self.exercise("bench")
        self.assertEqual([r["arm"] for r in data["runs"]], list("ABBA"))
        schedule = [("greedy", "fr"), ("greedy", "code"), ("sampled", "fr"), ("sampled", "code")]
        for i, run in enumerate(data["runs"]):
            self.assertEqual(run["cold"]["draft_load_seconds"], 0.5)
            self.assertEqual(run["cold"]["mlx_active_bytes"], 100 if run["arm"] == "A" else 80)
            self.assertEqual(run["cold"]["process_footprint_bytes"], 128)
            rows = run["requests"]
            self.assertEqual([r["mode"] for r in rows], ["MTP1"] * 5)
            self.assertEqual([r["stats"]["generated_tokens"] for r in rows], [8, 80, 80, 80, 80])
            self.assertEqual(rows[0]["kind"], "warmup")
            self.assertEqual(
                [(r["kind"], r["prompt"]) for r in rows[1:]], schedule if i < 2 else schedule[::-1]
            )
        for kind in ("greedy", "sampled"):
            summary = data["summary"][kind]
            self.assertAlmostEqual(summary["decode_tps"]["A"], 40 / 3)
            self.assertAlmostEqual(summary["decode_tps"]["B"], 80 / 3)
            self.assertAlmostEqual(summary["change_percent"], 100)
            self.assertEqual(summary["drift_percent"], {"A": -50, "B": -50})

    def test_check_detects_divergence_and_ill_formed_stats(self):
        for fault in (
            "greedy",
            "sampled",
            "repeat",
            "histogram",
            "history",
            "lookup",
            "depth",
            "shape",
            "invalid",
            "budget",
            "nan",
            "fallback",
        ):
            with self.subTest(fault=fault):
                self.exercise("check", fault)

    def test_strict_mtp_protocol(self):
        for fault in (
            "caller",
            "sampling",
            "dflash",
            "waiting",
            "error",
            "context",
            "duplicate",
            "hash",
            "format",
            "empty",
            "rate",
            "cached",
            "wrong_length",
            "ar_counts",
            "stats",
            "eos",
        ):
            with self.subTest(fault=fault):
                self.exercise("check", fault)

    def test_bench_does_not_publish_partial_results(self):
        for fault in (
            "silent",
            "crash",
            "malformed",
            "ready",
            "short",
            "tail",
            "exit",
            "counts",
            "reverse",
            "memory",
            "missing",
            "load",
        ):
            with self.subTest(fault=fault):
                self.exercise("bench", fault)

    def test_small_cycle_counts_against_enumerated_chains(self):
        def outcomes(left):
            if left < 2:
                return {(0, 0, left)}
            return {
                (1 + b, a + accepted, s)
                for accepted in range(min(left, 4))
                for b, a, s in outcomes(left - 1 - accepted)
            }

        for n in range(1, 11):
            expected = outcomes(n - 1)
            for blocks in range(-1, n + 1):
                for accepted in range(-1, n + 1):
                    for singles in range(-1, 3):
                        self.assertEqual(
                            driver.valid_cycles(n, blocks, accepted, singles),
                            (blocks, accepted, singles) in expected,
                        )
