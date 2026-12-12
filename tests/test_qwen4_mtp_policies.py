"""Run qualification and timed policy plans against a disposable JSON-lines process."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import qwen4_mtp_policies as driver

CHILD = """
import hashlib, json, os, sys, time
from pathlib import Path
_, registry, bridge, model, _, context = sys.argv[1:]
assert context == "4096" and bridge == "bridge"
arm = Path(registry).parent.name.split("-")[-1]
fault = (Path(model)/"fault").read_text()
env = os.environ
assert env["MLXL3_QWEN4_PREFIX_STORE"]=="0"
assert env["MLXL3_QWEN4_MTP_EVICT"]==env["MLXL3_QWEN4_MTP_COMPACT"]=="1"
lookup = arm in ("lookup","copy","both")
copy = arm in ("copy","both")
balanced = arm in ("vocab","both")
assert env["MLXL3_MTP_ADAPTIVE"]=="0"
assert env["MLXL3_MTP_LOOKUP"]==str(int(lookup))
assert env["MLXL3_QWEN4_MTP_COPY"]==str(int(copy))
assert env["MLXL3_QWEN4_MTP_VOCAB"]==("balanced" if balanced else "legacy")
if fault=="silent": time.sleep(20)
if fault=="crash": sys.exit(3)
if fault=="broken": print("{",flush=True)
if fault=="fallback": print("Compact Qwen4 MTP projection unavailable",file=sys.stderr)
def emit(tag, **kwargs):
    print(json.dumps(dict(type=tag,**kwargs)),flush=True)
vocab = "a3f4f224f806e16e1a14b3b732114868ee2757bcd67a3300ca0016315a03a7ac"
if balanced:
    vocab = "478140ef33568b8443112c52333e7086234e112a0f2c59ffeb88d412d53970f5"
    if fault=="vocab": vocab="e"*64
key = (f"model:adaptive=0:lookup={int(lookup)}:q4mtpevict-v1=1"
       f":q4mtpvocab-v1={vocab}:q4mtpcopy-v1={int(copy)}:q4mtpcompact=1")
if fault=="key": key+=":lookup=1"
mem = dict(mlx_active_bytes=42,process_footprint_bytes=50,process_lifetime_peak_bytes=60)
emit("ready",context_limit=4096,model=model,runtime_profile="release",mtp_builtin=True,
     mtp_supported=True,mtp_sampling_supported=True,mtp_max_depth=3,memory=mem,mtp_tuning_key=key)
for i,line in enumerate(sys.stdin):
    r=json.loads(line)
    if r["type"]=="shutdown":
        if fault=="tail": emit("complete")
        break
    def reply(tag,**kwargs):
        emit(tag,request_id="wrong" if fault=="caller" else r["request_id"],**kwargs)
    sample=r["temperature"]==1
    assert (r["top_k"],r["top_p"])==((20,.95) if sample else (1,1))
    assert not r["reuse_prompt_cache"] and not r["live_prompt_cache"] and r["seed"]==20261212
    depth=int(arm!="ar")
    assert r["mtp"]==bool(depth) and r["mtp_depth"]==(depth or 1)
    reply("generation_mode",mtp_active=bool(depth) and fault!="disabled",
          mtp_requested=bool(depth),mtp_depth=depth,
          mtp_sampling=sample and fault!="sample",dflash_requested=False,
          dflash_active=False,dflash_mode=0)
    if fault!="no_context":
        reply("context_usage",used_tokens=42,context_limit=4096)
    prompt=r["messages"][0]["content"]
    budget=r["max_tokens"]
    text=prompt[:10]+str(budget)
    if sample:
        text+=arm
        if fault=="seed": text+=str(i)
    if fault=="parity" and arm!="ar": text+="!"
    if fault=="late" and arm=="copy" and budget>=96: text+="!"
    reply("delta",text="" if fault=="empty" else text)
    rate=42 if budget>=96 else 1
    stats=dict(context_used=42+budget,context_limit=4096,prompt_tokens=42,
               cached_prompt_tokens=0,evaluated_prompt_tokens=42,generated_tokens=budget,
               decode_tokens=budget-1,elapsed_seconds=4,ttft_seconds=.25,prefill_seconds=.1,
               prefill_tps=420,decode_tps=rate if budget>1 else 0,decode_seconds=(budget-1)/rate,
               draft_load_seconds=0.1 if depth and i==0 else 0.0,memory=mem)
    if depth:
        left=budget-1
        choices=[0]*4
        head=[[0]*4 for _ in range(4)]
        copies=[[0]*4 for _ in range(4)]
        blocks=accepted=hits=0
        while left:
            hit=lookup and prompt.count("\\n")>20 and left>1 and fault!="inactive"
            neural=2 if fault=="second" else 1
            window=min(hits+1,3)
            if fault=="skip1":
                hit=hit and left>=3
                window=2
            if fault=="skip2" and hits: window=3
            width=min(left-1,(window if copy and fault!="narrow" else 1) if hit else neural)
            (copies if hit else head)[width][width]+=1
            choices[width or 1]+=1
            hits+=int(hit)
            blocks+=int(width>0)
            accepted+=width
            left-=1+width
        if fault=="depth": choices[0]=1
        if fault=="bin": copies[3][2]=True
        if fault=="shape": head.pop()
        if fault=="hits": hits+=1
        if fault=="blocks": blocks+=1
        stats.update(mtp_blocks=blocks,mtp_accepted_tokens=accepted,mtp_proposed_tokens=accepted,
                     mtp_depth_blocks=choices,mtp_accept_histogram=head,mtp_lookup_blocks=hits,
                     mtp_lookup_accept_histogram=copies)
    if fault=="short": sys.exit(0)
    if fault=="nan": stats["prefill_tps"]=float("nan")
    if fault=="cached": stats["cached_prompt_tokens"]=1
    if fault=="length": stats["generated_tokens"]=0
    if fault=="timing": stats["decode_seconds"]=-1
    if fault=="rate": stats["decode_tps"]=13
    if fault=="ar" and not depth: stats["mtp_blocks"]=0
    if fault=="no_memory": stats["memory"]=None
    token_hash=hashlib.sha256(text.encode()).hexdigest()[:16]
    if fault=="empty_hash": token_hash="cbf29ce484222325"
    if fault=="hash" and arm=="copy": token_hash="1"*16
    reply("complete",stats=stats,stop_reason="eos" if fault=="eos" else "max_tokens",
          context_full=False,cache_context="changed" if fault=="history" and depth else text,
          token_hash=token_hash)
"""


class PolicyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.binary = self.root / "bridge"
        self.binary.write_text(f"#!{sys.executable}\n" + CHILD)
        self.binary.chmod(0o700)
        self.serial = 0

    def execute(self, *options, qualification=None, fault="", fail=False):
        self.serial += 1
        (self.root / "fault").write_text(fault)
        out = self.root / f"run-{self.serial}"
        args = [
            "test",
            "--binary",
            str(self.binary),
            "--model",
            str(self.root),
            "--out",
            str(out),
            "--phase",
            "check" if qualification is None else "bench",
            "--timeout",
            "0.35" if fault == "silent" else "4",
            *options,
        ]
        if qualification is not None:
            args.extend(["--qualification", str(qualification)])
        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(driver, "conditions", dict),
            patch.object(driver.signal, "signal"),
        ):
            if fail:
                with self.assertRaises((ValueError, RuntimeError, TimeoutError, InterruptedError)):
                    driver.main()
            else:
                driver.main()
        path = out / "report.json"
        report = json.loads(path.read_text())
        self.assertEqual(report["status"], "failed" if fail else "complete")
        self.assertEqual(report["parity"], not fail)
        if report["runs"]:
            self.assertTrue(report["reaped"])
            self.assertTrue(all(r["reaped"] for r in report["runs"]))
        if fail:
            self.assertNotIn("summary", report)
            self.assertIn("error", report)
        return path, report

    def test_isolated_arms_qualification_and_qualified_subset(self):
        path, report = self.execute()
        self.assertEqual([r["arm"] for r in report["runs"]], ["ar", *driver.ARMS])
        self.assertEqual(
            [r["budget"] for r in report["runs"][1]["requests"]],
            [1, 2, 3, 8, 96, 96, 96, 96, 96, 96, 17, 17],
        )
        self.assertGreater(report["runs"][-1]["coverage"]["lookup_widths"][3], 0)
        self.assertEqual(report["prompts"], ["fr", "python", "exact", "edit", "f_fr", "f_code"])
        self.assertEqual(report["arms"], ["base", "vocab", "lookup", "copy", "both"])
        for run in report["runs"][1:]:
            self.assertTrue(all(r["mode"] == "MTP1" for r in run["requests"]))
        _, bench = self.execute(
            "--arms",
            "lookup",
            "copy",
            "copy",
            "lookup",
            "--prompts",
            "exact",
            "edit",
            qualification=path,
        )
        for i, run in enumerate(bench["runs"]):
            self.assertEqual(
                [r["prompt"] for r in run["requests"]],
                ["python", "exact", "edit"] if i < 2 else ["python", "edit", "exact"],
            )
        self.assertEqual(bench["summary"]["lookup"]["greedy"]["pass_tps"], [42, 42])

    def test_late_divergence_or_interruption(self):
        opts = ("--arms", "base", "copy", "--prompts", "exact")
        path, _ = self.execute(*opts)
        _, failed = self.execute(*opts, qualification=path, fault="late", fail=True)
        self.assertIn("diverged from AR", failed["error"])
        self.assertEqual(len(failed["runs"]), 2)
        with patch.object(driver.PolicyBridge, "receive", side_effect=InterruptedError("stop")):
            _, failed = self.execute(*opts, qualification=path, fail=True)
        self.assertIn("InterruptedError", failed["error"])

    def test_optional_sampling(self):
        opts = (
            "--tokens",
            "128",
            "--arms",
            "base",
            "vocab",
            "--sampled",
            "--prompts",
            "fr",
            "f_code",
        )
        path, _ = self.execute(*opts)
        _, bench = self.execute(*opts, qualification=path)
        self.assertAlmostEqual(bench["summary"]["vocab"]["sampled"]["decode_tps"], 42)

    def test_refuse_unqualified_before_launch(self):
        path, data = self.execute("--arms", "base", "--prompts", "fr")
        args = ("--arms", "base", "--prompts", "fr")
        for options in (
            ("--arms", "vocab"),
            ("--prompts", "python"),
            ("--tokens", "128"),
            ("--sampled",),
        ):
            with self.subTest(options=options):
                _, report = self.execute(*args, *options, qualification=path, fail=True)
                self.assertEqual(report["runs"], [])
        for mutation in (
            {"parity": False},
            {"status": "running"},
            {"binary_sha256": "other"},
            {"runs": data["runs"][:-1]},
        ):
            path.write_text(json.dumps(data | mutation))
            _, report = self.execute(*args, qualification=path, fail=True)
            self.assertEqual(report["runs"], [])
        data["runs"][0]["requests"][-1]["text"] = "wrong"
        path.write_text(json.dumps(data))
        _, report = self.execute(*args, qualification=path, fail=True)
        self.assertEqual(report["runs"], [])

    def test_no_false_success(self):
        for fault in (
            "silent",
            "crash",
            "short",
            "tail",
            "broken",
            "seed",
            "key",
            "fallback",
            "eos",
            "parity",
            "second",
            "nan",
            "cached",
            "length",
            "timing",
            "rate",
            "ar",
            "no_memory",
            "empty_hash",
            "hash",
            "caller",
            "disabled",
            "sample",
            "no_context",
            "empty",
            "history",
            "skip1",
            "skip2",
            "shape",
            "depth",
            "inactive",
            "narrow",
            "bin",
            "blocks",
            "hits",
            "vocab",
        ):
            with self.subTest(fault=fault):
                arm = "vocab" if fault == "vocab" else "copy"
                self.execute("--arms", arm, fault=fault, fail=True)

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
