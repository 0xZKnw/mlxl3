"""Standard-library tests for the Qwen4 packed-format bridge benchmark."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import q4_packed_bridge as driver

# Fixed ordered-token fingerprints from little-endian uint32 test vectors.
OUTPUTS = {
    "Paris": ([7], "6d3572669b2cde42"),
    "word": ([1, 2, 3, 4], "84c39a079fc08121"),
    "city": ([5, 6, 7, 8], "21ae45a89d6cb129"),
}


class Tokenizer:
    @staticmethod
    def from_file(path):
        return Tokenizer()

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        ids = OUTPUTS[text][0] if text in OUTPUTS else [0] * len(text.split())
        return SimpleNamespace(ids=ids)

    def token_to_id(self, text):
        return {"Ġ": 9, "a": 10, "b": 11, "ab": 12}.get(text)


def completion(text, target):
    ids, fingerprint = OUTPUTS[text]
    return {
        "type": "complete",
        "token_hash": fingerprint,
        "context_full": False,
        "stop_reason": "eos" if text == "Paris" else "max_tokens",
        "stats": {
            "prompt_tokens": target,
            "evaluated_prompt_tokens": target,
            "cached_prompt_tokens": 0,
            "generated_tokens": len(ids),
            "decode_tokens": len(ids) - 1,
            **dict.fromkeys(
                ("prefill_seconds", "ttft_seconds", "prefill_tps", "decode_seconds", "decode_tps"),
                1,
            ),
        },
    }


class MemoryBridge(driver.Wire):
    """Replace pipe I/O while exercising the driver's requests, pairing and report writer."""

    def __init__(self, process, raw):
        self.p, self.raw, self.buffer = process, raw, bytearray()
        self.events = [{"type": "ready", "model": "fixture"}]
        self.add_memory(self.events[0], "ready")

    def add_memory(self, event, stage):
        memory = {
            "mlx_active_bytes": 1000,
            "process_footprint_bytes": 2000,
            "process_lifetime_peak_bytes": 2500,
        }
        fault = self.p.fault
        if self.p.head == "1" and isinstance(fault, tuple) and fault[0] == stage:
            _, field, value = fault
            if field is None:
                return
            if value is None:
                del memory[field]
            else:
                memory[field] = value
        event["memory"] = memory

    def read(self, deadline):
        if not self.events:
            if self.p.fault == "crash":
                raise EOFError("fixture ended mid-request")
            raise TimeoutError("fixture sent no completion")
        event = self.events.pop(0)
        self.record("response", event)
        return event

    def send(self, payload, deadline):
        self.record("request", payload)
        rid = payload["request_id"]
        _, _, kind, target, _ = rid.split("-")
        count = int(target)
        text = "Paris" if kind == "smoke" else "word"
        if kind == "smoke" and self.p.fault == "wrong-city":
            text = "city"
        if self.p.fault == "late" and rid.endswith("-4") and self.p.p1 == "1":
            text = "city"
        if kind == "timed" and self.p.fault == "diverge" and self.p.reference == "0":
            text = "city"
        mode = dict.fromkeys(
            ("mtp_requested", "mtp_active", "dflash_requested", "dflash_active"), False
        )
        self.events = [
            {"type": "generation_mode", **mode},
            {"type": "context_usage", "used_tokens": count},
            {"type": "delta", "text": text, "phase": "answer"},
            completion(text, count),
        ]
        if self.p.p0 == self.p.p1 == "1" and kind != "smoke" and payload["max_tokens"] in (8, 128):
            budget = payload["max_tokens"]
            done = self.events[-1]
            stats = done["stats"]
            stats.update(
                generated_tokens=budget,
                decode_tokens=budget - 1,
                decode_seconds=2.0,
                decode_tps=(budget - 1) / 2.0,
                prefill_tps=count,
                elapsed_seconds=3.1,
            )
            # The visible text deliberately cannot reconstruct this token sequence.
            done["token_hash"] = "340ffa90bceb8815"
            if kind == "timed":
                self.add_memory(stats, "timed")
                if self.p.fault == "long-hash":
                    done["token_hash"] = ""
                elif self.p.fault == "empty-sequence":
                    done["token_hash"] = "cbf29ce484222325"
                elif self.p.fault == "hash-only" and self.p.decode == "1":
                    done["token_hash"] = "af547bc26865931a"
                elif self.p.fault == "long-text" and self.p.decode == "1":
                    self.events[2]["text"] = "city"
                elif self.p.fault == "empty-answer":
                    self.events[2]["text"] = " "
                elif self.p.fault == "rate":
                    stats["decode_tps"] *= 2
                elif self.p.fault == "short":
                    stats["generated_tokens"] = budget - 1
                elif self.p.fault == "early-eos":
                    done["stop_reason"] = "eos"
                elif self.p.fault == "duration":
                    stats["elapsed_seconds"] = 1.0
        for event in self.events:
            event["request_id"] = rid
        if self.p.fault in ("silent", "crash"):
            self.events.pop()
        elif self.p.fault == "trailing":
            self.buffer.extend(b"unsolicited event\n")
        elif self.p.fault == "wrong-id":
            self.events[-1]["request_id"] = "stale"
        elif self.p.fault == "bad-hash":
            self.events[-1]["token_hash"] = "0" * 16


class PackedBridgeTest(unittest.TestCase):
    def run_fixture(self, directory, fault, *options, cli_defaults=False):
        model = Path(directory)
        (model / "tokenizer.json").write_text("{}")
        output = model / "report"
        binaries = []

        def start(command, **kwargs):
            self.assertEqual(command[1:], ["bridge", str(model.resolve())])
            self.assertEqual(kwargs["env"]["MLXL3_QWEN4_PREFIX_STORE"], "0")
            process = Mock(pid=42, returncode=0, stdin=io.BytesIO(), stdout=io.BytesIO())
            process.reference = kwargs["env"]["TRELLIS_Q4_REFERENCE"]
            process.p0 = kwargs["env"]["TRELLIS_Q4_P0"]
            process.p1 = kwargs["env"]["TRELLIS_Q4_P1"]
            process.decode = kwargs["env"]["TRELLIS_Q4_DECODE"]
            process.head = kwargs["env"]["TRELLIS_Q4_HEAD"]
            process.fault = fault
            process.wait.return_value = 0
            binaries.append(process)
            return process

        args = [
            "driver",
            "--binary",
            sys.executable,
            "--model",
            str(model),
            "--out",
            str(output),
            "--mode",
            "qualify",
            *([] if cli_defaults else ["--order", "AB", "--lengths", "128", "--tokens", "4"]),
            *options,
        ]
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.dict(
                    driver.os.environ,
                    TRELLIS_Q4_REFERENCE="1",
                    TRELLIS_Q4_P0="1",
                    TRELLIS_Q4_P1="1",
                    TRELLIS_Q4_DECODE="1",
                    TRELLIS_Q4_HEAD="1",
                )
            )
            stack.enter_context(patch.object(sys, "argv", args))
            stack.enter_context(
                patch.dict(sys.modules, tokenizers=SimpleNamespace(Tokenizer=Tokenizer))
            )
            stack.enter_context(patch.object(driver.subprocess, "Popen", side_effect=start))
            stack.enter_context(patch.object(driver, "conditions", return_value={}))
            stack.enter_context(patch.object(driver, "Wire", MemoryBridge))
            stack.enter_context(patch.object(driver.signal, "signal"))
            stack.enter_context(patch.object(driver.signal, "SIGKILL", 9, create=True))
            kill = stack.enter_context(patch.object(driver.os, "killpg", create=True))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            status = driver.main()
        for process in binaries:
            process.wait.assert_any_call(timeout=10)
            self.assertTrue(process.stdin.closed and process.stdout.closed)
        self.assertEqual(kill.call_count, int(status != 0))
        return status, json.loads((output / "report.json").read_text()), binaries

    def test_long_decode_compares_engine_hash_and_text_with_matched_budgets(self):
        opts = ("--baseline", "p1", "--tokens", "128", "--mode", "time", "--order", "ABBA")
        with tempfile.TemporaryDirectory() as directory:
            status, report, binaries = self.run_fixture(directory, None, *opts)
            self.assertEqual((status, report["parity"], report["repeat"]), (0, True, 2))
            self.assertEqual([p.decode for p in binaries], ["0", "1", "1", "0"])
            self.assertTrue(all(p.head == "0" for p in binaries))
            self.assertTrue(all((p.p0, p.p1, p.reference) == ("1", "1", "0") for p in binaries))
            self.assertEqual(report["timed_identity"], "engine_token_hash_and_text")
            for arm in "AB":
                self.assertEqual(
                    report["summary"]["128"]["decode_by_arm"][arm],
                    {
                        "requests": 4,
                        "decode_tokens": 508,
                        "decode_seconds": 8.0,
                        "median_decode_tps": 63.5,
                        "weighted_decode_tps": 63.5,
                    },
                )
            hashes = []
            for run in report["runs"]:
                warm, smoke, first, second = run["requests"]
                hashes.append([first["prompt_sha256"], second["prompt_sha256"]])
                self.assertNotEqual(*hashes[-1])
                self.assertEqual(
                    [r["stats"]["generated_tokens"] for r in run["requests"]], [8, 1, 128, 128]
                )
                self.assertEqual(smoke["generated_ids"], [7])
                self.assertNotIn("generated_ids", first)
                self.assertEqual(warm["token_hash"], first["token_hash"])
                raw = Path(directory, "report", f"{run['serial']:02}-{run['arm']}.jsonl")
                requests = [
                    r["data"]
                    for line in raw.read_text().splitlines()
                    if (r := json.loads(line))["direction"] == "request"
                ]
                self.assertEqual([r["max_tokens"] for r in requests], [8, 12, 128, 128])
                self.assertIn("Python module", requests[-1]["messages"][0]["content"])
                self.assertIn("capital city", requests[1]["messages"][0]["content"])
            self.assertEqual(hashes[0], hashes[1])
            self.assertEqual(hashes[2], hashes[3])
            self.assertNotEqual(hashes[0], hashes[2])

    def test_head_baselines_use_decode_defaults_and_effective_flags(self):
        for baseline, a_flags in (("gen", "01110"), ("full", "01100")):
            with self.subTest(baseline=baseline), tempfile.TemporaryDirectory() as directory:
                status, report, binaries = self.run_fixture(
                    directory, None, "--baseline", baseline, "--mode", "time", cli_defaults=True
                )
                self.assertEqual(
                    (status, report["status"], report["parity"]), (0, "complete", True)
                )
                self.assertEqual(
                    (report["order"], report["repeat"], report["max_tokens"]), ("ABBA", 2, 128)
                )
                self.assertEqual(report["target_prompt_lengths"], [128])
                self.assertEqual(report["timed_identity"], "engine_token_hash_and_text")
                for p, run in zip(binaries, report["runs"], strict=True):
                    arm = run["arm"]
                    self.assertEqual(
                        p.reference + p.p0 + p.p1 + p.decode + p.head,
                        a_flags if arm == "A" else "01111",
                    )
                    self.assertEqual(run["flags"]["TRELLIS_Q4_HEAD"], p.head)
                    self.assertEqual(report["preset"][f"arm_{arm}_TRELLIS_Q4_HEAD"], p.head)
                    self.assertGreater(run["ready"]["memory"]["mlx_active_bytes"], 0)
                    self.assertEqual(
                        [q["kind"] for q in run["requests"]], ["warmup", "smoke", "timed", "timed"]
                    )
                    for q in run["requests"][2:]:
                        self.assertEqual(q["stats"]["generated_tokens"], 128)
                        self.assertEqual(q["stats"]["memory"]["process_lifetime_peak_bytes"], 2500)

    def test_head_baselines_fail_if_required_memory_is_missing_or_invalid(self):
        for baseline in ("gen", "full"):
            for stage in ("ready", "timed"):
                for field, value in (
                    (None, None),
                    ("mlx_active_bytes", None),
                    ("process_footprint_bytes", True),
                    ("process_lifetime_peak_bytes", 1.0),
                    ("process_footprint_bytes", 0),
                    ("mlx_active_bytes", -1),
                ):
                    fault = stage, field, value
                    with (
                        self.subTest(baseline=baseline, fault=fault),
                        tempfile.TemporaryDirectory() as directory,
                    ):
                        status, report, _ = self.run_fixture(
                            directory, fault, "--baseline", baseline, "--tokens", "128"
                        )
                        self.assertEqual(
                            (status, report["status"], report["parity"]), (1, "failed", False)
                        )
                        location = "ready" if stage == "ready" else "timed.stats"
                        self.assertIn(
                            f"{location}.memory.{field or 'mlx_active_bytes'}", report["error"]
                        )
                        self.assertTrue(report["runs"][0]["finished"])
                        self.assertFalse(report["runs"][1]["finished"])
                        self.assertNotIn("summary", report)

    def test_long_decode_rejects_bad_identity_lengths_and_rates(self):
        for fault, error in (
            ("long-hash", "bad ordered-token hash"),
            ("empty-sequence", "non-empty ordered-token"),
            ("empty-answer", "empty visible answer"),
            ("hash-only", "paired A/B disagreement"),
            ("long-text", "paired A/B disagreement"),
            ("rate", "inconsistent decode_tps"),
            ("short", "generation length mismatch"),
            ("early-eos", "full decode budget"),
            ("duration", "exceed elapsed_seconds"),
        ):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                status, report, _ = self.run_fixture(
                    directory, fault, "--baseline", "p1", "--tokens", "128"
                )
                self.assertEqual((status, report["status"], report["parity"]), (1, "failed", False))
                self.assertIn(error, report["error"])
                self.assertNotIn("summary", report)

    def test_repeated_prompts_are_paired_individually(self):
        for fault in (None, "late"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                status, report, binaries = self.run_fixture(
                    directory, fault, "--baseline", "p0", "--repeat", "3"
                )
                self.assertEqual(len(binaries), 2)
                if fault:
                    self.assertNotEqual(status, 0)
                    self.assertIs(report["parity"], False)
                    self.assertEqual(report["status"], "failed")
                    self.assertIn("paired A/B disagreement", report["error"])
                    self.assertNotIn("summary", report)
                else:
                    self.assertEqual(status, 0)
                    self.assertEqual(report["repeat"], 3)
                    self.assertIs(report["parity"], True)
                    self.assertEqual(
                        [p["repetition"] for p in report["summary"]["128"]["pairs"]], [0, 1, 2]
                    )
                    for r in report["runs"]:
                        self.assertEqual(len(r["requests"]), 5)
                        self.assertEqual(len({q["prompt_sha256"] for q in r["requests"][2:]}), 3)

    def test_p0_baseline_keeps_p0_active_and_changes_only_p1(self):
        for order in ["AB", "BA"]:
            with self.subTest(order=order), tempfile.TemporaryDirectory() as directory:
                status, report, binaries = self.run_fixture(
                    directory, None, "--baseline", "p0", "--order", order
                )
                self.assertEqual((status, report["baseline"], report["parity"]), (0, "p0", True))
                self.assertEqual(len(binaries), 2)
                for arm, p, run in zip(order, binaries, report["runs"], strict=True):
                    self.assertEqual((p.reference, p.p0, p.p1), ("0", "1", str(int(arm == "B"))))
                    self.assertEqual(p.decode, "0")
                    self.assertEqual(p.head, "0")
                    self.assertEqual(run["arm"], arm)
                    self.assertEqual(run["flags"]["TRELLIS_Q4_P1"], p.p1)
                    self.assertEqual(report["preset"][f"arm_{arm}_TRELLIS_Q4_P1"], p.p1)

    def test_packed_baseline_assigns_p0_by_arm_and_reports_effective_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            status, report, binaries = self.run_fixture(
                directory, None, "--baseline", "packed", "--order", "BA"
            )
        self.assertEqual((status, report["baseline"], report["parity"]), (0, "packed", True))
        self.assertEqual([(p.reference, p.p0) for p in binaries], [("0", "1"), ("0", "0")])
        self.assertEqual([r["arm"] for r in report["runs"]], ["B", "A"])
        for run, p0 in zip(report["runs"], ("1", "0"), strict=True):
            expected = {
                "TRELLIS_Q4_REFERENCE": "0",
                "TRELLIS_Q4_P0": p0,
                "TRELLIS_Q4_P1": "0",
                "TRELLIS_Q4_DECODE": "0",
                "TRELLIS_Q4_HEAD": "0",
            }
            self.assertEqual(run["flags"], expected)
            for name, value in expected.items():
                self.assertEqual(report["preset"][f"arm_{run['arm']}_{name}"], value)

    def test_paired_qualification_uses_reference_and_persists_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            status, report, binaries = self.run_fixture(directory, None)
            self.assertEqual(status, 0)
            self.assertEqual([p.reference for p in binaries], ["1", "0"])
            self.assertEqual([p.p0 for p in binaries], ["0", "0"])
            self.assertEqual([p.p1 for p in binaries], ["0", "0"])
            self.assertEqual([p.decode for p in binaries], ["0", "0"])
            self.assertEqual([p.head for p in binaries], ["0", "0"])
            self.assertEqual(report["baseline"], "reference")
            self.assertEqual((report["status"], report["parity"]), ("complete", True))
            self.assertEqual(report["summary"]["128"]["median_prefill_tps_gain_pct"], 0)
            for run in report["runs"]:
                self.assertTrue(run["finished"])
                warm, smoke, timed = run["requests"]
                self.assertEqual(
                    [r["kind"] for r in (warm, smoke, timed)], ["warmup", "smoke", "timed"]
                )
                self.assertEqual(smoke["answer"], "Paris")
                self.assertEqual(timed["generated_ids"], [1, 2, 3, 4])
                raw = Path(directory, "report", f"{run['serial']:02}-{run['arm']}.jsonl")
                requests = [
                    r["data"]
                    for line in raw.read_text().splitlines()
                    if (r := json.loads(line))["direction"] == "request"
                ]
                self.assertEqual(len({r["conversation_id"] for r in requests}), 3)
                for request in requests:
                    for key in (
                        "mtp",
                        "dspark",
                        "dflash2",
                        "lookup",
                        "reuse_prompt_cache",
                        "live_prompt_cache",
                    ):
                        self.assertIs(request[key], False)

    def test_failures_persist_without_parity_or_partial_summary(self):
        for fault, message in (
            ("silent", "TimeoutError"),
            ("crash", "EOFError"),
            ("trailing", "unexpected trailing"),
            ("wrong-city", "not Paris"),
            ("wrong-id", "wrong request ID"),
            ("bad-hash", "cannot reconstruct"),
            ("diverge", "paired A/B disagreement"),
        ):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                status, report, _ = self.run_fixture(directory, fault)
                self.assertEqual(status, 1)
                self.assertEqual((report["status"], report["parity"]), ("failed", False))
                self.assertNotIn("summary", report)
                self.assertIn(message, report["error"])
                self.assertFalse(report["runs"][-1]["finished"])

    def test_invalid_or_incomplete_counters_are_rejected(self):
        for field, value in (
            ("cached_prompt_tokens", 1),
            ("evaluated_prompt_tokens", 100),
            ("generated_tokens", 0),
            ("decode_tokens", 0),
            ("mtp_accepted_tokens", 1),
            ("prefill_tps", float("nan")),
        ):
            with self.subTest(field=field):
                event = completion("word", 128)
                event["stats"][field] = value
                with self.assertRaises(ValueError):
                    driver.check(event, 128, 4, False)

    def test_byte_piece_reconstruction_requires_ordered_hash(self):
        event = {"stats": {"generated_tokens": 2}, "token_hash": "fece5a30e12404d4"}
        self.assertEqual(driver.ids_for(Tokenizer(), event, [("answer", "ab")]), [10, 11])
        with self.assertRaisesRegex(ValueError, "cannot reconstruct"):
            driver.ids_for(Tokenizer(), event, [("answer", "ba")])

    def test_wire_rejects_malformed_error_and_non_object_events(self):
        for line, error in (
            (b"{", ValueError),
            (b"[]", ValueError),
            (b"NaN", ValueError),
            (b'{"type":"error"}', RuntimeError),
            (b'{"type":"cancelled"}', RuntimeError),
        ):
            with self.subTest(line=line):
                wire = object.__new__(driver.Wire)
                wire.raw = io.StringIO()
                wire.buffer = bytearray(line + b"\n")
                with self.assertRaises(error):
                    wire.read(float("inf"))


if __name__ == "__main__":
    unittest.main()
