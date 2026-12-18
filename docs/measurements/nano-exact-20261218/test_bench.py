"""Throwaway testing only. No weights, GPU or model executable."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench

DRIVER = Path(bench.__file__).resolve()
# Fake requires the exact input, command and env. All numbers are fixtures.
FAKE = """#!/usr/bin/python3
import os, signal, sys, time
from pathlib import Path
p = Path(__file__).parent
(p / "pid").write_text(str(os.getpid()))
assert sys.argv[1:] == ["bridge", "NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw", "--context-length", "2048"]
assert {k:v for k,v in os.environ.items() if k.startswith("TRELLIS_NANO_")} == {"TRELLIS_NANO_BLOCK":"0" if Path(__file__).stem=="a" else "exact"}
assert sys.stdin.buffer.read() == (p / "requests.jsonl").read_bytes()
print("fake", file=sys.stderr, flush=True)
mode = (p / "mode").read_text()
if mode == "interrupt":
    os.kill(os.getppid(), signal.SIGTERM)
if mode in ("silent", "interrupt"):
    time.sleep(8)
if mode == "died":
    os.kill(os.getpid(), signal.SIGTERM)
sys.stdout.buffer.write((p / Path(__file__).stem).with_suffix(".out").read_bytes())
if mode == "badexit":
    sys.exit(3)
"""


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=DRIVER.parent)
        self.addCleanup(temp.cleanup)
        self.p = Path(temp.name)
        self.out = self.p / "result"
        self.req = self.p / "requests.jsonl"
        self.oracle = self.p / "expected.json"
        self.a, self.b = self.p / "a.py", self.p / "b.py"
        self.cmd = list(map(str, [sys.executable, "-O", DRIVER, self.a, self.b, self.req, self.out]))
        self.req.write_bytes(DRIVER.with_name("ref.jsonl").read_bytes())
        self.ref = json.loads(DRIVER.with_name("expected.json").read_text())
        self.oracle.write_text(json.dumps(self.ref))
        self.raw = DRIVER.with_name("serial1.jsonl").read_bytes()
        self.events = [json.loads(line) for line in self.raw.splitlines()]
        reported = copy.deepcopy(self.events)
        for event in reported:
            if event["type"] == "complete":
                event["stats"]["prefill_mode"] = "exact"
        self.exact_raw = b"".join((json.dumps(e) + "\n").encode() for e in reported)
        self.mode = self.p / "mode"
        self.mode.write_text("ok")
        for path in (self.a, self.b):
            path.write_text(FAKE + "\n# " + path.stem + "\n")
            path.chmod(0o700)
            path.with_suffix(".out").write_bytes(self.raw if path == self.a else self.exact_raw)

    def invoke(self, good=False):
        result = subprocess.run(
            self.cmd, check=False, env=dict(os.environ, TRELLIS_NANO_TEST="1"), capture_output=True, timeout=7
        )
        status = json.loads((self.out / "status.json").read_bytes())
        self.assertEqual(result.returncode == 0, good, result.stderr)
        self.assertEqual(status["status"], "complete" if good else "failed")
        self.assertNotIn("parity", status)
        with self.assertRaises(ProcessLookupError):
            os.kill(int((self.p / "pid").read_text()), 0)
        return status

    def test_success_and_no_overwrite(self):
        report = self.invoke(True)
        self.assertEqual(report["completed"], 8)
        runs = [json.loads(line) for line in (self.out / "runs.jsonl").read_bytes().splitlines()]
        self.assertEqual([x["engine"] for x in runs], [e for e in "ABABBAAB" for _ in range(2)])
        self.assertEqual([x["prompt_tokens"] for x in runs], [66, 1924] * 8)
        self.assertEqual(sum(r["warmup"] for r in runs), 4)
        for i in range(8):
            self.assertEqual(
                (self.out / f"run-{i}.out").read_bytes(), self.raw if "ABABBAAB"[i] == "A" else self.exact_raw
            )
            self.assertEqual((self.out / f"run-{i}.err").read_text(), "fake\n")
        self.assertNotEqual(
            subprocess.run(self.cmd, check=False, capture_output=True, timeout=5).returncode, 0
        )
        self.assertEqual(json.loads((self.out / "status.json").read_bytes()), report)

    def exact_control(self):
        self.cmd.insert(3, "--exact-control")
        prev = self.a.read_text()
        changed = prev.replace('"0" if Path(__file__).stem=="a" else "exact"', '"exact"')
        self.assertNotEqual(prev, changed)
        self.a.write_text(changed)

    def test_distinct_paths_must_contain_distinct_engines(self):
        self.b.write_bytes(self.a.read_bytes())
        with self.assertRaisesRegex(ValueError, "identical binaries"):
            bench.run(self.a, self.b, self.req, self.out)
        status = json.loads((self.out / "status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["completed"], 0)
        self.assertFalse((self.p / "pid").exists())

    def test_compare_two_exact_engines(self):
        self.exact_control()
        self.a.with_suffix(".out").write_bytes(self.exact_raw)
        status = self.invoke(True)
        self.assertEqual(status["modes"], {"A": "exact", "B": "exact"})
        self.assertEqual(status["completed"], 8)
        self.assertEqual("".join(s["engine"] for s in status["sessions"]), "ABABBAAB")

    def test_reject_unmarked_control(self):
        self.exact_control()
        status = self.invoke()
        self.assertEqual(status["completed"], 0)
        self.assertEqual(status["sessions"][0]["returncode"], 0)

    def test_reject_timed_profile(self):
        with self.a.open("a") as sink:
            sink.write('print("PHASE 5 1924 1.0",file=sys.stderr)\n')
        status = self.invoke()
        self.assertEqual(status["completed"], 0)
        self.assertIn("instrumented bridge", status["error"])

    def test_scores(self):
        ref = DRIVER.with_name("oracle.sha256")
        expected = json.loads(DRIVER.with_name("expected.json").read_text())
        self.assertEqual(len(bench.validate_output(DRIVER.with_name("serial1.jsonl"), expected)), 2)
        raw = [line for line in ref.read_text().splitlines() if line.startswith("LOGITS")]
        self.assertEqual(len(raw), 7)
        p = self.p / "trial"
        p.write_text("\n".join(raw))
        self.assertEqual(bench.verify(ref, p, expected), 7)
        for lines in (
            [],
            raw[:-1],
            raw[::-1],
            raw + raw[:1],
            raw[:6] + [raw[6].replace("262144", "262143")],
            raw[:6] + [raw[6][:-1]],
            raw[:6] + [raw[6][:-1] + "0"],
        ):
            p.write_text("\n".join(lines))
            with self.assertRaises(ValueError):
                bench.verify(ref, p, expected)

    def test_rejects_unmarked_and_fallback_exact_runs(self):
        candidate = self.b.with_suffix(".out")
        bench.validate_output(candidate, self.ref, mode="exact")
        with self.assertRaises(ValueError):
            bench.validate_output(candidate, self.ref, mode="0")
        candidate.write_bytes(self.exact_raw.replace(b'"exact"', b'"sequential"', 1))
        with self.assertRaises(ValueError):
            bench.validate_output(candidate, self.ref, mode="exact")
        candidate.write_bytes(self.raw)
        rejected = self.invoke()
        self.assertEqual(rejected["completed"], 1)
        self.assertIn("unexpected prefill implementation", rejected["error"])

    def test_partial(self):
        self.b.with_suffix(".out").write_bytes(self.exact_raw[: -len(self.exact_raw.splitlines()[-1]) - 1])
        self.assertEqual(self.invoke()["completed"], 1)
        self.assertTrue((self.out / "run-1.out").exists())

    def test_interrupt_parent(self):
        self.mode.write_text("interrupt")
        self.assertIn("SystemExit", self.invoke()["error"])

    def test_signal_child(self):
        self.mode.write_text("died")
        self.assertEqual(self.invoke()["sessions"][0]["returncode"], -15)

    def test_bad_exit_after_all_output(self):
        self.mode.write_text("badexit")
        self.assertEqual(self.invoke()["sessions"][0]["returncode"], 3)

    def test_timeout(self):
        self.mode.write_text("silent")
        with patch.object(bench, "TIMEOUT", 1), self.assertRaises(subprocess.TimeoutExpired):
            bench.run(self.a, self.b, self.req, self.out)
        self.assertEqual(json.loads((self.out / "status.json").read_bytes())["status"], "failed")
        with self.assertRaises(ProcessLookupError):
            os.kill(int((self.p / "pid").read_text()), 0)

    def test_truncation_and_invalid_mutations(self):
        path = self.p / "trial"
        for fragment in (
            b"",
            self.raw[:-1],
            self.raw + b"false\n",
            self.raw + b'{"type":"error"}\n',
            b"junk\n",
        ):
            path.write_bytes(fragment)
            with self.assertRaises(ValueError):
                bench.validate_output(path, self.ref)
        for i, ev in enumerate(self.events):
            path.write_bytes(b"".join(line for j, line in enumerate(self.raw.splitlines(True)) if j != i))
            with self.assertRaises(ValueError):
                bench.validate_output(path, self.ref)
        for i, obj, key, value in [
            (1, "", "modules", 3),
            (2, "", "request_id", "wrong"),
            (4, "", "text", "BAD"),
            (13, "", "assistant_context", ""),
            (13, "stats", "ttft_seconds", float("nan")),
            (13, "stats", "elapsed_seconds", 0),
            (13, "stats", "prefill_tps", 350),
            (13, "stats", "prompt_tokens", 0),
            (13, "stats", "generated_tokens", True),
            (14, "memory", "mlx_active_bytes", -1),
            (1, "memory", "mlx_cache_bytes", None),
            (14, "memory", "process_footprint_bytes", 0),
            (14, "memory", "mlx_peak_bytes", 0),
            (14, "memory", "process_lifetime_peak_bytes", 0),
        ]:
            changed = copy.deepcopy(self.events)
            target = changed[i][obj] if obj else changed[i]
            target[key] = value
            path.write_text("".join(json.dumps(ev) + "\n" for ev in changed))
            with self.assertRaises(ValueError):
                bench.validate_output(path, self.ref)

    def test_oracle_and_requests(self):
        data = self.req.read_bytes()
        bad: list[dict[str, object]]
        for bad in ([], self.ref[::-1], self.ref[:1], [dict(self.ref[0], prompt_tokens=True)] + self.ref[1:]):
            with self.assertRaises(ValueError):
                bench.validate_input(data, bad)
        with self.assertRaises(ValueError):
            bench.validate_input(data.replace(b"long-mem", b"short-mem"), self.ref)
        for n in range(-1, 2050):
            for k in range(-1, 14):
                self.assertEqual(bench.fits_context(n, k), 1 <= k <= 12 and 1 <= n < 2048 - k)


if __name__ == "__main__":
    unittest.main()
