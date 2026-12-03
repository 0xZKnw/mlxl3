import json
import os
import subprocess
import sys

import numpy as np
import physical_inkling_conversion as driver
import pytest


def test_logit_comparison_catches_changed_distributions():
    expected = np.arange(12.0).reshape((3, 4)) / 3
    assert driver.compare(expected, expected, 0, 0) == {
        "relative_l2": 0.0,
        "mean_kl": 0.0,
        "top1_agreement": 1.0,
    }
    with pytest.raises(ValueError, match="logits diverged"):
        driver.compare(expected[:, ::-1], expected, 0.035, 0.001)


@pytest.mark.parametrize("invalid", [np.empty((0, 4)), np.ones((3, 3)), np.full((3, 4), np.nan)])
def test_incomplete_or_nonfinite_logits_are_errors(invalid):
    with pytest.raises(ValueError, match="Malformed"):
        driver.compare(invalid, np.ones((3, 4)), 0.035, 0.001)


def test_command_rejects_bad_json_and_failures():
    with pytest.raises(json.JSONDecodeError):
        driver.command([sys.executable, "-c", "print('{')"], os.environ, 5)
    with pytest.raises(RuntimeError, match="exited 7"):
        driver.command([sys.executable, "-c", "raise SystemExit(7)"], os.environ, 5)


def test_silent_command_times_out_and_is_reaped(tmp_path):
    pid_path = tmp_path / "pid"
    blocked = (
        "import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(20)"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        driver.command([sys.executable, "-c", blocked, str(pid_path)], os.environ, 1)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_path.read_text()), 0)


def test_failure_report_never_claims_success(tmp_path, monkeypatch):
    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(driver, "qualify", interrupted)
    dest = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["driver", "--output", str(dest), "--fixture-only"])
    with pytest.raises(KeyboardInterrupt):
        driver.main()
    report = json.loads((dest / "report.json").read_text())
    assert report["status"] == "failed" and report["passed"] is False


def test_capture_checks_sample_multiplicity_and_pairing():
    rng = np.random.default_rng(42)
    source = {}
    sample = {}
    for layer in range(2):
        for expert in range(2):
            prefix = f"model.llm.layers.{layer}.mlp.experts.{expert}."
            for role in ("gate_proj", "down_proj"):
                rows = rng.normal(size=(38, driver.HIDDEN)).astype(np.float32)
                source[prefix + role] = rows
                sample[prefix + role] = rows[:32].astype(np.float16)
            sample[prefix + "up_proj"] = sample[prefix + "gate_proj"].copy()
    assert driver.check_capture(sample, source) < 0.001
    with pytest.raises(ValueError, match="Wrong set"):
        driver.check_capture({}, {})
    bad = dict(sample)
    bad[prefix + "down_proj"] = bad[prefix + "down_proj"][::-1]
    with pytest.raises(ValueError, match="Invalid routed calibration"):
        driver.check_capture(bad, source)
    bad = {k: np.repeat(v[:1], 32, axis=0) for k, v in sample.items()}
    with pytest.raises(ValueError, match="Duplicated routed calibration"):
        driver.check_capture(bad, source)


@pytest.mark.parametrize(
    "kind", ["complete", "wrong-token", "wrong-request", "extra-token", "truncated"]
)
def test_bridge_checks_one_complete_matching_token(tmp_path, kind):
    script = """
import json,sys
print(json.dumps({"type":"loading"}),flush=True)
print(json.dumps({"type":"ready"}),flush=True)
r=json.loads(input())
assert r["messages"]==[{"role":"user","content":"word0 word1"}] and r["temperature"]==0 and r["max_tokens"]==1
f=sys.argv[1]
if f!="truncated":
    print(json.dumps({"type":"complete","request_id":"incorrect" if f=="wrong-request" else r["request_id"],
                      "token_hash":"9"*16 if f=="wrong-token" else "4d25767f9dce13f5",
                      "stats":{"generated_tokens":2 if f=="extra-token" else 1,"prompt_tokens":2}}),flush=True)
"""
    args = [sys.executable, "-c", script, kind]
    if kind == "complete":
        assert (
            driver.bridge_greedy(args, os.environ, tmp_path / "err", "word0 word1", 2, 0, 3)[
                "generated_token"
            ]
            == 0
        )
    else:
        with pytest.raises((ValueError, RuntimeError)):
            driver.bridge_greedy(args, os.environ, tmp_path / "err", "word0 word1", 2, 0, 3)


@pytest.mark.parametrize("separate", [False, True])
def test_cli_selects_inference_binary_and_preserves_converter(tmp_path, monkeypatch, separate):
    converter = tmp_path / "mlxl3-convert"
    inference = tmp_path / "mlxl3"
    output = tmp_path / "qualification"
    seen = []

    def record(
        root, engine, fixture_only, timeout, report, variant, bits, requested, inference_engine
    ):
        seen.append((engine, inference_engine))

    argv = ["driver", "--engine", str(converter), "--output", str(output)]
    if separate:
        argv.extend(["--inference-engine", str(inference)])
    monkeypatch.setattr(driver, "qualify", record)
    monkeypatch.setattr(sys, "argv", argv)
    driver.main()
    assert seen == [(converter, inference if separate else converter)]
