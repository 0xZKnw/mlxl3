import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from physical_qwen_flash_conversion import (
    HIDDEN,
    bridge,
    check_capture,
    check_plan,
    check_record,
    checked_extent,
    command,
    distances,
    expert_prefix,
    gate,
    mini_config,
    record_offsets,
)


def test_flash_config_matches_source_names_and_reduces_sizes():
    all_ = mini_config("all")
    sparse = mini_config("sparse")
    assert all_["architectures"] == ["Qwen4ExpForConditionalGeneration"]
    assert all_["text_config"]["num_experts_per_tok"] == 2
    assert sparse["text_config"]["num_experts_per_tok"] == 1
    assert sparse["text_config"]["ple_layer_ids"] == [1]
    assert all_["text_config"]["indexer_budget"] >= 40 > sparse["text_config"]["indexer_budget"]
    assert sparse["text_config"]["mtp_num_hidden_layers"] == 1
    assert sparse["text_config"]["layer_types"] == ["linear_attention", "full_attention"]
    with pytest.raises(ValueError):
        mini_config("other")


def test_routed_capture_rejects_wrong_expert_and_duplicate_rows():
    r = np.random.default_rng(5151)
    expected, captured = {}, {}
    for layer in range(2):
        for expert in range(2):
            base = expert_prefix(layer, expert)
            for role in ("gate_proj", "down_proj"):
                rows = r.normal(size=(8, HIDDEN)).astype(np.float32)
                expected[base + "." + role] = rows
                captured[base + "." + role] = rows[[5, 0, 3, 1]].astype(np.float16)
            captured[base + ".up_proj"] = captured[base + ".gate_proj"]
    assert check_capture(captured, expected, 4) < 0.002
    key = expert_prefix(0, 0) + ".down_proj"
    with pytest.raises(ValueError, match="Wrong routed calibration pair"):
        check_capture(
            {**captured, key: captured[key.replace("experts.0", "experts.1")]}, expected, 4
        )
    # A true top-1 switch stays a strict failure even when both branches receive
    # the same visit and the native down activation is correctly recorded.
    switch = expert_prefix(0, 0)
    other = expert_prefix(0, 1)
    swapped = {key: value.copy() for key, value in captured.items()}
    for role in ("gate_proj", "up_proj", "down_proj"):
        swapped[switch + "." + role][0] = captured[other + "." + role][0]
    banks = {}
    with pytest.raises(ValueError, match="Wrong routed calibration pair"):
        check_capture(swapped, expected, 4, details=banks)
    assert banks[switch]["unmatched_rows"] == [0]
    assert all(v["distinct_routed_visits"] for k, v in banks.items() if k != switch)
    duplicates = {k: v[[0, 0, 0, 0]] for k, v in captured.items()}
    with pytest.raises(ValueError, match="Repeated routed calibration visit"):
        check_capture(duplicates, expected, 4)


@pytest.mark.parametrize("value", [np.empty((0, 96)), np.zeros((2, 1)), np.full((2, 96), np.nan)])
def test_distances_reject_empty_and_nonfinite(value):
    with pytest.raises(ValueError):
        distances(value, value)


def test_logit_gates_and_metrics_are_nontrivial():
    a = np.eye(4)
    assert distances(a, a) == {"relative_l2": 0.0, "mean_kl": 0.0, "top1_agreement": 1.0}
    swapped = distances(a, a[::-1])
    assert swapped["top1_agreement"] == 0
    assert swapped["mean_kl"] > 0.2
    gate(0.035, 0.001, 0.035, 0.001)
    for relative, kl in [(0.0351, 0.0), (0.0, 0.0011), (np.nan, 0.0), (0.0, -0.5)]:
        with pytest.raises(ValueError):
            gate(relative, kl, 0.035, 0.001)


def test_invalid_shard_header_is_rejected(tmp_path):
    f = tmp_path / "model.safetensors"
    f.write_bytes((10**8).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="header length"):
        record_offsets(tmp_path)


def test_command_bounds_silent_child_and_checks_output(tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        command(
            [sys.executable, "-c", "import time;time.sleep(20)"],
            os.environ,
            0.15,
            tmp_path / "silent",
        )
    with pytest.raises(json.JSONDecodeError):
        command([sys.executable, "-c", "print('broken')"], os.environ, 5, tmp_path / "malformed")
    with pytest.raises(RuntimeError, match="exited 7"):
        command([sys.executable, "-c", "raise SystemExit(7)"], os.environ, 5, tmp_path / "failure")


def test_packed_extent_accepts_scalar_and_tiles_but_rejects_bad_offsets():
    assert checked_extent(516, 520, 1, 4) == 520
    assert checked_extent(520, 4616, 8 * 8 * 32, 2) == 4616
    for args in [(516, 522, 1, 4), (0, 0, 0, 2), (-1, 1, 1, 2), (6, 4, 1, 2), (6, 6, 1, 0)]:
        with pytest.raises(ValueError):
            checked_extent(*args)


def test_bridge_checks_generated_token_and_handles_incomplete_reply(tmp_path):
    cli = tmp_path / "fake-bridge"
    cli.write_text(
        f"#!{sys.executable}\n"
        + """import json, os, sys
print(json.dumps({"type":"loading"}), flush=True)
print(json.dumps({"type":"ready"}), flush=True)
request = json.loads(input())
if os.environ.get("CUT_OFF"):
    sys.exit(0)
print(json.dumps({"type":"complete", "request_id":request["request_id"],
    "stats":{"generated_tokens":1,"prompt_tokens":40}, "token_hash":"ad2aca7747985764"}), flush=True)
"""
    )
    cli.chmod(0o755)
    observed = bridge(cli, tmp_path, "word0", 40, 1, tmp_path / "bridge.log", os.environ, 5)
    assert observed["next_token"] == 1
    with pytest.raises(ValueError, match="differs from imposed"):
        bridge(cli, tmp_path, "word0", 40, 2, tmp_path / "wrong.log", os.environ, 5)
    with pytest.raises(RuntimeError, match="before a complete"):
        bridge(
            cli, tmp_path, "word0", 40, 1, tmp_path / "eof.log", {**os.environ, "CUT_OFF": "yes"}, 5
        )


def test_failure_report_preserves_output_and_disallows_reuse(tmp_path):
    output = tmp_path / "evidence"
    script = Path(__file__).with_name("physical_qwen_flash_conversion.py")
    argv = [
        sys.executable,
        script,
        "--decode",
        tmp_path / "missing-bundle",
        "--fixture",
        tmp_path / "missing-input",
        "--output",
        output,
    ]
    result = subprocess.run(argv, capture_output=True, timeout=15, check=False)
    assert result.returncode != 0
    path = output / "report.json"
    saved = path.read_bytes()
    report = json.loads(saved)
    assert report["status"] == "failed" and report["passed"] is False
    assert "FileNotFoundError" in report["error"]
    assert subprocess.run(argv, capture_output=True, timeout=15, check=False).returncode != 0
    assert path.read_bytes() == saved


@pytest.mark.parametrize("bits", [2, 4, 6])
def test_flash_records_require_matching_payload_and_published_plan(bits):
    fields, offsets, storage = {}, {}, {}
    cursor = 0
    stem = "model.language_model.layers.0.mlp.experts.1"
    for role in ("down_proj", "gate_proj", "up_proj"):
        name = f"{stem}.{role}"
        own = {}
        for part, shape, dtype, nbytes in (
            ("suh", [128], "float16", 256),
            ("svh", [128], "float16", 256),
            ("mul1", [], "int32", 4),
            ("trellis", [8, 8, 16 * bits], "int16", 2048 * bits),
        ):
            key = f"{name}.{part}"
            own[key] = {"dtype": dtype, "shape": shape, "n_bytes": nbytes}
            offsets[key] = ("expert.safetensors", cursor, cursor + nbytes)
            cursor += nbytes
        fields.update(own)
        storage[name] = {
            "stored_tensors": own,
            "quant_format": "exl3",
            "bits_per_weight": bits,
            "mul1_multiplier": True,
            "mcg_multiplier": False,
        }
    projections = set(storage)
    plan = {"bits": bits, "codebook": "mul1", "quant_method": "exl3", "tensor_storage": storage}
    conversion = {
        "status": "complete",
        "family": "qwen4_exp",
        "codebook": "mul1",
        "bits": bits,
        "average_bits": bits,
        "shards": 1,
        "modules": 3,
        "protected_tensors": 0,
        "tensor_bytes": cursor,
    }
    check_record(fields, stem, offsets, bits)
    check_plan(plan, conversion, fields, projections, bits, 1)
    other = 6 if bits != 6 else 2
    with pytest.raises(ValueError, match="mul1 record"):
        check_record(fields, stem, offsets, other)
    moved = dict(offsets)
    key = f"{stem}.up_proj.suh"
    file, first, last = moved[key]
    moved[key] = (file, first + 2, last + 2)
    with pytest.raises(ValueError, match="Non-contiguous"):
        check_record(fields, stem, moved, bits)
    altered = copy.deepcopy(plan)
    altered["tensor_storage"][f"{stem}.gate_proj"]["bits_per_weight"] = other
    with pytest.raises(ValueError, match="per-projection"):
        check_plan(altered, conversion, fields, projections, bits, 1)
    with pytest.raises(ValueError, match="conversion report"):
        check_plan(plan, {**conversion, "average_bits": other}, fields, projections, bits, 1)
    with pytest.raises(ValueError, match="global"):
        check_plan(plan, conversion, fields, projections, other, 1)


@pytest.mark.parametrize("value", ["1", "3", "5", "7", "4.5"])
def test_cli_rejects_unsupported_flash_width_before_work(tmp_path, value):
    output = tmp_path / "unused"
    cmd = [
        sys.executable,
        Path(__file__).with_name("physical_qwen_flash_conversion.py"),
        "--engine",
        "unused",
        "--output",
        output,
        "--bits",
        value,
    ]
    result = subprocess.run(cmd, capture_output=True, check=False, timeout=10)
    assert result.returncode == 2 and b"--bits" in result.stderr
    assert not output.exists()
