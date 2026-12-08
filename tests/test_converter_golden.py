"""The frozen converter expectations stay consistent with the harnesses that read them."""

import json

import converter_golden
import numpy as np
import physical_convert_model as model
import physical_convert_module as module
import physical_convert_prepare as prepare
import pytest


def test_every_harness_case_has_exactly_one_frozen_expectation():
    assert sorted(converter_golden.load("prepare"), key=int) == [
        str(n) for n in range(len(prepare.CASES))
    ]
    assert sorted(converter_golden.load("module"), key=int) == [
        str(n) for n in range(len(module.CASES))
    ]
    assert sorted(converter_golden.load("model")) == sorted(model.CASES)
    for sets, cases in ((prepare.SETS, prepare.CASES), (module.SETS, module.CASES)):
        assert set(sets["full"]) == set(range(len(cases)))
        assert set(sets["smoke"]) <= set(sets["full"])
    assert {name for names in model.SETS.values() for name in names} == set(model.CASES)


def test_prepare_expectations_match_their_cases():
    golden = converter_golden.load("prepare")
    for number, case in enumerate(prepare.CASES):
        frozen = golden[str(number)]
        rows, features, *_ = case
        assert frozen["case"] == list(case) and frozen["seed"] == 20261202 + number
        assert frozen["input"] == {
            "dtype": "<f4",
            "shape": [rows, features],
            "sha256": frozen["input"]["sha256"],
        }
        expected = frozen["expected"]
        assert expected is not None, "the frozen full set has no rejected Hessian"
        for name in ("hessian", "factor"):
            assert expected[name]["dtype"] == "<f4"
            assert expected[name]["shape"] == [features, features]
            assert len(expected[name]["sha256"]) == 64
        assert expected["diag_mean"] > 0 and expected["dead"] >= 0 and expected["retries"] >= 0
    assert any(golden[n]["expected"]["retries"] > 0 for n in golden)


def test_module_expectations_match_their_cases():
    golden = converter_golden.load("module")
    for number, case in enumerate(module.CASES):
        rows, cols, act_rows, k, _cb = case
        frozen = golden[str(number)]
        assert frozen["case"] == list(case) and frozen["seed"] == 20261202 + number
        assert frozen["suh"]["shape"] == [rows] and frozen["svh"]["shape"] == [cols]
        assert frozen["packed"] == {
            "dtype": "<u2",
            "shape": [rows // 16, cols // 16, 16 * k],
            "sha256": frozen["packed"]["sha256"],
        }
        assert [d["shape"] for d in frozen["inputs"]] == [[rows, cols], [act_rows, rows]]
        assert [d["dtype"] for d in frozen["inputs"]] == ["<f4", "<f2"]
        assert sorted(frozen["scalars"]) == sorted(module.STATS)


def test_model_expectations_match_their_cases():
    golden = converter_golden.load("model")
    for name, (family, _builder, bits, head_bits, codebook, shard_gb) in model.CASES.items():
        frozen = golden[name]
        assert [frozen[k] for k in ("family", "bits", "head_bits", "codebook")] == [
            family,
            bits,
            head_bits,
            codebook,
        ]
        assert frozen["shard_size_gb"] == shard_gb
        assert model.MANIFEST not in frozen["files"]
        assert "quantization_config.json" in frozen["files"]
        assert any(n.endswith(".safetensors") for n in frozen["files"])
        assert all(d["bytes"] > 0 and len(d["sha256"]) == 64 for d in frozen["files"].values())
        uniform = frozen["plan_mode"] == "fixed_uniform"
        assert sorted(frozen["plan"]) == sorted(
            ["bit_plan", *([] if uniform else model.PLAN_FIELDS)]
        )
        assert bool(frozen["scores"]) != uniform
        assert frozen["scores"] == sorted(frozen["scores"])


def test_array_digest_is_byte_order_independent_and_rejects_unusable_arrays():
    values = np.arange(12, dtype="<f4").reshape(3, 4)
    digest = converter_golden.array_digest(values)
    assert converter_golden.array_digest(values.astype(">f4")) == digest
    assert converter_golden.array_digest(np.asfortranarray(values)) == digest
    assert digest["shape"] == [3, 4] and digest["dtype"] == "<f4"
    assert converter_golden.array_digest(values.T) != digest
    with pytest.raises(ValueError, match="empty"):
        converter_golden.array_digest(np.zeros((0, 4), np.float32))
    with pytest.raises(ValueError, match="nonfinite"):
        converter_golden.array_digest(np.array([1.0, np.nan], np.float32))
    with pytest.raises(ValueError, match="empty"):
        converter_golden.bytes_digest(b"")


def test_load_refuses_an_unknown_schema_or_an_empty_harness(tmp_path, monkeypatch):
    path = tmp_path / "golden.json"
    monkeypatch.setattr(converter_golden, "GOLDEN", path)
    path.write_text(json.dumps({"schema": 2, "harnesses": {"prepare": {"0": {}}}}))
    with pytest.raises(ValueError, match="schema"):
        converter_golden.load("prepare")
    path.write_text(json.dumps({"schema": 1, "harnesses": {"prepare": {}}}))
    with pytest.raises(ValueError, match="no frozen cases"):
        converter_golden.load("prepare")
