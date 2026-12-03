import importlib.util
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from safetensors.numpy import save_file

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "quantization_studio", ROOT / "scripts/quantization_studio.py"
)
studio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(studio)


@pytest.mark.parametrize("status", ["running", "complete", "failed", "interrupted"])
def test_parent_exit_preserves_terminal_job_reports(tmp_path, monkeypatch, status):
    record = tmp_path / "job.json"
    original = {"status": status, "output": "fixture", "error": "original"}
    record.write_text(json.dumps(original))
    monkeypatch.setattr(studio, "_JOB_RECORD", record)
    monkeypatch.setattr(studio.os, "getppid", lambda: 2)
    monkeypatch.setattr(studio.os, "_exit", sys.exit)
    with pytest.raises(SystemExit) as exited:
        studio.watch_parent(1)
    assert exited.value.code == 130
    expected = (
        dict(original, status="interrupted", error="Desktop process exited")
        if status == "running"
        else original
    )
    assert json.loads(record.read_text()) == expected


@pytest.fixture
def source(tmp_path):
    tmp_path = tmp_path / "source"
    tmp_path.mkdir()
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "lfm2", "tie_word_embeddings": True})
    )
    (tmp_path / "tokenizer.json").write_text("{}")
    save_file(
        {
            "model.layers.0.feed_forward.w1.weight": np.zeros((128, 128), np.float16),
            "scalar": np.array(1, np.float32),
        },
        tmp_path / "model.safetensors",
    )
    return tmp_path


@pytest.mark.parametrize(
    "value,expected",
    [
        ("LiquidAI/LFM2.5-2.6B", ("LiquidAI/LFM2.5-2.6B", "main")),
        ("https://huggingface.co/owner/model", ("owner/model", "main")),
        ("https://huggingface.co/owner/model/tree/v1", ("owner/model", "v1")),
        ("https://hf.co/owner/model/resolve/main/model.safetensors", ("owner/model", "main")),
    ],
)
def test_hub_reference(value, expected):
    assert studio.hub_reference(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "https://evil.test/owner/model",
        "http://huggingface.co/owner/model",
        "https://huggingface.co@evil.test/a/b",
        "https://huggingface.co:443/a/b",
        "../model",
        "owner/../file",
        "https://huggingface.co/a/b/tree/..",
        "https://huggingface.co/a/b?token=secret",
        "a/b/c",
        "a/b\0",
    ],
)
def test_hub_reference_rejects_non_model_inputs(value):
    with pytest.raises(ValueError):
        studio.hub_reference(value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("bits", True),
        ("bits", math.nan),
        ("bits", math.inf),
        ("bits", 1.9),
        ("bits", 8.1),
        ("rows", 0),
        ("rows", 8193),
        ("rows", 32.0),
        ("sequence", 4097),
        ("head_bits", 1),
        ("excluded", ["../secret"]),
        ("excluded", ["x;rm -rf /"]),
        ("keep_head", "yes"),
    ],
)
def test_settings_fail_closed(field, value):
    with pytest.raises(ValueError):
        studio.settings({field: value})


def test_settings_boundaries_and_holdout(tmp_path):
    for bits in (2, 3.5, 8):
        assert studio.settings({"bits": bits, "rows": 32, "sequence": 4096})["bits"] == bits
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("same corpus")
    b.write_text("same corpus")
    with pytest.raises(ValueError, match="separate"):
        studio.settings({"calibration": str(a), "validation": str(b)})
    b.write_text("held out corpus")
    assert studio.settings({"validation": str(b)})["validation"] == str(b)


def test_probe_headers_and_source_change(source):
    result = studio.inspect_local(source)
    assert (
        result["inference_supported"]
        and result["conversion_supported"]
        and result["header_checked"]
    )
    assert result["parameters"] == 128 * 128 + 1
    assert result["modules"] == ["model.layers.0.feed_forward.w1"]
    assert studio.probe(str(source / "model.safetensors"))["fingerprint"] == result["fingerprint"]
    tokenizer = source / "tokenizer.json"
    tokenizer.write_text('{"changed": true}')
    assert studio.inspect_local(source)["fingerprint"] != result["fingerprint"]
    tokenizer.write_text("{}")
    config = source / "config.json"
    config.write_text(config.read_text() + " ")
    assert studio.inspect_local(source)["fingerprint"] != result["fingerprint"]


def test_inference_and_conversion_are_separate(source):
    (source / "config.json").write_text('{"model_type":"qwen3_5"}')
    result = studio.inspect_local(source)
    assert result["inference_supported"] and not result["conversion_supported"]
    (source / "config.json").write_text('{"model_type":"unknown"}')
    result = studio.inspect_local(source)
    assert not result["inference_supported"] and not result["conversion_supported"]


@pytest.fixture
def inkling_source(source):
    config = {
        "model_type": "inkling2_loop",
        "text_config": {
            "num_hidden_layers": 1,
            "n_routed_experts": 2,
            "hidden_size": 128,
            "intermediate_size": 128,
        },
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    }
    (source / "config.json").write_text(json.dumps(config))
    prefix = "model.llm.layers.0.mlp.experts."
    weights = {
        prefix + key + suffix: np.ones((2, r, c), np.uint8)
        for key, r in [("w13_weight", 256), ("w2_weight", 128)]
        for suffix, c in [("", 64), ("_scale", 8)]
    }
    weights["model.llm.norm.weight"] = np.ones(128, np.float32)
    save_file(weights, source / "model.safetensors")
    (source / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": dict.fromkeys(weights, "model.safetensors"),
            }
        )
    )
    save_file({"draft": np.ones((1,), np.float32)}, source / "mtp.safetensors")
    return source


def test_inkling_packed_source_and_studio_commands(inkling_source, fake_converter, tmp_path, capfd):
    result = studio.inspect_local(inkling_source)
    assert result["conversion_supported"] and result["inference_supported"]
    assert result["inkling_protected_bytes"] == 512 + sum(
        (inkling_source / name).stat().st_size
        for name in ("config.json", "mtp.safetensors", "tokenizer.json")
    )
    request = convert_request(inkling_source, tmp_path / "out", tmp_path / "jobs", bits=3.33)
    assert studio.convert(request)["status"] == "complete"
    capture, convert, inspect = (call["argv"] for call in fake_converter())
    assert capture[0] == "capture-calibration"
    assert convert[convert.index("--family") + 1] == "inkling2_loop"
    assert convert[convert.index("--bits") + 1] == "3.33"
    assert inspect[-1] == "--summary"
    events = [json.loads(line) for line in capfd.readouterr().out.splitlines()]
    assert [
        (e["completed"], e["total"])
        for e in events
        if e["type"] == "progress" and e["phase"] == "calib"
    ] == [(1, 2), (2, 2)]
    (inkling_source / "quantization_config.json").write_text('{"quant_method":"exl3"}')
    assert not studio.inspect_local(inkling_source)["conversion_supported"]


def test_inkling_rejects_mismatched_bank_and_unsupported_source(inkling_source):
    config_path = inkling_source / "config.json"
    config = json.loads(config_path.read_text())
    config["text_config"]["num_hidden_layers"] = 2
    config_path.write_text(json.dumps(config))
    assert "Incomplete Inkling" in studio.inspect_local(inkling_source)["reason"]
    config["quantization_config"]["quant_algo"] = "OTHER"
    config_path.write_text(json.dumps(config))
    assert not studio.inspect_local(inkling_source)["conversion_supported"]


def test_inkling_exclusions_and_capture_space(
    inkling_source, fake_converter, tmp_path, monkeypatch
):
    request = convert_request(
        inkling_source, tmp_path / "out", tmp_path / "jobs", excluded=["model"]
    )
    with pytest.raises(ValueError, match="exclusions"):
        studio.convert(request)
    assert studio.inkling_row_bytes(2, 3, 5, 7) == 204
    with pytest.raises(ValueError):
        studio.inkling_row_bytes(1, True, 128, 128)
    original = studio.shutil.disk_usage
    monkeypatch.setattr(
        studio.shutil,
        "disk_usage",
        lambda p: original(p)._replace(free=64 * 1024**2 if p == tmp_path else 1),
    )
    request["settings"] = {}
    with pytest.raises(ValueError, match="space for Inkling"):
        studio.convert(request)
    assert fake_converter() == []
    assert (
        json.loads(next((tmp_path / "jobs").glob("*/job.json")).read_text())["status"] == "failed"
    )


INKLING_MINI_GEOMETRY = {
    "num_hidden_layers": 24,
    "n_routed_experts": 128,
    "hidden_size": 2304,
    "intermediate_size": 1152,
}


def test_inkling_peak_files_and_shared_or_separate_volumes(monkeypatch):
    gib = 1024**3
    protected = 4_490_000_000  # representative copied dense tensors and MTP
    capture, out4 = studio.inkling_disk_bytes(INKLING_MINI_GEOMETRY, 1024, 4, protected)
    _, mixed = studio.inkling_disk_bytes(INKLING_MINI_GEOMETRY, 1024, 10 / 3, protected)
    _, seven = studio.inkling_disk_bytes(INKLING_MINI_GEOMETRY, 1024, 7, protected)
    assert 33.75 * gib < capture < 33.76 * gib
    assert 27.08 * gib < out4 < 27.3 * gib  # K4 staging and K4 final coexist
    assert 33.78 * gib < mixed < 34.1 * gib  # K3 and K4 staging, final bounded by 10/3
    assert 64 * gib < seven < 65 * gib  # K6 and K8 staging, final bounded by K7

    job, out = Mock(), Mock()
    job.stat.return_value.st_dev = out.stat.return_value.st_dev = 4
    free = {job: 58 * gib, out: 58 * gib}
    monkeypatch.setattr(studio.shutil, "disk_usage", lambda path: SimpleNamespace(free=free[path]))
    with pytest.raises(ValueError, match="space for Inkling"):
        studio.require_inkling_space(job, out, capture, out4)
    free[job] = free[out] = 62 * gib
    studio.require_inkling_space(job, out, capture, out4)
    with pytest.raises(ValueError, match="space for Inkling"):
        studio.require_inkling_space(job, out, capture, mixed)
    out.stat.return_value.st_dev = 5
    free[job], free[out] = capture, out4
    studio.require_inkling_space(job, out, capture, out4)
    for path in (job, out):
        free[path] -= 1
        with pytest.raises(ValueError, match="space for Inkling"):
            studio.require_inkling_space(job, out, capture, out4)
        free[path] += 1


def test_studio_rejects_58_gib_before_capture(
    inkling_source, fake_converter, tmp_path, monkeypatch
):
    # Header-only stand-ins exercise the production Studio preflight without large weights.
    config_path = inkling_source / "config.json"
    config = json.loads(config_path.read_text())
    config["text_config"] = INKLING_MINI_GEOMETRY
    config_path.write_text(json.dumps(config))
    packed = {
        f"model.llm.layers.{layer}.mlp.experts.{projection}{suffix}": np.zeros(1, np.uint8)
        for layer in range(24)
        for projection in ("w13_weight", "w2_weight")
        for suffix in ("", "_scale")
    }
    save_file(packed, inkling_source / "model.safetensors")
    (inkling_source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(packed, "model.safetensors")})
    )
    sidecar = inkling_source / "mtp.safetensors"
    original_stat = Path.stat

    def source_stat(path, *args, **kwargs):
        stat = original_stat(path, *args, **kwargs)
        if path == sidecar:
            return SimpleNamespace(
                st_mode=stat.st_mode, st_mtime_ns=stat.st_mtime_ns, st_size=4_490_000_000
            )
        return stat

    monkeypatch.setattr(Path, "stat", source_stat)
    monkeypatch.setattr(studio.shutil, "disk_usage", lambda _: SimpleNamespace(free=58 * 1024**3))
    with pytest.raises(ValueError, match="space for Inkling"):
        studio.convert(convert_request(inkling_source, tmp_path / "out", tmp_path / "jobs"))
    assert fake_converter() == []


def test_remote_inkling_peak_checked_before_downloading_weights(
    inkling_source, tmp_path, monkeypatch
):
    import huggingface_hub

    revision = "a" * 40
    model = {"model_type": "inkling2_loop", "revision": revision, "source": "fixture/Inkling"}
    (inkling_source / "config.json").write_text(json.dumps({"text_config": INKLING_MINI_GEOMETRY}))
    api = Mock()
    api.model_info.return_value.siblings = [
        SimpleNamespace(rfilename=name, size=size)
        for name, size in [
            ("model-00001-of-00001.safetensors", 19_500_000_000),
            ("mtp.safetensors", 635_000_000),
            ("config.json", 1000),
        ]
    ]
    api.parse_safetensors_file_metadata.return_value.tensors = {
        "model.llm.norm.weight": SimpleNamespace(data_offsets=(0, 3_855_000_000)),
        "model.llm.layers.0.mlp.experts.w13_weight": SimpleNamespace(
            data_offsets=(3_855_000_000, 10_000_000_000)
        ),
    }
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    fetch = Mock(return_value=str(inkling_source / "config.json"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    free = 18 * 1024**3
    monkeypatch.setattr(studio.shutil, "disk_usage", lambda _: SimpleNamespace(free=free))
    args = (model, tmp_path / "cache", tmp_path, {"rows": 1024, "bits": 4})
    with pytest.raises(ValueError, match="space for source download"):
        studio.download(*args)
    fetch.assert_not_called()
    free = 77 * 1024**3
    with pytest.raises(ValueError, match="space for Inkling"):
        studio.download(*args)
    fetch.assert_called_once_with(model["source"], "config.json", revision=revision)
    api.parse_safetensors_file_metadata.assert_called_once_with(
        model["source"], "model-00001-of-00001.safetensors", revision=revision
    )
    free = 81 * 1024**3
    assert studio.download(*args) == tmp_path / "cache"
    assert sum("local_dir" in call.kwargs for call in fetch.call_args_list) == 3


def test_rejects_partial_mixed_linked_and_quantized_weights(source):
    index = source / "model.safetensors.index.json"
    index.write_text('{"weight_map":{"x":"../secret.safetensors"}}')
    with pytest.raises(ValueError, match="index"):
        studio.inspect_local(source)
    index.unlink()
    other = source / "other.safetensors"
    other.write_bytes((source / "model.safetensors").read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        studio.inspect_local(source)
    other.unlink()
    other.symlink_to(source / "model.safetensors")
    with pytest.raises(ValueError, match="Linked"):
        studio.inspect_local(source)
    other.unlink()
    (source / "quantization_config.json").write_text('{"quant_method":"exl3"}')
    assert not studio.inspect_local(source)["conversion_supported"]


def test_missing_tokenizer_is_visible(source):
    (source / "tokenizer.json").unlink()
    result = studio.inspect_local(source)
    assert not result["conversion_supported"] and "tokenizer" in result["reason"]


def test_worker_protocol_real_probe_and_invalid_input(source):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/quantization_studio.py")],
        input=json.dumps({"operation": "probe", "source": str(source)}),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0
    event = json.loads(result.stdout)
    assert event["type"] == "result" and event["result"]["header_checked"]
    for payload in ("{}", "{broken", "x" * 1_000_001):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/quantization_studio.py")],
            input=payload,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode != 0 and json.loads(result.stdout)["type"] == "error"


FAKE_CONVERTER = """
import json, os, sys, time
from pathlib import Path
command = sys.argv[1]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "offline": os.environ.get("HF_HUB_OFFLINE")}) + "\\n")
mode = os.environ.get("FAKE_MODE", "")
if command == "capture-calibration" and mode in ("fail-capture-calibration", "hang-capture-calibration"):
    (Path(sys.argv[3]).parent / ".fake-native-tmp").write_text("partial")
if mode == "hang-" + command:
    if command == "capture-calibration":
        Path(sys.argv[3]).with_name(".tmp-native-capture").write_bytes(b"partial")
    if command == "convert-model" and json.loads((Path(sys.argv[2]) / "config.json").read_text())["model_type"] == "qwen4_exp":
        import signal
        stage = Path(sys.argv[3]).parent / ".fake-native-stage"
        stage.mkdir()
        def cleanup(_signum, _frame):
            stage.rmdir()
            sys.exit(1)
        signal.signal(signal.SIGTERM, cleanup)
    Path(os.environ["FAKE_PID"]).write_text(str(os.getpid()))
    print("silent start", file=sys.stderr, flush=True)
    time.sleep(60)
    sys.exit(0)
if mode == "fail-" + command:
    print("boom: converter refused", file=sys.stderr)
    sys.exit(3)
if command == "capture-calibration":
    inkling = json.loads((Path(sys.argv[2]) / "config.json").read_text())["model_type"] == "inkling2_loop"
    label = "Inkling sequence" if inkling else "sequence"
    for index in (1, 2):
        print(f"capture: {label} {index}/2, 1 modules", file=sys.stderr, flush=True)
    Path(sys.argv[3]).write_bytes(b"calibration")
    print(json.dumps({"modules": ["m"], "tokens": 2048, "seqs_run": 2}))
elif command == "convert-model":
    source, output = Path(sys.argv[2]), Path(sys.argv[3])
    if output.exists() or not Path(sys.argv[sys.argv.index("--calibration") + 1]).is_file():
        sys.exit(4)
    for index in (1, 2):
        print(f"[convert] {index}/2 m K=4 output_rel_rms=0.01", file=sys.stderr, flush=True)
    output.mkdir()
    model_type = json.loads((source / "config.json").read_text())["model_type"]
    if mode == "wrong-type":
        model_type = "gemma4"
    (output / "config.json").write_text(json.dumps({"model_type": model_type}))
    print(json.dumps({"status": "complete", "modules": 1, "average_bits": 4.0}))
elif command == "inspect":
    config = json.loads((Path(sys.argv[2]) / "config.json").read_text())
    if "--summary" in sys.argv:
        count = 12 if config["model_type"] == "qwen4_exp" and mode != "incomplete" else 1
        print(json.dumps({"model_type": config["model_type"], "module_count": count}, indent=2))
    else:
        print(json.dumps({"model_type": config["model_type"], "modules": ["m"]}, indent=2))
else:
    sys.exit(5)
"""


@pytest.fixture
def fake_converter(tmp_path, monkeypatch):
    tool = tmp_path / "mlxl3-convert"
    tool.write_text(f"#!{sys.executable}\n" + FAKE_CONVERTER)
    tool.chmod(0o755)
    log = tmp_path / "converter-calls.jsonl"
    monkeypatch.setenv("MLXL3_CONVERTER", str(tool))
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setenv("FAKE_PID", str(tmp_path / "child.pid"))
    monkeypatch.setenv("FAKE_MODE", "")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def calls():
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]

    return calls


def convert_request(source, output, jobs, **settings):
    return {
        "source": studio.inspect_local(source),
        "output": str(output),
        "settings": settings,
        "jobs": str(jobs),
    }


def test_existing_output_never_modified(source, fake_converter):
    before = (source / "model.safetensors").read_bytes()
    with pytest.raises(ValueError, match="new output"):
        studio.convert(convert_request(source, source, source / "jobs"))
    assert (source / "model.safetensors").read_bytes() == before
    assert not (source / "jobs").exists()
    assert fake_converter() == []


def test_missing_converter_fails_before_any_job(source, tmp_path, monkeypatch):
    monkeypatch.setenv("MLXL3_CONVERTER", str(tmp_path / "absent"))
    with pytest.raises(ValueError, match="converter is missing"):
        studio.convert(convert_request(source, tmp_path / "out", tmp_path / "jobs"))
    assert not (tmp_path / "jobs").exists()


def test_convert_runs_the_native_converter_in_order(source, tmp_path, fake_converter, capfd):
    output = tmp_path / "out"
    report = studio.convert(
        convert_request(
            source,
            output,
            tmp_path / "jobs",
            bits=4.5,
            head_bits=8,
            rows=64,
            sequence=128,
            excluded=["model.layers.0"],
            keep_head=True,
        )
    )
    assert report["status"] == "complete" and report["output"] == str(output)
    assert report["conversion"]["average_bits"] == 4.0 and "modules" not in report["calibration"]
    calls = fake_converter()
    assert [c["argv"][0] for c in calls] == ["capture-calibration", "convert-model", "inspect"]
    assert all(c["offline"] == "1" for c in calls)
    capture, convert, inspect = (c["argv"] for c in calls)
    assert capture[1] == str(source) and capture[capture.index("--text") + 1] == str(
        studio.default_calibration()
    )
    assert capture[capture.index("--rows") + 1] == "64"
    assert capture[capture.index("--seq-len") + 1] == "128"
    assert convert[1:3] == [str(source), str(output)]
    assert convert[convert.index("--calibration") + 1] == capture[2]
    assert convert[convert.index("--bits") + 1] == "4.5"
    assert convert[convert.index("--head-bits") + 1] == "8"
    assert convert[convert.index("--family") + 1] == "lfm2"
    # Tied LFM checkpoints have no lm_head module, so keep_head adds no exclusion.
    assert [convert[i + 1] for i, a in enumerate(convert) if a == "--exclude"] == ["model.layers.0"]
    assert inspect == ["inspect", str(output), "--summary"]
    assert not Path(capture[2]).exists(), "calibration rows are deleted after conversion"
    events = [json.loads(line) for line in capfd.readouterr().out.splitlines()]
    progress = [(e["phase"], e["completed"], e["total"]) for e in events if e["type"] == "progress"]
    assert ("calib", 2, 2) in progress and ("convert", 1, 2) in progress
    assert progress.index(("calib", 2, 2)) < progress.index(("convert", 1, 2))
    job = json.loads(next((tmp_path / "jobs").glob("*/job.json")).read_text())
    assert job["status"] == "complete" and len(job["converter_sha256"]) == 64


def test_convert_passes_lm_head_exclusion_only_when_untied_head_exists(
    source, tmp_path, fake_converter
):
    save_file(
        {
            "model.layers.0.feed_forward.w1.weight": np.zeros((128, 128), np.float16),
            "lm_head.weight": np.zeros((128, 128), np.float16),
        },
        source / "model.safetensors",
    )
    studio.convert(convert_request(source, tmp_path / "out", tmp_path / "jobs", keep_head=True))
    convert = fake_converter()[1]["argv"]
    assert [convert[i + 1] for i, a in enumerate(convert) if a == "--exclude"] == ["lm_head"]


@pytest.mark.parametrize(
    "mode,message",
    [
        ("fail-capture-calibration", "capture failed with status 3: boom"),
        ("fail-convert-model", "convert failed with status 3: boom"),
        ("wrong-type", "does not match the source architecture"),
    ],
)
def test_converter_failures_are_reported_and_never_complete(
    source, tmp_path, fake_converter, monkeypatch, mode, message
):
    monkeypatch.setenv("FAKE_MODE", mode)
    with pytest.raises(ValueError, match=message):
        studio.convert(convert_request(source, tmp_path / "out", tmp_path / "jobs"))
    job = json.loads(next((tmp_path / "jobs").glob("*/job.json")).read_text())
    assert job["status"] == "failed" and message.split(":")[0] in job["error"]


def test_inkling_failed_conversion_removes_only_capture(
    inkling_source, tmp_path, fake_converter, monkeypatch
):
    monkeypatch.setenv("FAKE_MODE", "fail-convert-model")
    with pytest.raises(ValueError, match="convert failed"):
        studio.convert(convert_request(inkling_source, tmp_path / "out", tmp_path / "jobs"))
    capture = Path(fake_converter()[0]["argv"][2])
    assert not capture.exists()
    job_record = next((tmp_path / "jobs").glob("*/job.json"))
    assert json.loads(job_record.read_text())["status"] == "failed"
    assert "boom: converter refused" in (job_record.parent / "work" / "convert.log").read_text()
    assert (inkling_source / "model.safetensors").exists()


def test_exclusion_must_match_a_source_module(source, tmp_path, fake_converter):
    with pytest.raises(ValueError, match="matches no source module"):
        studio.convert(
            convert_request(
                source, tmp_path / "out", tmp_path / "jobs", excluded=["model.layers.1"]
            )
        )
    assert fake_converter() == []


def test_silent_child_times_out_and_is_killed(tmp_path, fake_converter, monkeypatch):
    import os

    monkeypatch.setenv("FAKE_MODE", "hang-inspect")
    with pytest.raises(TimeoutError, match="exceeded"):
        studio.run_child(
            [os.environ["MLXL3_CONVERTER"], "inspect", str(tmp_path)], tmp_path, "inspect", 1.0
        )
    pid = int((tmp_path / "child.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert studio._CHILD is None


@pytest.mark.parametrize(
    "model,stage",
    [
        ("source", "convert-model"),
        ("inkling_source", "capture-calibration"),
        ("inkling_source", "convert-model"),
        ("flash_source", "capture-calibration"),
        ("flash_source", "convert-model"),
    ],
)
def test_sigterm_interrupts_the_worker_and_kills_the_converter(
    model, stage, tmp_path, fake_converter, monkeypatch, request
):
    import os
    import signal
    import time

    monkeypatch.setenv("FAKE_MODE", "hang-" + stage)
    source = request.getfixturevalue(model)
    options = convert_request(source, tmp_path / "out", tmp_path / "jobs")
    worker = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts/quantization_studio.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    try:
        worker.stdin.write(json.dumps({"operation": "convert", **options}))
        worker.stdin.close()
        deadline = time.monotonic() + 20
        while not (tmp_path / "child.pid").exists():
            assert time.monotonic() < deadline and worker.poll() is None
            time.sleep(0.05)
        child = int((tmp_path / "child.pid").read_text())
        worker.send_signal(signal.SIGTERM)
        assert worker.wait(timeout=20) == 1
        events = [json.loads(line) for line in worker.stdout.read().splitlines()]
        assert events[-1] == {"type": "error", "text": "Conversion stopped"}
        with pytest.raises(ProcessLookupError):
            os.kill(child, 0)
    finally:
        # The worker and fake native command share a private process group.
        try:
            os.killpg(worker.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        worker.wait(timeout=5)
        worker.stdin.close()
        worker.stdout.close()
    job = json.loads(next((tmp_path / "jobs").glob("*/job.json")).read_text())
    assert job["status"] == "interrupted" and not (tmp_path / "out").exists()
    capture = Path(fake_converter()[0]["argv"][2])
    assert capture.exists() == (model == "source")
    assert not capture.with_name(".tmp-native-capture").exists()
    assert next((tmp_path / "jobs").glob("*/work/capture.log")).is_file()
    if model == "flash_source":
        assert not list((tmp_path / "jobs").rglob("flash-calibration-*"))
        assert not (tmp_path / ".fake-native-stage").exists()
        assert (source / "base.safetensors").exists()


@pytest.mark.parametrize(
    "config,convertible",
    [
        (
            {"model_type": "lfm3", "layer_types": ["conv", "sliding_attention", "full_attention"]},
            True,
        ),
        ({"model_type": "lfm3", "layer_types": ["conv", "mamba"]}, False),
        ({"model_type": "lfm2", "layer_types": ["conv", "full_attention"]}, True),
        ({"model_type": "lfm2", "layer_types": ["conv", "sliding_attention"]}, False),
        ({"model_type": "lfm2", "num_experts": 32}, False),
        ({"model_type": "lfm3", "tie_word_embeddings": False}, False),
        ({"model_type": "lfm2_moe"}, False),
        ({"model_type": "bailing_hybrid"}, False),
    ],
)
def test_desktop_lfm_and_ling_compatibility(config, convertible):
    result = studio.compatibility({"tie_word_embeddings": True, **config}, 1)
    assert result["conversion_supported"] is convertible
    assert result["inference_supported"]


QWEN_TEXT = {
    "tie_word_embeddings": True,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "vocab_size": 248320,
}


@pytest.mark.parametrize(
    "config,convertible",
    [
        ({"model_type": "qwen3_5", "text_config": QWEN_TEXT}, True),
        # Untied Qwen3.5 (9B, 27B) keeps its stored head; no tie requirement.
        (
            {"model_type": "qwen3_5", "text_config": {**QWEN_TEXT, "tie_word_embeddings": False}},
            True,
        ),
        (
            {"model_type": "qwen3_5", "text_config": {**QWEN_TEXT, "layer_types": ["conv"]}},
            False,
        ),
        ({"model_type": "qwen3_5", "text_config": {**QWEN_TEXT, "num_experts": 256}}, False),
        ({"model_type": "qwen3_5_moe", "text_config": QWEN_TEXT}, False),
        ({"model_type": "gemma4"}, False),
        ({"model_type": "qwen3"}, False),
    ],
)
def test_desktop_converts_dense_qwen35(config, convertible):
    result = studio.compatibility(config, 1)
    assert result["conversion_supported"] is convertible
    if config["model_type"] == "qwen3_5":
        assert result["tied_head"] is config["text_config"]["tie_word_embeddings"]


def test_text_config_reads_multimodal_and_flat_configs():
    assert studio.text_config({"text_config": {"vocab_size": 7}, "vocab_size": 9}) == {
        "vocab_size": 7
    }
    flat = {"vocab_size": 9}
    assert studio.text_config(flat) is flat
    assert studio.text_config({"text_config": None, "vocab_size": 9})["vocab_size"] == 9


def test_qwen_conversion_passes_the_qwen_family(tmp_path, fake_converter):
    source = tmp_path / "qwen"
    source.mkdir()
    (source / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": QWEN_TEXT})
    )
    (source / "tokenizer.json").write_text("{}")
    save_file(
        {"model.language_model.layers.0.mlp.up_proj.weight": np.zeros((128, 128), np.float16)},
        source / "model.safetensors",
    )
    report = studio.convert(convert_request(source, tmp_path / "out", tmp_path / "jobs"))
    assert report["status"] == "complete"
    convert = next(call for call in fake_converter() if call["argv"][0] == "convert-model")
    family = convert["argv"][convert["argv"].index("--family") + 1]
    assert family == "qwen3_5"


@pytest.fixture
def flash_source(tmp_path):
    root = tmp_path / "flash"
    root.mkdir()
    text = {
        "model_type": "qwen4_exp_text",
        "hidden_size": 128,
        "moe_intermediate_size": 128,
        "vocab_size": 96,
        "num_hidden_layers": 1,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "layer_types": ["full_attention"],
        "mtp": {"num_hidden_layers": 1},
    }
    (root / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "text_config": text}))
    (root / "tokenizer.json").write_text("{}")
    shapes = {"lm_head.weight": [96, 128], "model.language_model.embed_tokens.weight": [96, 128]}
    for prefix in ("model.language_model.layers.0", "mtp.layers.0"):
        shapes.update(
            {
                prefix + ".mlp.experts.gate_up_proj": [2, 256, 128],
                prefix + ".mlp.experts.down_proj": [2, 128, 128],
                prefix + ".mlp.gate.weight": [2, 128],
            }
        )
    for shard, condition in (("base.safetensors", False), ("mtp.safetensors", True)):
        offset, header = 0, {}
        for key, shape in shapes.items():
            if key.startswith("mtp.") == condition:
                end = offset + 2 * math.prod(shape)
                header[key] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}
                offset = end
        data = json.dumps(header).encode()
        data += b" " * (-len(data) % 8)
        (root / shard).write_bytes(struct.pack("<Q", len(data)) + data + bytes(offset))
    index = {k: ("mtp.safetensors" if k.startswith("mtp.") else "base.safetensors") for k in shapes}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return root


@pytest.mark.parametrize("mutate", ["nested-quant", "marker", "index", "mtp-type", "router"])
def test_flash_probe_rejects_incompatible_sources(flash_source, mutate):
    config = json.loads((flash_source / "config.json").read_text())
    if mutate == "nested-quant":
        config["text_config"]["quantization"] = {"bits": 4}
    elif mutate == "marker":
        config["mlxl3_text_runtime"] = "qwen4_exp_exl3_v1"
    elif mutate == "mtp-type":
        config["text_config"].update(mtp_num_hidden_layers=1, mtp={"num_hidden_layers": True})
    elif mutate == "index":
        (flash_source / "model.safetensors.index.json").unlink()
    else:
        path = flash_source / "mtp.safetensors"
        data = path.read_bytes()
        start = data.index(b"mtp.layers.0.mlp.gate.weight")
        path.write_bytes(data[:start] + data[start:].replace(b'"BF16"', b'"F16" ', 1))
    (flash_source / "config.json").write_text(json.dumps(config))
    assert not studio.probe(str(flash_source))["conversion_supported"]


def test_marked_flash_export_is_metadata_only(flash_source, tmp_path, monkeypatch, fake_converter):
    import safetensors

    config = flash_source / "config.json"
    data = json.loads(config.read_text())
    data["mlxl3_text_runtime"] = "qwen4_exp_exl3_v1"
    config.write_text(json.dumps(data))
    # The published-size index would exceed 8 MiB. Keep a tiny sentinel and fail on any read.
    index = flash_source / "model.safetensors.index.json"
    index.write_text("index must not be opened")
    open_file = Path.open

    def metadata_only(path, *args, **kwargs):
        assert path != index
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", metadata_only)
    monkeypatch.setattr(safetensors, "safe_open", lambda *_a, **_kw: pytest.fail("opened shard"))
    result = studio.probe(str(flash_source))
    assert not result["conversion_supported"] and not result["header_checked"]
    assert "already quantized" in result["reason"]
    assert result["parameters"] == 0 and result["modules"] == []
    assert result["source_bytes"] == sum(
        f.stat().st_size for f in flash_source.glob("*.safetensors")
    )
    assert (
        studio.probe(str(flash_source / "base.safetensors"))["fingerprint"] == result["fingerprint"]
    )
    with pytest.raises(ValueError, match="already quantized"):
        studio.convert(
            {"source": result, "output": str(tmp_path / "out"), "jobs": str(tmp_path / "jobs")}
        )
    assert not fake_converter()
    (flash_source / "alias.safetensors").symlink_to(flash_source / "base.safetensors")
    with pytest.raises(ValueError, match="Linked"):
        studio.probe(str(flash_source))


@pytest.mark.parametrize(
    "options", [{"bits": 2.5}, {"excluded": ["lm_head"]}, {"keep_head": False}]
)
def test_flash_refuses_incompatible_settings_before_job(
    flash_source, fake_converter, tmp_path, options
):
    request = convert_request(flash_source, tmp_path / "out", tmp_path / "jobs", **options)
    assert request["source"]["conversion_supported"]
    with pytest.raises(ValueError, match="Flash Next"):
        studio.convert(request)
    assert not (tmp_path / "jobs").exists() and not fake_converter()


@pytest.mark.parametrize(
    "mode,success", [("", True), ("incomplete", False), ("fail-capture-calibration", False)]
)
def test_flash_commands_and_cleanup(
    flash_source, tmp_path, fake_converter, monkeypatch, mode, success
):
    monkeypatch.setenv("FAKE_MODE", mode)
    request = convert_request(
        flash_source, tmp_path / "out", tmp_path / "jobs", bits=2, head_bits=6
    )
    if success:
        report = studio.convert(request)
        assert report["settings"]["keep_head"]
        capture, convert, inspect = (c["argv"] for c in fake_converter())
        assert capture[0] == "capture-calibration" and capture[1] == str(flash_source)
        assert capture[2] == convert[convert.index("--calibration") + 1]
        assert convert[convert.index("--family") + 1] == "qwen4_exp"
        assert convert[convert.index("--codebook") + 1] == "mul1"
        assert "--exclude" not in convert
        assert inspect == ["inspect", request["output"], "--summary"]
    else:
        with pytest.raises(ValueError):
            studio.convert(request)
    job = next((tmp_path / "jobs").iterdir())
    assert json.loads((job / "job.json").read_text())["status"] == (
        "complete" if success else "failed"
    )
    assert (job / "work" / "capture.log").exists()
    assert not list((job / "work").rglob(".fake-native-tmp"))
    assert not list((job / "work").rglob("calibration.safetensors"))
    assert (flash_source / "base.safetensors").exists()


def test_flash_remote_budget_uses_pinned_files_before_weights(
    flash_source, tmp_path, monkeypatch, fake_converter
):
    import huggingface_hub as hub

    revision = "a" * 40
    files = {f.name: f.stat().st_size for f in flash_source.iterdir()}
    files.update({"corpus.txt": 1 << 30, "nested/extra.safetensors": 2 << 30})
    downloads = []

    def metadata(repo, name, revision):
        downloads.append(name)
        assert revision == "a" * 40
        assert name in {"config.json", "model.safetensors.index.json"}
        return str(flash_source / name)

    def info(repo, revision, files_metadata):
        assert files_metadata and revision in {"main", "a" * 40}
        return SimpleNamespace(
            sha="a" * 40,
            safetensors=None,
            siblings=[SimpleNamespace(rfilename=k, size=v) for k, v in files.items()],
        )

    monkeypatch.setattr(hub, "hf_hub_download", metadata)
    monkeypatch.setattr(hub, "HfApi", lambda: SimpleNamespace(model_info=info))
    p = studio.probe("owner/flash")
    assert p["conversion_supported"] and p["revision"] == revision and not p["header_checked"]
    assert set(downloads) == {"config.json", "model.safetensors.index.json"}
    # Mimic the Desktop encoder, which transmits only public fields.
    public = {k: p[k] for k in ("source", "revision", "fingerprint", "model_type", "source_bytes")}
    monkeypatch.setattr(studio.shutil, "disk_usage", lambda _: SimpleNamespace(free=512 << 20))
    with pytest.raises(ValueError, match="disk space"):
        studio.convert(
            {"source": public, "jobs": str(tmp_path / "jobs"), "output": str(tmp_path / "out")}
        )
    assert not list((tmp_path / "jobs").glob("conversion-*")) and not fake_converter()
    assert set(downloads) == {"config.json", "model.safetensors.index.json"}
    del files["mtp.safetensors"]
    assert not studio.probe("owner/flash")["conversion_supported"]


def test_flash_disk_budget_at_official_geometry(monkeypatch):
    from unittest.mock import Mock

    text = {
        "model_type": "qwen4_exp_text",
        "hidden_size": 2560,
        "moe_intermediate_size": 640,
        "vocab_size": 248320,
        "num_experts": 512,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 48,
        "mtp_num_hidden_layers": 1,
        "layer_types": ["linear_attention"] * 48,
    }
    config = {"text_config": text}
    sizes = {
        "source_bytes": 359_999_963_128,
        "download_bytes": 360_015_000_000,
        "asset_bytes": 10_000_000,
    }
    # 49 banks × 512 experts, two H×I input matrices plus one I×H output.
    assert studio.flash_storage(25_088, 2560, 640, 1024, 2) == (
        246_625_075_200,
        31_310_125_056,
        295_950_090_240,
    )
    jobs, out = Mock(), Mock()
    job_space, output_space = 296_042_889_216, 144_957_642_744 + 10_000_000
    available = {}
    monkeypatch.setattr(studio.shutil, "disk_usage", lambda p: SimpleNamespace(free=available[p]))
    jobs.stat.return_value.st_dev = 4
    for downloading in (False, True):
        on_jobs = job_space + (sizes["download_bytes"] if downloading else 0)
        out.stat.return_value.st_dev = 4
        available[jobs] = on_jobs + output_space
        studio.require_flash_space(sizes, config, 1024, jobs, out, downloading=downloading, bits=2)
        available[jobs] -= 1
        with pytest.raises(ValueError, match="disk space"):
            studio.require_flash_space(
                sizes, config, 1024, jobs, out, downloading=downloading, bits=2
            )
        out.stat.return_value.st_dev = 5
        available.update({jobs: on_jobs, out: output_space})
        studio.require_flash_space(sizes, config, 1024, jobs, out, downloading=downloading, bits=2)
        for path in (jobs, out):
            available[path] -= 1
            with pytest.raises(ValueError, match="disk space"):
                studio.require_flash_space(
                    sizes, config, 1024, jobs, out, downloading=downloading, bits=2
                )
            available[path] += 1


@pytest.mark.parametrize("kind", ["qwen4_exp", "lfm3"])
def test_studio_validation_selects_family_timeout(tmp_path, monkeypatch, kind):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import eval_lfm25_quality as quality

    source = tmp_path / "source"
    source.mkdir()
    vocab = {"vocab_size": 2}
    config = {"model_type": kind, **({"text_config": vocab} if kind == "qwen4_exp" else vocab)}
    (source / "config.json").write_text(json.dumps(config))
    data = tmp_path / "heldout"
    data.write_text("test data")

    def teacher(command, _work, _name, timeout):
        assert timeout == 1800
        np.save(command[3], np.zeros((32, 2), dtype=np.float32))
        return {"tokens": [1] * 33}

    def check_engine(
        _native, _output, tokens, _labels, _teacher, _log, timeout, *, response_timeout, env=None
    ):
        assert (timeout, response_timeout) == (
            (14_400, 900) if kind == "qwen4_exp" else (120, None)
        )
        return {"tokens": len(tokens), "nll": 0.0, "bf16_nll": 0.0, "kl": 0.0}

    monkeypatch.setattr(studio, "run_child", teacher)
    monkeypatch.setattr(quality, "native_window", check_engine)
    report = studio.validate_quality(source, tmp_path, data, tmp_path, data, data)
    assert report["tokens"] == 32 and report["kl"] == 0.0 and report["ppl"] == 1.0


@pytest.mark.parametrize("bits", [2, 4, 6])
def test_flash_output_size_matches_exl3_tiles(bits):
    n, hidden, inner, rows = 6, 256, 128, 48
    raw, packed, capture = studio.flash_storage(n, hidden, inner, rows, bits)
    # Each 16×16 tile stores 16 K words of I16. Each matrix also stores two F16 scales arrays and the MUL1 marker.
    words = (hidden // 16) * (inner // 16) * (16 * bits)
    matrix = 2 * words + 2 * (hidden + inner) + 4
    assert packed == n * 3 * matrix
    assert raw == n * 3 * hidden * inner * 2
    assert capture == n * rows * 2 * (hidden + hidden + inner)


def test_flash_defaults_use_the_qualified_profile(flash_source, fake_converter, tmp_path):
    request = convert_request(flash_source, tmp_path / "out", tmp_path / "jobs")
    request["settings"] = {}
    result = studio.convert(request)
    assert (result["settings"]["bits"], result["settings"]["rows"]) == (4, 128)
    capture, convert, _ = (c["argv"] for c in fake_converter())
    assert capture[capture.index("--rows") + 1] == "128"
    assert float(convert[convert.index("--bits") + 1]) == 4
