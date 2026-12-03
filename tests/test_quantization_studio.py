import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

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
if mode == "hang-" + command:
    Path(os.environ["FAKE_PID"]).write_text(str(os.getpid()))
    print("silent start", file=sys.stderr, flush=True)
    time.sleep(60)
    sys.exit(0)
if mode == "fail-" + command:
    print("boom: converter refused", file=sys.stderr)
    sys.exit(3)
if command == "capture-calibration":
    for index in (1, 2):
        print(f"capture: sequence {index}/2, 1 modules", file=sys.stderr, flush=True)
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
    assert inspect == ["inspect", str(output)]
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


def test_sigterm_interrupts_the_worker_and_kills_the_converter(
    source, tmp_path, fake_converter, monkeypatch
):
    import os
    import signal
    import time

    monkeypatch.setenv("FAKE_MODE", "hang-convert-model")
    request = convert_request(source, tmp_path / "out", tmp_path / "jobs")
    worker = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts/quantization_studio.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    worker.stdin.write(json.dumps({"operation": "convert", **request}))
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
    job = json.loads(next((tmp_path / "jobs").glob("*/job.json")).read_text())
    assert job["status"] == "interrupted" and not (tmp_path / "out").exists()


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
def test_desktop_converts_only_dense_lfm2_and_lfm3(config, convertible):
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
