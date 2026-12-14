"""Hub publishing: folder checks, the generated card, dry runs and the upload calls.

No test reaches the network: uploads go to a recording `HfApi` double.
"""

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("mlxl3_publish", ROOT / "scripts/mlxl3_publish.py")
publish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish)

APACHE = "                                 Apache License\n                           Version 2.0, January 2004\n"


@pytest.fixture
def bundle(tmp_path):
    folder = tmp_path / "Qwen3.5-0.8B-EXL3-4.0bpw"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    (folder / "quantization_config.json").write_text(
        json.dumps(
            {
                "quant_method": "exl3",
                "bits": 4.0,
                "head_bits": 6,
                "codebook": "mcg",
                "tensor_storage": {
                    "model.visual.blocks.0.attn.qkv": {
                        "stored_tensors": {
                            "model.visual.blocks.0.attn.qkv.weight": {"n_bytes": 2_000_000}
                        }
                    }
                },
            }
        )
    )
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {"a": "model-00001-of-00001.safetensors"}})
    )
    (folder / "model-00001-of-00001.safetensors").write_bytes(b"\0" * 64)
    (folder / "tokenizer.json").write_text("{}")
    (folder / "LICENSE").write_text(APACHE)
    (folder / "mlxl3_convert_report.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "bits": 4.0,
                "head_bits": 6,
                "codebook": 1,
                "modules": ["m1", "m2"],
                "plan": {"average_bits": 4.0034},
                "converter": {"engine_version": "2.0.43", "commit": "0123456789abcdef"},
                "tied_head_from_embeddings": True,
            }
        )
    )
    (folder / ".mlxl3-convert-work-x").mkdir()
    return folder


def test_dry_run_card_states_format_source_license_and_project(bundle):
    result = publish.publish(
        bundle, "someone/Qwen3.5-0.8B-EXL3-4.0bpw", base_model="Qwen/Qwen3.5-0.8B", dry_run=True
    )
    card = result["card"]
    assert result["status"] == "dry_run"
    assert card.startswith("---\nbase_model: Qwen/Qwen3.5-0.8B\nbase_model_relation: quantized\n")
    assert "license: apache-2.0" in card
    assert "MCG codebook" in card and "| Target bits per weight | 4.00 |" in card
    assert "| Average bits of the quantized linears, head included | 4.003 |" in card
    assert (
        "| Vision tower | kept unquantized (2.00 MB); MLXL3 runs this model as text only |" in card
    )
    assert "| Output head | 6 bits |" in card
    assert "Converted with [MLXL3](https://github.com/0xZKnw/trellis)." in card
    assert "engine 2.0.43 (`0123456789ab`)" in card
    assert "tied embeddings" in card
    # No measurement was passed: the card says so instead of inventing one.
    assert "No quality measurement was recorded for this conversion." in card
    assert "Perplexity" not in card
    assert result["files"][-1] == "README.md"
    assert ".mlxl3-convert-work-x" not in result["files"]


def test_card_lists_only_recorded_finite_measurements(bundle):
    quality = {
        "ppl": 12.3456,
        "teacher_ppl": 12.0,
        "kl": 0.0312,
        "tokens": 256,
        "argmax_agreement": float("nan"),
        "scope": "one window of 256 tokens",
    }
    card = publish.publish(bundle, "a/b", quality=quality, dry_run=True)["card"]
    assert "| Perplexity (EXL3) | 12.3456 |" in card
    assert "| Mean KL divergence vs source | 0.03120 |" in card
    assert "| Scored tokens | 256 |" in card
    assert "Top-1" not in card  # NaN is not a measurement
    assert "Scope: one window of 256 tokens." in card


@pytest.mark.parametrize(
    "repo",
    ["noslash", "a/b/c", "../x", "a/..", "a/b.git", "-a/b", "a/ b", "a/" + "x" * 97, ""],
)
def test_repository_names_fail_closed(bundle, repo):
    with pytest.raises(publish.PublishError):
        publish.publish(bundle, repo, dry_run=True)


def test_incomplete_or_foreign_folders_are_refused(bundle):
    (bundle / "model-00001-of-00001.safetensors").unlink()
    with pytest.raises(publish.PublishError, match="missing"):
        publish.publish(bundle, "a/b", dry_run=True)


def test_non_exl3_and_unfinished_reports_are_refused(bundle):
    report = json.loads((bundle / "mlxl3_convert_report.json").read_text())
    (bundle / "mlxl3_convert_report.json").write_text(json.dumps({**report, "status": "running"}))
    with pytest.raises(publish.PublishError, match="not complete"):
        publish.publish(bundle, "a/b", dry_run=True)
    (bundle / "mlxl3_convert_report.json").write_text(json.dumps(report))
    (bundle / "quantization_config.json").write_text(json.dumps({"quant_method": "gptq"}))
    with pytest.raises(publish.PublishError, match="EXL3"):
        publish.publish(bundle, "a/b", dry_run=True)


def test_local_paths_are_never_published(bundle):
    (bundle / "generation_config.json").write_text(json.dumps({"path": str(Path.home())}))
    with pytest.raises(publish.PublishError, match="local path"):
        publish.publish(bundle, "a/b", dry_run=True)


def test_unknown_license_falls_back_to_other(bundle):
    (bundle / "LICENSE").write_text("Custom terms")
    card = publish.publish(bundle, "a/b", dry_run=True)["card"]
    assert "license: other\nlicense_name: same-as-base-model" in card
    with pytest.raises(publish.PublishError, match="license"):
        publish.publish(bundle, "a/b", license_id="Bad License!", dry_run=True)


class FakeApi:
    calls: ClassVar[list] = []
    existing: ClassVar[list] = []

    def create_repo(self, repo, **options):
        self.calls.append(("create_repo", repo, options))
        return f"https://huggingface.co/{repo}"

    def list_repo_files(self, repo):
        return [".gitattributes", *self.existing]

    def create_commit(self, repo, operations, **options):
        self.calls.append(("create_commit", repo, [op.path_in_repo for op in operations], options))
        return types.SimpleNamespace(oid="c0ffee")


@pytest.fixture
def hub(monkeypatch):
    import huggingface_hub

    FakeApi.calls, FakeApi.existing = [], []
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "hf_test_token_value")
    return FakeApi


def test_upload_creates_the_repository_then_one_commit(bundle, hub):
    steps = []
    result = publish.publish(
        bundle, "a/b", private=True, progress=lambda text, done, total: steps.append(done)
    )
    assert result["status"] == "published" and result["url"] == "https://huggingface.co/a/b"
    assert hub.calls[0] == (
        "create_repo",
        "a/b",
        {"repo_type": "model", "private": True, "exist_ok": True},
    )
    _, _, files, options = hub.calls[1]
    assert "README.md" in files and "model-00001-of-00001.safetensors" in files
    assert "mlxl3_convert_report.json" in files and "LICENSE" in files
    assert options["repo_type"] == "model"
    assert steps == [0, 1, 3]
    assert "hf_test_token_value" not in json.dumps(result)


def test_upload_refuses_existing_files_and_missing_token(bundle, hub, monkeypatch):
    hub.existing = ["README.md"]
    with pytest.raises(publish.PublishError, match="already has files"):
        publish.publish(bundle, "a/b")
    assert [call[0] for call in hub.calls] == ["create_repo"]
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    with pytest.raises(publish.PublishError, match="Sign in"):
        publish.publish(bundle, "a/b")


def test_command_line_dry_run_writes_the_card(bundle, tmp_path):
    card = tmp_path / "README.md"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/mlxl3_publish.py"),
            str(bundle),
            "--repo",
            "a/b",
            "--base-model",
            "Qwen/Qwen3.5-0.8B",
            "--dry-run",
            "--card-out",
            str(card),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "dry_run"
    assert "Converted with [MLXL3]" in card.read_text()
    failed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/mlxl3_publish.py"), str(bundle), "--repo", "bad"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert failed.returncode == 1 and json.loads(failed.stdout)["status"] == "failed"


def test_studio_publish_reads_the_completed_job(bundle, tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "quantization_studio", ROOT / "scripts/quantization_studio.py"
    )
    studio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(studio)
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps(
            {
                "status": "complete",
                "output": str(bundle),
                "source": {"source": "Qwen/Qwen3.5-0.8B", "revision": "2fc0636"},
                "quality": {"ppl": 10.0, "teacher_ppl": 9.5, "kl": 0.03, "tokens": 256},
            }
        )
    )
    result = studio.publish_job(
        {"output": str(bundle), "repo": "a/b", "private": True, "job": str(job), "dry_run": True}
    )
    assert "base_model: Qwen/Qwen3.5-0.8B" in result["card"]
    assert "| Perplexity (EXL3) | 10.0000 |" in result["card"]
    job.write_text(json.dumps({"status": "failed", "output": str(bundle)}))
    with pytest.raises(ValueError, match="completed conversion"):
        studio.publish_job(
            {
                "output": str(bundle),
                "repo": "a/b",
                "private": True,
                "job": str(job),
                "dry_run": True,
            }
        )
    with pytest.raises(ValueError, match="visibility"):
        studio.publish_job({"output": str(bundle), "repo": "a/b", "private": "yes"})
