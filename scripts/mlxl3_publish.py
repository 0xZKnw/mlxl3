"""Publish an MLXL3-converted EXL3 folder to the Hugging Face Hub, with a model card.

The token is the user's own: `HF_TOKEN` (the Desktop app passes its Keychain item this
way) or the one `hf auth login` stored. It is never an argument, never printed, never
written. `--dry-run` checks the folder and prints the plan and the card without any
network access.

    python scripts/mlxl3_publish.py <EXL3 folder> --repo owner/name \
        [--base-model Qwen/Qwen3.5-0.8B] [--license apache-2.0] [--quality quality.json] \
        [--private] [--dry-run] [--card-out README.md]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

PROJECT_URL = "https://github.com/0xZKnw/trellis"
MAX_JSON = 8 * 1024 * 1024
# Top-level files a converted bundle may hold; anything else is left out of the upload.
UPLOADED_SUFFIXES = (".safetensors", ".json", ".jinja", ".txt", ".model", ".tiktoken")
UPLOADED_NAMES = {"LICENSE", "NOTICE", "USE_POLICY.md"}
REPO_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
LICENSE_IDS = {
    "apache-2.0",
    "mit",
    "gemma",
    "llama3.1",
    "llama3.2",
    "llama3.3",
    "lfm1.0",
    "other",
}


class PublishError(ValueError):
    """A folder, option or Hub state that publishing refuses."""


def read_json(path: Path) -> dict:
    with path.open("rb") as handle:
        data = handle.read(MAX_JSON + 1)
    if len(data) > MAX_JSON:
        raise PublishError(f"{path.name} exceeds 8 MiB")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise PublishError(f"{path.name} is not a JSON object")
    return value


def check_repo(repo: str) -> str:
    """`owner/name`, the only form accepted.

    pre: isinstance(repo, str)
    post: __return__.count("/") == 1
    """
    if not REPO_PATTERN.fullmatch(repo) or ".." in repo or repo.endswith((".git", ".")):
        raise PublishError("Expected a Hugging Face repository as owner/name")
    return repo


def detect_license(folder: Path) -> str | None:
    """The SPDX-like id of a copied source LICENSE, when it is recognizable."""
    path = folder / "LICENSE"
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")[:20000]
    if "Apache License" in text and "Version 2.0" in text:
        return "apache-2.0"
    if "MIT License" in text or "Permission is hereby granted, free of charge" in text:
        return "mit"
    if "LFM Open License" in text:
        return "lfm1.0"
    if "Gemma Terms of Use" in text:
        return "gemma"
    return None


def bundle(folder: Path) -> dict:
    """Validates a converted folder and returns its metadata and upload list."""
    folder = folder.resolve(strict=True)
    if not folder.is_dir():
        raise PublishError("Choose the converted model folder")
    quantization = read_json(folder / "quantization_config.json")
    if quantization.get("quant_method") != "exl3":
        raise PublishError("Not an EXL3 folder (quantization_config.json)")
    config = read_json(folder / "config.json")
    index_path = folder / "model.safetensors.index.json"
    shards = sorted(folder.glob("*.safetensors"))
    if index_path.is_file():
        index = read_json(index_path)
        listed = sorted(set(index.get("weight_map", {}).values()))
        if not listed or [p.name for p in shards if p.name in listed] != listed:
            raise PublishError("A shard listed by model.safetensors.index.json is missing")
    elif not shards:
        raise PublishError("The folder has no Safetensors weights")
    report_path = folder / "mlxl3_convert_report.json"
    report = read_json(report_path) if report_path.is_file() else {}
    if report and report.get("status") != "complete":
        raise PublishError("The conversion report is not complete")
    files = []
    for path in sorted(folder.iterdir()):
        if path.name.startswith(".") or path.is_symlink() or not path.is_file():
            continue
        if path.name == "README.md":
            continue  # replaced by the generated card
        if path.name in UPLOADED_NAMES or path.name.endswith(UPLOADED_SUFFIXES):
            files.append(path)
    names = {path.name for path in files}
    for required in ("config.json", "quantization_config.json"):
        if required not in names:
            raise PublishError(f"{required} is missing")
    if not any(name.startswith("tokenizer") or name == "vocab.json" for name in names):
        raise PublishError("Tokenizer files are missing")
    # Never publish local paths (home folder, user name) inside metadata.
    home = str(Path.home())
    for path in files:
        if (
            path.suffix in {".json", ".txt", ".jinja"}
            and path.stat().st_size <= MAX_JSON
            and home in path.read_text(encoding="utf-8", errors="replace")
        ):
            raise PublishError(f"{path.name} contains a local path; refusing to publish it")
    storage = quantization.get("tensor_storage")
    vision_bytes = 0
    if isinstance(storage, dict):
        for key, entry in storage.items():
            stored = entry.get("stored_tensors") if isinstance(entry, dict) else None
            if key.startswith("model.visual.") and isinstance(stored, dict):
                vision_bytes += sum(
                    t.get("n_bytes", 0)
                    for t in stored.values()
                    if isinstance(t, dict) and isinstance(t.get("n_bytes"), int)
                )
    return {
        "folder": folder,
        "vision_bytes": vision_bytes,
        "config": config,
        "quantization": quantization,
        "report": report,
        "files": files,
        "bytes": sum(path.stat().st_size for path in files),
        "license": detect_license(folder),
    }


def finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def quality_rows(quality: dict | None) -> list[str]:
    """Markdown rows of the measurements actually recorded; none invented."""
    if not quality:
        return []
    rows = []
    labels = (
        ("ppl", "Perplexity (EXL3)", "{:.4f}"),
        ("teacher_ppl", "Perplexity (source)", "{:.4f}"),
        ("kl", "Mean KL divergence vs source", "{:.5f}"),
        ("mean_kl", "Mean KL divergence vs source", "{:.5f}"),
        ("delta_nll", "Δ NLL vs source (nats/token)", "{:+.5f}"),
        ("argmax_agreement", "Top-1 agreement with source", "{:.2%}"),
        ("tokens", "Scored tokens", "{}"),
    )
    for key, label, form in labels:
        value = quality.get(key)
        if finite(value):
            rows.append(f"| {label} | {form.format(value)} |")
    return rows


def human_size(count: int) -> str:
    size = float(count)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1000
    return f"{size:.2f} GB"


def model_card(
    info: dict,
    *,
    repo: str,
    base_model: str | None,
    license_id: str | None,
    quality: dict | None,
) -> str:
    """The README.md uploaded with the weights (English, Hub front matter first)."""
    quantization, report, config = info["quantization"], info["report"], info["config"]
    plan = report.get("plan", {}) if isinstance(report.get("plan"), dict) else {}
    target = report.get("bits", quantization.get("bits"))
    average = plan.get("average_bits")
    head = report.get("head_bits", quantization.get("head_bits"))
    codebook = quantization.get("codebook")
    if codebook is None and isinstance(report.get("codebook"), int):
        codebook = {0: "3inst", 1: "mcg", 2: "mul1"}.get(report["codebook"])
    license_id = license_id or info["license"] or "other"
    if license_id not in LICENSE_IDS and not re.fullmatch(r"[a-z0-9.\-]{1,40}", license_id):
        raise PublishError("Invalid license id")
    name = repo.split("/", 1)[1]
    bits_label = f"{target:.2f} bpw" if finite(target) else "EXL3"
    front = ["---"]
    if base_model:
        front += [f"base_model: {base_model}", "base_model_relation: quantized"]
    front.append(f"license: {license_id}")
    if license_id == "other":
        front.append("license_name: same-as-base-model")
    front += [
        "pipeline_tag: text-generation",
        "tags:",
        "  - exl3",
        "  - mlxl3",
        "  - quantized",
        "  - apple-silicon",
        "---",
        "",
    ]
    source_text = (
        f"[{base_model}](https://huggingface.co/{base_model})" if base_model else "the source model"
    )
    lines = [
        f"# {name}",
        "",
        (
            f"EXL3 quantization ({bits_label}) of {source_text}, converted with "
            f"[MLXL3]({PROJECT_URL}) on a Mac (Apple Silicon, Metal), without a CUDA GPU."
        ),
        "",
        "| | |",
        "|---|---|",
        "| Format | EXL3 (ExLlamaV3 trellis), "
        + (
            f"{codebook.upper()} codebook"
            if isinstance(codebook, str)
            else "codebook in each module"
        )
        + " |",
    ]
    if finite(target):
        lines.append(f"| Target bits per weight | {target:.2f} |")
    if finite(average):
        lines.append(f"| Average bits of the quantized linears, head included | {average:.3f} |")
    if isinstance(head, int):
        lines.append(f"| Output head | {head} bits |")
    lines.append(f"| Architecture | `{config.get('model_type', 'unknown')}` |")
    if isinstance(report.get("modules"), list):
        lines.append(f"| Quantized modules | {len(report['modules'])} |")
    lines.append(f"| Size | {human_size(info['bytes'])} |")
    converter = report.get("converter", {}) if isinstance(report.get("converter"), dict) else {}
    if converter.get("engine_version"):
        lines.append(
            f"| Converter | `mlxl3 convert-model`, engine {converter['engine_version']}"
            + (f" (`{str(converter.get('commit'))[:12]}`)" if converter.get("commit") else "")
            + " |"
        )
    if info["vision_bytes"]:
        lines.append(
            f"| Vision tower | kept unquantized ({human_size(info['vision_bytes'])}); "
            "MLXL3 runs this model as text only |"
        )
    if report.get("tied_head_from_embeddings"):
        lines.append("| Output head source | tied embeddings, quantized as `lm_head` |")
    lines += ["", "## Quality", ""]
    rows = quality_rows(quality)
    if rows:
        scope = quality.get("scope") if isinstance(quality.get("scope"), str) else None
        lines += ["Measured after conversion against the unquantized source:", ""]
        lines += ["| Metric | Value |", "|---|---|", *rows, ""]
        if scope:
            lines += [f"Scope: {scope}.", ""]
    else:
        lines += ["No quality measurement was recorded for this conversion.", ""]
    lines += [
        "## Use",
        "",
        f"Run it with [MLXL3]({PROJECT_URL}) on Apple Silicon (Desktop app or CLI):",
        "",
        "```bash",
        f"hf download {repo} --local-dir {name}",
        f"mlxl3 register {name.lower()} ./{name}",
        f"mlxl3 run {name.lower()} --prompt 'Hello'",
        "```",
        "",
        "## License",
        "",
        "Same terms as the base model"
        + (f" ({license_id})" if license_id != "other" else "")
        + "; its license file is included when the source provided one.",
        "",
        f"Converted with [MLXL3]({PROJECT_URL}).",
        "",
    ]
    return "\n".join(front + lines)


def publish(
    folder: Path,
    repo: str,
    *,
    base_model: str | None = None,
    license_id: str | None = None,
    quality: dict | None = None,
    private: bool = False,
    dry_run: bool = False,
    allow_existing: bool = False,
    progress=None,
) -> dict:
    """Creates the repository and uploads the bundle and its card in one commit."""
    repo = check_repo(repo)
    if base_model is not None:
        check_repo(base_model)
    info = bundle(folder)
    card = model_card(
        info, repo=repo, base_model=base_model, license_id=license_id, quality=quality
    )
    plan = {
        "repo": repo,
        "private": private,
        "files": [path.name for path in info["files"]] + ["README.md"],
        "bytes": info["bytes"],
        "card": card,
    }
    if dry_run:
        return {"status": "dry_run", **plan}
    from huggingface_hub import CommitOperationAdd, HfApi, get_token

    if not get_token():
        raise PublishError("Sign in to Hugging Face first (hf auth login) or provide HF_TOKEN")
    api = HfApi()
    if progress:
        progress("Creating repository", 0, 3)
    url = api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    existing = [name for name in api.list_repo_files(repo) if name != ".gitattributes"]
    if existing and not allow_existing:
        raise PublishError("The repository already has files; choose a new name")
    operations = [
        CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path))
        for path in info["files"]
    ]
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode()))
    if progress:
        progress("Uploading weights", 1, 3)
    commit = api.create_commit(
        repo,
        operations,
        commit_message="Upload EXL3 conversion made with MLXL3",
        repo_type="model",
    )
    if progress:
        progress("Published", 3, 3)
    return {
        "status": "published",
        "url": str(url),
        "commit": getattr(commit, "oid", None),
        **{key: plan[key] for key in ("repo", "private", "files", "bytes")},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repo", required=True, help="owner/name of the new model repository")
    parser.add_argument("--base-model", help="owner/name of the source model on the Hub")
    parser.add_argument("--license", dest="license_id", help="license id (default: detected)")
    parser.add_argument("--quality", type=Path, help="JSON object with recorded measurements")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; no network")
    parser.add_argument("--card-out", type=Path, help="also write the generated card here")
    args = parser.parse_args(argv)
    try:
        quality = read_json(args.quality) if args.quality else None
        result = publish(
            args.folder,
            args.repo,
            base_model=args.base_model,
            license_id=args.license_id,
            quality=quality,
            private=args.private,
            dry_run=args.dry_run,
        )
    except (PublishError, OSError, ValueError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}))
        return 1
    card = result.pop("card", None)
    if args.card_out and card is not None:
        args.card_out.write_text(card, encoding="utf-8")
    print(json.dumps(result, indent=2))
    if card is not None and not args.card_out:
        sys.stderr.write(card)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    raise SystemExit(main())
