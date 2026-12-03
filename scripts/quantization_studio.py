"""Desktop's bounded JSON interface to the native EXL3 converter; no remote code."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import unquote, urlparse

INFERENCE = {
    "inkling2_loop",
    "lfm2",
    "lfm3",
    "lfm2_moe",
    "bailing_hybrid",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen4_exp",
    "gemma4",
}
# model_type -> `mlxl3-convert convert-model --family`; the converter captures
# calibration with the engine's own forward pass (dense LFM2/LFM3/Qwen3.5 text models
# and the routed experts of Inkling 2 Mini).
CONVERSION = {"lfm2": "lfm2", "lfm3": "lfm3", "qwen3_5": "qwen3_5", "inkling2_loop": "inkling2_loop"}
LAYER_TYPES = {
    "lfm2": ({"conv", "full_attention"}, {"conv", "full_attention"}),
    "lfm3": ({"conv"}, {"conv", "full_attention", "sliding_attention"}),
    "qwen3_5": ({"full_attention"}, {"linear_attention", "full_attention"}),
}
# Families whose converter requires tied embeddings (the LFM adapters).
TIED_ONLY = {"lfm2", "lfm3"}
VALIDATION_TOKENS = 257
MAX_JSON = 8 * 1024 * 1024
MAX_FILES = 20_000
# Files copied by the native Inkling adapter alongside the exported shards.
INKLING_ASSETS = {
    "config.json",
    "configuration.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "LICENSE",
    "mtp.safetensors",
    "processor_config.json",
    "special_tokens_map.json",
}
_JOB_RECORD: Path | None = None
_JOB_LOCK = threading.Lock()
_CHILD: subprocess.Popen | None = None


def watch_parent(parent: int) -> None:
    while os.getppid() == parent:
        time.sleep(0.2)
    child = _CHILD
    if child is not None and child.poll() is None:
        child.kill()
    with _JOB_LOCK:
        if _JOB_RECORD is not None:
            try:
                state = read_json(_JOB_RECORD)
                if state.get("status") == "running":
                    state.update(status="interrupted", error="Desktop process exited")
                    temporary = _JOB_RECORD.with_suffix(".json.tmp")
                    temporary.write_text(json.dumps(state, indent=2) + "\n")
                    temporary.replace(_JOB_RECORD)
            except (OSError, ValueError, TypeError):
                pass
        os._exit(130)


def emit(kind: str, **values) -> None:
    sys.__stdout__.write(json.dumps({"type": kind, **values}, allow_nan=False) + "\n")
    sys.__stdout__.flush()


def read_json(path: Path):
    with path.open("rb") as handle:
        data = handle.read(MAX_JSON + 1)
    if len(data) > MAX_JSON:
        raise ValueError("JSON metadata exceeds 8 MiB")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise TypeError("Expected JSON object")
    return value


def hub_reference(value: str) -> tuple[str, str]:
    """Accept model pages or owner/repo, never arbitrary download hosts.

    raises: ValueError
    post: len(__return__[0].split('/')) == 2
    """
    value = value.strip()
    revision = "main"
    if "://" in value:
        url = urlparse(value)
        if (
            url.scheme != "https"
            or url.netloc not in {"huggingface.co", "hf.co"}
            or url.query
            or url.fragment
        ):
            raise ValueError("Use a Hugging Face model URL or owner/repository")
        parts = unquote(url.path).strip("/").split("/")
        if len(parts) > 2:
            if len(parts) < 4 or parts[2] not in {"tree", "resolve"}:
                raise ValueError("Unsupported Hugging Face URL")
            revision = parts[3]
        value = "/".join(parts[:2])
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", value)
        or ".." in value
    ):
        raise ValueError("Expected owner/repository")
    if not revision or revision.startswith("-") or ".." in revision or "\x00" in revision:
        raise ValueError("Invalid revision")
    return value, revision


def settings(value: dict) -> dict:
    bits = value.get("bits", 4)
    head = value.get("head_bits", 6)
    rows = value.get("rows", 1024)
    sequence = value.get("sequence", 1024)
    if (
        isinstance(bits, bool)
        or not isinstance(bits, (int, float))
        or not math.isfinite(bits)
        or not 2 <= bits <= 8
    ):
        raise ValueError("BPW must be finite and between 2 and 8")
    for label, number, lower, upper in (
        ("head", head, 2, 8),
        ("rows", rows, 32, 8192),
        ("sequence", sequence, 32, 4096),
    ):
        if type(number) is not int or not lower <= number <= upper:
            raise ValueError(f"Invalid {label}: expected integer in [{lower}, {upper}]")
    excluded = value.get("excluded", [])
    if (
        not isinstance(excluded, list)
        or len(excluded) > 128
        or not all(
            isinstance(p, str) and re.fullmatch(r"[A-Za-z0-9_.]+", p) and ".." not in p
            for p in excluded
        )
    ):
        raise ValueError("Exclusions must be module prefixes, one per line")
    keep_head = value.get("keep_head", False)
    if type(keep_head) is not bool:
        raise ValueError("Invalid head setting")
    for key in ("calibration", "validation"):
        path = value.get(key, "")
        if not isinstance(path, str) or "\0" in path:
            raise ValueError(f"Invalid {key} file")
        if path and (not Path(path).is_file() or Path(path).stat().st_size > 8 * 1024 * 1024):
            raise ValueError(f"{key} text must exist and be at most 8 MiB")
    if (
        value.get("validation")
        and value.get("calibration")
        and Path(value["validation"]).read_bytes() == Path(value["calibration"]).read_bytes()
    ):
        raise ValueError("Validation must use a separate held-out text")
    return {
        "bits": float(bits),
        "head_bits": head,
        "rows": rows,
        "sequence": sequence,
        "excluded": excluded,
        "keep_head": keep_head,
        "calibration": value.get("calibration", ""),
        "validation": value.get("validation", ""),
    }


def text_config(config: dict) -> dict:
    """The language-model fields: `text_config` of multimodal Qwen3.5 configs, else the root."""
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def inkling_packed_source(config: dict) -> bool:
    quant = config.get("quantization_config")
    return (
        config.get("model_type") == "inkling2_loop"
        and isinstance(quant, dict)
        and quant.get("quant_method") == "modelopt"
        and quant.get("quant_algo") == "NVFP4"
    )


def inkling_row_bytes(layers: int, experts: int, hidden: int, intermediate: int) -> int:
    """Bytes for one F16 calibration row in every routed gate, up and down projection.

    raises: ValueError
    post: __return__ > 0
    post: __return__ == layers * experts * (4 * hidden + 2 * intermediate)
    """
    if any(type(n) is not int or n <= 0 for n in (layers, experts, hidden, intermediate)):
        raise ValueError("Invalid Inkling calibration dimensions")
    return 2 * layers * experts * (2 * hidden + intermediate)


def inkling_candidate_bytes(weights: int, scale_bytes: int, lower: int, upper: int) -> int:
    """Space occupied by all candidate files before the native allocator chooses each bank.

    pre: weights > 0 and scale_bytes > 0 and 2 <= lower <= upper <= 8
    post: __return__ >= weights * upper // 8 + scale_bytes
    post: lower != upper or __return__ == weights * lower // 8 + scale_bytes
    post: lower == upper or __return__ == weights * lower // 8 + weights * upper // 8 + 2 * scale_bytes
    """
    staged = weights * lower // 8 + scale_bytes
    if lower != upper:
        staged += weights * upper // 8 + scale_bytes
    return staged


def inkling_disk_bytes(
    config: dict, rows: int, bits: float, protected_bytes: int
) -> tuple[int, int]:
    """Peak additional bytes on the job and output volumes, before combining shared volumes."""
    layers, experts, hidden = (
        config.get(key) for key in ("num_hidden_layers", "n_routed_experts", "hidden_size")
    )
    intermediate = config.get("intermediate_size", config.get("moe_intermediate_size"))
    row_bytes = inkling_row_bytes(layers, experts, hidden, intermediate)
    modules = 3 * layers * experts
    weights = modules * hidden * intermediate
    scales = modules * 2 * (hidden + intermediate)  # SU and SV, FP16
    # Match the bracketing K values in convert_model::inkling_widths. K=7 uses K6 and K8.
    widths = (2, 3, 4, 5, 6, 8)
    lower = max(k for k in widths if k <= bits)
    upper = min(k for k in widths if k >= bits)
    staged = inkling_candidate_bytes(weights, scales, lower, upper)
    candidates = 1 if lower == upper else 2
    # The allocator never exceeds its rounded bit budget. All candidate files survive
    # until the winning shards, FP16 scales, raw tensors, MCG markers and assets exist.
    output = (round(weights * bits) + 7) // 8 + scales + modules * 4 + protected_bytes
    # Allow for per-tensor headers, pretty-printed reports, logs and filesystem blocks.
    capture = rows * row_bytes + 4096 + modules * 256
    overhead = 65536 + modules * 8192 * (1 + candidates)
    return capture, staged + output + overhead


def require_inkling_space(
    work: Path, destination: Path, capture: int, output: int, download_bytes: int = 0
) -> None:
    job = capture + download_bytes
    volumes = [(work, job), (destination, output)]
    if work.stat().st_dev == destination.stat().st_dev:
        volumes = [(work, job + output)]
    for path, required in volumes:
        free = shutil.disk_usage(path).free
        if free < required:
            raise ValueError(
                f"Insufficient free disk space for Inkling on {path}: "
                f"estimated {required / 1024**3:.2f} GiB needed, {free / 1024**3:.2f} GiB free"
            )


def compatibility(config: dict, size: int, *, already_quantized: bool = False) -> dict:
    kind = config.get("model_type", "unknown")
    text = text_config(config)
    already_quantized = bool(
        already_quantized
        or config.get("quantization")
        or (config.get("quantization_config") and not inkling_packed_source(config))
    )
    convertible = kind in CONVERSION and not already_quantized
    reason = (
        "Native EXL3 converter available"
        if convertible
        else "This architecture has no validated EXL3 converter in Desktop"
    )
    if already_quantized:
        reason = "Source is already quantized; choose original BF16/FP16 Safetensors weights"
    if kind == "inkling2_loop":
        convertible = not already_quantized and inkling_packed_source(config)
        reason = (
            "Native conversion of routed Inkling experts (tested on miniature checkpoints)"
            if convertible
            else "Choose the original Inkling 2 Mini ModelOpt NVFP4/MXFP8 checkpoint"
        )
    if kind in TIED_ONLY and not config.get(
        "tie_word_embeddings", config.get("tie_embedding", False)
    ):
        convertible, reason = False, "This LFM converter requires tied embeddings"
    layers = text.get("layer_types")
    # LFM configs without `layer_types` are left to the converter's own check; Qwen3.5
    # needs them to know which layers are Gated DeltaNet.
    if kind in LAYER_TYPES and (isinstance(layers, list) or kind == "qwen3_5"):
        required, allowed = LAYER_TYPES[kind]
        if (
            not isinstance(layers, list)
            or not required.issubset(layers)
            or not set(layers).issubset(allowed)
        ):
            convertible, reason = (
                False,
                "Calibration requires the native hybrid layer layout of this architecture",
            )
    if (
        kind in CONVERSION
        and kind != "inkling2_loop"
        and (text.get("num_experts") or text.get("moe_intermediate_size"))
    ):
        convertible, reason = False, "Routed-expert conversion is not available in Desktop"
    return {
        "model_type": kind,
        "inference_supported": kind in INFERENCE,
        "conversion_supported": convertible,
        "reason": reason,
        "source_bytes": size,
        "tied_head": bool(text.get("tie_word_embeddings", config.get("tie_embedding", False))),
    }


def inspect_local(folder: Path) -> dict:
    from safetensors import safe_open

    folder = folder.resolve(strict=True)
    config_path = folder / "config.json"
    if config_path.is_symlink():
        raise ValueError("Linked model configuration refused")
    config = read_json(config_path)
    inkling = inkling_packed_source(config)
    protected = (
        sum((folder / name).stat().st_size for name in INKLING_ASSETS if (folder / name).is_file())
        if inkling
        else 0
    )
    quantized = bool(
        config.get("quantization")
        or config.get("quantization_config")
        or (folder / "quantization_config.json").exists()
    )
    files = sorted(folder.glob("*.safetensors"))
    if not files or len(files) > MAX_FILES:
        raise ValueError(
            "Choose a complete model folder containing config.json and Safetensors weights"
        )
    tensors, owners, total, parameters = {}, {}, 0, 0
    identity = {"config": hashlib.sha256(config_path.read_bytes()).hexdigest(), "files": {}}
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
        "hf_quant_config.json",
    ):
        asset = folder / name
        if asset.is_symlink():
            raise ValueError("Linked model metadata refused")
        if asset.is_file():
            with asset.open("rb") as handle:
                identity[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    for file in files:
        if file.is_symlink() or not file.is_file():
            raise ValueError("Linked/non-regular weights refused")
        stat = file.stat()
        total += stat.st_size
        identity["files"][file.name] = [stat.st_size, stat.st_mtime_ns]
        # The official Inkling release ships this auxiliary checkpoint outside
        # the language model's shard index. Its tensor names can overlap.
        if config.get("model_type") == "inkling2_loop" and file.name == "mtp.safetensors":
            continue
        with safe_open(file, framework="numpy") as handle:
            for key in handle.keys():  # noqa: SIM118
                if key in tensors or len(tensors) >= 200_000:
                    raise ValueError("Duplicate tensors or too many tensor entries")
                item = handle.get_slice(key)
                shape = item.get_shape()
                if len(shape) > 8 or any(type(x) is not int or x <= 0 for x in shape):
                    raise ValueError(f"Invalid tensor shape: {key}")
                if (
                    not quantized
                    and key.endswith(".weight")
                    and len(shape) == 2
                    and item.get_dtype() not in {"BF16", "F16", "F32"}
                ):
                    raise ValueError("Weights are not unquantized BF16/FP16/FP32")
                count = math.prod(shape)
                if count > 2**48:
                    raise ValueError("Unreasonable tensor shape")
                tensors[key] = shape
                owners[key] = file.name
                parameters += count
                if inkling and ".mlp.experts." not in key:
                    width = {"F16": 2, "BF16": 2, "F32": 4}.get(item.get_dtype())
                    if width is None:
                        raise ValueError(f"Unsupported non-expert tensor dtype for {key}")
                    protected += count * width
    index_path = folder / "model.safetensors.index.json"
    if index_path.exists():
        if index_path.is_symlink():
            raise ValueError("Linked index refused")
        index = read_json(index_path).get("weight_map")
        if (
            not isinstance(index, dict)
            or not index
            or any(
                not isinstance(name, str) or Path(name).name != name or owners.get(key) != name
                for key, name in index.items()
            )
        ):
            raise ValueError("Incomplete, unsafe or inconsistent Safetensors shard index")
        if set(index) != set(tensors):
            raise ValueError("Shard index does not match all source tensors")
    result = compatibility(
        config, total, already_quantized=(folder / "quantization_config.json").exists()
    )
    if result["model_type"] == "inkling2_loop" and result["conversion_supported"]:
        text_config = config.get("text_config")
        result["inkling_protected_bytes"] = protected
        layers = text_config.get("num_hidden_layers") if isinstance(text_config, dict) else None
        if (
            type(layers) is not int
            or not 1 <= layers <= len(tensors) // 4
            or any(
                f"model.llm.layers.{layer}.mlp.experts.{projection}{suffix}" not in tensors
                for layer in range(layers)
                for projection in ("w13_weight", "w2_weight")
                for suffix in ("", "_scale")
            )
        ):
            result.update(
                conversion_supported=False, reason="Incomplete Inkling expert banks or scales"
            )
    if not (folder / "tokenizer.json").is_file():
        result.update(
            conversion_supported=False,
            reason="A local tokenizer.json is required; custom Python tokenizers are not executed",
        )
    result.update(
        source=str(folder),
        revision="local",
        parameters=parameters,
        fingerprint=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        modules=sorted(
            key.removesuffix(".weight")
            for key, shape in tensors.items()
            if key.endswith(".weight") and len(shape) == 2
        ),
        header_checked=True,
    )
    return result


def probe(source: str) -> dict:
    if Path(source).expanduser().is_file() and Path(source).suffix == ".safetensors":
        return inspect_local(Path(source).expanduser().parent)
    if Path(source).expanduser().is_dir():
        return inspect_local(Path(source).expanduser())
    from huggingface_hub import HfApi, hf_hub_download

    repo, revision = hub_reference(source)
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    if not info.sha or not re.fullmatch(r"[0-9a-f]{40}", info.sha):
        raise ValueError("Hugging Face returned no immutable source revision")
    config = read_json(Path(hf_hub_download(repo, "config.json", revision=info.sha)))
    files = info.siblings or []
    weights = [f for f in files if f.rfilename.endswith(".safetensors") and "/" not in f.rfilename]
    result = compatibility(
        config,
        sum(f.size or 0 for f in weights),
        already_quantized=any(f.rfilename == "quantization_config.json" for f in files),
    )
    if (
        not weights
        or len(weights) > MAX_FILES
        or not any(f.rfilename == "tokenizer.json" for f in files)
    ):
        result.update(
            conversion_supported=False,
            reason="A complete Safetensors checkpoint with tokenizer.json is required",
        )
    result.update(
        source=repo,
        revision=info.sha,
        parameters=int(getattr(info.safetensors, "total", 0) or 0),
        fingerprint=info.sha,
        modules=[],
        header_checked=False,
    )
    return result


def download(source: dict, cache: Path, destination: Path, options: dict) -> Path:
    if source["revision"] == "local":
        return Path(source["source"])
    from huggingface_hub import HfApi, hf_hub_download

    repo, revision = source["source"], source["revision"]
    api = HfApi()
    files = api.model_info(repo, revision=revision, files_metadata=True).siblings or []
    selected = [
        entry
        for entry in files
        if "/" not in (name := entry.rfilename)
        and (
            name.endswith((".safetensors", ".json", ".model", ".txt", ".jinja", ".md"))
            or name.startswith(("LICENSE", "NOTICE"))
        )
    ]
    if not selected or len(selected) > MAX_FILES:
        raise ValueError("Invalid source file list")
    if any(type(f.size) is not int or f.size < 0 for f in selected):
        raise ValueError("Missing download size in the pinned Hub file list")
    download_bytes = sum(f.size for f in selected)
    if download_bytes > shutil.disk_usage(cache.parent).free:
        raise ValueError("Insufficient free disk space for source download")
    if source["model_type"] == "inkling2_loop":
        config = read_json(Path(hf_hub_download(repo, "config.json", revision=revision)))
        protected = sum(f.size for f in selected if f.rfilename in INKLING_ASSETS)
        for f in selected:
            if f.rfilename.endswith(".safetensors") and f.rfilename != "mtp.safetensors":
                # Only request shard headers before committing space to the download.
                header = api.parse_safetensors_file_metadata(repo, f.rfilename, revision=revision)
                protected += sum(
                    tensor.data_offsets[1] - tensor.data_offsets[0]
                    for name, tensor in header.tensors.items()
                    if ".mlp.experts." not in name
                )
        capture, output = inkling_disk_bytes(
            config["text_config"], options["rows"], options["bits"], protected
        )
        require_inkling_space(cache.parent, destination, capture, output, download_bytes)
    for index, entry in enumerate(selected):
        name = entry.rfilename
        emit("progress", phase="download", completed=index, total=len(selected), text=name)
        hf_hub_download(repo, name, revision=revision, local_dir=cache)
    emit(
        "progress",
        phase="download",
        completed=len(selected),
        total=len(selected),
        text="Source downloaded",
    )
    return cache


def converter() -> Path:
    """The bundled `mlxl3-convert` (mlx,direct-metal,chat), or `MLXL3_CONVERTER`."""
    override = os.environ.get("MLXL3_CONVERTER", "")
    if override:
        path = Path(override)
    elif getattr(sys, "frozen", False):
        path = Path(sys.executable).resolve().parent / "mlxl3-convert"
    else:
        raise ValueError("Set MLXL3_CONVERTER to an mlxl3-rs built with mlx,direct-metal,chat")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("The native EXL3 converter is missing from this package")
    return path


def default_calibration() -> Path:
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        return Path(bundle) / "calibration" / "wikitext2.txt"
    return (
        Path(__file__).resolve().parents[1]
        / "apps/MLXL3Studio/Vendor/PonyExl3/ponyexl3/convert/calibration_data/wikitext2.txt"
    )


PROGRESS = (
    (re.compile(r"capture: (?:Inkling )?sequence (\d+)/(\d+)"), "calib"),
    (re.compile(r"\[convert\] (\d+)/(\d+)"), "convert"),
)


def run_child(command: list[str], work: Path, name: str, timeout: float | None = None) -> dict:
    """Runs one converter command; relays stderr as logs/progress, parses its JSON stdout.

    The child is killed on any exception (SIGTERM -> InterruptedError included), when
    the Desktop parent disappears (`watch_parent`) or, silent or not, after `timeout`.
    """
    global _CHILD
    stdout_path = work / f"{name}.out"
    log_path = work / f"{name}.log"
    expired = threading.Event()
    with stdout_path.open("wb") as stdout, log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.PIPE,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        _CHILD = process

        def expire() -> None:
            expired.set()
            process.kill()

        timer = None if timeout is None else threading.Timer(timeout, expire)
        try:
            if timer is not None:
                timer.daemon = True
                timer.start()
            for raw in iter(process.stderr.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip()
                log.write(line + "\n")
                if not line.strip():
                    continue
                emit("log", text=line[:4000])
                for pattern, phase in PROGRESS:
                    match = pattern.search(line)
                    if match:
                        emit(
                            "progress",
                            phase=phase,
                            completed=int(match[1]),
                            total=int(match[2]),
                            text=line[:500],
                        )
                        break
            code = process.wait()
        except BaseException:
            if process.poll() is None:
                process.kill()
                process.wait()
            raise
        finally:
            if timer is not None:
                timer.cancel()
            process.stderr.close()
            _CHILD = None
    if expired.is_set():
        raise TimeoutError(f"{name} exceeded {timeout:.0f} s")
    if code != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
        raise ValueError(f"{name} failed with status {code}: " + " | ".join(tail)[:2000])
    text = stdout_path.read_bytes()
    if len(text) > MAX_JSON:
        raise ValueError(f"{name} output exceeds 8 MiB")
    try:
        value = json.loads(text)
    except ValueError as error:
        raise ValueError(f"{name} returned no JSON summary") from error
    if not isinstance(value, dict):
        raise TypeError(f"{name} returned no JSON summary")
    return value


def validate_quality(
    source: Path, output: Path, text: Path, work: Path, native: Path, convert: Path
) -> dict:
    import numpy as np
    from eval_lfm25_quality import native_window

    emit("progress", phase="validation", completed=0, total=2, text="source teacher")
    teacher_path = work / "teacher.npy"
    summary = run_child(
        [
            str(convert),
            "teacher-logits",
            str(source),
            str(teacher_path),
            "--text",
            str(text),
            "--max-tokens",
            str(VALIDATION_TOKENS),
        ],
        work,
        "teacher",
        timeout=1800,
    )
    tokens = summary.get("tokens")
    source_config = read_json(source / "config.json")
    text = text_config(source_config)
    vocabulary = (
        text.get("unpadded_vocab_size", 0)
        if source_config.get("model_type") == "inkling2_loop"
        else text.get("vocab_size", 0)
    )
    if (
        not isinstance(tokens, list)
        or not 33 <= len(tokens) <= VALIDATION_TOKENS
        or type(vocabulary) is not int
        or not 1 < vocabulary <= 262_144
        or any(type(t) is not int or not 0 <= t < vocabulary for t in tokens)
    ):
        raise ValueError("Held-out validation requires at least 33 valid tokens")
    teacher = np.load(teacher_path, mmap_mode="r", allow_pickle=False)
    if (
        teacher.dtype != np.float32
        or teacher.shape != (len(tokens) - 1, vocabulary)
        or not np.isfinite(teacher).all()
    ):
        raise ValueError("Incomplete or nonfinite teacher logits")
    emit("progress", phase="validation", completed=1, total=2, text="native EXL3 engine")
    # Match the source teacher's dense precision. Ordinary Inkling generation
    # can requantize the head and dense weights at load time.
    student_env = None
    if config.get("model_type") == "inkling2_loop":
        student_env = {
            **os.environ,
            "MLXL3_INKLING_HEAD_BITS": "16",
            "MLXL3_INKLING_DENSE_BITS": "16",
            "MLXL3_INKLING_EMBED_BITS": "16",
        }
    result = native_window(
        native,
        output,
        tokens[:-1],
        tokens[1:],
        teacher,
        work / "native-validation.log",
        120,
        env=student_env,
    )
    metrics = {
        "tokens": result["tokens"],
        "ppl": math.exp(result["nll"]),
        "teacher_ppl": math.exp(result["bf16_nll"]),
        "kl": result["kl"],
        "text_sha256": hashlib.sha256(text.read_bytes()).hexdigest(),
        "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "converter_sha256": hashlib.sha256(convert.read_bytes()).hexdigest(),
        "scope": "one held-out window, at most 256 predicted tokens; one GPU model at a time",
    }
    if (
        not all(math.isfinite(metrics[key]) for key in ("ppl", "teacher_ppl", "kl"))
        or metrics["kl"] < -1e-7
    ):
        raise ValueError("Invalid quality metrics")
    return metrics


def convert(request: dict) -> dict:
    global _JOB_RECORD

    options = settings(request.get("settings", {}))
    native = Path(request.get("engine", ""))
    if options["validation"] and (not native.is_file() or not os.access(native, os.X_OK)):
        raise ValueError("Native MLXL3 engine is required for KL/perplexity validation")
    expected = request["source"]
    if expected.get("model_type") not in CONVERSION:
        raise ValueError("This architecture has no EXL3 converter in Desktop")
    tool = converter()
    destination = Path(request["output"]).expanduser().absolute()
    if destination.exists() or not destination.parent.is_dir() or destination.is_symlink():
        raise ValueError("Choose a new output folder; existing files are never overwritten")
    inkling = expected["model_type"] == "inkling2_loop"
    if inkling and options["excluded"]:
        raise ValueError("Individual expert exclusions are incompatible with Inkling expert banks")
    if not inkling:
        physical_memory = (
            os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            if sys.platform != "darwin"
            else int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=3))
        )
        if expected["source_bytes"] > physical_memory * 0.65:
            raise ValueError(
                "Dense calibration needs the source model in RAM; this model is too large for this Mac"
            )
        if shutil.disk_usage(destination.parent).free < max(
            expected["source_bytes"], 64 * 1024 * 1024
        ):
            raise ValueError("Insufficient free disk space for conversion and calibration")
    jobs = Path(request["jobs"])
    jobs.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="conversion-", dir=jobs))
    report = {
        "status": "running",
        "source": expected,
        "settings": options,
        "output": str(destination),
        "converter_sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
    }

    def save():
        with _JOB_LOCK:
            temporary = job / "job.json.tmp"
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            temporary.replace(job / "job.json")

    _JOB_RECORD = job / "job.json"
    save()
    emit("job", path=str(job))
    capture_dir = None
    try:
        source = download(expected, job / "source", destination.parent, options)
        actual = inspect_local(source)
        if not actual["conversion_supported"] or actual["model_type"] != expected["model_type"]:
            raise ValueError(actual["reason"])
        if expected["revision"] == "local" and actual["fingerprint"] != expected["fingerprint"]:
            raise ValueError("Source changed after inspection; inspect again")
        if destination.resolve().is_relative_to(
            source.resolve()
        ) or source.resolve().is_relative_to(destination.resolve()):
            raise ValueError("Output and source folders must be separate")
        for prefix in options["excluded"]:
            if not any(key == prefix or key.startswith(prefix + ".") for key in actual["modules"]):
                raise ValueError(f"Exclusion matches no source module: {prefix}")
        exclusions = list(options["excluded"])
        if not inkling and options["keep_head"] and "lm_head" in actual["modules"]:
            exclusions.append("lm_head")
        calibration_text = Path(options["calibration"] or default_calibration())
        if not calibration_text.is_file():
            raise ValueError("The calibration text is missing from this package")
        work = job / "work"
        work.mkdir()
        if inkling:
            config = read_json(source / "config.json")["text_config"]
            capture_bytes, output_bytes = inkling_disk_bytes(
                config, options["rows"], options["bits"], actual["inkling_protected_bytes"]
            )
            require_inkling_space(work, destination.parent, capture_bytes, output_bytes)
        emit(
            "progress",
            phase="calibration",
            completed=0,
            total=0,
            text="Capturing calibration; source weights stay unchanged",
        )
        # Native Inkling capture writes a NamedTempFile beside its output. Isolate
        # both files so an interrupted child cannot leave a reservoir in the job.
        if inkling:
            capture_dir = tempfile.TemporaryDirectory(dir=work, prefix="inkling-calibration-")
        calibration = (Path(capture_dir.name) if capture_dir else work) / "calibration.safetensors"
        report["calibration"] = run_child(
            [
                str(tool),
                "capture-calibration",
                str(source),
                str(calibration),
                "--text",
                str(calibration_text),
                "--rows",
                str(options["rows"]),
                "--seq-len",
                str(options["sequence"]),
            ],
            work,
            "capture",
        )
        report["calibration"].pop("modules", None)
        save()
        command = [
            str(tool),
            "convert-model",
            str(source),
            str(destination),
            "--calibration",
            str(calibration),
            "--bits",
            str(options["bits"]),
            "--head-bits",
            str(options["head_bits"]),
            "--family",
            CONVERSION[actual["model_type"]],
            "--codebook",
            "mcg",
        ]
        for prefix in exclusions:
            command += ["--exclude", prefix]
        report["conversion"] = run_child(command, work, "convert")
        if report["conversion"].get("status") != "complete":
            raise ValueError("The converter did not report a complete checkpoint")
        if capture_dir:
            capture_dir.cleanup()
            capture_dir = None
        else:
            calibration.unlink()
        checkpoint = run_child(
            [str(tool), "inspect", str(destination), "--summary"], work, "inspect"
        )
        count = checkpoint.get("module_count")
        if (
            checkpoint.get("model_type") != actual["model_type"]
            or type(count) is not int
            or count < 1
        ):
            raise ValueError("Converted checkpoint does not match the source architecture")
        if inspect_local(source)["fingerprint"] != actual["fingerprint"]:
            raise ValueError("Source changed during conversion; output remains unregistered")
        if options["validation"]:
            report["quality"] = validate_quality(
                source, destination, Path(options["validation"]), work, native, tool
            )
        report.update(
            status="complete",
            output_bytes=sum(p.stat().st_size for p in destination.iterdir() if p.is_file()),
        )
        save()
        return report
    except BaseException as error:
        report.update(
            status="interrupted"
            if isinstance(error, (KeyboardInterrupt, InterruptedError))
            else "failed",
            error=str(error),
            traceback=traceback.format_exc(),
        )
        if capture_dir:
            try:
                capture_dir.cleanup()
            except OSError as cleanup_error:
                report["calibration_cleanup_error"] = str(cleanup_error)
        save()
        raise


def publish_job(request: dict) -> dict:
    """Uploads a finished conversion and its card to the user's Hugging Face account.

    The token comes from `HF_TOKEN` (Desktop passes its Keychain item that way) or the
    `hf auth login` store; it is never part of the request, the events or the job record.
    """
    from mlxl3_publish import publish

    folder = Path(request.get("output", "")).expanduser()
    repo = request.get("repo")
    private = request.get("private", True)
    if not isinstance(repo, str) or type(private) is not bool:
        raise ValueError("Publishing needs a repository name and a visibility")
    quality, base_model = None, None
    job_path = request.get("job")
    if job_path:
        job = read_json(Path(job_path))
        if job.get("status") != "complete" or Path(job.get("output", "")) != folder:
            raise ValueError("Publish a completed conversion of this folder")
        quality = job.get("quality") if isinstance(job.get("quality"), dict) else None
        source = job.get("source", {})
        if isinstance(source, dict) and source.get("revision") != "local":
            base_model = source.get("source")
    base_model = request.get("base_model") or base_model

    def progress(text: str, completed: int, total: int) -> None:
        emit("progress", phase="publish", completed=completed, total=total, text=text)

    result = publish(
        folder,
        repo,
        base_model=base_model,
        license_id=request.get("license"),
        quality=quality,
        private=private,
        dry_run=bool(request.get("dry_run", False)),
        progress=progress,
    )
    return result


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "publish":
        # `mlxl3-quantize publish <folder> --repo owner/name ...` (command-line use).
        from mlxl3_publish import main as publish_main

        return publish_main(sys.argv[2:])
    threading.Thread(
        target=watch_parent,
        args=(int(os.environ.get("MLXL3_OWNER_PID", str(os.getppid()))),),
        daemon=True,
    ).start()

    def interrupted(*_):
        raise InterruptedError("Conversion stopped")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        data = sys.stdin.buffer.read(1_000_001)
        if len(data) > 1_000_000:
            raise ValueError("Request too large")
        request = json.loads(data)
        if request.get("operation") == "probe":
            emit("result", result=probe(request["source"]))
        elif request.get("operation") == "convert":
            emit("result", result=convert(request))
        elif request.get("operation") == "publish":
            emit("result", result=publish_job(request))
        else:
            raise ValueError("Unknown quantization operation")
    except BaseException as error:  # noqa: BLE001 - every failure must remain a structured event
        emit("error", text=str(error)[:4000])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
