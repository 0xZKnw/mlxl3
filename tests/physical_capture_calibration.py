"""CONVERT-RUST-20261202 C4a: engine calibration capture against independent oracles.

1. Tokens: `transformers.AutoTokenizer.encode` (special tokens on, as PonyExl3 through
   mlx_lm) doubled like `_load_text_tokens`; the engine reports the SHA-256 of its ids.
2. Activations: a NumPy FP32 forward of LFM3, transcribed from LiquidAI's
   `modeling_lfm3.py` (not from the engine), collecting every linear input.

The engine computes in F16 from BF16 weights, so rows are compared with explicit
tolerances (pre-registered in opti.md), never claimed bit-identical.

    .venv/bin/python tests/physical_capture_calibration.py --engine target/release/mlxl3-rs \
        --source <LFM3 dir> --text <file> --output report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEXT = (
    ROOT / "apps/MLXL3Studio/Vendor/PonyExl3/ponyexl3/convert/calibration_data/wikitext2.txt"
)
# Pre-registered (opti.md, C4a): per module, relative Frobenius error of the rows
# and of the Hessian X^T X / n.
ROW_TOLERANCE = 2e-2
HESSIAN_TOLERANCE = 2e-2
HAD = 128


def safetensors_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(size))
    return header, 8 + size


class Weights:
    """Lazy reads of a source checkpoint's tensors as FP32 (BF16/F16/F32)."""

    def __init__(self, directory: Path):
        self.index: dict[str, tuple[Path, dict, int]] = {}
        for file in sorted(directory.glob("model*.safetensors")):
            header, start = safetensors_header(file)
            for name, info in header.items():
                if name != "__metadata__":
                    self.index[name] = (file, info, start)

    def __contains__(self, name: str) -> bool:
        return name in self.index

    def shape(self, name: str) -> list[int]:
        return self.index[name][1]["shape"]

    def get(self, name: str) -> np.ndarray:
        file, info, start = self.index[name]
        begin, end = info["data_offsets"]
        raw = np.memmap(file, dtype=np.uint8, mode="r", offset=start + begin, shape=(end - begin,))
        if info["dtype"] == "BF16":
            values = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F16":
            values = raw.view(np.float16).astype(np.float32)
        elif info["dtype"] == "F32":
            values = np.array(raw.view(np.float32))
        else:
            raise ValueError(f"{name}: unsupported dtype {info['dtype']}")
        return values.reshape(info["shape"])


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    variance = np.mean(x * x, axis=-1, keepdims=True)
    return weight * (x / np.sqrt(variance + eps))


def rope_inv_freq(params: dict, head_dim: int) -> np.ndarray:
    """`compute_default_rope_parameters`: zero-tail partial rotation."""
    if params.get("rope_type", "default") != "default":
        raise ValueError("only default RoPE is transcribed")
    base = float(params["rope_theta"])
    angles = int(params.get("partial_rotary_factor", 1.0) * head_dim) // 2
    inv = 1.0 / (base ** (np.arange(0, 2 * angles, 2, dtype=np.float32) / head_dim))
    return np.concatenate([inv, np.zeros(head_dim // 2 - angles, dtype=np.float32)]).astype(
        np.float32
    )


def rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def reference_forward(source: Path, tokens: list[int], rows: int) -> dict:
    """NumPy FP32 LFM3 forward; returns the first `rows` inputs of every linear."""
    config = json.loads((source / "config.json").read_text())
    if config["model_type"] != "lfm3":
        raise ValueError("the NumPy reference transcribes LFM3 only")
    weights = Weights(source)
    dim = config["hidden_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config.get("head_dim") or dim // heads
    eps = float(config["norm_eps"])
    window = int(config["sliding_window"])
    sandwich = bool(config.get("use_sandwich_norm"))
    steps = len(tokens)
    positions = np.arange(steps, dtype=np.float32)
    captured: dict[str, np.ndarray] = {}

    def linear(name: str, x: np.ndarray) -> np.ndarray:
        captured[name] = np.ascontiguousarray(x[:rows])
        return x @ weights.get(f"{name}.weight").T

    def norm(name: str, x: np.ndarray) -> np.ndarray:
        return rms_norm(x, weights.get(f"{name}.weight"), eps)

    embed = weights.get("model.embed_tokens.weight")
    x = embed[np.asarray(tokens)].astype(np.float32)
    query = np.arange(steps)[:, None]
    key = np.arange(steps)[None, :]
    for index, kind in enumerate(config["layer_types"]):
        prefix = f"model.layers.{index}"
        normed = norm(f"{prefix}.operator_norm", x)
        if kind == "conv":
            bcx = linear(f"{prefix}.conv.in_proj", normed)
            b, c, xx = bcx[:, :dim], bcx[:, dim : 2 * dim], bcx[:, 2 * dim :]
            bx = b * xx
            kernel = weights.get(f"{prefix}.conv.conv.weight")[:, 0, :]  # [D, K]
            width = kernel.shape[1]
            padded = np.concatenate([np.zeros((width - 1, dim), np.float32), bx], axis=0)
            conv = np.zeros_like(bx)
            for k in range(width):
                conv += padded[k : k + steps] * kernel[:, k]
            if config.get("conv_bias"):
                conv += weights.get(f"{prefix}.conv.conv.bias")
            mixed = linear(f"{prefix}.conv.out_proj", c * conv)
        else:
            attn = f"{prefix}.self_attn"
            q = linear(f"{attn}.q_proj", normed).reshape(steps, heads, head_dim)
            k = linear(f"{attn}.k_proj", normed).reshape(steps, kv_heads, head_dim)
            v = linear(f"{attn}.v_proj", normed).reshape(steps, kv_heads, head_dim)
            q = rms_norm(q, weights.get(f"{attn}.q_norm.weight"), eps)
            k = rms_norm(k, weights.get(f"{attn}.k_norm.weight"), eps)
            inv = rope_inv_freq(config["rope_parameters"][kind], head_dim)
            freqs = positions[:, None] * inv[None, :]
            emb = np.concatenate([freqs, freqs], axis=-1)
            cos, sin = np.cos(emb)[:, None, :], np.sin(emb)[:, None, :]
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            allowed = key <= query
            if kind == "sliding_attention":
                allowed &= (query - key) < window
            group = heads // kv_heads
            out = np.empty((steps, heads, head_dim), np.float32)
            for h in range(heads):
                scores = (q[:, h, :] @ k[:, h // group, :].T) * head_dim**-0.5
                scores = np.where(allowed, scores, -np.inf)
                scores -= scores.max(axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs /= probs.sum(axis=-1, keepdims=True)
                out[:, h, :] = probs @ v[:, h // group, :]
            gate = 1.0 / (1.0 + np.exp(-linear(f"{attn}.gate_proj", normed)))
            mixed = linear(f"{attn}.o_proj", (out * gate[:, :, None]).reshape(steps, -1))
        if sandwich:
            mixed = norm(f"{prefix}.post_operator_norm", mixed)
        h = x + mixed
        normed = norm(f"{prefix}.ffn_norm", h)
        w1 = linear(f"{prefix}.feed_forward.w1", normed)
        w3 = linear(f"{prefix}.feed_forward.w3", normed)
        activated = w1 / (1.0 + np.exp(-w1)) * w3
        output = linear(f"{prefix}.feed_forward.w2", activated)
        if sandwich:
            output = norm(f"{prefix}.post_ffn_norm", output)
        x = h + output
    hidden = norm("model.embedding_norm", x)
    if "lm_head.weight" in weights:
        captured["lm_head"] = np.ascontiguousarray(hidden[:rows])
        raw = hidden @ weights.get("lm_head.weight").T
    else:
        raw = hidden @ embed.T
    logits = raw.astype(np.float64)
    logits -= logits.max(axis=-1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    targets = np.asarray(tokens[1:])
    loss = float(-log_probs[np.arange(steps - 1), targets].mean())
    return {
        "captured": captured,
        "loss": loss,
        "perplexity": math.exp(loss),
        "logits": raw.astype(np.float32),
    }


def oracle_tokens(source: Path, text: Path, min_tokens: int) -> tuple[list[int], int]:
    from transformers import AutoTokenizer

    # The tokenizer is a plain fast tokenizer; the checkpoint's Python code is never run.
    tokenizer = AutoTokenizer.from_pretrained(str(source), trust_remote_code=False)
    ids = [int(x) for x in tokenizer.encode(text.read_text(encoding="utf-8"))]
    encoded = len(ids)
    if not ids:
        raise ValueError("empty tokenization")
    while len(ids) < min_tokens:
        ids.extend(ids)
    return ids, encoded


def convert_model_modules(weights: Weights) -> list[str]:
    """`convert-model --family lfm2` discovery, written independently from the spec."""
    lfm = (".feed_forward.w1", ".feed_forward.w2", ".feed_forward.w3", ".conv.in_proj")
    lfm += (".conv.out_proj",)
    out = []
    for name in weights.index:
        if not name.endswith(".weight") or "mtp" in name.split("."):
            continue
        key = name.removesuffix(".weight")
        shape = weights.shape(name)
        if len(shape) != 2:
            continue
        head = key in ("lm_head", "head")
        generic = head or (
            ".embed_" not in key
            and not key.endswith(".mlp.gate")
            and not key.endswith(".attention.kv_b_proj")
            and (
                ".experts." in key
                or any(p in key for p in (".self_attn.", ".attention.", ".mlp.", ".linear_attn."))
            )
        )
        lfm_match = key.startswith("model.layers.") and any(key.endswith(s) for s in lfm)
        if (generic or lfm_match) and shape[0] % HAD == 0 and shape[1] % HAD == 0:
            out.append(key)
    return sorted(out)


def read_capture(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    header, start = safetensors_header(path)
    data = path.read_bytes()
    arrays = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "F16" or len(info["shape"]) != 2:
            raise ValueError(f"{name}: expected 2D F16, got {info}")
        begin, end = info["data_offsets"]
        values = np.frombuffer(data[start + begin : start + end], dtype=np.float16)
        arrays[name] = values.reshape(info["shape"]).astype(np.float32)
    return arrays, header.get("__metadata__", {})


def compare(engine: np.ndarray, reference: np.ndarray) -> dict:
    reference = reference.astype(np.float64)
    engine = engine.astype(np.float64)
    norm = np.linalg.norm(reference)
    row_rel = float(np.linalg.norm(engine - reference) / norm) if norm else math.inf
    dots = np.sum(engine * reference, axis=1)
    norms = np.linalg.norm(engine, axis=1) * np.linalg.norm(reference, axis=1)
    cosine = float(np.min(np.where(norms > 0, dots / np.maximum(norms, 1e-300), 1.0)))
    h_ref = reference.T @ reference / reference.shape[0]
    h_eng = engine.T @ engine / engine.shape[0]
    h_norm = np.linalg.norm(h_ref)
    hessian_rel = float(np.linalg.norm(h_eng - h_ref) / h_norm) if h_norm else math.inf
    return {"row_rel": row_rel, "min_row_cosine": cosine, "hessian_rel": hessian_rel}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    running = subprocess.run(["pgrep", "-x", "mlxl3-rs"], capture_output=True, check=False)
    if running.stdout.strip():
        print("refusing: another mlxl3-rs process holds the GPU", file=sys.stderr)
        return 2
    report: dict = {
        "status": "failed",
        "within_tolerance": False,
        "engine": str(args.engine),
        "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(),
        "source": str(args.source.resolve()),
        "text": str(args.text),
        "text_sha256": hashlib.sha256(args.text.read_bytes()).hexdigest(),
        "rows": args.rows,
        "seq_len": args.seq_len,
        "tolerances": {"row_rel": ROW_TOLERANCE, "hessian_rel": HESSIAN_TOLERANCE},
    }

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    try:
        with tempfile.TemporaryDirectory(prefix="c4a-") as work:
            capture = Path(work) / "calibration.safetensors"
            started = time.perf_counter()
            process = subprocess.run(
                [
                    str(args.engine),
                    "capture-calibration",
                    str(args.source),
                    str(capture),
                    "--text",
                    str(args.text),
                    "--rows",
                    str(args.rows),
                    "--seq-len",
                    str(args.seq_len),
                    "--max-seqs",
                    "1",
                ],
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
            report["engine_seconds"] = time.perf_counter() - started
            report["engine_returncode"] = process.returncode
            report["engine_stderr_tail"] = process.stderr[-2000:]
            if process.returncode != 0:
                raise RuntimeError(f"engine failed: {process.stderr[-800:]}")
            summary = json.loads(process.stdout.strip().splitlines()[-1])
            report["engine_summary"] = {k: v for k, v in summary.items() if k != "modules"}
            arrays, metadata = read_capture(capture)
            report["capture_metadata"] = metadata

        min_tokens = max(args.seq_len, args.rows)
        ids, encoded = oracle_tokens(args.source, args.text, min_tokens)
        digest = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()
        tokens_equal = (
            digest == summary["token_sha256"]
            and len(ids) == summary["tokens"]
            and encoded == summary["encoded_tokens"]
        )
        report["tokens"] = {
            "equal": tokens_equal,
            "oracle_count": len(ids),
            "oracle_encoded": encoded,
            "oracle_sha256": digest,
            "first": ids[:4],
        }

        weights = Weights(args.source)
        expected = convert_model_modules(weights)
        missing = sorted(set(expected) - set(arrays))
        report["coverage"] = {
            "convert_model_modules": len(expected),
            "captured": len(arrays),
            "missing": missing,
        }

        started = time.perf_counter()
        reference = reference_forward(args.source, ids[: args.seq_len], args.rows)
        report["reference_seconds"] = time.perf_counter() - started
        report["reference_loss"] = reference["loss"]
        report["reference_perplexity"] = reference["perplexity"]
        ref_arrays = reference["captured"]
        modules = {}
        failures = []
        for key in sorted(set(arrays) | set(ref_arrays)):
            if key not in arrays or key not in ref_arrays:
                failures.append(f"{key}: present on one side only")
                continue
            engine_rows, ref_rows = arrays[key], ref_arrays[key]
            if engine_rows.shape != ref_rows.shape:
                failures.append(f"{key}: shape {engine_rows.shape} != {ref_rows.shape}")
                continue
            if not np.isfinite(engine_rows).all():
                failures.append(f"{key}: non-finite engine rows")
                continue
            metrics = compare(engine_rows, ref_rows)
            modules[key] = metrics
            if not (
                metrics["row_rel"] <= ROW_TOLERANCE and metrics["hessian_rel"] <= HESSIAN_TOLERANCE
            ):
                failures.append(f"{key}: {metrics}")
        report["modules"] = modules
        report["worst"] = {
            metric: max(modules.items(), key=lambda kv: kv[1][metric])
            for metric in ("row_rel", "hessian_rel")
        } | {"min_row_cosine": min(modules.items(), key=lambda kv: kv[1]["min_row_cosine"])}
        report["failures"] = failures
        sane = reference["perplexity"] < 50
        report["reference_sane"] = sane
        ok = tokens_equal and not missing and not failures and sane and len(modules) > 0
        report["within_tolerance"] = ok
        report["status"] = "complete" if ok else "diverged"
    except (  # saved with an explicit failed state
        OSError,
        ValueError,
        KeyError,
        IndexError,
        RuntimeError,
        subprocess.SubprocessError,
        ImportError,
    ) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        print(json.dumps({"status": "failed", "error": report["error"]}))
        return 1
    save()
    print(
        json.dumps(
            {
                "status": report["status"],
                "within_tolerance": report["within_tolerance"],
                "tokens_equal": report["tokens"]["equal"],
                "modules": len(report["modules"]),
                "failures": len(report["failures"]),
                "worst_row_rel": report["worst"]["row_rel"][1]["row_rel"],
                "worst_hessian_rel": report["worst"]["hessian_rel"][1]["hessian_rel"],
                "reference_perplexity": report["reference_perplexity"],
            }
        )
    )
    return 0 if report["within_tolerance"] else 1


if __name__ == "__main__":
    sys.exit(main())
