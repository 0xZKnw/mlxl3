"""CONVERT-QWEN-20261203: quality of engine-converted Qwen3.5 checkpoints.

One held-out passage, every token imposed, next-token labels (the C4b protocol). The
teacher is an independent oracle: `mlx_lm`'s `qwen3_5` text model with the source
weights cast to FP32, run in its own process before any engine process starts. The
engine's own `teacher-logits` (F16 compute) is compared with it, then each student
(`<engine> forward` on an EXL3 checkpoint, one token at a time, the path the studio's
validation uses) is scored against it. One GPU model at a time; any error or gate
failure leaves `status` other than `complete`.

    .venv/bin/python tests/physical_qwen35_quality.py --engine <mlxl3-rs> \
        --source <Qwen3.5 BF16> --passage passage.txt \
        --student converted=<EXL3 dir> --student reference=<EXL3 dir> --output report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "scripts")]
from eval_lfm25_quality import losses, native_logits
from native_json_process import JsonProcess

# Pre-registered (opti.md, CONVERT-QWEN-20261203).
GATE = {"mean_kl_max": 0.05, "delta_nll_max": 0.1}
ENGINE_TEACHER_KL_MAX = 1e-3


def plain(value):
    """NumPy scalars as JSON numbers/booleans."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def tokenize(source: Path, passage: Path) -> list[int]:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    tokens = tokenizer.encode(passage.read_text(encoding="utf-8"), add_special_tokens=True).ids
    if len(tokens) < 25:
        raise ValueError("the passage gives fewer than 25 tokens")
    return [int(t) for t in tokens]


def teacher_process(source: Path, tokens_path: Path, output: Path) -> None:
    """Child process: FP32 `mlx_lm` logits of every input position."""
    import mlx.core as mx
    from mlx_lm import load

    tokens = json.loads(tokens_path.read_text())
    model, _ = load(str(source))
    model.set_dtype(mx.float32)
    logits = model(mx.array(tokens[:-1])[None]).astype(mx.float32)
    mx.eval(logits)
    values = np.array(logits[0], copy=True)
    if values.shape[0] != len(tokens) - 1 or not np.isfinite(values).all():
        raise ValueError("incomplete or non-finite teacher logits")
    np.save(output, values, allow_pickle=False)


def compare(values: np.ndarray, teacher: np.ndarray, labels: list[int]) -> dict:
    if values.shape != teacher.shape or not np.isfinite(values).all():
        raise ValueError("logits shape or finiteness mismatch")
    totals = np.zeros(3, dtype=np.float64)
    matches = 0
    for index, label in enumerate(labels):
        totals += losses(values[index].astype(np.float64), teacher[index].astype(np.float64), label)
        matches += int(np.argmax(values[index]) == np.argmax(teacher[index]))
    count = len(labels)
    return {
        "tokens": count,
        "actual_nll": totals[0] / count,
        "reference_nll": totals[1] / count,
        "delta_nll": (totals[0] - totals[1]) / count,
        "mean_kl": totals[2] / count,
        "argmax_agreement": matches / count,
        "max_abs": float(np.max(np.abs(values.astype(np.float64) - teacher))),
    }


def student(engine: Path, model: Path, tokens: list[int], vocab: int, timeout, log: Path):
    """Imposes `tokens[:-1]` one by one; returns the engine's FP32 logit rows."""
    inputs = tokens[:-1]
    command = [str(engine), "forward", str(model), "--tokens", ",".join(map(str, inputs))]
    deadline = time.monotonic() + timeout
    rows = []
    with log.open("w") as errors, JsonProcess(command, stderr=errors) as process:
        for token in inputs:
            rows.append(native_logits(process.receive(deadline), token, vocab))
        if process.process.wait(timeout=min(30, timeout)) != 0:
            raise RuntimeError("engine forward exited with an error")
        if bytes(process.buffer).strip() or (process.process.stdout.read() or b"").strip():
            raise RuntimeError("engine forward emitted more rows than requested")
    return np.stack(rows)


def gpu_busy() -> bool:
    found = subprocess.run(["pgrep", "-x", "mlxl3-rs"], capture_output=True, check=False)
    return bool(found.stdout.strip())


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--passage", type=Path, required=True)
    parser.add_argument("--student", action="append", default=[], help="name=<EXL3 dir>")
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher-child", nargs=2, type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.teacher_child:
        teacher_process(args.source, *args.teacher_child)
        return 0
    students = []
    for item in args.student:
        name, _, path = item.partition("=")
        if not name or not path:
            parser.error("--student expects name=<EXL3 dir>")
        students.append((name, Path(path)))
    if gpu_busy():
        print("refusing: another mlxl3-rs process holds the GPU", file=sys.stderr)
        return 2
    report: dict = {
        "status": "failed",
        "gates_passed": False,
        "gates": GATE,
        "engine_teacher_kl_max": ENGINE_TEACHER_KL_MAX,
        "engine_sha256": sha256(args.engine),
        "source": str(args.source.resolve()),
        "passage_sha256": sha256(args.passage),
        "students": {},
    }

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2, sort_keys=True, default=plain, allow_nan=False)
        args.output.write_text(text + "\n")

    try:
        tokens = tokenize(args.source, args.passage)
        labels = tokens[1:]
        report["passage_tokens"] = len(tokens)
        config = json.loads((args.source / "config.json").read_text())
        vocab = int(config.get("text_config", config)["vocab_size"])
        with tempfile.TemporaryDirectory(prefix="mlxl3-qwen-quality-") as scratch:
            scratch = Path(scratch)
            (scratch / "tokens.json").write_text(json.dumps(tokens))
            started = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--engine",
                    str(args.engine),
                    "--source",
                    str(args.source),
                    "--passage",
                    str(args.passage),
                    "--output",
                    str(args.output),
                    "--teacher-child",
                    str(scratch / "tokens.json"),
                    str(scratch / "teacher.npy"),
                ],
                check=True,
                timeout=args.timeout,
            )
            report["teacher_seconds"] = time.perf_counter() - started
            teacher = np.load(scratch / "teacher.npy").astype(np.float64)
            if teacher.shape != (len(labels), vocab):
                raise ValueError(f"teacher shape {teacher.shape}, expected {(len(labels), vocab)}")
            report["teacher"] = "mlx_lm qwen3_5, source weights cast to float32"

            # The engine's teacher (F16 compute on the BF16 source) against the oracle.
            engine_teacher = scratch / "engine-teacher.npy"
            started = time.perf_counter()
            summary = subprocess.run(
                [
                    str(args.engine),
                    "teacher-logits",
                    str(args.source),
                    str(engine_teacher),
                    "--text",
                    str(args.passage),
                    "--max-tokens",
                    str(len(tokens)),
                ],
                check=True,
                capture_output=True,
                timeout=args.timeout,
            )
            engine_summary = json.loads(summary.stdout)
            if engine_summary.get("tokens") != tokens:
                raise ValueError("engine teacher tokenization differs from tokenizer.json")
            values = np.load(engine_teacher)
            result = compare(values, teacher, labels)
            result["seconds"] = time.perf_counter() - started
            result["within_tolerance"] = result["mean_kl"] <= ENGINE_TEACHER_KL_MAX
            report["engine_teacher"] = result
            save()

            gates = result["within_tolerance"]
            for name, path in students:
                if gpu_busy():
                    raise RuntimeError("another mlxl3-rs process holds the GPU")
                started = time.perf_counter()
                log = args.output.with_name(f"{args.output.stem}.{name}.stderr.log")
                values = student(args.engine, path, tokens, vocab, args.timeout, log)
                result = compare(values, teacher, labels)
                result["seconds"] = time.perf_counter() - started
                result["model"] = str(path.resolve())
                result["gates_passed"] = (
                    result["mean_kl"] <= GATE["mean_kl_max"]
                    and result["delta_nll"] <= GATE["delta_nll_max"]
                )
                gates &= result["gates_passed"]
                report["students"][name] = result
                save()
        report["gates_passed"] = bool(gates and students)
        report["status"] = "complete" if report["gates_passed"] else "gate_failed"
    except (OSError, ValueError, KeyError, RuntimeError, TimeoutError, ImportError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        print(json.dumps({"status": "failed", "error": report["error"]}))
        return 1
    except subprocess.CalledProcessError as error:
        report["error"] = f"{error.cmd[0]} exited with {error.returncode}: {error.stderr!r}"[:4000]
        save()
        print(json.dumps({"status": "failed", "error": report["error"]}))
        return 1
    save()
    summary = {
        name: {k: r[k] for k in ("mean_kl", "delta_nll", "argmax_agreement")}
        for name, r in report["students"].items()
    }
    print(json.dumps({"status": report["status"], "students": summary}, default=plain))
    return 0 if report["gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
