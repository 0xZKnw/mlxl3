"""CONVERT-RUST-20261202 C4b: quality of an engine-converted LFM3 against the FP32 source.

Follows the published `0xzknw/LFM3-1.7B-EXL3` validation protocol (one passage, every
token imposed, next-token labels): the teacher is the NumPy FP32 transcription of
`modeling_lfm3.py` (tests/physical_capture_calibration.py); the student is the engine's
`forward` command on the converted checkpoint, the path the studio's validation uses.
Only one GPU model is loaded (the student); the teacher runs on CPU first.

    .venv/bin/python tests/physical_lfm3_quality.py --engine target/release/mlxl3-rs \
        --source <LFM3 source> --model <converted> --passage passage.txt --output report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "benchmarks"), str(ROOT / "scripts")]
from eval_lfm25_quality import losses, native_logits
from native_json_process import JsonProcess
from physical_capture_calibration import reference_forward

# Pre-registered (opti.md, C4b).
PUBLISHED_REFERENCE_NLL = 2.8681856301367263
REFERENCE_NLL_TOLERANCE = 0.01
GATE = {"mean_kl_max": 0.05, "delta_nll_max": 0.1}
PUBLISHED_449 = {"mean_kl": 0.01894990911806944, "argmax_agreement": 0.9158316633266533}
PUBLISHED_449 |= {"delta_nll": 0.006094698484932604}


def plain(value):
    """NumPy scalars (float64, bool_) as JSON numbers/booleans."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def student(engine, model, tokens, teacher, timeout, stderr: Path):
    """Imposes `tokens[:-1]` one by one and scores each next-token label."""
    inputs, labels = tokens[:-1], tokens[1:]
    command = [str(engine), "forward", str(model), "--tokens", ",".join(map(str, inputs))]
    deadline = time.monotonic() + timeout
    totals = np.zeros(3, dtype=np.float64)
    matches = 0
    max_abs = 0.0
    with stderr.open("w") as errors, JsonProcess(command, stderr=errors) as process:
        for index, token in enumerate(inputs):
            values = native_logits(process.receive(deadline), token, teacher.shape[1])
            reference = teacher[index].astype(np.float64)
            totals += losses(values, reference, labels[index])
            matches += int(np.argmax(values) == np.argmax(reference))
            max_abs = max(max_abs, float(np.max(np.abs(values - reference))))
        if process.process.wait(timeout=min(30, timeout)) != 0:
            raise RuntimeError("engine forward exited with an error")
        if bytes(process.buffer).strip() or (process.process.stdout.read() or b"").strip():
            raise RuntimeError("engine forward emitted more rows than requested")
    count = len(inputs)
    return {
        "tokens": count,
        "actual_nll": totals[0] / count,
        "reference_nll": totals[1] / count,
        "mean_kl": totals[2] / count,
        "argmax_agreement": matches / count,
        "max_abs": max_abs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--passage", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher-out", type=Path, help="also save the FP32 teacher logits (.npy)")
    args = parser.parse_args()
    if subprocess.run(["pgrep", "-x", "mlxl3-rs"], capture_output=True, check=False).stdout:
        print("refusing: another mlxl3-rs process holds the GPU", file=sys.stderr)
        return 2
    report: dict = {
        "status": "failed",
        "gates_passed": False,
        "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(),
        "source": str(args.source.resolve()),
        "model": str(args.model.resolve()),
        "passage_sha256": hashlib.sha256(args.passage.read_bytes()).hexdigest(),
        "gates": GATE,
        "published_4_49": PUBLISHED_449,
    }

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2, sort_keys=True, default=plain, allow_nan=False)
        args.output.write_text(text + "\n")

    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.source), trust_remote_code=False)
        tokens = [int(t) for t in tokenizer.encode(args.passage.read_text(encoding="utf-8"))]
        report["passage_tokens"] = len(tokens)
        started = time.perf_counter()
        teacher = reference_forward(args.source, tokens, 1)
        report["teacher_seconds"] = time.perf_counter() - started
        logits = teacher["logits"]
        if logits.shape[0] != len(tokens) or not np.isfinite(logits).all():
            raise ValueError("incomplete or non-finite teacher logits")
        if args.teacher_out:
            np.save(args.teacher_out, logits, allow_pickle=False)
            report["teacher_out"] = str(args.teacher_out)
        started = time.perf_counter()
        log = args.output.with_suffix(".stderr.log")
        result = student(args.engine, args.model, tokens, logits, args.timeout, log)
        report["student_seconds"] = time.perf_counter() - started
        result["delta_nll"] = result["actual_nll"] - result["reference_nll"]
        report["result"] = result
        reference_ok = (
            abs(result["reference_nll"] - PUBLISHED_REFERENCE_NLL) <= REFERENCE_NLL_TOLERANCE
        )
        report["reference_matches_published"] = reference_ok
        gates = (
            result["mean_kl"] <= GATE["mean_kl_max"]
            and result["delta_nll"] <= GATE["delta_nll_max"]
        )
        report["gates_passed"] = gates
        report["versus_published_4_49"] = {
            key: result[key] - PUBLISHED_449[key] for key in PUBLISHED_449
        }
        report["status"] = "complete" if gates else "gate_failed"
    except (OSError, ValueError, KeyError, RuntimeError, TimeoutError, ImportError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        print(json.dumps({"status": "failed", "error": report["error"]}))
        return 1
    save()
    print(json.dumps({"status": report["status"], **report["result"]}, default=plain))
    return 0 if report["gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
