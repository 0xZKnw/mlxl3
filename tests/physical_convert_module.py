"""Bitwise check of the engine's whole-module quantization against frozen digests.

Physical Metal test: run alone on the GPU. The expectations in
`tests/fixtures/native-converter/golden.json` are the digests of what PonyExl3
8e7fa6b's `ldlq_quantize_layer` (the function its converter measures and emits
with) produced on the same inputs, recorded in a run where the engine's
`quantize-module` matched it bit for bit (opti.md, CONVERT-INDEP-20261208).
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from converter_golden import array_digest, load

# inputs, outputs, activation rows, k, codebook; the seed is 20261202 + index.
CASES = [
    (128, 256, 300, 4, 1),
    (256, 128, 150, 3, 0),
    (384, 512, 400, 2, 1),
    (256, 256, 250, 8, 1),
    (128, 384, 200, 6, 2),
    (1024, 512, 2100, 5, 1),
    (2048, 1536, 2100, 4, 1),
]
SETS = {"smoke": [0, 1], "full": list(range(len(CASES)))}
NAMES = ("suh", "svh", "packed")


def inputs(case, seed):
    rows, cols, act_rows, *_ = case
    rng = np.random.default_rng(seed)
    public = rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(0.05)
    public[:, 5] = 0
    public[3] *= np.float32(25)
    mix = rng.standard_normal((rows, rows), dtype=np.float32) / np.float32(np.sqrt(rows))
    acts = rng.standard_normal((act_rows, rows), dtype=np.float32) @ (
        np.eye(rows, dtype=np.float32) + np.float32(0.35) * mix
    )
    # Calibration rows are captured in FP16.
    return np.ascontiguousarray(public), np.ascontiguousarray(acts, dtype=np.float16)


STATS = (
    "regularize_g_scale",
    "regularize_g_scale_mse",
    "regularize_g_scale_evals",
    "regularize_zero_out_scales",
    "regularize_zero_in_scales",
    "hessian_diag_mean",
    "ldl_retries",
    "public_mse",
    "public_rel_rms",
    "output_mse",
    "output_rel_rms",
)


def engine(binary, public, acts, k, cb, timeout):
    rows, cols = public.shape
    with tempfile.TemporaryDirectory(prefix="mlxl3-module-") as directory:
        root = Path(directory)
        np.ascontiguousarray(public.T, dtype="<f4").tofile(root / "source.f32")
        acts.astype("<f4").tofile(root / "acts.f32")
        command = [str(binary), "quantize-module", "source.f32", "acts.f32", "out", "--metrics"]
        for name, value in [
            ("inputs", rows),
            ("outputs", cols),
            ("activation-rows", acts.shape[0]),
            ("k", k),
            ("codebook", cb),
        ]:
            command += [f"--{name}", str(value)]
        started = time.perf_counter()
        process = subprocess.run(
            command, cwd=root, capture_output=True, text=True, timeout=timeout, check=False
        )
        elapsed = time.perf_counter() - started
        if process.returncode != 0:
            raise RuntimeError(f"engine failed: {process.stderr[-1000:]}")
        report = json.loads(process.stdout)
        out = root / "out"
        words = rows // 16 * (cols // 16) * 16 * k
        sizes = {
            "suh.f32": rows * 4,
            "svh.f32": cols * 4,
            "reconstructed.f32": rows * cols * 4,
            "packed.u16": words * 2,
        }
        if (
            report != json.loads((out / "report.json").read_text())
            or report["status"] != "complete"
            or (report["inputs"], report["outputs"], report["k"], report["codebook"])
            != (rows, cols, k, cb)
            or report["packed_words"] != words
            or {p.name: p.stat().st_size for p in out.iterdir() if p.name != "report.json"} != sizes
        ):
            raise RuntimeError("incomplete or foreign module report")
        search, stats = report["global_scale"], report["stats"]
        return (
            {
                "suh": np.fromfile(out / "suh.f32", "<f4"),
                "svh": np.fromfile(out / "svh.f32", "<f4"),
                "packed": np.fromfile(out / "packed.u16", "<u2").reshape(
                    rows // 16, cols // 16, 16 * k
                ),
            },
            {
                "regularize_g_scale": search["scale"],
                "regularize_g_scale_mse": search["mse"],
                "regularize_g_scale_evals": float(search["evaluations"]),
                "regularize_zero_out_scales": float(report["zero_out_scales"]),
                "regularize_zero_in_scales": float(report["zero_in_scales"]),
                "hessian_diag_mean": report["hessian_diag_mean"],
                "ldl_retries": float(report["ldl_retries"]),
                **{key: stats[key] for key in STATS[7:]},
            },
            elapsed,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", choices=sorted(SETS), default="smoke")
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()
    binary = args.engine.resolve(strict=True)
    if args.output.exists():
        parser.error("--output already exists")
    busy = subprocess.run(["pgrep", "-x", "mlxl3-rs"], capture_output=True, text=True, check=False)
    if busy.stdout.strip():
        parser.error(f"another mlxl3-rs process is running: {busy.stdout.split()}")
    report = {
        "schema": 2,
        "status": "failed",
        "parity": False,
        "set": args.set,
        "oracle": "frozen PonyExl3 8e7fa6b digests",
        "numpy": np.__version__,
        "engine_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "cases": [],
    }
    try:
        golden = load("module")
        parity = True
        for number in SETS[args.set]:
            case = CASES[number]
            frozen = golden[str(number)]
            if frozen["case"] != list(case) or frozen["seed"] != 20261202 + number:
                raise RuntimeError(f"case {number} does not match its frozen expectation")
            _rows, _cols, _act_rows, k, cb = case
            public, acts = inputs(case, 20261202 + number)
            if [array_digest(public), array_digest(acts)] != frozen["inputs"]:
                raise RuntimeError(f"case {number}: inputs differ from the frozen run")
            actual, actual_scalars, engine_seconds = engine(
                binary, public, acts, k, cb, args.timeout
            )
            different = [name for name in NAMES if array_digest(actual[name]) != frozen[name]]
            expected_scalars = frozen["scalars"]
            if sorted(expected_scalars) != sorted(actual_scalars):
                raise RuntimeError("the engine report lacks a frozen statistic")
            scalars = {
                key: [expected_scalars[key], actual_scalars[key]] for key in expected_scalars
            }
            equal = not different and all(a == b for a, b in scalars.values())
            parity &= equal
            report["cases"].append(
                {
                    "case": list(case),
                    "values": {name: int(actual[name].size) for name in NAMES},
                    "different": different,
                    "scalars": scalars,
                    "equal": equal,
                    "seconds": {"engine_process": engine_seconds},
                    "packed_sha256": array_digest(actual["packed"])["sha256"],
                }
            )
        report["parity"] = parity
        report["status"] = "complete" if parity else "diverged"
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "parity")}))
    if not report["parity"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
