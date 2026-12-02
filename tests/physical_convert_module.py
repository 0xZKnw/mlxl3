"""Bitwise parity of the engine's whole-module quantization against PonyExl3.

Physical Metal test: run alone on the GPU. The oracle is the maintained converter
function that measures and emits a module (`ldlq_quantize_layer`), called unchanged
with its `native` search backend and a stub fixture; the engine runs `quantize-module`
in one process. MLX must stay unimported on both sides.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "apps/MLXL3Studio/Vendor/PonyExl3")]
# inputs, outputs, activation rows, k, codebook
CASES = {
    "smoke": [(128, 256, 300, 4, 1), (256, 128, 150, 3, 0)],
    "full": [
        (128, 256, 300, 4, 1),
        (256, 128, 150, 3, 0),
        (384, 512, 400, 2, 1),
        (256, 256, 250, 8, 1),
        (128, 384, 200, 6, 2),
        (1024, 512, 2100, 5, 1),
        (2048, 1536, 2100, 4, 1),
    ],
}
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


def oracle(public, acts, k, cb):
    """`ldlq_quantize_layer`, the function the converter measures and emits with."""
    from types import SimpleNamespace

    from ponyexl3.convert import direct, hessian
    from ponyexl3.ref.codebook import CodebookMode

    rows, cols = public.shape
    # The converter reads a `[outputs, inputs]` tensor and works on its transposed view.
    direct.read_source_public_matrix = lambda *_: np.ascontiguousarray(public.T).T
    layer = SimpleNamespace(in_features=rows, out_features=cols, k=k, mcg=cb == 1, mul1=cb == 2)
    hessian.build_layer_fixture = lambda *_, activations: SimpleNamespace(
        source=None,
        oracle=SimpleNamespace(layer=layer, cb=CodebookMode(cb)),
        activations=activations.astype(np.float32),
    )
    started = time.perf_counter()
    result = hessian.ldlq_quantize_layer(
        None,
        None,
        "module",
        search_backend="native",
        scale_mode="computed",
        calibration_activations=acts,
        quant_bits=k,
        compare_oracle=False,
        fast_metrics=False,
        compute_proxy=False,
    )
    elapsed = time.perf_counter() - started
    if "mlx.core" in sys.modules:
        raise RuntimeError("the native oracle imported MLX")
    if result.stats.get("native_ldlq_matrix") is not True:
        raise RuntimeError("the oracle did not use the whole-matrix native loop")
    return (
        {
            "suh": np.asarray(result.layer.suh, np.float32),
            "svh": np.asarray(result.layer.svh, np.float32),
            "packed": np.asarray(result.layer.trellis, np.uint16),
        },
        {key: float(result.stats[key]) for key in STATS},
        elapsed,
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
    parser.add_argument("--set", choices=sorted(CASES), default="smoke")
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()
    binary = args.engine.resolve(strict=True)
    if args.output.exists():
        parser.error("--output already exists")
    os.environ["MLXL3_NATIVE_ENGINE"] = str(binary)
    report = {
        "schema": 1,
        "status": "failed",
        "parity": False,
        "set": args.set,
        "numpy": np.__version__,
        "engine_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "cases": [],
    }
    try:
        parity = True
        for number, case in enumerate(CASES[args.set]):
            _rows, _cols, _act_rows, k, cb = case
            public, acts = inputs(case, 20261202 + number)
            expected, expected_scalars, oracle_seconds = oracle(public, acts, k, cb)
            actual, actual_scalars, engine_seconds = engine(
                binary, public, acts, k, cb, args.timeout
            )
            different = {}
            for name in NAMES:
                a, b = expected[name], actual[name]
                if a.shape != b.shape or a.size == 0:
                    raise RuntimeError(f"{name} has an unexpected shape")
                if a.dtype.kind == "f" and not (np.isfinite(a).all() and np.isfinite(b).all()):
                    raise RuntimeError(f"nonfinite {name}")
                width = np.uint32 if a.dtype.kind == "f" else np.uint16
                different[name] = int(np.count_nonzero(a.view(width) != b.view(width)))
            scalars = {
                key: [expected_scalars[key], actual_scalars[key]] for key in expected_scalars
            }
            equal = not any(different.values()) and all(a == b for a, b in scalars.values())
            parity &= equal
            report["cases"].append(
                {
                    "case": list(case),
                    "values": {name: int(expected[name].size) for name in NAMES},
                    "different": different,
                    "scalars": scalars,
                    "equal": equal,
                    "seconds": {"oracle": oracle_seconds, "engine_process": engine_seconds},
                    "packed_sha256": hashlib.sha256(actual["packed"].tobytes()).hexdigest(),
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
