"""Bitwise parity of the engine's whole-module quantization against PonyExl3.

Physical Metal test: run alone on the GPU. The oracle is the maintained converter
called unchanged with its `native` search backend; the engine runs `quantize-module`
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
NAMES = ("suh", "svh", "packed", "reconstructed")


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
    return np.ascontiguousarray(public), np.ascontiguousarray(acts, dtype=np.float32)


def oracle(public, acts, k, cb):
    from ponyexl3.convert import direct, hessian
    from ponyexl3.ref.codebook import CodebookMode

    direct.read_source_public_matrix = lambda *_: public.copy()
    started = time.perf_counter()
    basis = direct.prepare_layer_quantization_basis(
        None,
        None,
        None,
        CodebookMode(cb),
        scale_mode="computed",
        search_backend="native",
        quant_bits=k,
    )
    inner, _ = hessian._public_activations_to_inner_for_backend(
        acts, basis.suh, search_backend="native"
    )
    prepared, _ = hessian._prepare_activation_hessian(inner, sigma_reg=0.025, hessian_shrinkage=0.0)
    ldl = hessian.block_ldl(prepared.hessian, block_size=16, sigma_reg=0.025)
    result = hessian.ldlq_inner_matrix(
        basis.target_inner,
        ldl.l,
        k=k,
        cb=CodebookMode(cb),
        search_backend="native",
        collect_states=False,
        compute_proxy=False,
    )
    elapsed = time.perf_counter() - started
    if "mlx.core" in sys.modules:
        raise RuntimeError("the native oracle imported MLX")
    stats = basis.stats
    return (
        {
            "suh": np.asarray(basis.suh, np.float32),
            "svh": np.asarray(basis.svh, np.float32),
            "packed": np.asarray(result.packed, np.uint16),
            "reconstructed": np.asarray(result.reconstructed, np.float32),
        },
        {
            "scale": stats["regularize_g_scale"],
            "mse": stats["regularize_g_scale_mse"],
            "evaluations": int(stats["regularize_g_scale_evals"]),
            "zero_out_scales": int(stats["regularize_zero_out_scales"]),
            "zero_in_scales": int(stats["regularize_zero_in_scales"]),
            "hessian_diag_mean": prepared.diag_mean,
            "ldl_retries": ldl.retries,
        },
        elapsed,
    )


def engine(binary, public, acts, k, cb, timeout):
    rows, cols = public.shape
    with tempfile.TemporaryDirectory(prefix="mlxl3-module-") as directory:
        root = Path(directory)
        public.astype("<f4").tofile(root / "public.f32")
        acts.astype("<f4").tofile(root / "acts.f32")
        command = [str(binary), "quantize-module", "public.f32", "acts.f32", "out"]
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
        search = report["global_scale"]
        return (
            {
                "suh": np.fromfile(out / "suh.f32", "<f4"),
                "svh": np.fromfile(out / "svh.f32", "<f4"),
                "packed": np.fromfile(out / "packed.u16", "<u2").reshape(
                    rows // 16, cols // 16, 16 * k
                ),
                "reconstructed": np.fromfile(out / "reconstructed.f32", "<f4").reshape(rows, cols),
            },
            {
                "scale": search["scale"],
                "mse": search["mse"],
                "evaluations": search["evaluations"],
                "zero_out_scales": report["zero_out_scales"],
                "zero_in_scales": report["zero_in_scales"],
                "hessian_diag_mean": report["hessian_diag_mean"],
                "ldl_retries": report["ldl_retries"],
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
