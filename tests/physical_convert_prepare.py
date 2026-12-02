"""Bitwise parity of the engine's Hessian/LDL preparation against the NumPy converter.

CPU only (Accelerate on both sides), no GPU. The oracle is the maintained converter
code called unchanged; the engine runs `prepare-ldl` in its own process.
"""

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
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "apps/MLXL3Studio/Vendor/PonyExl3")]
# rows, features, sigma_reg, shrinkage, kind
CASES = {
    "smoke": [(300, 128, 0.025, 0.0, "plain"), (64, 128, 1e-7, 0.0, "deficient")],
    "full": [
        (300, 128, 0.025, 0.0, "plain"),
        (1000, 256, 0.025, 0.0, "dead"),
        (700, 384, 0.025, 0.3, "plain"),
        (2049, 1024, 0.025, 0.0, "plain"),
        (4096, 2048, 0.025, 0.0, "dead"),
        (64, 128, 0.025, 0.0, "deficient"),
        (64, 128, 1e-7, 0.0, "deficient"),
        (64, 128, 3e-8, 0.0, "deficient"),
        (200, 512, 1e-7, 0.5, "deficient"),
        (3, 32, 0.025, 1.0, "plain"),
        (9000, 7680, 0.025, 0.0, "plain"),
    ],
}


def activations(rows, features, kind, seed):
    rng = np.random.default_rng(seed)
    mix = rng.standard_normal((features, features), dtype=np.float32) / np.float32(
        np.sqrt(features)
    )
    x = rng.standard_normal((rows, features), dtype=np.float32) @ (
        np.eye(features, dtype=np.float32) + np.float32(0.35) * mix
    )
    x[:, features // 3] *= np.float32(30)
    if kind == "dead":
        x[:, [0, 17, features - 1]] = 0
    return np.ascontiguousarray(x, dtype=np.float32)


def oracle(x, sigma, shrinkage):
    from ponyexl3.convert import hessian

    started = time.perf_counter()
    try:
        prepared, _ = hessian._prepare_activation_hessian(
            x, sigma_reg=sigma, hessian_shrinkage=shrinkage
        )
        ldl = hessian.block_ldl(prepared.hessian, block_size=16, sigma_reg=sigma)
    except np.linalg.LinAlgError:
        return None, time.perf_counter() - started
    return {
        "hessian": ldl.hessian,
        "factor": ldl.l,
        "diag_mean": prepared.diag_mean,
        "dead": int(prepared.dead.sum()),
        "retries": ldl.retries,
    }, time.perf_counter() - started


def engine(binary, x, sigma, shrinkage, timeout):
    rows, features = x.shape
    with tempfile.TemporaryDirectory(prefix="mlxl3-prepare-") as directory:
        root = Path(directory)
        x.astype("<f4").tofile(root / "x.f32")
        started = time.perf_counter()
        process = subprocess.run(
            [
                str(binary),
                "prepare-ldl",
                str(root / "x.f32"),
                str(root / "out"),
                "--rows",
                str(rows),
                "--features",
                str(features),
                "--sigma-reg",
                repr(sigma),
                "--hessian-shrinkage",
                repr(shrinkage),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        elapsed = time.perf_counter() - started
        if process.returncode != 0:
            if (root / "out").exists():
                raise RuntimeError("a failed preparation left an output directory")
            return None, elapsed, process.stderr[-300:]
        report = json.loads(process.stdout)
        if report != json.loads((root / "out/report.json").read_text()):
            raise RuntimeError("printed and published reports differ")
        if (
            report["status"] != "complete"
            or (report["rows"], report["features"]) != (rows, features)
            or report["values"] != features * features
            or {p.name for p in (root / "out").iterdir()}
            != {"report.json", "hessian.f32", "factor.f32"}
        ):
            raise RuntimeError("incomplete or foreign preparation report")
        result = {
            name: np.fromfile(root / f"out/{name}.f32", dtype="<f4").reshape(features, features)
            for name in ("hessian", "factor")
        }
        result.update({k: report[k] for k in ("diag_mean", "dead", "retries")})
        return result, elapsed, ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", choices=sorted(CASES), default="smoke")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    binary = args.engine.resolve(strict=True)
    if args.output.exists():
        parser.error("--output already exists")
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
            rows, features, sigma, shrinkage, kind = case
            x = activations(rows, features, kind, 20261202 + number)
            expected, numpy_seconds = oracle(x, sigma, shrinkage)
            actual, engine_seconds, error = engine(binary, x, sigma, shrinkage, args.timeout)
            entry = {
                "case": list(case),
                "seconds": {"numpy": numpy_seconds, "engine_process": engine_seconds},
            }
            report["cases"].append(entry)
            if expected is None or actual is None:
                # Both sides must refuse the same non-positive-definite Hessian.
                entry["outcome"] = "rejected"
                entry["engine_error"] = error
                entry["equal"] = expected is None and actual is None
            else:
                different = {}
                for name in ("hessian", "factor"):
                    a, b = expected[name], actual[name]
                    if a.shape != (features, features) or b.shape != a.shape or a.size == 0:
                        raise RuntimeError(f"{name} has an unexpected shape")
                    if not (np.isfinite(a).all() and np.isfinite(b).all()):
                        raise RuntimeError(f"nonfinite {name}")
                    different[name] = int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))
                scalars = {k: [expected[k], actual[k]] for k in ("diag_mean", "dead", "retries")}
                entry.update(
                    outcome="complete",
                    values=features * features,
                    different=different,
                    scalars=scalars,
                    factor_sha256=hashlib.sha256(actual["factor"].tobytes()).hexdigest(),
                )
                entry["equal"] = not any(different.values()) and all(
                    a == b for a, b in scalars.values()
                )
            parity &= entry["equal"]
        outcomes = [c["outcome"] for c in report["cases"]]
        retried = any(c.get("scalars", {}).get("retries", [0])[0] > 0 for c in report["cases"])
        report["covers"] = {"retries": retried, "rejected": "rejected" in outcomes}
        if "complete" not in outcomes:
            raise RuntimeError("no case produced a factor to compare")
        report["parity"] = parity
        report["status"] = "complete" if parity else "diverged"
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "parity", "covers")}))
    if not report["parity"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
