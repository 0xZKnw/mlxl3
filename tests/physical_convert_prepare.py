"""Bitwise check of the engine's Hessian/LDL preparation against frozen digests.

CPU only (Accelerate), no GPU. The expectations in
`tests/fixtures/native-converter/golden.json` are the SHA-256 digests of what
PonyExl3 8e7fa6b's NumPy converter produced on the same inputs, recorded in a run
where the engine matched it bit for bit (opti.md, CONVERT-INDEP-20261208). The
inputs come from NumPy's generator and an Accelerate matmul: an input digest
mismatch means the environment changed, not the engine.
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

# rows, features, sigma_reg, shrinkage, kind; the seed is 20261202 + index.
CASES = [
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
]
SETS = {"smoke": [0, 6], "full": list(range(len(CASES)))}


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
    parser.add_argument("--set", choices=sorted(SETS), default="smoke")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    binary = args.engine.resolve(strict=True)
    if args.output.exists():
        parser.error("--output already exists")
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
        golden = load("prepare")
        parity = True
        for number in SETS[args.set]:
            case = CASES[number]
            frozen = golden[str(number)]
            if frozen["case"] != list(case) or frozen["seed"] != 20261202 + number:
                raise RuntimeError(f"case {number} does not match its frozen expectation")
            rows, features, sigma, shrinkage, kind = case
            x = activations(rows, features, kind, 20261202 + number)
            if array_digest(x) != frozen["input"]:
                raise RuntimeError(f"case {number}: inputs differ from the frozen run")
            expected = frozen["expected"]
            actual, engine_seconds, error = engine(binary, x, sigma, shrinkage, args.timeout)
            entry = {"case": list(case), "seconds": {"engine_process": engine_seconds}}
            report["cases"].append(entry)
            if expected is None or actual is None:
                # Both sides must refuse the same non-positive-definite Hessian.
                entry["outcome"] = "rejected"
                entry["engine_error"] = error
                entry["equal"] = expected is None and actual is None
            else:
                different = [
                    name
                    for name in ("hessian", "factor")
                    if array_digest(actual[name]) != expected[name]
                ]
                scalars = {k: [expected[k], actual[k]] for k in ("diag_mean", "dead", "retries")}
                entry.update(
                    outcome="complete",
                    values=features * features,
                    different=different,
                    scalars=scalars,
                    factor_sha256=array_digest(actual["factor"])["sha256"],
                )
                entry["equal"] = not different and all(a == b for a, b in scalars.values())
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
