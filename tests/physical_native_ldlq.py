"""Bitwise parity of the whole-matrix native LDLQ against the maintained loops.

Physical Metal test: run alone on the GPU. Each backend runs in its own exited
child process. `group` is the qualified per-feedback-group native path, `matrix`
one engine process per matrix, `service` the resident engine process, `metal` the
MLX loop with the upstream search and `production` the same loop with the search
the Desktop adapters install. `--calls N` repeats the call inside each child: the
first call pays the launch or kernel compilation, the others are the steady state.
With `service`, one more child sends every case twice through a single engine, so
K, codebook and shape change between requests.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "apps/MLXL3Studio/Vendor/PonyExl3"
# rows, cols, k, codebook, buf_rows, feedback_rows
CASES = {
    "smoke": [(128, 128, 4, 1, 32, 16), (144, 160, 3, 0, 128, 16)],
    "full": [
        (128, 128, 4, 1, 32, 16),
        (144, 160, 3, 0, 128, 16),
        (256, 512, 2, 1, 128, 16),
        (256, 512, 8, 1, 128, 32),
        (320, 256, 6, 2, 128, 16),
        (1024, 1536, 4, 1, 128, 16),
        (2048, 1536, 4, 1, 128, 16),
    ],
    "speed": [(2048, 1536, 4, 1, 128, 16), (1536, 2048, 4, 1, 128, 16)],
}


def inputs(rows, cols, seed):
    """Deterministic correlated activations, a real block LDL factor and a weight."""
    from ponyexl3.convert.hessian import block_ldl, prepare_hessian_for_ldl

    rng = np.random.default_rng(seed)
    mix = rng.standard_normal((rows, rows), dtype=np.float32) / np.float32(np.sqrt(rows))
    acts = rng.standard_normal((rows * 2, rows), dtype=np.float32) @ (
        np.eye(rows, dtype=np.float32) + np.float32(0.35) * mix
    )
    hessian = (acts.T @ acts / np.float32(acts.shape[0])).astype(np.float32)
    factor = block_ldl(prepare_hessian_for_ldl(hessian).hessian).l
    inner = rng.standard_normal((rows, cols), dtype=np.float32)
    # A few zero, tied and large finite rows exercise ties and saturation.
    inner[0] = 0
    inner[1] = inner[2]
    inner[-1] *= np.float32(40)
    assert np.isfinite(factor).all() and factor.shape == (rows, rows)
    return inner, np.ascontiguousarray(factor, dtype=np.float32)


def child(work, backend, cases, calls):
    from ponyexl3.convert import hessian
    from ponyexl3.ref.codebook import CodebookMode

    mlx = backend in ("metal", "production")
    if backend == "production":
        # The search the Desktop adapters install over the upstream one.
        from ponyexl3.convert import metal_search

        from mlxl3_quantizer import quantize_tiles_mlx

        metal_search.quantize_tiles_mlx = quantize_tiles_mlx
    if not mlx:
        os.environ["MLXL3_NATIVE_LDLQ_MATRIX"] = "0" if backend == "group" else "1"
        os.environ["MLXL3_NATIVE_LDLQ_SERVICE"] = "1" if backend == "service" else "0"
    sequence = len(cases) > 1
    for call in range(calls):
        for number, case in enumerate(cases):
            _rows, _cols, k, cb, buf, feedback = case
            folder = work / f"case-{number:02d}" if sequence else work
            data = np.load(folder / "inputs.npz")
            started = time.perf_counter()
            result = hessian.ldlq_inner_matrix(
                data["inner"],
                data["factor"],
                k=k,
                cb=CodebookMode(cb),
                search_backend="metal" if mlx else "native",
                buf_size_rows=buf,
                feedback_rows=feedback,
                collect_states=False,
                compute_proxy=False,
            )
            elapsed = time.perf_counter() - started
            if bool(result.stats.get("native_ldlq_matrix", False)) != (
                backend in ("matrix", "service")
            ):
                raise RuntimeError("unexpected LDLQ implementation was selected")
            name = f"{backend}-sequence" if sequence else backend
            packed = np.asarray(result.packed, dtype=np.uint16)
            reconstructed = np.asarray(result.reconstructed, dtype=np.float32)
            if call:
                previous = np.load(folder / f"{name}.npz")
                if not (
                    np.array_equal(previous["packed"], packed)
                    and np.array_equal(
                        previous["reconstructed"].view(np.uint32), reconstructed.view(np.uint32)
                    )
                ):
                    raise RuntimeError(f"{backend} call {call} differs from its first call")
                seconds = json.loads((folder / f"{name}.json").read_text())["seconds"]
            else:
                np.savez(folder / f"{name}.npz", packed=packed, reconstructed=reconstructed)
                seconds = []
            (folder / f"{name}.json").write_text(json.dumps({"seconds": [*seconds, elapsed]}))
    if not mlx and "mlx.core" in sys.modules:
        raise RuntimeError("native LDLQ imported MLX")
    if backend == "service":
        from mlxl3_quantizer import ldlq

        if ldlq._SERVICE is None or ldlq._SERVICE[1].request_id != calls * len(cases):
            raise RuntimeError("the resident engine did not serve every request")


def run(work, backend, cases, engine, timeout, calls):
    """Run one child; a single case returns its outputs and per-call seconds."""
    env = dict(os.environ, MLXL3_NATIVE_ENGINE=str(engine))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(VENDOR)])
    for name in ("MLXL3_NATIVE_LDLQ_MATRIX", "MLXL3_NATIVE_LDLQ_SERVICE"):
        env.pop(name, None)
    for stale in (work / f"{backend}.npz", work / f"{backend}.json"):
        stale.unlink(missing_ok=True)
    process = subprocess.run(
        [
            sys.executable,
            __file__,
            "--child",
            backend,
            "--work",
            str(work),
            "--case",
            json.dumps(cases),
            "--calls",
            str(calls),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(f"{backend} failed: {process.stderr[-2000:]}")
    if len(cases) > 1:
        return None
    data = np.load(work / f"{backend}.npz")
    seconds = json.loads((work / f"{backend}.json").read_text())["seconds"]
    if len(seconds) != calls:
        raise RuntimeError(f"{backend} reported {len(seconds)} of {calls} calls")
    return data["packed"], data["reconstructed"], seconds


def compare(case, reference, candidate):
    rows, cols, k, *_ = case
    shapes = {"packed": (rows // 16, cols // 16, 16 * k), "reconstructed": (rows, cols)}
    result = {}
    for name, a, b in zip(shapes, reference, candidate):
        if a.shape != shapes[name] or b.shape != shapes[name] or a.size == 0:
            raise RuntimeError(f"{name} has an unexpected shape")
        if name == "reconstructed" and not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise RuntimeError("nonfinite reconstruction")
        width = np.uint32 if name == "reconstructed" else np.uint16
        result[name] = {
            "words": int(a.size),
            "different": int(np.count_nonzero(a.view(width) != b.view(width))),
            "sha256": hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest(),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--set", choices=sorted(CASES), default="smoke")
    parser.add_argument("--backends", default="group,matrix,metal")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()
    if args.calls < 1 or args.repeats < 1:
        parser.error("--calls and --repeats must be positive")
    if args.child:
        child(args.work, args.child, [tuple(c) for c in json.loads(args.case)], args.calls)
        return
    sys.path[:0] = [str(ROOT / "src"), str(VENDOR)]
    backends = args.backends.split(",")
    if (
        args.engine is None
        or len(backends) < 2
        or set(backends) - {"group", "matrix", "service", "metal", "production"}
    ):
        parser.error("--engine and at least two known backends are required")
    engine = args.engine.resolve(strict=True)
    args.work.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1,
        "status": "failed",
        "parity": False,
        "set": args.set,
        "backends": backends,
        "repeats": args.repeats,
        "calls": args.calls,
        "engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
        "cases": [],
    }
    try:
        parity = True
        for number, case in enumerate(CASES[args.set]):
            work = args.work / f"case-{number:02d}"
            work.mkdir()
            inner, factor = inputs(case[0], case[1], 20261202 + number)
            np.savez(work / "inputs.npz", inner=inner, factor=factor)
            entry = {"case": list(case), "seconds": {b: [] for b in backends}, "comparisons": {}}
            report["cases"].append(entry)
            outputs = {}
            for repeat in range(args.repeats):
                # Alternate the order between repeats to expose drift.
                for backend in backends if repeat % 2 == 0 else reversed(backends):
                    packed, reconstructed, seconds = run(
                        work, backend, [case], engine, args.timeout, args.calls
                    )
                    # One list per child: first call, then the steady state.
                    entry["seconds"][backend].append(seconds)
                    if backend in outputs and not all(
                        np.array_equal(a, b)
                        for a, b in zip(outputs[backend], (packed, reconstructed))
                    ):
                        raise RuntimeError(f"{backend} is not repeatable")
                    outputs[backend] = (packed, reconstructed)
            for backend in backends[1:]:
                result = compare(case, outputs[backends[0]], outputs[backend])
                entry["comparisons"][f"{backends[0]}:{backend}"] = result
                parity &= all(v["different"] == 0 for v in result.values())
            (args.work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if "service" in backends:
            # Every case twice through one engine: K, codebook and shape change in place.
            run(args.work, "service", CASES[args.set], engine, args.timeout, 2)
            for number, entry in enumerate(report["cases"]):
                work = args.work / f"case-{number:02d}"
                reference = np.load(work / f"{backends[0]}.npz")
                data = np.load(work / "service-sequence.npz")
                result = compare(
                    entry["case"],
                    (reference["packed"], reference["reconstructed"]),
                    (data["packed"], data["reconstructed"]),
                )
                entry["comparisons"][f"{backends[0]}:service-sequence"] = result
                parity &= all(v["different"] == 0 for v in result.values())
        report["parity"] = parity
        report["status"] = "complete" if parity else "diverged"
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (args.work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "parity": report["parity"]}))
    if not report["parity"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
