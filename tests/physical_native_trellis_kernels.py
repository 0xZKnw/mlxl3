"""Bitwise parity and timing of the conversion trellis kernels (physical Metal test).

Runs the real `quantize-tiles` command with a baseline MLXL3_QUANT_KERNEL
(`reference` by default), then the candidate kernel, in successive processes, on
the same deterministic tiles.
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

FILES = ("decoded.f32", "states.u16", "packed.u16")


def tiles(count, seed):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((count, 256), dtype=np.float32)
    data[0] = 0
    data[1] = np.float32(0.25)
    data[2, ::2] = data[2, 1::2]
    data[3] = np.float32(3.0e4) * np.sign(data[3])
    data[4] = np.float32(1.0e-40)
    data[5] *= np.float32(60)
    data[6, :128] = np.float32(-250)
    data[7] = rng.integers(-3, 4, 256).astype(np.float32)
    return data


def run(engine, kernel, source, output, k, cb):
    started = time.perf_counter()
    process = subprocess.run(
        [
            str(engine),
            "quantize-tiles",
            str(source),
            str(output),
            "--k",
            str(k),
            "--codebook",
            str(cb),
            "--max-scratch-bytes",
            str(8 << 30),
        ],
        env=dict(os.environ, MLXL3_QUANT_KERNEL=kernel),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(f"{kernel} K{k} cb{cb} failed: {process.stderr[-1000:]}")
    return elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--tiles", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--k", default="2,3,4,5,6,7,8")
    parser.add_argument("--codebooks", default="0,1,2")
    parser.add_argument("--baseline", default="reference")
    parser.add_argument("--candidate", default="ported")
    args = parser.parse_args()
    baseline, candidate = args.baseline, args.candidate
    if baseline == candidate:
        parser.error("baseline and candidate must differ")
    engine = args.engine.resolve(strict=True)
    args.work.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1,
        "status": "failed",
        "parity": False,
        "tiles": args.tiles,
        "repeats": args.repeats,
        "baseline": baseline,
        "candidate": candidate,
        "engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
        "variants": [],
    }
    try:
        source = args.work / "tiles.f32"
        tiles(args.tiles, 20261202).astype("<f4").tofile(source)
        parity = True
        for k in map(int, args.k.split(",")):
            for cb in map(int, args.codebooks.split(",")):
                entry = {
                    "k": k,
                    "codebook": cb,
                    "seconds": {baseline: [], candidate: []},
                    "different": {},
                    "words": {},
                    "retried_tiles": {},
                }
                report["variants"].append(entry)
                hashes = {}
                for repeat in range(args.repeats):
                    order = (baseline, candidate) if repeat % 2 == 0 else (candidate, baseline)
                    for kernel in order:
                        output = args.work / f"k{k}-cb{cb}-{kernel}-{repeat}"
                        entry["seconds"][kernel].append(run(engine, kernel, source, output, k, cb))
                        digest = [
                            hashlib.sha256((output / name).read_bytes()).hexdigest()
                            for name in FILES
                        ]
                        if hashes.setdefault(kernel, digest) != digest:
                            raise RuntimeError(f"{kernel} K{k} cb{cb} is not repeatable")
                        retried = json.loads((output / "report.json").read_text())["retried_tiles"]
                        if entry["retried_tiles"].setdefault(kernel, retried) != retried:
                            raise RuntimeError(f"{kernel} K{k} cb{cb} retried tiles changed")
                        if repeat:
                            for name in FILES:
                                (output / name).unlink()
                for name, width in zip(FILES, ("<u4", "<u2", "<u2")):
                    a = np.fromfile(args.work / f"k{k}-cb{cb}-{baseline}-0" / name, dtype=width)
                    b = np.fromfile(args.work / f"k{k}-cb{cb}-{candidate}-0" / name, dtype=width)
                    expected = args.tiles * (16 * k if name == "packed.u16" else 256)
                    if a.size != expected or b.size != expected:
                        raise RuntimeError(f"{name} K{k} cb{cb} has an unexpected size")
                    entry["words"][name] = int(a.size)
                    entry["different"][name] = int(np.count_nonzero(a != b))
                    parity &= entry["different"][name] == 0
                entry["median"] = {
                    key: statistics.median(v[1:] or v) for key, v in entry["seconds"].items()
                }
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
