"""Whole-matrix LDLQ through one native engine process, without MLX."""

import json
import math
import os
import tempfile
from operator import index
from pathlib import Path

import numpy as np

from .process import run_native

_LIMIT = 4 << 30


def ldlq_bytes(rows: int, cols: int, buf_rows: int, feedback_rows: int) -> tuple[int, int]:
    """Validate the native request shape; return inner and factor byte counts.

    raises: ValueError
    post: __return__[0] == rows * cols * 4 and __return__[1] == rows * rows * 4
    post: 0 < __return__[0] <= 4294967296 and 0 < __return__[1] <= 4294967296
    """
    if (
        any(v <= 0 or v % 16 for v in (rows, cols, buf_rows, feedback_rows))
        or feedback_rows > buf_rows
        or rows > 65536
        or cols > 0xFFFFFFFF
        or rows * cols * 4 > _LIMIT
        or rows * rows * 4 > _LIMIT
    ):
        raise ValueError("invalid native LDLQ shape, row buffer or feedback group")
    return rows * cols * 4, rows * rows * 4


def ldlq_matrix_native(
    inner,
    l_factor,
    k,
    cb=0,
    *,
    engine,
    buf_size_rows=128,
    feedback_rows=16,
    # One launch per feedback group up to 3 968 columns at K4 (reference-layout budget).
    max_scratch_bytes=512 * 1024 * 1024,
    timeout=3600.0,
    cancel_check=None,
):
    """Return the packed `[rows/16, cols/16, 16k]` trellis and reconstructed inner matrix."""
    k, cb, scratch = index(k), index(cb), index(max_scratch_bytes)
    buf, feedback = index(buf_size_rows), index(feedback_rows)
    weight = np.asarray(inner, dtype=np.float32)
    factor = np.asarray(l_factor, dtype=np.float32)
    if weight.ndim != 2 or factor.ndim != 2 or factor.shape != (weight.shape[0],) * 2:
        raise ValueError("native LDLQ requires a matrix and its square row factor")
    rows, cols = weight.shape
    ldlq_bytes(rows, cols, buf, feedback)
    if not (2 <= k <= 8 and 0 <= cb <= 2 and 0 < scratch < 1 << 64):
        raise ValueError("invalid native LDLQ K, codebook or scratch budget")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("conversion deadline must be positive and finite")
    if not np.isfinite(weight).all() or not np.isfinite(factor).all():
        raise ValueError("native LDLQ inputs must be finite")
    executable = Path(engine).expanduser().resolve(strict=True)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("native engine must be executable")
    if cancel_check is not None:
        cancel_check()
    words = rows // 16 * (cols // 16) * 16 * k
    with tempfile.TemporaryDirectory(prefix="mlxl3-native-ldlq-") as directory:
        root = Path(directory)
        np.ascontiguousarray(weight, dtype="<f4").tofile(root / "inner.f32")
        np.ascontiguousarray(factor, dtype="<f4").tofile(root / "factor.f32")
        output = root / "result"
        response = run_native(
            [
                str(executable),
                "ldlq-matrix",
                str(root / "inner.f32"),
                str(root / "factor.f32"),
                str(output),
                "--rows",
                str(rows),
                "--cols",
                str(cols),
                "--k",
                str(k),
                "--codebook",
                str(cb),
                "--buf-rows",
                str(buf),
                "--feedback-rows",
                str(feedback),
                "--max-scratch-bytes",
                str(scratch),
            ],
            root=root,
            timeout=timeout,
            cancel_check=cancel_check,
            label="LDLQ matrix",
        )
        report = json.loads(response)
        arithmetic = report.get("arithmetic") if isinstance(report, dict) else None
        expected = {
            "schema": 1,
            "status": "complete",
            "rows": rows,
            "cols": cols,
            "k": k,
            "codebook": cb,
            "buf_rows": buf,
            "feedback_rows": feedback,
            "max_scratch_bytes": scratch,
            "values": rows * cols,
            "packed_words": words,
            "arithmetic": arithmetic,
        }
        manifest = output / "report.json"
        files = {"reconstructed.f32": rows * cols * 4, "packed.u16": words * 2}
        if (
            output.is_symlink()
            or not output.is_dir()
            or not isinstance(report, dict)
            or arithmetic not in {"nax-tf32", "simdgroup-fp32"}
            or report != expected
            or any(
                type(v) is not int
                for key, v in report.items()
                if key in expected and key not in {"status", "arithmetic"}
            )
            or manifest.is_symlink()
            or not manifest.is_file()
            or manifest.stat().st_size > 65536
            or json.loads(manifest.read_text()) != report
            or {p.name for p in output.iterdir()} != {"report.json", *files}
            or any(
                (output / name).is_symlink()
                or not (output / name).is_file()
                or (output / name).stat().st_size != size
                for name, size in files.items()
            )
        ):
            raise ValueError("incomplete or foreign native LDLQ result")
        reconstructed = np.fromfile(output / "reconstructed.f32", dtype="<f4").reshape(rows, cols)
        packed = np.fromfile(output / "packed.u16", dtype="<u2").reshape(
            rows // 16, cols // 16, 16 * k
        )
    if not np.isfinite(reconstructed).all():
        raise ValueError("nonfinite native LDLQ result")
    if cancel_check is not None:
        cancel_check()
    return packed, reconstructed


def fits(rows: int, cols: int, buf_rows: int, feedback_rows: int) -> bool:
    """Whether one request stays inside the native whole-matrix protocol."""
    try:
        ldlq_bytes(rows, cols, buf_rows, feedback_rows)
    except ValueError:
        return False
    return True


def converter_ldlq(inner, l_factor, *, k, cb, buf_size_rows, feedback_rows):
    """Converter entry: explicit engine, shared single-flight lock, no MLX fallback."""
    from ponyexl3.convert.cancel import raise_if_requested

    from .native import _converter_lock

    engine = os.environ.get("MLXL3_NATIVE_ENGINE")
    if not engine:
        raise RuntimeError("native conversion requires MLXL3_NATIVE_ENGINE")
    with _converter_lock(raise_if_requested):
        try:
            return ldlq_matrix_native(
                inner,
                l_factor,
                k,
                cb,
                engine=engine,
                buf_size_rows=buf_size_rows,
                feedback_rows=feedback_rows,
                cancel_check=raise_if_requested,
            )
        except (OSError, ValueError) as exc:
            # A failed native child is fatal; the driver must not skip the module.
            raise RuntimeError(f"native LDLQ service failed: {exc}") from exc
