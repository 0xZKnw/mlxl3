"""Whole-matrix LDLQ through one native engine process, without MLX."""

import atexit
import json
import math
import os
import shutil
import tempfile
from operator import index
from pathlib import Path

import numpy as np

from .process import TileWorker, run_native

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
    _service=None,
):
    """Return the packed `[rows/16, cols/16, 16k]` trellis and reconstructed inner matrix.

    `_service` is an owned `(TileWorker, root)` resident engine; the caller must
    close it after any exception, since its request stream is then undefined.
    """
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
    if _service is None:
        holder = tempfile.TemporaryDirectory(prefix="mlxl3-native-ldlq-")
        root = Path(holder.name)
    else:
        # One directory per sequential request; removed below, whatever happens.
        root = _service[1] / str(_service[0].request_id + 1)
        root.mkdir()
    try:
        np.ascontiguousarray(weight, dtype="<f4").tofile(root / "inner.f32")
        np.ascontiguousarray(factor, dtype="<f4").tofile(root / "factor.f32")
        output = root / "result"
        if _service is None:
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
        else:
            envelope = json.loads(
                _service[0].request(
                    timeout=timeout,
                    cancel_check=cancel_check,
                    payload=f" {rows} {cols} {k} {cb} {buf} {feedback}",
                )
            )
            if (
                not isinstance(envelope, dict)
                or set(envelope) != {"id", "report"}
                or type(envelope["id"]) is not int
                or envelope["id"] != _service[0].request_id
            ):
                raise ValueError("foreign native LDLQ worker response")
            report = envelope["report"]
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
    finally:
        if _service is None:
            holder.cleanup()
        else:
            shutil.rmtree(root, ignore_errors=True)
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


_SCRATCH = 512 * 1024 * 1024
# The conversion's resident engine: (executable, worker, temporary root), or None.
_SERVICE = None


def close_service():
    """Kill and reap the resident engine, then remove its request root."""
    global _SERVICE
    service, _SERVICE = _SERVICE, None
    if service is not None:
        try:
            service[1].close()
        finally:
            service[2].cleanup()


atexit.register(close_service)


def _resident(executable):
    """The resident engine for `executable`, started on first use."""
    global _SERVICE
    if _SERVICE is not None and (
        _SERVICE[0] != executable or _SERVICE[1].process.poll() is not None
    ):
        close_service()
    if _SERVICE is None:
        holder = tempfile.TemporaryDirectory(prefix="mlxl3-ldlq-worker-")
        try:
            root = Path(holder.name).resolve(strict=True)
            worker = TileWorker(
                [str(executable), "ldlq-worker", str(root), "--max-scratch-bytes", str(_SCRATCH)]
            )
        except BaseException:
            holder.cleanup()
            raise
        _SERVICE = (executable, worker, holder)
    return _SERVICE[1], Path(_SERVICE[2].name).resolve(strict=True)


def converter_ldlq(inner, l_factor, *, k, cb, buf_size_rows, feedback_rows):
    """Converter entry: explicit engine, shared single-flight lock, no MLX fallback.

    One resident engine serves every matrix of the process unless
    `MLXL3_NATIVE_LDLQ_SERVICE=0` asks for one engine process per matrix.
    """
    from ponyexl3.convert.cancel import raise_if_requested

    from .native import _converter_lock

    engine = os.environ.get("MLXL3_NATIVE_ENGINE")
    if not engine:
        raise RuntimeError("native conversion requires MLXL3_NATIVE_ENGINE")
    flag = os.environ.get("MLXL3_NATIVE_LDLQ_SERVICE", "1")
    if flag not in {"0", "1"}:
        raise RuntimeError("MLXL3_NATIVE_LDLQ_SERVICE must be 0 or 1")
    with _converter_lock(raise_if_requested):
        try:
            service = None
            if flag == "1":
                service = _resident(Path(engine).expanduser().resolve(strict=True))
            return ldlq_matrix_native(
                inner,
                l_factor,
                k,
                cb,
                engine=engine,
                buf_size_rows=buf_size_rows,
                feedback_rows=feedback_rows,
                max_scratch_bytes=_SCRATCH,
                cancel_check=raise_if_requested,
                _service=service,
            )
        except (OSError, ValueError) as exc:
            # A failed native child is fatal; the driver must not skip the module.
            close_service()
            raise RuntimeError(f"native LDLQ service failed: {exc}") from exc
        except BaseException:
            # Cancellation, deadline or a dead worker: its stream cannot be reused.
            close_service()
            raise
