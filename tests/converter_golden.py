"""Frozen expectations for the physical converter harnesses.

The digests in `tests/fixtures/native-converter/golden.json` were taken from the
outputs of PonyExl3 8e7fa6b (the converter the engine ports), on the same synthetic
inputs, in a run where the engine matched PonyExl3 bit for bit (opti.md,
CONVERT-INDEP-20261208). PonyExl3 is no longer needed to run these checks.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

GOLDEN = Path(__file__).resolve().parent / "fixtures/native-converter/golden.json"


def array_digest(array):
    """dtype, shape and SHA-256 of the little-endian, C-ordered bytes of `array`."""
    array = np.asarray(array)
    if array.size == 0:
        raise ValueError("empty array")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError("nonfinite array")
    data = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    return {
        "dtype": data.dtype.str,
        "shape": list(data.shape),
        "sha256": hashlib.sha256(data.tobytes()).hexdigest(),
    }


def bytes_digest(data):
    if not data:
        raise ValueError("empty file")
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def load(harness):
    """The frozen expectations of one harness: `{case key: expectation}`."""
    golden = json.loads(GOLDEN.read_text())
    if golden.get("schema") != 1:
        raise ValueError("unknown golden schema")
    cases = golden["harnesses"][harness]
    if not cases:
        raise ValueError(f"no frozen cases for {harness}")
    return cases
