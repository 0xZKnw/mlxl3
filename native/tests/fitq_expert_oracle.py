"""Generate little-endian float32 routed outputs for the Morrowmake 3.20 v1.0.2 layer 0 test.

Usage: python3 fitq_expert_oracle.py MODEL.fitq FITQ/FORMAT.md expected.f32
Requires NumPy and a C99 compiler. The arithmetic decoder is the normative C99
source in Morrowmake/fitq e9345aa0, not the Trellis implementation under test.
"""

import argparse
import ctypes
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

EXPERTS = [0, 1, 2, 6, 8, 29, 60, 155]
IDENTITY = "a434d349456e2cd71ccef19966776b804e701962bb3cb242f9c82a89e43686c0"


def bf16(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounded = np.bitwise_and(bits + np.uint32(0x7FFF) + ((bits >> 16) & 1), np.uint32(0xFFFF0000))
    return rounded.view(np.float32)


def hadamard(x, block):
    a = x.copy().reshape(-1, block)
    step = 1
    while step < block:
        pairs = a.reshape(-1, 2, step)
        plus = pairs[:, 0].copy()
        minus = pairs[:, 1].copy()
        pairs[:, 0] = plus + minus
        pairs[:, 1] = plus - minus
        step *= 2
    return a.reshape(x.shape) * np.float32(1 / np.sqrt(block))


def decoder(spec, directory):
    code = spec.read_text().split("<!-- spec-c:begin -->\n```c\n")[1].split("\n```")[0]
    if (
        hashlib.sha256(code.encode()).hexdigest()
        != "baf7237622382684fba27340d8fcaa7495eb2c3e19c22a9cb24d852f17c22b2c"
    ):
        raise ValueError("expected normative FITQ decoder at revision e9345aa0")
    source = directory / "reference.c"
    source.write_text(
        code
        + """
int decode(const char* name, const uint32_t* words, uint8_t* out, int tiles) {
    const code_type* c = code_type_by_name(name);
    if (!c) return 1;
    for (int i = 0; i < tiles; ++i) decode_tile(c, words + i * c->W, out + i * 256);
    return 0;
}
"""
    )
    lib = directory / "reference.so"
    subprocess.run(
        ["cc", "-std=c99", "-O2", "-shared", "-fPIC", str(source), "-o", str(lib)],
        check=True,
        timeout=60,
    )
    function = ctypes.CDLL(str(lib)).decode
    function.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    function.restype = ctypes.c_int
    return function


def run(model, spec, output):
    with model.open("rb") as f, tempfile.TemporaryDirectory() as work:
        magic, version, length = struct.unpack("<4sIQ", f.read(16))
        if magic != b"FITQ" or version != 1 or length > 256 << 20:
            raise ValueError("invalid FITQ prefix")
        header = json.loads(f.read(length))
        if header["meta"]["weights_sha256"] != IDENTITY:
            raise ValueError("expected Qwen4 3.20 bpw Morrowmake v1.0.2")
        decode = decoder(spec, Path(work))

        def parts(name):
            record = header["tensors"][name]
            result = {}
            for k, (offset, size) in sorted(record["parts"].items()):
                f.seek(16 + length + offset)
                result[k] = f.read(size)
                if len(result[k]) != size:
                    raise ValueError(f"truncated {name}.{k}")
            if (
                hashlib.sha256(b"".join(result.values())).hexdigest()
                != header["meta"]["tensor_sha256"][name]
            ):
                raise ValueError(f"wrong digest for {name}")
            return result

        def signs(data, n):
            bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")[:n]
            return np.float32(1) - 2 * bits.astype(np.float32)

        def projection(name, x):
            r = header["tensors"][name]
            d = parts(name)
            n, k = r["shape"]
            tiles = n * k // 256
            block = np.empty((n // 16, k // 16, 16, 16), dtype=np.uint8)
            words = np.frombuffer(d["streams"], dtype="<u4")
            if decode(r["code"].encode(), words.ctypes.data, block.ctypes.data, tiles):
                raise ValueError(r["code"])
            # Reconstruct the uncentred uint8 matrix independent of the Metal row/word addressing.
            q = block.transpose(0, 2, 1, 3).reshape(n, k).astype(np.int32)
            xr = hadamard(x * signs(parts(r["sign_in"])["bits"], k), r["rot_in"])
            amax = np.maximum(np.max(np.abs(xr), axis=-1, keepdims=True), np.float32(1e-8))
            a = np.clip(np.rint(xr * (np.float32(127) / amax)), -127, 127).astype(np.int32)
            acc = a @ q.T
            # Float64 centring with exact dyadic centre; round once to FP32 before scale/epilogue.
            centre = np.float64(r["centre"])
            centred = (acc.astype(np.float64) - centre * a.sum(-1, keepdims=True)).astype(
                np.float32
            )
            scale = np.frombuffer(d["s_row"], dtype="<f2").astype(np.float32)
            y = centred * (amax / np.float32(127)) * np.float32(r["unit"]) * scale
            return bf16(hadamard(y, r["rot_out"]) * signs(d["out_signs"], n))

        # Two dyadically representable inputs, 33 distinct route permutations/weights. The
        # sorted four-route tiles contain both repeated experts and mixed-expert boundaries.
        x = np.array(
            [[((17 * i + 37 * r) % 97 - 48) / 32 for i in range(2048)] for r in range(2)],
            np.float32,
        )
        per_expert = {}
        for e in EXPERTS:
            prefix = f"model.language_model.layers.0.mlp.experts.{e}"
            gate, up = np.split(projection(prefix + ".gate_up", x), 2, axis=-1)
            inner = bf16(bf16(gate / (1 + np.exp(-gate))) * up)
            per_expert[e] = projection(prefix + ".down", inner)
        result = np.zeros((33, 2048), np.float32)
        for r in range(33):
            for j in range(8):
                e = EXPERTS[(r + j) % 8]
                result[r] += per_expert[e][r % 2] * np.float32((j + 1) / 36)
        result = result.astype(np.float16).astype("<f4")
        if not np.all(np.isfinite(result)) or np.linalg.norm(result) == 0:
            raise ValueError("invalid oracle output")
        # Publish only a complete result, even if a prior invocation was interrupted.
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as t:
            pending = Path(t.name)
            try:
                t.write(result.tobytes())
                t.flush()
                pending.replace(output)
            finally:
                pending.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "spec", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.model, args.spec, args.output)
