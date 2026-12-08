"""Independent NumPy reference for EXL3 weights: trellis decode, rotations and scales.

Written from the EXL3 format (ExLlamaV3), not from the engine's decoder, so tests
can use it as an oracle. Slow and exact; meant for checks, never for inference.
"""

import numpy as np


def decode_inner(packed, k, mcg, mul1=False):
    """EXL3 trellis to [input, output], without rotations, FP16 codewords."""
    if type(mcg) is not bool or type(mul1) is not bool or (mcg and mul1):
        raise ValueError("invalid or ambiguous EXL3 codebook")
    if (
        type(k) is not int
        or not 1 <= k <= 8
        or packed.ndim != 3
        or packed.shape[2] != 16 * k
        or min(packed.shape) <= 0
        or packed.dtype not in (np.dtype("uint16"), np.dtype("int16"))
    ):
        raise ValueError("invalid EXL3 trellis")
    tiles = packed.view(np.uint16).reshape(-1, 16 * k)
    pairs = tiles[:, ::2].astype(np.uint32) | (tiles[:, 1::2].astype(np.uint32) << 16)
    state = np.arange(256)
    b0 = state * k + k + 256 * k - 16
    b1 = b0 + 16
    i0, i1 = b0 // 32, (b1 - 1) // 32
    words = (
        (
            (pairs[:, i0 % (8 * k)].astype(np.uint64) << 32)
            | pairs[:, i1 % (8 * k)].astype(np.uint64)
        )
        >> ((i1 + 1) * 32 - b1).astype(np.uint64)
    ) & 65535
    words = words.astype(np.uint32)
    bits = (
        words * np.uint32(0xCBAC1FED)
        if mcg
        else (words * np.uint32(89_226_354) + np.uint32(64_248_484))
    )
    bits = np.uint32(0x3B603B60) ^ (bits & np.uint32(0x8FFF8FFF))
    values = (bits & 65535).astype(np.uint16).view(np.float16).astype(np.float32) + (
        bits >> 16
    ).astype(np.uint16).view(np.float16).astype(np.float32)
    if mul1:
        bits = words * np.uint32(0x83DCD12D)
        sums = 0x6400 + sum((bits >> shift) & 255 for shift in (0, 8, 16, 24))
        h = sums.astype(np.uint16).view(np.float16).astype(np.float64)
        inv, bias = np.array([0x1EEE, 0xC931], dtype=np.uint16).view(np.float16).astype(np.float64)
        values = h * inv + bias  # One final FP16 rounding, matching the Mul1 FMA.
    inverse = np.empty(256, dtype=int)
    for lane in range(32):
        r, c = lane % 4 * 2, lane // 4
        for cg, col in enumerate((c, c + 8)):
            for ri, row in enumerate((r, r + 1, r + 8, r + 9)):
                inverse[row * 16 + col] = lane * 8 + cg * 4 + ri
    return (
        values.astype(np.float16)[:, inverse]
        .reshape(packed.shape[0], packed.shape[1], 16, 16)
        .transpose(0, 2, 1, 3)
        .reshape(packed.shape[0] * 16, packed.shape[1] * 16)
    )


def rotate128(matrix):
    """Normalized Sylvester Hadamard over independent final-axis blocks."""
    if matrix.ndim != 2 or matrix.shape[1] == 0 or matrix.shape[1] % 128:
        raise ValueError("rotation requires 128-aligned matrix rows")
    shape = matrix.shape
    result = matrix.astype(np.float32).reshape(-1, 128).copy()
    width = 1
    while width < 128:
        blocks = result.reshape(-1, 128 // (2 * width), 2, width)
        left, right = blocks[:, :, 0].copy(), blocks[:, :, 1].copy()
        blocks[:, :, 0], blocks[:, :, 1] = left + right, left - right
        width *= 2
    return (result / np.sqrt(np.float32(128))).reshape(shape)


def effective_weight(packed, k, mcg, suh, svh, mul1=False):
    inner = decode_inner(packed, k, mcg, mul1)
    if (
        suh.shape != (inner.shape[0],)
        or svh.shape != (inner.shape[1],)
        or not np.isfinite(suh).all()
        or not np.isfinite(svh).all()
    ):
        raise ValueError("invalid EXL3 scales")
    return rotate128(rotate128(inner).T) * suh.astype(np.float32) * svh[:, None]


def public_weight(trellis, suh, svh, k, *, mcg=False, mul1=False):
    """The checkpoint's `[outputs, inputs]` FP32 weight of one EXL3 linear."""
    return effective_weight(
        np.asarray(trellis), int(k), bool(mcg), np.asarray(suh), np.asarray(svh), bool(mul1)
    )
