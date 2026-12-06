// SPEED-2026-12-03-INK2M-R: `finish_and_reduce(down.take(inverse), svh.take(selected), scores)` in one kernel,
// with the arithmetic of the MLX 0.32.2 chain:
//   F16 down row of the slot (read through `inverse`, no take) -> Hadamard-128 (radix 16 then radix 8,
//   F32 butterflies, F16 between stages) -> half(float(h) * scale) -> F16 product by svh[expert]
//   -> F32 product by the score -> sum over top-k from +0 in F32, slot k = 0 first (col_reduce_small).
// One threadgroup of 8 * TOP_K threads per (row, 128 block): threads 8k..8k+7 rotate slot k.
uint tid = thread_position_in_threadgroup.x;
short i = short(tid & 7u);
uint k = tid >> 3u;
uint block = threadgroup_position_in_grid.x;
uint row = threadgroup_position_in_grid.y;
uint base = block * 128u;
threadgroup half bufs[TOP_K * 128];
threadgroup half* buf = bufs + k * 128u;
uint slot = row * TOP_K + k;
const device half* source = down + ulong(inverse[slot]) * WIDTH + base;
for (short r = 0; r < 16; ++r) buf[i * 16 + r] = source[i * 16 + r];
threadgroup_barrier(mem_flags::mem_threadgroup);
mlxl3_hadamard128_mlx(buf, i);
float scale = as_type<float>(uint(SCALE_BITS));
for (uint c = tid; c < 128u; c += 8u * TOP_K) {
    float total = 0.0f;
    for (uint step = 0u; step < TOP_K; ++step) {
#if MUTATION == 2
        uint s = TOP_K - 1u - step;
#else
        uint s = step;
#endif
        uint route = row * TOP_K + s;
        half w = svh[ulong(selected[route]) * WIDTH + base + c];
#if MUTATION == 3
        half scaled = half(float(half(bufs[s * 128u + c] * w)) * scale);
#else
        half rotated = half(float(bufs[s * 128u + c]) * scale);
        half scaled = rotated * w;
#endif
        volatile float term = float(scaled) * scores[route];
#if MUTATION == 1
        total = (step == 0u) ? float(term) : term + total;
#else
        total = term + total;
#endif
    }
#ifdef ADDEND
    // SPEED-2026-12-06-QWEN4-MOE-DIRECT-GLUE: the MLX `add` of the caller, one F32 addition after the sum
    volatile float reduced = total;
    total = reduced + float(addend[ulong(row) * WIDTH + base + c]);
#endif
    out[ulong(row) * WIDTH + base + c] = total;
}
