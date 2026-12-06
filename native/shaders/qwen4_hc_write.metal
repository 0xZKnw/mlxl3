// SPEED-2026-12-06-QWEN4-MIA-HC-GLUE: streams + gate (x) branch in one dispatch. Same arithmetic
// as the MLX chain astype(F32) -> multiply -> add: the product is rounded before the sum.
// One thread per (row, hidden column).
uint h = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
float b = float(branch[ulong(row) * HIDDEN + ulong(h)]);
ulong base = ulong(row) * (HIDDEN * STREAMS) + ulong(h);
for (uint s = 0u; s < STREAMS; ++s) {
    float product = b * gate[ulong(row) * STREAMS + ulong(s)];
    out[base + ulong(s) * HIDDEN] = streams[base + ulong(s) * HIDDEN] + product;
}
