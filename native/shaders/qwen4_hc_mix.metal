// SPEED-2026-12-06-QWEN4-MIA-HC-GLUE: mean over the streams of sigmoid(weights) * normalized in
// one dispatch. Same arithmetic as the compiled MLX 0.32.2 chain: `Sigmoid` with the precise
// exponential (a custom kernel gets the fast one by default), product, sum of the streams in
// order, times 1 / STREAMS. One thread per (row, hidden column).
uint h = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
ulong base = ulong(row) * (HIDDEN * STREAMS) + ulong(h);
float p[STREAMS];
for (uint s = 0u; s < STREAMS; ++s) {
    float x = weights[base + ulong(s) * HIDDEN];
    float y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    float gate = (x < 0) ? y : 1 - y;
    p[s] = gate * normalized[base + ulong(s) * HIDDEN];
}
#if MIX_ORDER == 0
float total = 0.0f;
for (uint s = 0u; s < STREAMS; ++s) total = p[s] + total;
#else
// deliberately different association (tests only)
float total = (p[0] + p[2]) + (p[1] + p[3]);
#endif
out[ulong(row) * HIDDEN + ulong(h)] = total * as_type<float>(uint(INVERSE_BITS));
