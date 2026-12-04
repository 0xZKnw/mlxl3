// ENGINE-2026-12-04-QWEN4-MTP: flash_hc_gemv.metal for ROWS input rows at once. Every row keeps
// that kernel's geometry and its fma and reduction order (MLX 0.32.2, Apple Inc., MIT license);
// each half weight is loaded once and used by all rows.
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint group_n = sg % BN;
uint output = threadgroup_position_in_grid.x * (BM * 4) + (sg / BN) * 4;
float result[ROWS][4];
for (uint r = 0; r < ROWS; ++r) {
    for (uint m = 0; m < 4; ++m) result[r][m] = 0.0f;
}
uint column = (group_n * 32 + lane) * 4;
for (uint block = 0; block < (K + BN * 128 - 1) / (BN * 128); ++block) {
    float coeff[ROWS][4];
    for (uint r = 0; r < ROWS; ++r) {
        for (uint n = 0; n < 4; ++n) {
            coeff[r][n] = column + n < K ? x[r * K + column + n] : 0.0f;
        }
    }
    for (uint m = 0; m < 4; ++m) {
        for (uint n = 0; n < 4; ++n) {
            float w = column + n < K ? float(weight[(output + m) * K + column + n]) : 0.0f;
            for (uint r = 0; r < ROWS; ++r) {
                result[r][m] = fma(w, coeff[r][n], result[r][m]);
            }
        }
    }
    column += BN * 128;
}
for (uint r = 0; r < ROWS; ++r) {
    for (uint m = 0; m < 4; ++m) {
        for (ushort delta = 16; delta >= 1; delta >>= 1) {
            result[r][m] += simd_shuffle_down(result[r][m], delta);
        }
    }
}
#if BN > 1
threadgroup float partials[BN * 8 * ROWS];
if (lane == 0) {
    for (uint r = 0; r < ROWS; ++r) {
        for (uint m = 0; m < 4; ++m) partials[(group_n * 8 + m) * ROWS + r] = result[r][m];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (group_n == 0) {
    for (uint other = 1; other < BN; ++other) {
        for (uint r = 0; r < ROWS; ++r) {
            for (uint m = 0; m < 4; ++m) result[r][m] += partials[(other * 8 + m) * ROWS + r];
        }
    }
}
#endif
if (group_n == 0 && lane == 0) {
    for (uint r = 0; r < ROWS; ++r) {
        for (uint m = 0; m < 4; ++m) out[r * N + output + m] = result[r][m];
    }
}
