// One SIMD group handles two columns and up to sixteen routes of the same expert.
uint lane = thread_position_in_threadgroup.x;
uint pair = threadgroup_position_in_grid.y;
uint o = (pair / 8u) * 16u + pair % 8u;
uint descriptor = threadgroup_position_in_grid.z * 3u;
uint n = ids[descriptor + 2u];
if (n == 0u) return;
uint e = ids[descriptor], first = ids[descriptor + 1u];
uint slots[16];
for (uint j = 0u; j < n; ++j) slots[j] = uint(order[first + j]);
float2 a[16] = {};
#if TRELLIS_LAYOUT == 2
float2 b[16] = {};
#endif
if (e < EXPERTS) {
    size_t expert_base = size_t(e) * (size_t(IN) * OUT / 4u);
    Q4Exlr8Window win = q4_exlr8_window(o, lane);
    for (uint block = 0u; block < IN / 128u; ++block) {
        uint i0 = block * 128u + lane;
        size_t byte0 = expert_base + (trellis_byte(o, i0, 0u) & ~size_t(63u));
#if TRELLIS_LAYOUT == 2
        size_t scale = size_t(e) * (IN / 128u) + block;
        float sg = float(gs[scale]), su = float(us[scale]);
#endif
        for (uint step = 0u; step < 4u; ++step) {
            uint i = i0 + step * 32u;
            // Both layouts advance sixteen 64-byte tiles per 32 inputs within a block.
            size_t at = byte0 + step * 1024u;
#if TRELLIS_LAYOUT == 2
            uint g = q4_exlr8_pair_bits(reinterpret_cast<device const uint *>(gate + at), win);
            uint u = q4_exlr8_pair_bits(reinterpret_cast<device const uint *>(up + at), win);
            float2 wg(q4_exlr8_mul1(g >> 8u), q4_exlr8_mul1(g & 65535u));
            float2 wu(q4_exlr8_mul1(u >> 8u), q4_exlr8_mul1(u & 65535u));
#else
            uint d = q4_exlr8_pair_bits(reinterpret_cast<device const uint *>(packed + at), win);
            float2 wd(q4_exlr8_mul1(d >> 8u), q4_exlr8_mul1(d & 65535u));
#endif
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                if (j < n) {
#if TRELLIS_LAYOUT == 2
                    float v = x[size_t(slots[j] / PICKS) * IN + i];
                    a[j] = fma(float2(v * sg), wg, a[j]);
                    b[j] = fma(float2(v * su), wu, b[j]);
#else
                    float v = x[size_t(slots[j]) * IN + i];
                    a[j] = fma(float2(v), wd, a[j]);
#endif
                }
            }
        }
    }
}
#pragma clang loop unroll(full)
for (uint j = 0u; j < 16u; ++j) {
    if (j < n) {
        float a0 = simd_sum(a[j].x), a1 = simd_sum(a[j].y);
#if TRELLIS_LAYOUT == 2
        float b0 = simd_sum(b[j].x), b1 = simd_sum(b[j].y);
#endif
        if (lane == 0u) {
            size_t at = size_t(slots[j]) * OUT + o;
#if TRELLIS_LAYOUT == 2
            g_out[at] = a0; g_out[at + 8u] = a1;
            u_out[at] = b0; u_out[at + 8u] = b1;
#else
            result[at] = a0; result[at + 8u] = a1;
#endif
        }
    }
}
