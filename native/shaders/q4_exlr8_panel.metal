uint tid = thread_position_in_threadgroup.x, lane = tid % 32u;
uint o = q4_panel_column(threadgroup_position_in_grid.y);
uint descriptor = threadgroup_position_in_grid.z * 3u;
uint count = ids[descriptor + 2u];
if (count == 0u) return;
uint expert = ids[descriptor], first = ids[descriptor + 1u];
uint row0 = (tid / 32u) * 4u;
uint live = count > row0 ? min(count - row0, 4u) : 0u;
// A tail uses row zero for the unused accumulators. Inputs have at least
// one row. Only live routes read the permutation and write their outputs.
uint slots[4] = {};
for (uint j = 0u; j < live; ++j) slots[j] = uint(order[first + row0 + j]);
float4 a[4] = {};
threadgroup half4 w0[128];
#if TRELLIS_LAYOUT == 2
float4 b[4] = {};
threadgroup half4 w1[128];
#endif
if (expert < EXPERTS) {
    size_t expert_base = size_t(expert) * (size_t(IN) * OUT / 4u);
    Q4Exlr8Window win = q4_exlr8_window(o, tid);
    for (uint block = 0u; block < IN / 128u; ++block) {
        size_t at = expert_base + (trellis_byte(o, block * 128u + tid, 0u) & ~size_t(63u));
#if TRELLIS_LAYOUT == 2
        w0[tid] = q4_panel_weights(gate + at, win);
        w1[tid] = q4_panel_weights(up + at, win);
        size_t scale = size_t(expert) * (IN / 128u) + block;
        float sg = float(gs[scale]), su = float(us[scale]);
#else
        w0[tid] = q4_panel_weights(packed + at, win);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < 4u; ++step) {
            uint offset = lane + step * 32u;
            uint i = block * 128u + offset;
            float4 wa = float4(w0[offset]);
#if TRELLIS_LAYOUT == 2
            float4 wb = float4(w1[offset]);
#endif
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
#if TRELLIS_LAYOUT == 2
                float v = x[size_t(slots[j] / PICKS) * IN + i];
                a[j] = fma(float4(v * sg), wa, a[j]);
                b[j] = fma(float4(v * su), wb, b[j]);
#else
                float v = x[size_t(slots[j]) * IN + i];
                a[j] = fma(float4(v), wa, a[j]);
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#pragma clang loop unroll(full)
for (uint j = 0u; j < 4u; ++j) {
    if (j < live) {
        float4 ar(simd_sum(a[j].x), simd_sum(a[j].y), simd_sum(a[j].z), simd_sum(a[j].w));
#if TRELLIS_LAYOUT == 2
        float4 br(simd_sum(b[j].x), simd_sum(b[j].y), simd_sum(b[j].z), simd_sum(b[j].w));
#endif
        if (lane == 0u) {
            size_t at = size_t(slots[j]) * OUT + o;
#if TRELLIS_LAYOUT == 2
            g_out[at] = ar.x; g_out[at + 8u] = ar.y;
            g_out[at + 1u] = ar.z; g_out[at + 9u] = ar.w;
            u_out[at] = br.x; u_out[at + 8u] = br.y;
            u_out[at + 1u] = br.z; u_out[at + 9u] = br.w;
#else
            result[at] = ar.x; result[at + 8u] = ar.y;
            result[at + 1u] = ar.z; result[at + 9u] = ar.w;
#endif
        }
    }
}
