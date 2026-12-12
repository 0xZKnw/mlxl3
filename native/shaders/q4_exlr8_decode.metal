// One SIMD group per routed token and four output columns in the same K2 tile.
uint lane = thread_position_in_threadgroup.x;
uint o = q4_panel_column(threadgroup_position_in_grid.y);
uint route = threadgroup_position_in_grid.z;
uint expert = uint(ids[route]);
float4 a = float4(0.f);
#if TRELLIS_LAYOUT == 2
float4 b = float4(0.f);
#endif
if (expert < EXPERTS) {
    size_t expert_base = size_t(expert) * (size_t(IN) * OUT / 4u);
    Q4Exlr8Window window = q4_exlr8_window(o, lane);
    for (uint block = 0u; block < IN / 128u; ++block) {
        uint i0 = block * 128u + lane;
        size_t byte0 = expert_base + (trellis_byte(o, i0, 0u) & ~size_t(63u));
#if TRELLIS_LAYOUT == 2
        size_t scale = size_t(expert) * (IN / 128u) + block;
        float sg = float(gs[scale]), su = float(us[scale]);
#endif
        for (uint step = 0u; step < 4u; ++step) {
            uint i = i0 + step * 32u;
            // Within one 128-input block, both layouts advance sixteen 64-byte tiles.
            size_t at = q4_decode_tile(byte0, step);
#if TRELLIS_LAYOUT == 2
            float v = x[size_t(route / PICKS) * IN + i];
            a = fma(float4(v * sg), float4(q4_panel_weights(gate + at, window)), a);
            b = fma(float4(v * su), float4(q4_panel_weights(up + at, window)), b);
#else
            float v = x[size_t(route) * IN + i];
            a = fma(float4(v), float4(q4_panel_weights(packed + at, window)), a);
#endif
        }
    }
}
float4 va(simd_sum(a.x), simd_sum(a.y), simd_sum(a.z), simd_sum(a.w));
#if TRELLIS_LAYOUT == 2
float4 vb(simd_sum(b.x), simd_sum(b.y), simd_sum(b.z), simd_sum(b.w));
#endif
if (lane == 0u) {
    size_t at = size_t(route) * OUT + o;
#if TRELLIS_LAYOUT == 2
    g_out[at] = va.x; g_out[at + 8u] = va.y;
    g_out[at + 1u] = va.z; g_out[at + 9u] = va.w;
    u_out[at] = vb.x; u_out[at + 8u] = vb.y;
    u_out[at + 1u] = vb.z; u_out[at + 9u] = vb.w;
#else
    result[at] = va.x; result[at + 8u] = va.y;
    result[at + 1u] = va.z; result[at + 9u] = va.w;
#endif
}
