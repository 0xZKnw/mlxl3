// Four consecutive positions in the sorted routing permutation. Subdivide a
// tile on expert boundaries; an actual weight is decoded once per subspan.
uint lane = thread_position_in_threadgroup.x, o = threadgroup_position_in_grid.y;
uint first = threadgroup_position_in_grid.z * 4u;
uint count = min(4u, uint(ids_shape[0]) * PICKS - first);
uint slots[4];
for (uint j = 0u; j < count; ++j) slots[j] = uint(order[first + j]);
uint begin = 0u;
while (begin < count) {
    uint e = uint(ids[slots[begin]]);
    uint n = 1u;
    while (begin + n < count && uint(ids[slots[begin + n]]) == e) ++n;
    float a[4] = {};
#if TRELLIS_LAYOUT == 2
    float b[4] = {};
#endif
    if (e < EXPERTS) {
        size_t base = size_t(e) * (size_t(IN) * OUT / 4u);
        for (uint i = lane; i < IN; i += 32u) {
#if TRELLIS_LAYOUT == 2
            size_t scale = size_t(e) * (IN / 128u) + i / 128u;
            float sg = float(gs[scale]), su = float(us[scale]);
            float wg = trellis_value(q4_exlr8_state(gate + base,o,i),0u,gate);
            float wu = trellis_value(q4_exlr8_state(up + base,o,i),0u,up);
            for (uint j = 0u; j < n; ++j) {
                float v = x[size_t(slots[begin + j] / PICKS) * IN + i];
                a[j] = fma(v * sg, wg, a[j]);
                b[j] = fma(v * su, wu, b[j]);
            }
#else
            float w = trellis_value(q4_exlr8_state(packed + base,o,i),0u,packed);
            for (uint j = 0u; j < n; ++j) {
                a[j] = fma(x[size_t(slots[begin + j]) * IN + i], w, a[j]);
            }
#endif
        }
    }
    for (uint j = 0u; j < n; ++j) {
        size_t at = size_t(slots[begin + j]) * OUT + o;
        float va = simd_sum(a[j]);
#if TRELLIS_LAYOUT == 2
        float vb = simd_sum(b[j]);
        if (lane == 0u) { g_out[at] = va; u_out[at] = vb; }
#else
        if (lane == 0u) result[at] = va;
#endif
    }
    begin += n;
}
