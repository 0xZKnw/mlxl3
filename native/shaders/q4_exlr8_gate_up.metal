uint lane = thread_position_in_threadgroup.x;
uint o = threadgroup_position_in_grid.y, route = threadgroup_position_in_grid.z;
uint e = uint(ids[route]);
float g = 0.0f, u = 0.0f;
if (e < EXPERTS) {
    size_t base = size_t(e) * (size_t(IN) * OUT * RATE2 / 16u);
    size_t row = size_t(route / PICKS) * IN;
    for (uint i = lane; i < IN; i += 32u) {
        size_t scale = size_t(e) * (IN / 128u) + i / 128u;
        float v = x[row + i];
        uint component = 0u;
#if EXLR8_REFERENCE
        uint sg = trellis_state(gate + base,o,i,component);
        uint su = trellis_state(up + base,o,i,component);
#else
        uint sg = q4_exlr8_state(gate + base,o,i), su = q4_exlr8_state(up + base,o,i);
#endif
        g = fma(v * float(gs[scale]), trellis_value(sg,component,gate), g);
        u = fma(v * float(us[scale]), trellis_value(su,component,up), u);
    }
}
g = simd_sum(g);
u = simd_sum(u);
if (lane == 0u) {
    size_t at = size_t(route) * OUT + o;
    g_out[at] = g;
    u_out[at] = u;
}
