uint lane = thread_position_in_threadgroup.x;
uint o = threadgroup_position_in_grid.y, route = threadgroup_position_in_grid.z;
uint e = uint(ids[route]);
float y = 0.0f;
if (e < EXPERTS) {
    device const uchar *codes = packed + size_t(e) * (size_t(IN) * OUT / 4u);
    for (uint i = lane; i < IN; i += 32u) {
        uint state = q4_exlr8_state(codes, o, i);
        y = fma(x[size_t(route) * IN + i], trellis_value(state, 0u, codes), y);
    }
}
y = simd_sum(y);
if (lane == 0u) result[size_t(route) * OUT + o] = y;
