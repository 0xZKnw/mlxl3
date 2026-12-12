// Dense projection with K-major groups of 8 activations. Adjacent lanes read
// consecutive vectors, still accumulating k = lane, lane+32, ... in order.
const uint lane = thread_position_in_threadgroup.x;
const uint col = threadgroup_position_in_grid.y * 4u;
const uint row = threadgroup_position_in_grid.z * 8u;
float4 acc[8] = {};
for (uint k = lane; k < IN; k += 32u) {
    const device ACT4* p = reinterpret_cast<const device ACT4*>(
        x + size_t(row) * IN + k * 8u);
    const float4 v[2] = {float4(p[0]), float4(p[1])};
    float4 w;
#if Q4_G32
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        size_t i = size_t(col + j) * IN + k;
        w[j] = float(q[i]) * float(s[i / 32u]);
    }
#elif PLAIN
    #pragma unroll
    for (uint j = 0; j < 4; ++j)
        w[j] = float(q[size_t(col + j) * IN + k]) - CENTRE;
#else
    const device uchar4* columns = reinterpret_cast<const device uchar4*>(q);
    w = float4(columns[size_t(col / 4) * IN + k]) - CENTRE;
#endif
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        acc[i] = fma(float4(v[i / 4][i % 4]), w, acc[i]);
}
#pragma unroll
for (uint i = 0; i < 8; ++i) {
    float4 z = simd_sum(acc[i]);
    if (lane == 0)
        reinterpret_cast<device float4*>(y)[size_t(row + i) * (OUT / 4) + col / 4] = z;
}
