// One SIMD group owns one 16-column tile. Reproduce the eight logical
// two-tile accumulators of the 256-input MCG QMV before summing them in order.
uint lane = thread_index_in_simdgroup;
uint tile_n = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
uint row = threadgroup_position_in_grid.y;
float2 sum(0.0f);
for (uint part = 0; part < 8u; ++part) {
    float acc[8] = {};
    for (uint tile_k = part; tile_k < 16u; tile_k += 8u) {
        const device half* x = xhat + row * 256u + tile_k * 16u;
#if MLXL3_QMV_LANE_ORDER
        float4 a = float4(reinterpret_cast<const device half4*>(x)[lane & 3u]);
#else
        const device half2* pairs = reinterpret_cast<const device half2*>(x);
        float4 a = float4(float2(pairs[lane & 3u]), float2(pairs[(lane & 3u) + 4u]));
#endif
        const device uint* words = trellis + (tile_k * 512u + tile_n) * 64u;
        for (uint g = 0; g < 2u; ++g) {
            uint w = lane * 2u + g;
            ulong pair = (ulong(words[(w + 63u) & 63u]) << 32u) | words[w];
            for (uint j = 0; j < 4u; ++j) {
                float weight = mlxl3_decode_codeword(uint(pair >> ((3u - j) * 8u)), 0);
                acc[g * 4u + j] = fma(a[j], weight, acc[g * 4u + j]);
            }
        }
    }
    sum.x += quad_sum(acc[0] + acc[1]) + quad_sum(acc[2] + acc[3]);
    sum.y += quad_sum(acc[4] + acc[5]) + quad_sum(acc[6] + acc[7]);
}
if ((lane & 3u) == 0u) {
    uint index = row * 8192u + tile_n * 16u + (lane >> 2u);
    yhat[index] = sum.x;
    yhat[index + 8u] = sum.y;
}
