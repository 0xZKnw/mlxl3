// One SIMD group per 8 rows and 4 output channels. A lane owns the same
// stride-32 FMA chain as in the direct kernel, including the final simd_sum.
const uint lane = thread_position_in_threadgroup.x;
const uint col = 4u * threadgroup_position_in_grid.y;
const uint first = 8u * threadgroup_position_in_grid.z;
const uint rows = uint(x_shape[0]);
float4 acc[8] = {};
for (uint base = 0; base < IN; base += 128) {
#if !PLAIN
    uint4 words;
    const uint k0 = base + 4u * lane;
    const size_t tile = (size_t(col / 16) * (IN / 16) + k0 / 16) * WORDS;
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        const uint t = ((col + c) % 16) * 4 + lane % 4;
        words[c] = fitq_decode4<CODE>(packed + tile, t, 256);
    }
#endif
    #pragma unroll
    for (uint step = 0; step < 4; ++step) {
        const uint k = base + 32u * step + lane;
        float4 w;
#if PLAIN
        #pragma unroll
        for (uint c = 0; c < 4; ++c)
            w[c] = float(packed[size_t(col + c)*IN + k]) - CENTRE;
#else
        uint4 bytes = simd_shuffle(words, ushort(step * 8 + lane / 4));
        w = float4((bytes >> (8u * (lane % 4))) & 255u) - CENTRE;
#endif
        #pragma unroll
        for (uint b = 0; b < 8; ++b) {
            const size_t at = size_t(min(first+b, rows-1u)) * IN + k;
            acc[b] = fma(float4(x[at]), w, acc[b]);
        }
    }
}
#pragma unroll
for (uint b = 0; b < 8; ++b) {
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        float result = simd_sum(acc[b][c]);
        if (lane == 0 && first+b < rows) y[size_t(first+b)*OUT+col+c] = result;
    }
}
