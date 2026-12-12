// Multiple SIMD groups in a threadgroup. Each lane keeps its original
// stride-32 FMA chain, sharing the activation across adjacent outputs.
uint lane = thread_position_in_threadgroup.x;
uint first = thread_position_in_grid.y * CHANNELS;
float acc[CHANNELS] = {};
for (uint k = 0u; k < IN; k += 128u) {
#if !G32 && !PLAIN
    uint words[CHANNELS];
    #pragma unroll
    for (uint c = 0u; c < CHANNELS; ++c) {
        uint o = first + c, col = k + 4u * lane;
        size_t tile = (size_t(o / 16u) * (IN / 16u) + col / 16u) * WORDS;
        words[c] = fitq_decode4<CODE>(packed + tile, (o % 16u) * 4u + (col % 16u) / 4u, 256u);
    }
#endif
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint i = k + j * 32u + lane;
        float v = float(x[i]);
        #pragma unroll
        for (uint c = 0u; c < CHANNELS; ++c) {
#if G32
            size_t idx = size_t(first + c) * IN + i;
            float w = float(q[idx]) * float(s[idx / 32u]);
#elif PLAIN
            float w = float(packed[size_t(first + c) * IN + i]) - CENTRE;
#else
            uint full = simd_shuffle(words[c], ushort(j * 8u + lane / 4u));
            float w = float((full >> (8u * (lane % 4u))) & 255u) - CENTRE;
#endif
            acc[c] = fma(v, w, acc[c]);
        }
    }
}
#pragma unroll
for (uint c = 0u; c < CHANNELS; ++c) {
    float sum = simd_sum(acc[c]);
    if (lane == 0u) {
#ifdef FITQ_HEAD_SCALE
        sum *= head_scale[first + c];
#endif
        y[first + c] = sum;
    }
}
