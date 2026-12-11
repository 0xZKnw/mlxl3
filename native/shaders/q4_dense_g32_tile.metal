// One SIMD group computes 8 token rows by 4 neighboring output channels. Each
// (row, column, lane) owns exactly the same increasing-K FMA chain as q4_g32.
uint lane = thread_position_in_threadgroup.x;
uint col = threadgroup_position_in_grid.y * 4u;
uint first = threadgroup_position_in_grid.z * 8u;
uint rows = uint(x_shape[0]);
float4 acc[8] = {};
for (uint k = lane; k < IN; k += 32u) {
    float4 w;
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        size_t index = size_t(col + c) * IN + k;
        w[c] = float(q[index]) * float(s[index / 32u]);
    }
    #pragma unroll
    for (uint b = 0; b < 8; ++b) {
        // The last group may have fewer than eight rows. Repeat its last valid
        // input for unused accumulators, keeping the SIMD reduction convergent.
        size_t offset = size_t(min(first + b, rows - 1u)) * IN + k;
        acc[b] = fma(float4(float(x[offset])), w, acc[b]);
    }
}
#pragma unroll
for (uint b = 0; b < 8; ++b) {
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        float sum = simd_sum(acc[b][c]);
        if (lane == 0u && first + b < rows) {
            y[size_t(first + b) * OUT + col + c] = sum;
        }
    }
}
