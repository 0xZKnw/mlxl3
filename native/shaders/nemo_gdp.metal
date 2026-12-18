// One SIMD group per head and 16 output columns. Keep the 8x4 lane
// decomposition and 4x4 blocks of MLX 0.32.2 gemv_t for both dot products.
{
    #pragma clang fp contract(off)
    uint group = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint head = group / 4;
    uint col = (group % 4) * 16 + (lane % 4) * 4;
    uint base = (lane / 4) * 4;
    float4 values[16];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) {
        uint row = base + (i / 4) * 32 + i % 4;
        values[i] = *reinterpret_cast<const device float4*>(state + (head * 128 + row) * 64 + col);
    }
    for (uint j = 0; j < 4; ++j) {
        const device float* vector = j == 3 ? q + head * 128 : k + (head * 3 + j) * 128;
        float4 dot = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16; ++i) {
            uint row = base + (i / 4) * 32 + i % 4;
            dot = fma(float4(vector[row]), values[i], dot);
        }
        dot += simd_shuffle_down(dot, 16);
        dot += simd_shuffle_down(dot, 8);
        dot += simd_shuffle_down(dot, 4);
        if (j == 3) {
            if (lane < 4)
                *reinterpret_cast<device float4*>(y + head * 64 + col) = dot * as_type<float>(uint(SCALE_BITS));
            break;
        }
        float4 target = *reinterpret_cast<const device float4*>(v + (head * 3 + j) * 64 + col);
        float4 change = (target - simd_shuffle(dot, ushort(lane % 4))) * beta[head * 3 + j];
        // The reference outer product is a K=1 NAX matmul on M5.
        // Its operands are truncated to TF32; the GEMV operands are not.
        change = as_type<float4>(as_type<uint4>(change) & 0xffffe000u);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16; ++i) {
            uint row = base + (i / 4) * 32 + i % 4;
            // MLX materializes the outer product before adding it.
            float key = as_type<float>(as_type<uint>(vector[row]) & 0xffffe000u);
            float4 correction = key * change;
            values[i] += correction;
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) {
        uint row = base + (i / 4) * 32 + i % 4;
        *reinterpret_cast<device float4*>(updated + (head * 128 + row) * 64 + col) = values[i];
    }
}
