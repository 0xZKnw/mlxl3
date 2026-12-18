// Preserve MLX's separate FP32 products at the residual write. Each
// normalized input starts with the same three GEMVT FMAs as Weights::read.
#pragma clang fp contract(off)
uint t = threadgroup_position_in_grid.y;
uint c = thread_position_in_grid.x * 4;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
float mixed[4];
float sum = 0.0f;
#if DUAL
float other[4];
float sum2 = 0.0f;
#endif
for (uint j = 0; j < 4; ++j) {
    uint index = t * 3072 + c + j;
    float v = branch[index];
#if ADD_EXTRA
    v += extra[index];
#endif
    float z = 0.0f;
#if DUAL
    float z2 = 0.0f;
#endif
    for (uint s = 0; s < 3; ++s) {
        uint i = (t * 3 + s) * 3072 + c + j;
        float value = streams[i] * keep[s] + write[s] * v;
        updated[i] = value;
        z = fma(coeff[s], value, z);
#if DUAL
        z2 = fma(coeff2[s], value, z2);
#endif
    }
    mixed[j] = z;
    sum = fma(z, z, sum);
#if DUAL
    other[j] = z2;
    sum2 = fma(z2, z2, sum2);
#endif
}

// MLX 0.32.2 rms_single_row reads four adjacent values per lane. All 24
// groups reconstruct the same second reduction in the original order.
threadgroup float partials[24];
sum = simd_sum(sum);
if (lane == 0) partials[sg] = sum;
#if DUAL
threadgroup float partials2[24];
sum2 = simd_sum(sum2);
if (lane == 0) partials2[sg] = sum2;
#endif
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = simd_sum(lane < 24 ? partials[lane] : 0.0f);
float inverse = metal::precise::rsqrt(total / float(streams_shape[2]) + 1e-5f);
#if DUAL
float total2 = simd_sum(lane < 24 ? partials2[lane] : 0.0f);
float inverse2 = metal::precise::rsqrt(total2 / float(streams_shape[2]) + 1e-5f);
#endif
for (uint j = 0; j < 4; ++j) {
    uint i = t * 3072 + c + j;
    normalized[i] = norm[c + j] * (mixed[j] * inverse);
#if DUAL
    shortcut[i] = norm2[c + j] * (other[j] * inverse2);
#endif
}
