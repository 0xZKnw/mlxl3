// One SIMD group per output column and routed projection. The descriptor
// uses uint32 word offsets. A tile is a ring of 8*K words, MSB first.
uint row = threadgroup_position_in_grid.y;
uint col = threadgroup_position_in_grid.x;
uint lane = thread_index_in_simdgroup;
uint expert = routes[row / PROJECTIONS];
if (expert >= EXPERTS) return;
uint d = 4u * ((row % PROJECTIONS) * EXPERTS + expert);
uint base = desc[d], pitch = desc[d+1], words = desc[d+2], cb = desc[d+3];
uint pair_bits = words / 4u;
float acc = 0.0f;
for (uint i = lane; i < INPUT_DIMS; i += 32u) {
    uint tile = base + (i >> 4) * pitch + (col >> 4) * words;
    uint t = exl3_inv[((i & 15u) << 4) | (col & 15u)];
    // For half rates even positions take floor(K) bits, odd ones ceil(K).
    uint end = 32u * words + ((t + 1u) * pair_bits >> 1);
    uint first = ((end - 16u) >> 5) % words;
    uint last = ((end - 1u) >> 5) % words;
    ulong window = (ulong(trellis[tile + first]) << 32) | ulong(trellis[tile + last]);
    uint state = uint(window >> ((0u - end) & 31u)) & 65535u;
    float value = cb == 2u ? exl_mul1(state, 2) :
                  cb == 1u ? exl_mcg(state, 1) : exl_default(state, 0);
    acc = fma(float(xhat[row * INPUT_DIMS + i]), value, acc);
}
acc = simd_sum(acc);
if (lane == 0u) yhat[row * OUTPUT_DIMS + col] = acc;
