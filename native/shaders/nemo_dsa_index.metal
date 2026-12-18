// One SIMD group scores one index key against all four query heads.
// Negate for ascending argsort. The causal limit is local to this page.
uint col = thread_position_in_grid.x / 32u;
uint lane = thread_position_in_grid.x % 32u;
uint row = thread_position_in_grid.y;
uint width = keys_shape[0];
if (int(col) > offset[0] + int(row)) {
    if (lane == 0) costs[row*width + col] = INFINITY;
    return;
}
float4 k = nemo_unpack(keys[col*32 + lane]) * scales[col];
float value = 0;
for (uint h = 0; h < 4; ++h) {
    uint start = row*640 + h*128 + lane*4;
    float4 q = float4(query[start],query[start+1],query[start+2],query[start+3]);
    float score = simd_sum(dot(k,q));
    value += max(score,0.0f) * weights[4*row+h];
}
if (lane == 0) costs[row*width + col] = -value * 0.04419417382415922f;
