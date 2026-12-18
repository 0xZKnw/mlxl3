// W1 has one FP32 accumulator per column here, prior to scaling.
// Each shuffle group holds four adjacent values in each of 32 lanes.
uint r = thread_position_in_grid.y;
uint w = uint(mid_shape[2]) / 4;
uint c = thread_position_in_grid.x;
uint at = r * w + c;
half4 answer = 0;
if (r < uint(mid_shape[0])) {
    uint lane = thread_index_in_simdgroup;
    half4 v = half4(reinterpret_cast<device const float4*>(mid)[at]);
    half4 z = exact_hadamard(v, lane) * reinterpret_cast<device const half4*>(svh)[c];
    float4 h = 16.0f * precise::tanh(float4(z) * 0.0625f);
    float4 a = select(h, float4(0.0f), h <= 0.0f);
    half4 u = half4(a*a) * reinterpret_cast<device const half4*>(suh)[c];
    answer = exact_hadamard(u, lane);
}
reinterpret_cast<device half4*>(xhat)[at] = answer;
