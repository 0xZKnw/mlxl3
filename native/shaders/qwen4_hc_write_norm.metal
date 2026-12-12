// One threadgroup per stream-row, as in qwen4_hc_norm.metal.
uint t = thread_position_in_threadgroup.x;
uint group = threadgroup_position_in_grid.y;
uint row = group / GROUPS;
uint stream = group % GROUPS;
ulong h = ulong(t) * 4u;
ulong base = ulong(group) * WIDTH + h;
float v[4];
for (int i = 0; i < 4; ++i) {
    #pragma clang fp contract(off)
    float b = float(branch[ulong(row) * WIDTH + h + ulong(i)]);
    float product = b * gate[group];
    v[i] = streams[base + ulong(i)] + product;
    state[base + ulong(i)] = v[i];
}
// Preserve the two-stage SIMD reduction, the rounded reciprocal of WIDTH
// and the multiplication order of the standalone zero-centered norm.
float total = 0.0f;
for (int i = 0; i < 4; ++i) {
    float square = v[i] * v[i];
    total = square + total;
}
total = simd_sum(total);
threadgroup float shared[32];
threadgroup float result[1];
if (thread_index_in_simdgroup == 0u) shared[simdgroup_index_in_threadgroup] = total;
threadgroup_barrier(mem_flags::mem_threadgroup);
float value = (t < SIMDGROUPS) ? shared[t] : 0.0f;
total = simd_sum(value);
if (t == 0u) result[0] = total;
threadgroup_barrier(mem_flags::mem_threadgroup);
float mean = result[0] * as_type<float>(uint(INVERSE_BITS));
float scale = metal::precise::rsqrt(mean + as_type<float>(uint(EPS_BITS)));
for (int i = 0; i < 4; ++i) {
    float y = v[i] * scale;
    float g = 1.0f + gain[ulong(stream) * WIDTH + h + ulong(i)];
    normalized[base + ulong(i)] = y * g;
}
