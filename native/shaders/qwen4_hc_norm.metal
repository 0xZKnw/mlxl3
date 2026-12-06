// SPEED-2026-12-06-QWEN4-MIA-HC-GLUE: zero-centered RMS norm of one stream slice in one dispatch.
// Same arithmetic as the compiled MLX 0.32.2 chain square -> mean(-1) -> x * rsqrt(mean + eps)
// -> * (1 + w): the sum of squares follows `row_reduce_simple` (four contiguous elements per
// thread, `simd_sum` in the simdgroup, then `simd_sum` of the simdgroup totals on the first
// lanes). MLX writes the 1 / WIDTH constant of `mean` into its compiled kernel with seven
// significant digits; INVERSE_BITS holds that value, so the product is rounded before the sum
// with eps. One threadgroup of WIDTH / 4 threads per (row, stream).
uint t = thread_position_in_threadgroup.x;
uint group = threadgroup_position_in_grid.y;
ulong base = ulong(group) * WIDTH + ulong(t) * 4u;
float v[4];
for (int i = 0; i < 4; ++i) v[i] = x[base + ulong(i)];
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
uint stream = group % GROUPS;
for (int i = 0; i < 4; ++i) {
    float y = v[i] * scale;
    float g = 1.0f + gain[ulong(stream) * WIDTH + ulong(t) * 4u + ulong(i)];
    out[base + ulong(i)] = y * g;
}
