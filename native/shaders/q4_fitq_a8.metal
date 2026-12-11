const uint lane = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.y;
const size_t base = size_t(row) * WIDTH;
float m = 1.e-8f;
for (uint k=lane; k<WIDTH; k+=32) m = max(m,abs(x[base+k]));
m = simd_max(m);
const float mul = 127.f / m;
int sum = 0;
for (uint k=lane; k<WIDTH; k+=32) {
    const int a = int(clamp(rint(x[base+k]*mul),-127.f,127.f));
    quant[base+k] = char(a);
    sum += a;
}
sum = simd_sum(sum);
if (lane==0) { scale[row]=m/127.f; sums[row]=sum; }
