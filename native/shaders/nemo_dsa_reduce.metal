uint lane = thread_position_in_grid.x % 32u;
uint head = thread_position_in_grid.x / 32u;
uint base = head * 32 * 258;
uint part = base + lane*258;
float peak = parts[part+256];
float factor = exp(peak - simd_max(peak));
float denom = simd_sum(parts[part+257] * factor);
float4 a = 0, b = 0;
for (uint i = 0; i < 32; ++i) {
    float w = simd_broadcast(factor,i);
    uint off = base + 258*i + lane*4;
    a += float4(parts[off],parts[off+1],parts[off+2],parts[off+3])*w;
    b += float4(parts[off+128],parts[off+129],parts[off+130],parts[off+131])*w;
}
for (uint j = 0; j < 4; ++j) {
    result[head*256+lane*4+j] = a[j]/denom;
    result[head*256+128+lane*4+j] = b[j]/denom;
}
