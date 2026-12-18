// One SIMD group per head and 64 selected positions. No expanded history
// or [queries, topk, head_dim] gather buffer. Store online softmax partials.
device const uint* pages[16] = {kv0,kv1,kv2,kv3,kv4,kv5,kv6,kv7,
                                kv8,kv9,kv10,kv11,kv12,kv13,kv14,kv15};
uint lane = thread_position_in_grid.x % 32u;
uint split = thread_position_in_grid.x / 32u;
uint head = thread_position_in_grid.y;
uint row = head / 16u;
uint base = head*256 + lane*4;
float4 qa = float4(q[base],q[base+1],q[base+2],q[base+3]);
float4 qb = float4(q[base+128],q[base+129],q[base+130],q[base+131]);
float4 va = 0, vb = 0;
float total = 0, peak = -FLT_MAX;
for (uint j = 0; j < 64; ++j) {
    uint id = selected[row*2048 + split*64 + j];
    if (id > first[0]+row || id >= 131072u) continue;
    device const uint* p = pages[id/8192] + (id%8192)*132;
    float4 ka = nemo_unpack(p[lane]) * as_type<float>(p[128]);
    float4 kb = nemo_unpack(p[lane+32]) * as_type<float>(p[129]);
    float score = simd_sum(dot(qa,ka) + dot(qb,kb)) * 0.0625f;
    float next = max(peak,score);
    float old = exp(peak-next), weight = exp(score-next);
    va = va*old + nemo_unpack(p[lane+64]) * (weight*as_type<float>(p[130]));
    vb = vb*old + nemo_unpack(p[lane+96]) * (weight*as_type<float>(p[131]));
    total = total*old + weight;
    peak = next;
}
uint out = (head*32 + split)*258;
for (uint j = 0; j < 4; ++j) {
    parts[out+4*lane+j] = va[j];
    parts[out+128+4*lane+j] = vb[j];
}
if (lane == 0) {
    parts[out+256] = peak;
    parts[out+257] = total;
}
