const uint lane = thread_position_in_threadgroup.x;
const uint o = threadgroup_position_in_grid.y;
const uint first = threadgroup_position_in_grid.z * GROUP;
const uint count = min(uint(GROUP), uint(ids_shape[0]) - first);
uint slots[GROUP];
for (uint j=0; j<count; ++j) {
#if GROUP == 1
    slots[j] = first;
#else
    slots[j] = order[first+j];
#endif
}
uint next = 0;
while (next < count) {
    const uint e = uint(ids[slots[next]]);
    uint n = 1;
    while (next+n < count && uint(ids[slots[next+n]]) == e) ++n;
    if (e >= EXPERTS) {
        if (lane == 0) for (uint j=0; j<n; ++j) y[size_t(slots[next+j])*OUT + o] = 0.f;
        next += n;
        continue;
    }
    uint xrows[GROUP];
    int acc[GROUP] = {};
    for (uint j=0; j<n; ++j) xrows[j] = slots[next+j] / X_REPEAT;
    device const uint* stream = packed + desc[e*3];
    const uint code = desc[e*3 + 1];
    switch (code) {
#define Q4_CASE(c) case c: q4_fitq_dot<c>(stream, x, xrows, n, o, lane, acc); break;
        Q4_CASE(0) Q4_CASE(1) Q4_CASE(2) Q4_CASE(3) Q4_CASE(4) Q4_CASE(5) Q4_CASE(6)
#undef Q4_CASE
    }
    const uint centre = q4_centre256[code];
    const float unit = as_type<float>(desc[e*3 + 2]);
    for (uint j=0; j<n; ++j) {
        const int v = simd_sum(acc[j]);
        if (lane == 0) {
            const int s = xsum[xrows[j]];
            const float dot = float(q4_fitq_integer_part(v, s, centre)) - (float(centre & 255u)/256.f)*float(s);
            y[size_t(slots[next+j])*OUT+o] = ((dot * xscale[xrows[j]]) * unit) * float(scale[e*OUT+o]);
        }
    }
    next += n;
}
