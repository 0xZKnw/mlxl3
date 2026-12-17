// One SIMD group per 128 finite FP16 inputs. Four bytes per word, low byte first.
uint t = thread_position_in_grid.x;
uint row = t / 160u;
uint group = (t / 32u) % 5u;
uint lane = t % 32u;
float4 v = float4(x[4*t], x[4*t+1], x[4*t+2], x[4*t+3]);
float4 a = abs(v);
float peak = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
// ceil_pow2(peak / 448), with 448 = 1.75 * 2^8. No reciprocal
// rounding at the boundary. All nonzero half inputs are normal as float.
uint bits = as_type<uint>(peak);
uint exponent = (bits >> 23) - 8u + uint((bits & 0x7fffffu) > 0x600000u);
uint scale = bits == 0 ? 0u : (exponent << 23);
float4 scaled = a * as_type<float>(bits == 0 ? 0u : ((254u - exponent) << 23));
uint word = 0;
for (uint i = 0; i < 4; ++i) {
    // E4M3FN round-to-nearest-even, including the subnormal/normal boundary.
    uint b = as_type<uint>(scaled[i]);
    uint mag = b < 0x3c800000u ? uint(rint(scaled[i] * 512.0f))
        : ((b + 0x7ffffu + ((b >> 20) & 1u)) >> 20) - 960u;
    uint sign = (as_type<ushort>(x[4*t+i]) >> 8) & 128u;
    word |= (sign | min(mag, 126u)) << (8*i);
}
if (group < 4) {
    kv[row*132 + group*32 + lane] = word;
    if (lane == 0) kv[row*132 + 128 + group] = scale;
} else {
    keys[row*32 + lane] = word;
    if (lane == 0) scales[row] = as_type<float>(scale);
}
