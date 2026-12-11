// TRELLIS_LAYOUT: natural QTIP/GLQ, MMA-interleaved, EXLR8 output or input units.
// Each stream wraps within its own 16 x 16 tile. IN, OUT contain logical element counts.
inline size_t trellis_byte(uint o, uint i, uint b) {
    uint tr = o / 16, tc = i / 16;
    if (TRELLIS_LAYOUT == 1) {
        const uint k = max(1u, RATE2 / 2u);
        size_t group = size_t(tr / 2) * (IN / 32) + tc / 2;
        return ((((group * 32 + b / k) * 2 + tc % 2) * 2 + tr % 2) * k + k - 1 - b % k);
    }
    size_t tile;
    if (TRELLIS_LAYOUT == 2) tile = (size_t(o / 128) * (IN / 16) + tc) * 8 + tr % 8;
    else if (TRELLIS_LAYOUT == 3) tile = ((size_t(i / 128) * (OUT / 128) + o / 128) * 8 + tc % 8) * 8 + tr % 8;
    else tile = size_t(tr) * (IN / 16) + tc;
    return tile * (16 * RATE2) + (b ^ (TRELLIS_LAYOUT >= 2 ? 3u : 1u));
}
template <typename P>
inline uint trellis_state(P packed, uint o, uint i, thread uint &component) {
    uint r = o % 16, c = i % 16;
    uint slot = r * 16 + c;
    if (TRELLIS_LAYOUT == 1) slot = ((((r % 8) * 4 + (c % 8) / 2) * 2 + c / 8) * 2 + r / 8) * 2 + c % 2;
    if (TRELLIS_LAYOUT >= 2) slot = ((r % 8) * 4 + (c % 8) / 2) * 8 + (r / 8) * 4 + (c / 8) * 2 + c % 2;
    component = slot % VEC;
    const uint tile_bits = 128 * RATE2, step = (RATE2 * VEC) / 2;
    uint start = (slot / VEC) * step;
    if (TRELLIS_LAYOUT >= 2) start = (start + step + tile_bits - STATE_BITS) % tile_bits;
    uint word = 0;
    for (uint n = 0; n < 4; ++n) {
        uint b = (start / 8 + n) % (tile_bits / 8);
        word = (word << 8) | packed[trellis_byte(o, i, b)];
    }
    return (word >> (32 - (start % 8) - STATE_BITS)) & ((1u << STATE_BITS) - 1u);
}
inline uint trellis_bsum(uint w) { return (w & 255) + ((w >> 8) & 255) + ((w >> 16) & 255) + (w >> 24); }
inline uint trellis_hmask(uint h) { return (h & 0x8fff8fffu) ^ 0x3b603b60u; }
inline float trellis_pair_sum(uint lo, uint hi) {
    return float(as_type<half>(ushort(lo)) + as_type<half>(ushort(hi >> 16)));
}
template <typename T>
inline float trellis_value(uint s, uint c, T lut) {
    if (BOOK == 0) return lut[s * VEC + c];
    if (BOOK == 1 || BOOK == 2) {
        uint h = (s + 1) * s;
        uint ix = (h >> ((BOOK == 2 ? 15u : 16u) - LUT_BITS)) & ((1u << LUT_BITS) - 1u);
        float v = lut[ix * VEC + c];
        return BOOK == 2 && c == 0 && ((h >> 15) & 1) ? -v : v;
    }
    if (BOOK == 3 || BOOK == 4) {
        uint h = BOOK == 3 ? s * 34038481u + 76625530u : s * 264435761u + 1013904223u;
        if (BOOK == 4) h += mulhi(h, 1664525u);
        return (float(trellis_bsum(h)) - 510.0f) / 147.800537109375f;
    }
    if (BOOK == 5) {
        uint h = trellis_hmask(s * 89226354u + 64248484u);
        return trellis_pair_sum(h, h);
    }
    float value;
    if (BOOK == 6 || BOOK == 8) {
        uint a = trellis_hmask(s * 0xcbac1fedu);
        uint b = BOOK == 6 ? a : trellis_hmask(s * 0xbca14c51u);
        value = c == 0 ? trellis_pair_sum(a,b) : trellis_pair_sum(b,a);
    } else {
        uint a = BOOK == 7 ? s * 0x83dcd12du : s * 0x13755ec1u;
        uint b = BOOK == 7 ? a : s * 0xf8d9b559u;
        uint sum = trellis_bsum(c == 0 ? ((a & 65535u) | (b & 0xffff0000u)) : ((b & 65535u) | (a & 0xffff0000u)));
        if (!E4M3) return (float(sum) - 510.f) * 0.00676727294921875f;
        value = float(half(fma(float(1024u+sum), 0.00676727294921875f, -10.3828125f)));
    }
    if (!E4M3 || value == 0.f) return value;
    float a = min(abs(value), 448.f);
    int e = int(as_type<uint>(a) >> 23) - 127;
    float step = exp2(float(max(e - 3, -9)));
    return copysign(rint(a / step) * step, value);
}
