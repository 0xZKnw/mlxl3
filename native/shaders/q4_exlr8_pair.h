// Neighboring halves of an output tile (o, o+8) are four stream positions apart.
// Their two 16-bit states occupy a single 24-bit window in the 512-bit ring.
struct Q4Exlr8Window {
    uint first, next, shift;
};

inline Q4Exlr8Window q4_exlr8_window(uint o, uint i) {
    uint slot = ((o % 8u) * 4u + (i % 8u) / 2u) * 8u + (i % 16u) / 8u * 2u + i % 2u;
    uint start = (2u * slot + 498u) & 511u;
    Q4Exlr8Window window;
    window.first = start >> 5;
    window.next = (window.first + 1u) & 15u;
    window.shift = start & 31u;
    return window;
}

inline uint q4_exlr8_pair_bits(device const uint *words, Q4Exlr8Window w) {
    uint a = words[w.first];
    if (w.shift <= 8u) return (a >> (8u - w.shift)) & 0xffffffu;
    return ((a << w.shift) | (words[w.next] >> (32u - w.shift))) >> 8u;
}

#ifndef __CPROVER__
// MUL1's finite half result has magnitude < 4. E4M3 normals discard
// seven half mantissa bits, with ties to even. Below 2^-6 the grid is 2^-9.
inline float q4_exlr8_mul1(uint state) {
    uint h = state * 0x83dcd12du;
    uint pair_sums = (h & 0x00ff00ffu) + ((h >> 8u) & 0x00ff00ffu);
    uint sum = (pair_sums & 65535u) + (pair_sums >> 16u);
    half v = half(fma(float(1024u + sum), 0.00676727294921875f, -10.3828125f));
    uint bits = as_type<ushort>(v), magnitude = bits & 0x7fffu;
    if (magnitude < 0x2400u)
        return copysign(rint(abs(float(v)) * 512.f) * 0.001953125f, float(v));
    uint rounded = (magnitude + 63u + ((magnitude >> 7u) & 1u)) & ~127u;
    return float(as_type<half>(ushort((bits & 0x8000u) | rounded)));
}
#endif
