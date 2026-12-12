// One K2 tile is sixteen little-endian uint32 words. Stream bits are MSB first
// within each word. A state ends after the current two bits, wrapping on the tile.
inline uint q4_exlr8_state(device const uchar *packed, uint o, uint i) {
#if EXLR8_REFERENCE
    uint component = 0u;
    return trellis_state(packed, o, i, component);
#else
    uint r = o & 15u, c = i & 15u;
    uint slot = ((r % 8u) * 4u + (c % 8u) / 2u) * 8u + (r / 8u) * 4u + (c / 8u) * 2u + c % 2u;
    uint start = (2u * slot + 498u) & 511u;
    size_t base = trellis_byte(o, i, 0u) & ~size_t(63u);
    device const uint *words = reinterpret_cast<device const uint *>(packed + base);
    uint word = start >> 5, shift = start & 31u, a = words[word];
    if (shift <= 16u) return (a >> (16u - shift)) & 65535u;
    return ((a << shift) | (words[(word + 1u) & 15u] >> (32u - shift))) >> 16;
#endif
}
