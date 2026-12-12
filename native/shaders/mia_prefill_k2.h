// The 512-bit EXL3 K2 tile is an MSB-first ring of 16 uints. In little-endian
// memory the high half of each uint follows its low half.
inline uint mia_prefill_k2_state(const device ushort* tile, uint source) {
    uint half_index = source >> 3u;
    uint low = tile[half_index ^ 1u];
    uint high = tile[((half_index + 31u) & 31u) ^ 1u];
    uint window = (high << 16u) | low;
    return (window >> (14u - 2u * (source & 7u))) & 0xffffu;
}
