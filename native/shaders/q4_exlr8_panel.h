// Four outputs (o, o+8, o+1, o+9) belong to one physical K2 tile.
inline uint q4_panel_column(uint group) {
    return 16u * (group / 4u) + 2u * (group % 4u);
}

// A stride of 32 K positions skips 16 physical 64-byte tiles within a 128 block.
inline size_t q4_decode_tile(size_t byte0, uint step) {
    return byte0 + step * 1024u;
}

inline uint q4_panel_lut_index(uint state) {
    uint h = state * 0x83dcd12du;
    uint pairs = (h & 0x00ff00ffu) + ((h >> 8u) & 0x00ff00ffu);
    return (pairs & 65535u) + (pairs >> 16u);
}

#ifndef __CPROVER__
inline half q4_panel_value(uint state) {
    return as_type<half>(q4_mul1_lut[q4_panel_lut_index(state)]);
}
#endif

inline Q4Exlr8Window q4_panel_next_column(Q4Exlr8Window w) {
    // Advancing o by one advances the stream by 32 slots (64 bits).
    w.first = (w.first + 2u) & 15u;
    w.next = (w.next + 2u) & 15u;
    return w;
}

#ifndef __CPROVER__
inline half4 q4_panel_weights(device const uchar *tile, Q4Exlr8Window w) {
    device const uint *words = reinterpret_cast<device const uint *>(tile);
    uint a = q4_exlr8_pair_bits(words, w);
    uint b = q4_exlr8_pair_bits(words, q4_panel_next_column(w));
    return half4(q4_panel_value(a >> 8u), q4_panel_value(a & 65535u),
                 q4_panel_value(b >> 8u), q4_panel_value(b & 65535u));
}
#endif
