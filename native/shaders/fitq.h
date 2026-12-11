// FITQ 1.0 section 6. Words are little-endian; the coarse ring is read MSB first.
constant constexpr uint syav[4] = {0x229c08b7u, 0x1721c301u, 0x1cbe79b1u, 0xef93fdedu};
constant constexpr uint fitq_k0[4] = {0xa4b0a0d3u, 0x56a38bfbu, 0x67bc822du, 0xed744423u};
constant constexpr uint fitq_k1[4] = {0xca260199u, 0xe0a3bae7u, 0x30541ca5u, 0x6764aa37u};

template <typename P> inline uint fitq_word(P tile, uint t, uint count, uint code) {
    const uint phase = t % 4;
    const uint stride = code < 3 ? (8 + code * 2) : (code == 3 ? 6 : 8);
    const uint length = code == 3 ? 24 : 32, bits = count / 4 * stride;
    const uint start = ((t + 1) * stride + bits - length) % bits;
    const uint nw = (bits + 31) / 32, j = start / 32, shift = start % 32;
    uint x;
    if (bits % 32 == 0) {
        ulong pair = (ulong(tile[j]) << 32) | ulong(tile[(j + 1) % nw]);
        x = uint((pair << shift) >> (64 - length));
    } else {
        x = 0;
        for (uint b = 0; b < length; ++b) {
            uint pos = (start + b) % bits;
            x = (x << 1) | ((tile[pos / 32] >> (31 - pos % 32)) & 1u);
        }
    }
    uint output;
    if (code < 3) {
        uint a = x * syav[phase];
        output = a + (a & 0x87878787u) * 17u;
    } else {
        uint a = x * fitq_k0[phase];
        uint coarse = (a & 0x0f0f0f0fu) + ((a >> 4) & 0x0f0f0f0fu);
        if (code > 3) coarse += (x * fitq_k1[phase]) & 0x0f0f0f0fu;
        uint fine;
        if (code == 5) {
            uint g = nw + 3 * (t / 8), s = t % 8;
            if (s < 6) fine = (tile[g + s / 2] >> (3 * (s % 2))) & 0x07070707u;
            else if (s == 6) fine = ((tile[g] >> 6) & 0x03030303u) | ((tile[g + 1] >> 4) & 0x04040404u);
            else fine = ((tile[g + 1] >> 7) & 0x01010101u) | ((tile[g + 2] >> 5) & 0x06060606u);
        } else if (code == 6) fine = (tile[nw + t / 2] >> (4 * (t % 2))) & 0x0f0f0f0fu;
        else fine = (tile[nw + t / 4] >> (2 * (t % 4))) & 0x03030303u;
        output = code == 5 ? 4u * coarse + 7u * fine : (code == 6 ? 4u * coarse + 3u * fine : coarse + 4u * fine);
    }
    return output;
}

template <uint Code, typename P> inline uint fitq_decode4(P tile, uint t, uint count) {
    return fitq_word(tile, t, count, Code);
}

#ifndef FITQ_ONLY_QUADS
template <typename P> inline uint fitq_decode(P tile, uint slot, uint count) {
    return (fitq_word(tile, slot / 4, count, CODE) >> (8 * (slot % 4))) & 255u;
}
#endif
