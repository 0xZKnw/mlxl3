// Each lane uses two adjacent columns and their partners eight columns
// away. Both partners come from the same packed eight-state window.
// The first half4 holds the MPP term, the second the SIMD term.
uint flat = thread_position_in_grid.x * 8;
half4 out[2];
#pragma clang loop unroll(full)
for (uint h = 0; h < 2; ++h) {
    uint i = flat + 4 * h;
    uint lane = (i >> 3) & 31;
    uint lr = ((lane & 16) >> 2) | ((lane & 6) >> 1);
    uint lc = ((lane & 8) >> 1) | ((lane & 1) << 1);
    uint tbase = ((i / 256) % (TK / 8)) * 8;
    uint r = i / (TK * 32) * 2 + ((i >> 2) & 1);
    uint tb = ((lr & 4) >> 1) | ((lr & 2) >> 1) | (((lr ^ (lr >> 1)) & 1) << 2);
    uint t = tbase + ((i & 4) ? lr : tb);
    uint j = r & 15;
    uint g = (r >> 4) & 7;
    uint z = (r / 128) % NS;
    uint block = r / (128 * NS);
    half4 values = half4(0);
    if (t < DEPTH) {
        uint tk = g + 8 * (t + z * DEPTH);
        const device uint *p = trellis + (tk * (N / 16) + block) * (K * 8);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 2; ++c) {
            uint word = (lc + c) * 4 + ((j & 6) >> 1);
#if K == 4
            ulong bits = (ulong(p[(word + 31) & 31]) << 32) | ulong(p[word]);
#else
            ulong bits = ar20_window8(p, word, K);
#endif
            uint state = ((j & 8) >> 2) + (j & 1);
            values[c] = half(mlxl3_decode_codeword(uint(bits >> ((7 - state) * K)), 1));
            values[c + 2] = half(mlxl3_decode_codeword(uint(bits >> ((3 - state) * K)), 1));
        }
    }
    out[h] = values;
}
reinterpret_cast<device uint4*>(v)[flat / 8] =
    uint4(as_type<uint2>(out[0]), as_type<uint2>(out[1]));
