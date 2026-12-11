// Decode each four-weight word once for up to four assignments with the same expert.
// A SIMD group owns one output row of each assignment. Store back in original route-slot order.
constant constexpr uint q4_words[] = {16, 20, 24, 28, 32, 40, 48};
constant constexpr uint q4_centre256[] = {32347, 32347, 32347, 5376, 7296, 29312, 28800};

template <uint Code>
inline void q4_fitq_dot(device const uint* packed, device const int8_t* x,
                        thread const uint* xrows, uint nr, uint o, uint lane, thread int* sums) {
    for (uint k = 4 * lane; k < IN; k += 128) {
        const uint first = q4_fitq_tile_start(IN, q4_words[Code], o, k);
        const uint word = fitq_decode4<Code>(packed + first, q4_fitq_step(o, k), 256);
        const uchar4 w = as_type<uchar4>(word);
        for (uint j = 0; j < nr; ++j) {
            device const int8_t* a = x + size_t(xrows[j]) * IN + k;
            sums[j] += int(a[0])*int(w.x) + int(a[1])*int(w.y)
                     + int(a[2])*int(w.z) + int(a[3])*int(w.w);
        }
    }
}
