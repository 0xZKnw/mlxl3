// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdint.h>

struct Expert { uint32_t up, down, in1, out1, in2, out2, k, pad; };

inline bool nanoSpanFits(uint32_t bytes, uint32_t off, uint32_t len) {
    return off % 8 == 0 && off >= 16 && off <= bytes && len <= bytes - off;
}

// Rust checks the complete safetensors layout and rejects aliases. Bound
// every range again at the ABI before launching any parallel file reads.
inline bool validExpert(const Expert& e, uint32_t bytes) {
    return (e.k == 1 || e.k == 2) && e.pad == 0 &&
           nanoSpanFits(bytes, e.up, 786432) && nanoSpanFits(bytes, e.down, 393216 * e.k) &&
           nanoSpanFits(bytes, e.in1, 1536) && nanoSpanFits(bytes, e.out1, 8192) &&
           nanoSpanFits(bytes, e.in2, 8192) && nanoSpanFits(bytes, e.out2, 1536);
}

// Byte offsets into the layer-wide Metal buffers. Only the scratch, plan
// and dispatch geometry remain local to each 128-token block.
struct NanoOffsets { uint32_t input, routing, output; };

inline bool nanoOffsets(uint32_t start, uint32_t count, NanoOffsets& offsets) {
    if (start >= 2048 || start % 128 || !count || count > 128) return false;
    offsets.input = start * 768 * 2;
    offsets.routing = start * 10 * 4;
    offsets.output = start * 768 * 4;
    return true;
}
