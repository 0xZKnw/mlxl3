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
