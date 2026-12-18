// SPDX-License-Identifier: GPL-3.0-or-later
#include "nano/shard.hpp"
#include <assert.h>

static void checkBlock(uint32_t start, uint32_t count) {
    NanoOffsets block;
    bool ok = nanoOffsets(start, count, block);
    assert(ok == (start % 128 == 0 && start < 2048 && count >= 1 && count <= 128));
    if (ok) {
        assert(block.input % 256 == 0 && block.output % 256 == 0 && block.routing % 256 == 0);
        assert(block.input + count * 1536 == (start + count) * 1536 &&
               block.input + count * 1536 <= 2048 * 1536);
        assert(block.output + count * 3072 == (start + count) * 3072 &&
               block.output + count * 3072 <= 2048 * 3072);
        assert(block.routing + count * 40 == (start + count) * 40 &&
               block.routing + count * 40 <= 2048 * 40);
    }
}

#ifdef NANO_CBMC
extern unsigned nondet_uint();
int main() {
    checkBlock(nondet_uint(), nondet_uint());
}
#else
int main() {
    for (uint32_t start = 0; start <= 2048; ++start) {
        for (uint32_t count = 0; count <= 129; ++count) checkBlock(start, count);
        checkBlock(start, UINT32_MAX);
    }
    checkBlock(UINT32_MAX, 128);
}
#endif
