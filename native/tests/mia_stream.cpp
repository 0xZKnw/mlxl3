// The Metal shader is the source of the two lane-address expressions.
#define MIA_STREAM_INDEX_ONLY
#include "../shaders/_qmv_mapped_tile_kernel.metal"

extern "C" unsigned nondet_uint();
extern "C" void __CPROVER_assume(bool);
extern "C" void __CPROVER_assert(bool, const char*);
extern "C" void __CPROVER_cover(__CPROVER_bool);

int main() {
    unsigned lane = nondet_uint(), j = nondet_uint();
    __CPROVER_assume(lane < 32 && j < 8);
    const unsigned lo = MIA_LO(lane), hi = MIA_HI(lane);
    __CPROVER_assert(lo < 32 && hi < 32 && lo != hi, "both half words in tile");
    __CPROVER_assert(lo / 2 == lane / 2 && lo % 2 != lane % 2, "current lane, big-endian bit order");
    unsigned last = (lane + 31) % 32;
    __CPROVER_assert(hi / 2 == last / 2 && hi % 2 != last % 2, "previous half including tile wrap");
    unsigned prev = nondet_uint(), cur = nondet_uint();
    unsigned window = lane % 2 ? cur : (prev << 16) | (cur >> 16);
    unsigned long long ring = ((unsigned long long)prev << 32) | cur;
    unsigned end = 2 * (8 * (lane % 2) + j + 1);
    __CPROVER_assert(((window >> (14 - j * 2)) & 65535) == ((ring >> (32 - end)) & 65535),
                      "every state matches extraction from adjacent words");
#ifdef MIA_COVER
    __CPROVER_cover(lane == 0 && j == 0 && hi == 30);
    __CPROVER_cover(lane == 31 && j == 7 && lo == 30);
#endif
}
