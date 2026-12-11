// CBMC 6.11.0, little endian. Build once per TRELLIS_LAYOUT (2 and 3).
// All 512 bits of one aligned K2 tile and all 256 positions are symbolic.
// The floating-point codebook functions are outside this harness.
#include <stddef.h>
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef float half;
#define device
#define thread
#define IN 128u
#define OUT 128u
#define RATE2 4u
#define STATE_BITS 16u
#define VEC 1u
#define BOOK 7u
#define LUT_BITS 0u
#define E4M3 1
#define EXLR8_REFERENCE 0
#ifndef TRELLIS_LAYOUT
#define TRELLIS_LAYOUT 2
#endif
template <typename T> T max(T a, T b) { return a > b ? a : b; }
template <typename T> T min(T a, T b);
template <typename T> T as_type(float);
uint mulhi(uint, uint);
float abs(float), exp2(float), rint(float), copysign(float, float), fma(float, float, float);
#include "../shaders/trellis_packed.h"
#include "../shaders/q4_exlr8_state.h"
extern "C" uint nondet_uint();
extern "C" void __CPROVER_assume(bool);
extern "C" void __CPROVER_assert(bool, const char*);
extern "C" void __CPROVER_cover(__CPROVER_bool);

int main() {
    uint o = nondet_uint(), i = nondet_uint();
    __CPROVER_assume(o < 16 && i < 16);
    uint words[16];
    for (uint j = 0; j < 16; ++j) words[j] = nondet_uint();
    const uchar *bytes = reinterpret_cast<const uchar *>(&words[0]);
    uint component = 99;
    uint slow = trellis_state(bytes, o, i, component);
    uint fast = q4_exlr8_state(bytes, o, i);
    __CPROVER_assert(fast == slow && component == 0,
                     "K2 word extraction equals the byte reader for all tile bits and positions");
#ifdef EXLR8_COVER
    // slot 7 starts exactly at bit 0, slot 0 crosses the last-to-first word
    // boundary and slot 16 spans two other words starting at bit 18.
    __CPROVER_cover(o == 8 && i == 9);
    __CPROVER_cover(o == 0 && i == 0);
    __CPROVER_cover(o == 0 && i == 4);
    __CPROVER_cover(fast == 65535u);
#endif
}
