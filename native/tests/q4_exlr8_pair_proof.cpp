// CBMC, little-endian tile. Only the integer packed-reader functions are reachable.
// cbmc native/tests/q4_exlr8_pair_proof.cpp --function main --unwind 17 --unwinding-assertions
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
#ifndef TRELLIS_LAYOUT
#define TRELLIS_LAYOUT 2
#endif
template <typename T> T max(T a, T b) { return a > b ? a : b; }
template <typename T> T min(T a, T b);
template <typename T> T as_type(float);
uint mulhi(uint, uint);
float abs(float), exp2(float), rint(float), copysign(float, float), fma(float, float, float);
#include "../shaders/trellis_packed.h"
#include "../shaders/q4_exlr8_pair.h"
extern "C" uint nondet_uint();
extern "C" void __CPROVER_assume(bool);
extern "C" void __CPROVER_assert(bool, const char*);
extern "C" void __CPROVER_cover(__CPROVER_bool);

int main() {
    uint o = nondet_uint(), i = nondet_uint(), words[16];
    __CPROVER_assume(o < 8 && i < 16);
    for (uint j = 0; j < 16; ++j) words[j] = nondet_uint();
    const uchar *bytes = reinterpret_cast<const uchar *>(&words[0]);
    Q4Exlr8Window window = q4_exlr8_window(o, i);
    uint both = q4_exlr8_pair_bits(&words[0], window);
    uint component = 99;
    __CPROVER_assert((both >> 8u) == trellis_state(bytes, o, i, component),
                     "first state equals the reference ring reader");
    __CPROVER_assert((both & 65535u) == trellis_state(bytes, o + 8, i, component),
                     "second state equals the reference ring reader");
#ifdef EXLR8_COVER
    __CPROVER_cover(window.shift <= 8);
    __CPROVER_cover(window.shift > 8 && window.next != 0);
    __CPROVER_cover(window.shift > 8 && window.next == 0);
#endif
}
