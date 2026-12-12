// CBMC, little-endian tile. Only the integer packed-reader functions are reachable.
// cbmc native/tests/q4_exlr8_pair_proof.cpp --function main --unwind 17 --unwinding-assertions
#include <stddef.h>
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef float half;
#define device
#define thread
#define RATE2 4u
#define STATE_BITS 16u
#define VEC 1u
#define BOOK 7u
#define LUT_BITS 0u
#define E4M3 1
#ifndef TRELLIS_LAYOUT
#define TRELLIS_LAYOUT 2
#endif
#if TRELLIS_LAYOUT == 2
#define IN 2048u
#define OUT 512u
#elif TRELLIS_LAYOUT == 3
#define IN 512u
#define OUT 2048u
#else
#error Unsupported Qwen4 expert layout
#endif
template <typename T> T max(T a, T b) { return a > b ? a : b; }
template <typename T> T min(T a, T b);
template <typename T> T as_type(float);
uint mulhi(uint, uint);
float abs(float), exp2(float), rint(float), copysign(float, float), fma(float, float, float);
#include "../shaders/trellis_packed.h"
#include "../shaders/q4_exlr8_pair.h"
// The panel geometry and table index are reachable. Floating-point/Metal
// vector code is checked separately by the exhaustive physical test.
#include "../shaders/q4_exlr8_panel.h"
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
    uint group = nondet_uint();
    __CPROVER_assume(group < 4);
    uint c = q4_panel_column(group);
    __CPROVER_assert(c == group * 2 && c + 9 < 16,
                     "the four groups partition sixteen output columns");
    Q4Exlr8Window panel = q4_panel_next_column(q4_exlr8_window(c, i));
    Q4Exlr8Window target = q4_exlr8_window(c+1, i);
    __CPROVER_assert(panel.first == target.first && panel.next == target.next
                     && panel.shift == target.shift,
                     "second column pair uses precisely the next column's reader");
    uint state = nondet_uint();
    __CPROVER_assume(state <= 65535u);
    __CPROVER_assert(q4_panel_lut_index(state) == trellis_bsum(state * 0x83dcd12du)
                     && q4_panel_lut_index(state) <= 1020u,
                     "MUL1 index is the scalar unsigned byte sum within the table");
    // Actual gate/up or down matrix. Each block contains four strides of 32
    // columns. Prove the shortcut for every output, including both halves.
    const uint output = nondet_uint(), block = nondet_uint();
    const uint lane = nondet_uint(), step = nondet_uint();
    __CPROVER_assume(output < OUT && block < IN / 128u && lane < 32u && step < 4u);
    const uint base_k = block * 128u + lane;
    const uint k = base_k + 32u * step;
    const size_t byte0 = trellis_byte(output, base_k, 0u) & ~size_t(63u);
    const size_t addr = q4_decode_tile(byte0, step);
    __CPROVER_assert(addr == (trellis_byte(output, k, 0u) & ~size_t(63u)),
                     "hoisted decoder address selects the same 64-byte tile");
    __CPROVER_assert(addr % 64u == 0 && addr + 64u <= size_t(IN) * OUT / 4u,
                     "the complete decoder tile fits the expert payload");
    const Q4Exlr8Window initial = q4_exlr8_window(output, base_k);
    const Q4Exlr8Window advanced = q4_exlr8_window(output, k);
    __CPROVER_assert(initial.first == advanced.first && initial.next == advanced.next
                     && initial.shift == advanced.shift,
                     "the 24-bit ring window is invariant for all four K strides");
#ifdef EXLR8_COVER
    __CPROVER_cover(output == 0 && block == 0 && lane == 0 && step == 0);
    __CPROVER_cover(output == OUT - 1 && block == IN / 128u - 1 && lane == 31 && step == 3);
    __CPROVER_cover(window.shift <= 8);
    __CPROVER_cover(window.shift > 8 && window.next != 0);
    __CPROVER_cover(window.shift > 8 && window.next == 0);
#endif
}
