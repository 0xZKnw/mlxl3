// CBMC checks the index functions from the shipped Metal source. The floating-point
// codebook functions below are only declared for parsing and are outside this harness.
#include <stddef.h>

typedef unsigned int uint;
typedef unsigned short ushort;
typedef float half;
#define thread
const uint IN = 256, OUT = 256;
uint TRELLIS_LAYOUT, RATE2, STATE_BITS, VEC;
const uint BOOK = 0, LUT_BITS = 0, E4M3 = 0;
template <typename T> T max(T a, T b) { return a > b ? a : b; }
template <typename T> T min(T a, T b);
template <typename T> T as_type(float);
uint mulhi(uint, uint);
float abs(float), exp2(float), rint(float), copysign(float, float), fma(float, float, float);
#include "../shaders/trellis_packed.h"

extern "C" unsigned char nondet_byte();
extern "C" void __CPROVER_assume(bool);
extern "C" void __CPROVER_assert(bool, const char*);

struct Bytes {
    uint operator[](size_t position) const {
        __CPROVER_assert(position < size_t(IN) * OUT * RATE2 / 16,
                         "the production reader accesses only stored bytes");
        return nondet_byte();
    }
};

int main() {
    TRELLIS_LAYOUT = nondet_byte();
    RATE2 = nondet_byte();
    STATE_BITS = nondet_byte();
    VEC = nondet_byte();
    __CPROVER_assume(TRELLIS_LAYOUT <= 3 && STATE_BITS >= 1 && STATE_BITS <= 16);
    __CPROVER_assume(VEC == 1 || VEC == 2 || (TRELLIS_LAYOUT < 2 && (VEC == 4 || VEC == 8 || VEC == 16)));
    __CPROVER_assume(RATE2 >= 1 && RATE2 <= (TRELLIS_LAYOUT < 2 ? 16u : 12u));
    __CPROVER_assume((RATE2 % 2 == 0 || (TRELLIS_LAYOUT >= 2 && VEC == 2))
                     && RATE2 * VEC / 2 <= STATE_BITS);
    uint component;
    Bytes bytes;
    const uint state = trellis_state(bytes, nondet_byte(), nondet_byte(), component);
    __CPROVER_assert(component < VEC, "component selects an element of the codebook vector");
    __CPROVER_assert(state < (1u << STATE_BITS), "decoded state fits the declared lookup width");
}
