// Prove the Metal index/centering helpers used by Morrowmake 3.20 gate_up and down,
// for every legal coordinate, width code and accumulator admitted by these shapes.
typedef unsigned int uint;
#include "../shaders/q4_fitq_index.h"
extern "C" uint nondet_u32();
extern "C" int nondet_i32();
extern "C" bool nondet_bool();
extern "C" void __CPROVER_assume(bool);
extern "C" void __CPROVER_assert(bool, const char*);
extern "C" void __CPROVER_cover(__CPROVER_bool);

int main() {
#if defined(PROOF_CODE) && defined(PROOF_DOWN)
#if PROOF_CODE < 0 || PROOF_CODE >= 7 || PROOF_DOWN < 0 || PROOF_DOWN > 1
#error Invalid FITQ proof configuration
#endif
    const bool down = PROOF_DOWN;
    const uint code = PROOF_CODE;
#else
    const bool down = nondet_bool();
    const uint code = nondet_u32();
#endif
    const uint input = down ? 512 : 2048;
    const uint output = down ? 2048 : 1024;
    const uint words_by_code[] = {16, 20, 24, 28, 32, 40, 48};
    const uint centres[] = {32347, 32347, 32347, 5376, 7296, 29312, 28800};
    const uint o = nondet_u32(), k = nondet_u32();
    __CPROVER_assume(code < 7 && o < output && k < input && k % 4 == 0);
    const uint words = words_by_code[code], count = (input / 16) * (output / 16) * words;
    const uint start = q4_fitq_tile_start(input, words, o, k);
    const uint step = q4_fitq_step(o, k);
    __CPROVER_assert(start <= count - words, "complete stream inside expert record");
    __CPROVER_assert(step < 64, "four-byte step inside one complete 16x16 tile");
    // Recover the logical matrix coordinate for each of the four adjacent values.
    const uint v = nondet_u32();
    __CPROVER_assume(v < 4);
    // Identify the containing tile from the dense row-major scalar address. Checking
    // its word offset avoids a symbolic division by the selected format's tile size.
    const uint dense = o*input + k;
    const uint tile = (dense/(16*input))*(input/16) + (dense%input)/16;
    __CPROVER_assert(start == tile*words, "stream offset agrees with dense coordinate");
    __CPROVER_assert((tile / (input/16))*16 + (4*step+v)/16 == o, "recovers source output row");
    __CPROVER_assert((tile % (input/16))*16 + (4*step+v)%16 == k + v, "recovers source input column");
    const int sum_a = nondet_i32(), dot = nondet_i32();
    const int amax = int(input) * 127;
    __CPROVER_assume(-amax <= sum_a && sum_a <= amax);
    __CPROVER_assume(-amax*255 <= dot && dot <= amax*255);
    const uint centre = centres[code];
    const int residual = q4_fitq_integer_part(dot, sum_a, centre);
    const long long centred = static_cast<long long>(dot) - static_cast<long long>(centre >> 8)*sum_a;
    __CPROVER_assert(static_cast<long long>(residual) == centred,
                     "int32 integral centring agrees with widened arithmetic");
#ifdef Q4_FITQ_COVER
    __CPROVER_cover(down && code == 0 && k == 0 && o == 0);
    __CPROVER_cover(!down && code == 6 && k + 4 == input && o + 1 == output);
    __CPROVER_cover(code == 3 && sum_a == -amax);
#endif
}
