// Source-level bounded check of the integer helpers used by the Metal MPP kernel.
typedef unsigned int uint;
#define Q4_FITQ_MPP_INDEX_ONLY
#include "../shaders/q4_fitq_experts_mpp.h"
#include "../shaders/q4_fitq_index.h"

extern "C" uint nondet_uint();
extern "C" int nondet_int();
extern "C" void __CPROVER_assume(bool);
extern "C" void __CPROVER_assert(bool, const char*);
extern "C" void __CPROVER_cover(__CPROVER_bool);

int main() {
    const uint index = nondet_uint();
    __CPROVER_assume(index < 1024);
    const Q4FitqPanelIndex pos = q4_fitq_panel_index(index);
    __CPROVER_assert(pos.row < 64 && pos.column <= 60 && pos.column % 4 == 0,
                     "quad is aligned and inside the 64x64 panel");
    const uint output_word = pos.row * 16 + pos.column / 4;
    __CPROVER_assert(output_word < 1024, "threadgroup store is within the panel");
    const uint tile = (pos.row / 16) * 4 + pos.column / 16;
    const uint step = q4_fitq_step(pos.row, pos.column);
    __CPROVER_assert(tile * 64 + step == index, "tile-major input permutation is invertible");
    __CPROVER_assert(step == index % 64, "step matches the packed decode argument");

    // Induction over a dot of K<=2048 terms. Zero is the base case. The bounds
    // are conservative for every preceding prefix; A8 never generates -128.
    const int signed_dot = nondet_int(), sum = nondet_int();
    __CPROVER_assume(signed_dot >= -(2047 * 127 * 128) && signed_dot <= 2047 * 127 * 128);
    __CPROVER_assume(sum >= -(2047 * 127) && sum <= 2047 * 127);
    const int act = nondet_int(), w = nondet_int();
    __CPROVER_assume(act >= -127 && act <= 127 && w >= 0 && w <= 255);
    const int signed_weight = int((w ^ 128) & 127) - ((w ^ 128) & 128);
    const int restored = q4_fitq_unsigned_dot(signed_dot + act * signed_weight, sum + act);
    __CPROVER_assert(q4_fitq_unsigned_dot(0, 0) == 0, "zero prefix");
    __CPROVER_assert(restored == q4_fitq_unsigned_dot(signed_dot, sum) + act * w,
                     "signed MMA plus row correction preserves unsigned dot one term at a time");
#ifdef Q4_FITQ_COVER
    __CPROVER_cover(index == 0 && w == 0 && act == -127);
    __CPROVER_cover(index == 1023 && w == 255 && act == 127);
    __CPROVER_cover(w == 128 && sum < 0 && signed_dot > 0);
#endif
}
