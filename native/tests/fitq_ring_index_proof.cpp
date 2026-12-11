// The model checker executes the same word accesses as the FITQ Metal decoder.
#include <stddef.h>

typedef unsigned int uint;
typedef unsigned long long ulong;
#define constant
uint CODE, ring_words;
#include "../shaders/fitq.h"

extern "C" unsigned char nondet_byte();
extern "C" uint nondet_word();
extern "C" void __CPROVER_assume(bool);
extern "C" void __CPROVER_assert(bool, const char *);

struct Words {
    uint operator[](size_t position) const {
        __CPROVER_assert(position < ring_words, "every coarse and fine word is inside this ring");
        return nondet_word();
    }
};

int main() {
    const uint rates[] = {4, 5, 6, 7, 8, 10, 12};
    CODE = nondet_byte();
    __CPROVER_assume(CODE < 7);
    const uint blocks = nondet_byte();
    __CPROVER_assume(blocks >= 1 && blocks <= 8);
    const uint count = 32 * blocks, slot = nondet_byte();
    __CPROVER_assume(slot < count);
    ring_words = (count * rates[CODE] + 63) / 64;
    Words ring;
    const uint q = fitq_decode(ring, slot, count);
    __CPROVER_assert(q <= 255, "all FITQ codes produce an unsigned byte");
}
