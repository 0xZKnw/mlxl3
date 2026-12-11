#include <assert.h>
#include <limits.h>
#include "../shaders/mul1_pairs.h"

_Static_assert(UINT_MAX == 0xffffffffu, "Metal uint is 32 bits");

static void check_pairs(unsigned int bits) {
    unsigned int low = (bits & 255u) + ((bits >> 8) & 255u);
    unsigned int high = ((bits >> 16) & 255u) + (bits >> 24);
    unsigned int actual = mlxl3_mul1_pairs(bits);
    unsigned int expected = low | (high << 16);
#ifdef __CPROVER__
    __CPROVER_assert(actual == expected, "MUL1 pair sums equal the two separate byte sums");
#else
    assert(actual == expected);
#endif
}

#ifdef __CPROVER__
int main(void) {
    unsigned int bits;
    __CPROVER_havoc_object(&bits);
    check_pairs(bits);
}
#else
int main(void) {
    for (unsigned int word = 0; word <= 0xffffu; ++word)
        check_pairs(word * 0x83dcd12du);
    check_pairs(UINT_MAX);
}
#endif
