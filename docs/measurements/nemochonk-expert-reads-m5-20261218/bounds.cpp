// SPDX-License-Identifier: GPL-3.0-or-later
// CBMC entry point. Include the same header used by dispatch.mm.
#include "shard.hpp"

extern unsigned nondet_uint();
extern "C" void __CPROVER_assert(bool, const char*);

int main() {
    Expert e = {nondet_uint(), nondet_uint(), nondet_uint(), nondet_uint(),
                nondet_uint(), nondet_uint(), nondet_uint(), nondet_uint()};
    const unsigned size = nondet_uint();
    if (validExpert(e, size)) {
        __CPROVER_assert(e.k == 1 || e.k == 2, "mixed K");
        __CPROVER_assert(e.up + 786432ull <= size &&
                         e.down + 393216ull * e.k <= size, "trellises fit");
        __CPROVER_assert(e.in1 + 1536ull <= size && e.in2 + 8192ull <= size &&
                         e.out1 + 8192ull <= size && e.out2 + 1536ull <= size,
                         "scales fit");
        if (e.up + 786432ull == e.down)
            __CPROVER_assert(e.up + 786432ull + 393216ull * e.k <= size,
                             "merged data fits");
        if (e.in1 + 1536ull == e.out1 && e.out1 + 8192ull == e.in2 &&
            e.in2 + 8192ull == e.out2)
            __CPROVER_assert(e.in1 + 19456ull <= size, "merged scales fit");
    }
}
