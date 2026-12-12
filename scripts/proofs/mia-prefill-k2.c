// CBMC adapter for the production MSL scalar helper. Metal uint/ushort are
// 32/16 bits. Device address space and GPU execution are outside this model.
#include <assert.h>
#include <stdint.h>
typedef uint32_t uint;
typedef uint16_t ushort;
#define device
#define inline static inline
#include "mia_prefill_k2.h"
#undef inline

extern uint8_t nondet_u8(void);
extern uint16_t nondet_u16(void);

int main(void) {
    ushort physical[32];
    for (uint i = 0; i < 32; ++i) physical[i] = nondet_u16();
    uint source = nondet_u8();
    uint last = 2u * source + 1u;
    uint expected = 0;
    for (uint i = 0; i < 16; ++i) {
        uint bit = (last + 512u - i) % 512u;
        uint word = bit / 32u;
        uint host_word = (uint)physical[2u * word] | ((uint)physical[2u * word + 1u] << 16u);
        uint value = (host_word >> (31u - bit % 32u)) & 1u;
        expected |= value << i;
    }
    assert(mia_prefill_k2_state(physical, source) == expected);
#ifdef MIA_COVER
    __CPROVER_cover(source == 0);
    __CPROVER_cover(source == 7);
    __CPROVER_cover(source == 8);
    __CPROVER_cover(source == 255);
#endif
    return 0;
}
