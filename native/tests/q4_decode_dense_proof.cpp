// CBMC over the actual G3 shader. A symbolic lane in a symbolic output quartet
// represents either SIMD group of the 32x2 threadgroup. No GPU is simulated.
// Math is replaced by tags that record the input index, packed-byte position
// and per-channel FMA count. Floating-point identities are checked on Metal.
#include <stddef.h>
typedef unsigned int uint;
typedef unsigned short ushort;
extern "C" uint nondet_uint();
extern "C" void __CPROVER_assume(bool);
extern "C" void __CPROVER_assert(bool, const char*);
extern "C" void __CPROVER_cover(__CPROVER_bool);

#define CHANNELS 4u
#define CENTRE 0u
#ifndef IN
#define IN 256u
#endif
#ifndef OUT
#define OUT 8192u
#endif
#ifndef CODE
#define CODE 5u
#endif
static const uint WORDS = CODE == 4 ? 32u : CODE == 5 ? 40u : 48u;
static uint selected_lane, selected_group, input_col, channel, output_stores;
static uint store_value[4];

static size_t scalar_weight() {
    return size_t(selected_group * CHANNELS + channel) * IN + input_col;
}

struct Inputs {
    uint operator[](uint i) const {
        __CPROVER_assert(i < IN, "activation address within row");
        input_col = i;
        return i;
    }
};
struct Weights {
    uint operator[](size_t i) const {
        __CPROVER_assert(i < size_t(IN) * OUT && i == scalar_weight(),
                         "dense weight matches the scalar row and K");
        return 1;
    }
};
struct Scales {
    uint operator[](size_t i) const {
        __CPROVER_assert(i < size_t(IN) * OUT / 32u && i == scalar_weight() / 32u,
                         "group-32 scale belongs to the scalar coefficient");
        return 1;
    }
};
// Include the production plain8 epilogue for the full FITQ vocabulary.
// Return the identity as a tag. FP32 multiplication/rounding is tested on M5.
#if PLAIN && OUT == 248320u
#define FITQ_HEAD_SCALE 1
struct RowScales {
    uint operator[](uint i) const {
        __CPROVER_assert(selected_lane == 0 && i < OUT
                         && i == selected_group * CHANNELS + output_stores,
                         "row scale matches the vocabulary logit");
        return 1u;
    }
};
#endif
struct Outputs {
    uint& operator[](uint i) const {
        __CPROVER_assert(selected_lane == 0 && i < OUT && output_stores < CHANNELS
                         && i == selected_group * CHANNELS + output_stores,
                         "lane zero writes each logical output in order");
        return store_value[output_stores++];
    }
};

// A decoded word carries its logical quad number before the shuffle. The
// ring arithmetic itself is outside this proof. packed+offset is in U32 words.
template <uint C> uint fitq_decode4(size_t offset, uint step, uint count) {
    const size_t words = size_t(IN / 16u) * (OUT / 16u) * WORDS;
    __CPROVER_assert(offset % WORDS == 0 && offset <= words - WORDS
                     && step < 64u && count == 256u, "complete packed tile and legal step");
    const uint tile = uint(offset / WORDS);
    const uint row = (tile / (IN / 16u)) * 16u + step / 4u;
    const uint quad = (tile % (IN / 16u)) * 4u + step % 4u;
    return row * (IN / 4u) + quad;
}
uint simd_shuffle(uint here, ushort source) {
    // All lanes execute the same shader. Verify the per-lane tag identity,
    // then use that identity at the selected source lane in this SIMD group.
    const uint row = selected_group * CHANNELS + channel;
    const uint base = row * (IN / 4u) + (input_col / 128u) * 32u;
    __CPROVER_assert(here == base + selected_lane, "this lane produced its own quad");
    __CPROVER_assert(source < 32u && base + source == scalar_weight() / 4u,
                     "shuffled lane supplies exactly the scalar quad");
    return 0x03020100u;  // A distinct label for each byte in the selected quad.
}
uint trace_fma(uint input, uint weight, uint previous) {
    __CPROVER_assert(input == previous * 32u + selected_lane,
                     "each channel receives the unmodified lane-stride K sequence");
#if !G32 && !PLAIN
    __CPROVER_assert(weight == input % 4u, "little-endian sub-byte matches scalar K");
#else
    __CPROVER_assert(weight == 1u, "value was obtained from the dense reader");
#endif
    channel = (channel + 1u) % CHANNELS;
    return previous + 1u;
}
uint simd_sum(uint count) {
    __CPROVER_assert(count == IN / 32u, "all terms reach the SIMD reduction");
    return count;
}

int main() {
    selected_lane = nondet_uint(); selected_group = nondet_uint();
    __CPROVER_assume(selected_lane < 32 && selected_group < OUT / CHANNELS);
    struct Grid { uint x, y; } thread_position_in_threadgroup, thread_position_in_grid;
    thread_position_in_threadgroup.x = selected_lane;
    thread_position_in_grid.y = selected_group;
    Inputs x;
    Outputs y;
#ifdef FITQ_HEAD_SCALE
    RowScales head_scale;
#endif
#if G32
    Weights q; Scales s;
#elif PLAIN
    Weights packed;
#else
    const size_t packed = 0;
#endif
#define float uint
#define fma trace_fma
#include "../shaders/q4_decode_dense.metal"
#undef fma
#undef float
    __CPROVER_assert(output_stores == (selected_lane == 0 ? CHANNELS : 0u),
                     "only lane zero writes and all four outputs are complete");
#ifdef Q4_DECODE_COVER
    __CPROVER_cover(selected_group == 0 && selected_lane == 0);
    __CPROVER_cover(selected_group == OUT / CHANNELS - 1 && selected_lane == 31);
    __CPROVER_cover(selected_group == 1 && selected_lane == 17);
#endif
}
