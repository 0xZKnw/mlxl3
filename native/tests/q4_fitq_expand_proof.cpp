// CBMC 6.11.0, --unwind 5 --unwinding-assertions --bounds-check --pointer-check.
// Build with -DIN=I -DOUT=O -DCODE=C for each dense checkpoint shape and packed code.
// Model one symbolic grid lane, tracing actual shader stores in lieu of allocating
// a 16 MiB buffer. fitq_decode4 returns any raw u32; its codec is checked separately.
typedef unsigned int uint;
typedef unsigned char uchar;
extern "C" uint nondet_uint();
extern "C" void __CPROVER_assert(bool, const char*);
extern "C" void __CPROVER_assume(bool);
extern "C" void __CPROVER_cover(__CPROVER_bool);

#ifndef IN
#define IN 2048u
#define OUT 8192u
#define CODE 5u
#endif
#if CODE < 4 || CODE > 6
#error Invalid code for this checkpoint
#endif
static const uint WORDS = CODE == 4 ? 32u : CODE == 5 ? 40u : 48u;
static uint raw_word, lane_index;

// A uint models the word offset produced by adding the tile address to the buffer base.
template <uint C> uint fitq_decode4(uint offset, uint step, uint count) {
    const uint tiles_per_row = IN / 16;
    const uint tile_count = (OUT / 16) * tiles_per_row;
    __CPROVER_assert(count == 256 && step < 64, "decode addresses one of 64 quads");
    __CPROVER_assert(offset % WORDS == 0 && offset <= tile_count * WORDS - WORDS,
                     "complete aligned packed tile fits its input");
    const uint tile_id = offset / WORDS;
    const uint src_row = 16 * (tile_id / tiles_per_row) + step / 4;
    const uint src_quad = 4 * (tile_id % tiles_per_row) + step % 4;
    __CPROVER_assert(src_row * (IN / 4) + src_quad == lane_index,
                     "decoded packed tile and step invert to the original input quad");
    return raw_word;
}

struct Trace {
    uint count, offsets[4];
    uchar bytes[4];
    uchar& operator[](uint offset) {
        __CPROVER_assert(count < 4, "at most four byte stores");
        offsets[count] = offset;
        return bytes[count++];
    }
};

int main() {
    lane_index = nondet_uint();
    raw_word = nondet_uint();
    __CPROVER_assume(lane_index < IN * OUT / 4);
    struct Grid { uint x; } thread_position_in_grid;
    thread_position_in_grid.x = lane_index;
    const uint packed = 0;
    Trace y;
    y.count = 0;
#include "../shaders/q4_fitq_expand.metal"
    __CPROVER_assert(y.count == 4, "every quad writes four bytes");
    const uint divisor[4] = {1u, 256u, 65536u, 16777216u};
    for (uint byte = 0; byte < 4; ++byte) {
        const uint address = y.offsets[byte];
        __CPROVER_assert(address < IN * OUT, "output address within OUT times IN bytes");
        const uint r = (address / (4u * IN)) * 4u + address % 4u;
        const uint col = (address / 4u) % IN;
        __CPROVER_assert(r * IN + col == lane_index * 4 + byte,
                         "inverse of [OUT/4, IN, 4] uniquely recovers lane and byte");
        __CPROVER_assert(y.bytes[byte] == uchar(raw_word / divisor[byte]),
                         "little-endian decoded byte preserved");
    }
#ifdef Q4_EXPAND_COVER
    __CPROVER_cover(index == 0 && raw_word == 0);
    __CPROVER_cover(index == IN * OUT / 4 - 1 && raw_word == 0xffffffffu);
    __CPROVER_cover(row % 16 == 15 && k % 16 == 12 && (raw_word >> 24) == 128);
#endif
}
