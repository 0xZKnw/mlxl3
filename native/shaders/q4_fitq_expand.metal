// Unpack only this projection into [OUT/4, IN, 4]. Each lane owns four
// different positions. No scale, centre, activation or rotation is folded in.
const uint index = thread_position_in_grid.x;
const uint row = index / (IN / 4);
const uint k = (index % (IN / 4)) * 4u;
const uint tile = ((row / 16) * (IN / 16) + k / 16) * WORDS;
const uint word = fitq_decode4<CODE>(packed + tile, (row % 16) * 4 + (k % 16) / 4, 256);
#pragma unroll
for (uint j = 0; j < 4; ++j)
    y[(row / 4 * IN + k + j) * 4 + row % 4] = uchar(word >> (8u * j));
