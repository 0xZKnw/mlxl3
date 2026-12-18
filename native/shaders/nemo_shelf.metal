// Shelf EXL3-INT8, WMMA B layout. One SIMD group per output column.
// Each lane owns 8 consecutive inputs. The stream is circular inside each
// 16x16 tile; RATE is twice the bit width (6, 7 or 12).
uint col = thread_position_in_grid.x / 32u;
uint lane = thread_position_in_grid.x % 32u;
float acc = 0;
constexpr uint words = 4u * RATE;
for (uint row = lane * 8u; row < ROWS; row += 256u) {
    uint tile = (row / 16u) * (COLS / 16u) + col / 16u;
    uint t = (row & 8u) * 16u + (col & 15u) * 8u;
    for (uint j = 0; j < 8u; ++j) {
        uint end = (t + j + 1u) * RATE / 2u + 32u * words;
        uint hi = (end - 16u) / 32u;
        uint lo = (end - 1u) / 32u;
        uint a = packed[tile * words + hi % words];
        uint b = packed[tile * words + lo % words];
        uint state = uint(((ulong(a) << 32u) | ulong(b)) >> (31u - ((end - 1u) & 31u))) & 65535u;
        uint h = state * 0x00dcd12du;
        int sum = int((h & 255u) + ((h >> 8u) & 255u) + ((h >> 16u) & 255u) + (h >> 24u));
        acc += x[row + j] * float((sum - 509) >> 2);
    }
}
acc = simd_sum(acc);
if (lane == 0) y[col] = acc * (887.0f / 32768.0f);
