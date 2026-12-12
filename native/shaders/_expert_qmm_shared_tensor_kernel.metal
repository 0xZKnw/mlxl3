// ENGINE-2026-12-04-QWEN4-FRAC-TRELLIS: half-integer bitrate K_BITS + 0.5 (fractional trellis, MASK 0xAAAA): even
// positions carry K_BITS bits, odd positions K_BITS + 1, a pair MLXL3_K_PAIR = 2 K_BITS + 1 bits.
#ifndef MLXL3_K_HALF
#define MLXL3_K_HALF 0
#endif
#if MLXL3_K_HALF
#define MLXL3_EVEN_SHIFT (K_BITS + 1u)
#else
#define MLXL3_EVEN_SHIFT K_BITS
#endif
uint block = threadgroup_position_in_grid.y;
if (block >= block_count[0]) return;

uint column_block = threadgroup_position_in_grid.x;
uint expert = block_table[block];
uint segment_begin = block_table[MAX_BLOCKS + block];
uint segment_rows = block_table[2u * MAX_BLOCKS + block];
// Shared-decode variant: one threadgroup computes both 32-row subblocks of a
// 64-row segment with the same decoded weight fragment. Each accumulator sees
// exactly the per-subblock sequence of matmul2d calls of the reference kernel.
if (segment_rows == 0u) return;
bool second = segment_rows > BM;
uint row_begin = segment_begin;
#if defined(MLXL3_BANK_PROJECTIONS)
// Each expert has one or two contiguous matrices, each with its own K/N tile grid.
const device uint* bank = trellis + ulong(expert * MLXL3_BANK_PROJECTIONS + MLXL3_BANK_PROJECTION)
    * (INPUT_DIMS / 16u) * TILES_PER_EXPERT * PACKED_U32;
uint output_tile = column_block * (BN / 16u);
#else
const device uint* bank = trellis;
uint output_tile = WEIGHT_TILE_OFFSET + expert * TILES_PER_EXPERT
    + column_block * (BN / 16u);
#endif
device half* activation = const_cast<device half*>(xhat);

constexpr auto descriptor = tensor_ops::matmul2d_descriptor(
    BM,
    BN,
    BK,
    false,
    false,
    false,
    tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
);
tensor_ops::matmul2d<descriptor, execution_simdgroup> operation;
auto right = operation.get_right_input_cooperative_tensor<half, half, float>();
auto first_left = tensor(
    activation + ulong(row_begin) * INPUT_DIMS,
    dextents<int, 2>{int(BK), int(BM)},
    array<int, 2>{1, int(INPUT_DIMS)}
);
using right_type = tensor_ops::matmul2d<descriptor, execution_simdgroup>
    ::cooperative_tensor_right_input_t<half, half, float>;
auto accumulator = operation.get_destination_cooperative_tensor<
    tensor<device half, dextents<int, 2>, tensor_inline>, right_type, float
>();
auto accumulator1 = operation.get_destination_cooperative_tensor<
    tensor<device half, dextents<int, 2>, tensor_inline>, right_type, float
>();
for (ushort index = 0; index < accumulator.get_capacity(); ++index) {
    if (accumulator.is_valid_element(index)) accumulator[index] = 0.0f;
}
for (ushort index = 0; index < accumulator1.get_capacity(); ++index) {
    if (accumulator1.is_valid_element(index)) accumulator1[index] = 0.0f;
}

constexpr uint ADDRESS_CAPACITY = BN * BK / 32u;
#if MLXL3_MIA_PREFILL_K2
ushort positions[ADDRESS_CAPACITY];
#else
uint offset0[ADDRESS_CAPACITY], offset1[ADDRESS_CAPACITY], shifts[ADDRESS_CAPACITY];
#endif
if (right.get_capacity() <= ADDRESS_CAPACITY) {
    for (ushort index = 0; index < right.get_capacity(); ++index) {
        if (!right.is_valid_element(index)) continue;
        auto coordinate = right.get_multidimensional_index(index);
        uint local_column = uint(coordinate[0]);
        uint input_row = uint(coordinate[1]);
#if MLXL3_MIA_PREFILL_K2
        uint local = input_row * 16u + (local_column & 15u);
        positions[index] = ushort((local_column >> 4u) * 256u + mlxl3_perm_inv[local]);
#else
        uint tile_k = input_row >> 4u;
        uint tile_n = output_tile + (local_column >> 4u);
        uint local = (input_row & 15u) * 16u + (local_column & 15u);
        uint source = uint(mlxl3_perm_inv[local]);
        uint position = source >> 1u;
#if MLXL3_K_HALF
        // the odd position of pair `position` ends the pair
        int end = int((position + 1u) * MLXL3_K_PAIR + 128u * MLXL3_K_PAIR);
        int begin = end - int(K_BITS + 1u) - 16;
#else
        int begin = int(position * 2u * K_BITS + K_BITS)
            - 16 + int(256u * K_BITS);
        int end = begin + int(K_BITS) + 16;
#endif
        uint word0 = uint(begin / 32) % PACKED_U32;
        uint word1 = uint((end - 1) / 32) % PACKED_U32;
        uint shift = uint(((end - 1) / 32 + 1) * 32 - end)
            + ((source & 1u) ? 0u : MLXL3_EVEN_SHIFT);
        offset0[index] = (tile_k * TILES_N + tile_n) * PACKED_U32 + word0;
        offset1[index] = (tile_k * TILES_N + tile_n) * PACKED_U32 + word1;
        shifts[index] = shift;
#endif
    }
}

for (uint depth = 0u; depth < INPUT_DIMS; depth += BK) {
    for (ushort index = 0; index < right.get_capacity(); ++index) {
        if (!right.is_valid_element(index)) continue;
#if MLXL3_MIA_PREFILL_K2
        uint pos;
        if (right.get_capacity() <= ADDRESS_CAPACITY) {
            pos = positions[index];
        } else {
            auto coordinate = right.get_multidimensional_index(index);
            uint col = uint(coordinate[0]);
            pos = (col >> 4u) * 256u + mlxl3_perm_inv[uint(coordinate[1]) * 16u + (col & 15u)];
        }
        ulong tile = ulong(depth / 16u) * TILES_N + output_tile + (pos >> 8u);
        const device ushort* words = reinterpret_cast<const device ushort*>(bank + tile * PACKED_U32);
        uint codeword = mia_prefill_k2_state(words, (pos & 255u) ^ MLXL3_PREFILL_MUTATE);
        right[index] = half(mlxl3_decode_codeword(codeword, 0));
#else
        uint word0, word1, shift;
        const device uint* words;
        if (right.get_capacity() <= ADDRESS_CAPACITY) {
            words = bank + ulong(depth / 16u) * TILES_N * PACKED_U32;
            word0 = offset0[index];
            word1 = offset1[index];
            shift = shifts[index];
        } else {
            auto coordinate = right.get_multidimensional_index(index);
            uint local_column = uint(coordinate[0]);
            uint input_row = depth + uint(coordinate[1]);
            uint tile_k = input_row >> 4u;
            uint tile_n = output_tile + (local_column >> 4u);
            uint local = (input_row & 15u) * 16u + (local_column & 15u);
            uint source = uint(mlxl3_perm_inv[local]);
            uint position = source >> 1u;
#if MLXL3_K_HALF
            // the odd position of pair `position` ends the pair
            int end = int((position + 1u) * MLXL3_K_PAIR + 128u * MLXL3_K_PAIR);
            int begin = end - int(K_BITS + 1u) - 16;
#else
            int begin = int(position * 2u * K_BITS + K_BITS)
                - 16 + int(256u * K_BITS);
            int end = begin + int(K_BITS) + 16;
#endif
            word0 = uint(begin / 32) % PACKED_U32;
            word1 = uint((end - 1) / 32) % PACKED_U32;
            shift = uint(((end - 1) / 32 + 1) * 32 - end)
                + ((source & 1u) ? 0u : MLXL3_EVEN_SHIFT);
            words = bank + ulong(tile_k * TILES_N + tile_n) * PACKED_U32;
        }
        ulong merged = (ulong(words[word0]) << 32) | ulong(words[word1]);
        uint codeword = uint(merged >> shift) & 0xffffu;
        right[index] = half(mlxl3_decode_codeword(codeword, 0));
#endif
    }
    auto left = tensor(
        activation + ulong(row_begin) * INPUT_DIMS + depth,
        dextents<int, 2>{int(BK), int(BM)},
        array<int, 2>{1, int(INPUT_DIMS)}
    );
    operation.run(left, right, accumulator);
    if (second) {
        auto left1 = tensor(
            activation + ulong(row_begin + BM) * INPUT_DIMS + depth,
            dextents<int, 2>{int(BK), int(BM)},
            array<int, 2>{1, int(INPUT_DIMS)}
        );
        operation.run(left1, right, accumulator1);
    }
}

for (ushort index = 0; index < accumulator.get_capacity(); ++index) {
    if (!accumulator.is_valid_element(index)) continue;
    auto coordinate = accumulator.get_multidimensional_index(index);
    uint local_row = uint(coordinate[1]);
    if (local_row >= segment_rows) continue;
    uint output_row = row_begin + local_row;
    uint output_column = column_block * BN + uint(coordinate[0]);
    yhat[ulong(output_row) * OUTPUT_DIMS + output_column] = half(accumulator[index]);
}

if (second) {
    for (ushort index = 0; index < accumulator1.get_capacity(); ++index) {
        if (!accumulator1.is_valid_element(index)) continue;
        auto coordinate = accumulator1.get_multidimensional_index(index);
        uint local_row = BM + uint(coordinate[1]);
        if (local_row >= segment_rows) continue;
        uint output_row = row_begin + local_row;
        uint output_column = column_block * BN + uint(coordinate[0]);
        yhat[ulong(output_row) * OUTPUT_DIMS + output_column] = half(accumulator1[index]);
    }
}
