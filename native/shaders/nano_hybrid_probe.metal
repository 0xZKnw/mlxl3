// This kernel executes once, on an M5 with MPP support. Each lane checks
// the register coordinates used by the packed kernel and a cancellation
// that distinguishes all eight positions of its sparse FP32 FMA chain.
uint lane = thread_index_in_simdgroup;
uint row = ((lane & 16) >> 2) | ((lane & 6) >> 1);
uint col = ((lane & 8) >> 1) | ((lane & 1) << 1);
simdgroup_half8x8 tile;
simdgroup_load(tile, positions, 8);
bool ok = tile.thread_elements()[0] == half(8 * row + col)
       && tile.thread_elements()[1] == half(8 * row + col + 1);

// The eight-term SIMD product must behave like eight left-to-right
// FMAs even after a nonzero accumulator. Losing the small terms before
// cancellation is intentional, and makes any change of order visible.
for (uint i = 0; i < 2; ++i) {
    uint k = col + i;
    tile.thread_elements()[i] = k == row ? -16384.0h : 0.00048828125h;
}
auto ones = make_filled_simdgroup_matrix<half, 8, 8>(1.h);
auto chain = make_filled_simdgroup_matrix<float, 8, 8>(16384.f);
simdgroup_multiply_accumulate(chain, tile, ones, chain);
for (uint i = 0; i < 2; ++i)
    ok = ok && chain.thread_elements()[i] == float(7 - row) * 0.00048828125f;

constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, false, false,
    matmul2d_descriptor::mode::multiply_accumulate);
using Op = matmul2d<desc, execution_simdgroup>;
Op op;
auto a = op.get_left_input_cooperative_tensor<half, half, float>();
auto b = op.get_right_input_cooperative_tensor<half, half, float>();
auto c = op.get_destination_cooperative_tensor<
    Op::cooperative_tensor_left_input_t<half, half, float>,
    Op::cooperative_tensor_right_input_t<half, half, float>, float>();
if (!simd_all(a.get_capacity() == 16 && b.get_capacity() == 16 && c.get_capacity() == 8)) {
    flags[lane] = 0;
    return;
}

constexpr ushort slots[8] = {0, 11, 4, 15, 17, 26, 21, 30};
for (ushort i = 0; i < 16; ++i) {
    auto x = a.get_multidimensional_index(i);
    auto w = b.get_multidimensional_index(i);
    uint k = col * 2 + i % 4 + (i / 8) * 16;
    ok = ok && a.is_valid_element(i) && b.is_valid_element(i)
        && x[0] == k && x[1] == row + (i / 4 % 2) * 8
        && w[0] == col * 2 + i % 4 && w[1] == row + (i / 4) * 8;
    a[i] = (0x44228811u & (1u << k)) == 0 ? 0.0h
         : (k == slots[row] ? -16384.0h : 0.00048828125h);
    b[i] = 1.0h;
}
for (ushort i = 0; i < 8; ++i) {
    auto y = c.get_multidimensional_index(i);
    ok = ok && c.is_valid_element(i) && y[0] == col * 2 + i % 4
        && y[1] == row + (i / 4) * 8;
    c[i] = 16384.0f;
}
op.run(a, b, c);
for (ushort i = 0; i < 8; ++i)
    ok = ok && c[i] == float(7 - row) * 0.00048828125f;
flags[lane] = ok ? lane + 1 : 0;
