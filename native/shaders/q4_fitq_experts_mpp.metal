const uint tid = thread_position_in_threadgroup.x;
const uint out0 = threadgroup_position_in_grid.y * 64;
const uint block = threadgroup_position_in_grid.z;
const uint expert = plan[block * 3];
const uint first = plan[block * 3 + 1];
const uint count = plan[block * 3 + 2];
if (count == 0) return;
if (expert >= EXPERTS) {
    for (uint i = tid; i < count * 64; i += 128)
        y[size_t(order[first + i / 64]) * OUT + out0 + i % 64] = 0.f;
    return;
}

const uint code = desc[expert * 3 + 1];
const device uint* stream = packed + desc[expert * 3];
threadgroup uint acts[16 * 64 / 4];
threadgroup uint weights[64 * 64 / 4];
using namespace mpp::tensor_ops;
using namespace metal;
tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>
    lhs((threadgroup int8_t*)acts, dextents<int, 2>{64, 16});
tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>
    rhs((threadgroup int8_t*)weights, dextents<int, 2>{64, 64});
constexpr auto descriptor = matmul2d_descriptor(
    16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<descriptor, execution_simdgroups<4>> op;
auto acc = op.get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), int>();
for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;

// The two operand panels are private to the group, including the zero-padded
// activation rows of the final item. All four SIMD groups enter every barrier.
for (uint k0 = 0; k0 < IN; k0 += 64) {
    for (uint i = tid; i < 16 * 64 / 4; i += 128) {
        const uint row = i / 16;
        uint word = 0;
        if (row < count) {
            const uint xrow = order[first + row] / X_REPEAT;
            const size_t address = size_t(xrow) * IN + k0 + 4 * (i % 16);
            word = *reinterpret_cast<device const uint*>(x + address);
        }
        acts[i] = word;
    }
    switch (code) {
#define FITQ_PANEL(code_id) case code_id: q4_fitq_panel<code_id>(stream, weights, out0, k0, tid); break;
        FITQ_PANEL(0) FITQ_PANEL(1) FITQ_PANEL(2) FITQ_PANEL(3)
        FITQ_PANEL(4) FITQ_PANEL(5) FITQ_PANEL(6)
#undef FITQ_PANEL
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(lhs, rhs, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

const uint centre = q4_centre256[code];
const float unit = as_type<float>(desc[expert * 3 + 2]);
for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto position = acc.get_multidimensional_index(i);
    const uint row = uint(position[1]);
    if (row >= count) continue;
    const uint column = out0 + uint(position[0]);
    const uint slot = order[first + row];
    const uint xrow = slot / X_REPEAT;
    const int sum = xsum[xrow];
    const int unsigned_dot = q4_fitq_unsigned_dot(acc[i], sum);
    const float dot = float(q4_fitq_integer_part(unsigned_dot, sum, centre))
                      - (float(centre & 255u) / 256.f) * float(sum);
    y[size_t(slot) * OUT + column] =
        ((dot * xscale[xrow]) * unit) * float(scale[expert * OUT + column]);
}
