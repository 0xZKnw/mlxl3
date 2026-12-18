// SPDX-License-Identifier: GPL-3.0-or-later
// Compile MLX's runtime fragments on a headless Mac. Use one real shape of
// each packing rate. The physical MLX tests exercise the generated wrappers.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "../shaders/ar20_trellis.metal"
#include "../shaders/nano_h128.metal"

// Header provided by linear::codebook_header(Codebook::Mcg).
inline float mlxl3_decode_codeword(uint x, int) {
    uint bits = (x & 0xffffu) * 0xCBAC1FEDu;
    half2 v = as_type<half2>(0x3B603B60u ^ (bits & 0x8FFF8FFFu));
    return float(v.x + v.y);
}

kernel void nano_layout(device const half* positions [[buffer(0)]],
                        device uint* flags [[buffer(1)]],
                        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
#include "../shaders/nano_hybrid_probe.metal"
}

kernel void nano_transform(device const float* mid [[buffer(0)]],
                           device const half* svh [[buffer(1)]],
                           device const half* suh [[buffer(2)]],
                           device half* xhat [[buffer(3)]],
                           constant int* mid_shape [[buffer(4)]],
                           uint3 thread_position_in_grid [[thread_position_in_grid]],
                           uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
#include "../shaders/nano_ffn.metal"
}

#define DUAL NANO_TEST_DUAL
#define ADD_EXTRA NANO_TEST_ADD

kernel void nano_transition(device const float* streams [[buffer(0)]],
                            device const float* branch [[buffer(1)]],
                            device const float* keep [[buffer(2)]],
                            device const float* write [[buffer(3)]],
                            device const float* coeff [[buffer(4)]],
                            device const float* norm [[buffer(5)]],
                            device const float* extra [[buffer(6)]],
                            device const float* coeff2 [[buffer(7)]],
                            device const float* norm2 [[buffer(8)]],
                            device float* updated [[buffer(9)]],
                            device float* normalized [[buffer(10)]],
                            device float* shortcut [[buffer(11)]],
                            constant int* streams_shape [[buffer(12)]],
                            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                            uint3 thread_position_in_grid [[thread_position_in_grid]],
                            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
#include "../src/nemochonk/transition.metal"
}

#define K NANO_TEST_K
#define D 3072u
#if K == 4
#define N 4096u
#define NS 1u
#define DEPTH 24u
#define TK 24u
#elif K == 5
#define N 768u
#define NS 4u
#define DEPTH 6u
#define TK 8u
#else
#error Expected K=4 or K=5
#endif

kernel void nano_pack(device const half* xhat [[buffer(0)]],
                      device half* u [[buffer(1)]],
                      uint3 thread_position_in_grid [[thread_position_in_grid]]) {
#include "../shaders/nano_hybrid_activation.metal"
}

kernel void nano_unpack(device const uint* trellis [[buffer(0)]],
                        device half* v [[buffer(1)]],
                        uint3 thread_position_in_grid [[thread_position_in_grid]]) {
#include "../shaders/nano_hybrid_mcg.metal"
}

kernel void nano_product(device const half* u [[buffer(0)]],
                         device const half* v [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant int* u_shape [[buffer(3)]],
                         uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                         uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                         uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
#include "../shaders/nano_hybrid_mma.metal"
}

#define NANO_EPILOGUE 1
#if K == 5
#undef D
#undef N
#undef NS
#define D 768u
#define N 3072u
#define NS 1u
#endif
kernel void nano_product_h128(device const half* u [[buffer(0)]],
                              device const half* v [[buffer(1)]],
                              device const half* svh [[buffer(2)]],
                              device float* y [[buffer(3)]],
                              constant int* u_shape [[buffer(4)]],
                              uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                              uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                              uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
#include "../shaders/nano_hybrid_mma.metal"
}
