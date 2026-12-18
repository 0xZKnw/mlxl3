// Traverse four row tiles for each column tile to reuse X and W in cache.
// Preserve the bijection for a final band of just one to three tiles.
uint tx = threadgroup_position_in_grid.x;
uint ty = threadgroup_position_in_grid.y;
uint base = ty / 4 * 4;
#ifdef NANO_EPILOGUE
constexpr uint teams = 8;
threadgroup half scratch[16 * 128];
#else
constexpr uint teams = 4;
#endif
uint i = (N / (16 * teams)) * (ty - base) + tx;
uint size = min(uint(u_shape[0]) / 16 - base, 4u);
uint mb = base + i % size;
uint block = i / size;
uint team = simdgroup_index_in_threadgroup;
uint nb = block * teams + team;
uint z = threadgroup_position_in_grid.z;
uint lane = thread_index_in_simdgroup;
bool high = (lane & 8) != 0;

constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, false, false,
    matmul2d_descriptor::mode::multiply_accumulate);
using Op = matmul2d<desc, execution_simdgroup>;
Op op;
auto left = op.get_left_input_cooperative_tensor<half, half, float>();
auto right = op.get_right_input_cooperative_tensor<half, half, float>();
auto dest = op.get_destination_cooperative_tensor<
    Op::cooperative_tensor_left_input_t<half, half, float>,
    Op::cooperative_tensor_right_input_t<half, half, float>, float>();

// Hold the eight group contributions in the same lanes and add them
// in the decoder's original order. Each SIMD group owns a full tile.
float2 sum[4];
for (uint i = 0; i < 4; ++i) sum[i] = float2(0);
#pragma clang loop unroll(disable)
for (uint sg = 0; sg < 8; ++sg) {
    const device half *a = u + ((mb * NS + z) * 8 + sg) * (256 * TK);
    const device half *b = v + ((nb * NS + z) * 8 + sg) * (256 * TK);
    float2 level[4][4];
    #pragma clang loop unroll_count(2)
    for (uint p = 0; p < 8; ++p) {
        simdgroup_float8x8 acc[4];
        for (uint i = 0; i < 4; ++i)
            acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (ushort i = 0; i < 8; ++i) dest[i] = 0.f;

        #pragma clang loop unroll(full)
        for (uint k = 0; k < TK; k += 8) {
            uint off = (p * (TK / 8) + k / 8) * 32 + lane;
            uint4 ax = reinterpret_cast<const device uint4*>(a)[off];
            uint4 bx = reinterpret_cast<const device uint4*>(b)[off];

            // Residue 2*p+1. Four ordinary SIMD products cover a 16x16 tile.
            simdgroup_half8x8 x[2], w[2];
            for (uint i = 0; i < 2; ++i) {
                half2 xx = as_type<half2>(ax[2 + i]);
                half2 ww = as_type<half2>(bx[2 + i]);
                x[i].thread_elements()[0] = xx.x;
                x[i].thread_elements()[1] = xx.y;
                w[i].thread_elements()[0] = ww.x;
                w[i].thread_elements()[1] = ww.y;
            }

            // Residue 2*p. Use positions 0,11,4,15,17,26,21,30 of K=32.
            // Exactly one nonzero operand per four-term dot preserves the
            // eight sequential FP32 FMAs. MCG weights are finite and may be
            // repeated in the otherwise unused positions of the right tile.
            half4 av = as_type<half4>(ax.xy);
            half4 bv = as_type<half4>(bx.xy);
            for (ushort i = 0; i < 4; ++i) {
                left[i * 4    ] = !high && i <  2 ? av[i] : half(0);
                left[i * 4 + 1] = !high && i >= 2 ? av[i] : half(0);
                left[i * 4 + 2] =  high && i >= 2 ? av[i] : half(0);
                left[i * 4 + 3] =  high && i <  2 ? av[i] : half(0);
                right[i] = bv[i];
                right[i + 4] = bv[i];
                right[i + 8] = bv[i];
                right[i + 12] = bv[i];
            }
            for (uint i = 0; i < 4; ++i)
                simdgroup_multiply_accumulate(acc[i], x[i / 2], w[i % 2], acc[i]);
            op.run(left, right, dest);
        }

        // Preserve the QMV pair, quad and half-tile reduction tree.
        for (uint i = 0; i < 4; ++i) {
            float2 odd = float2(acc[i].thread_elements()[0], acc[i].thread_elements()[1]);
            float2 even = float2(dest[i * 2], dest[i * 2 + 1]);
            float2 q = even + odd;
            if (p % 2 == 0) { level[0][i] = q; continue; }
            q = level[0][i] + q;
            if (p % 4 != 3) { level[1][i] = q; continue; }
            q = level[1][i] + q;
            if (p == 3) { level[2][i] = q; continue; }
            level[3][i] = level[2][i] + q;
        }
    }
    for (uint i = 0; i < 4; ++i) sum[i] += level[3][i];
}

#ifdef NANO_EPILOGUE
// One split. Round the 128 adjacent columns to FP16 before the output
// rotation, exactly where the standalone projection would convert them.
for (uint i = 0; i < 4; ++i) {
    simdgroup_half8x8 out;
    out.thread_elements()[0] = half(sum[i].x);
    out.thread_elements()[1] = half(sum[i].y);
    uint row = (i / 2) * 8;
    uint col = team * 16 + (i % 2) * 8;
    simdgroup_store(out, scratch + row * 128 + col, 128);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
half4 scale = reinterpret_cast<device const half4*>(svh)[block * 32 + lane];
for (uint r = team; r < 16; r += teams) {
    half4 v4 = reinterpret_cast<threadgroup half4*>(scratch)[r * 32 + lane];
    half4 h = exact_hadamard(v4, lane);
    uint index = (mb * 16 + r) * (N / 4) + block * 32 + lane;
    reinterpret_cast<device float4*>(y)[index] = float4(h * scale);
}
#else
for (uint i = 0; i < 4; ++i) {
    simdgroup_float8x8 out;
    out.thread_elements()[0] = sum[i].x;
    out.thread_elements()[1] = sum[i].y;
    uint row = mb * 16 + (i / 2) * 8;
    uint col = nb * 16 + (i % 2) * 8;
    simdgroup_store(out, y + (row * NS + z) * N + col, NS * N);
}
#endif
