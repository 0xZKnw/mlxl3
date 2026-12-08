// Engine trellis search (generated until 2026-12-08 from MLXL3's former MLX kernels).
// Edit with care: replay tests/physical_native_trellis_kernels.py after any change.
#include <metal_stdlib>
using namespace metal;

inline float mlxl3_quantize_codeword(uint cw) {
#if MLXL3_QUANT_CB == 0
    uint bits = cw * 89226354u + 64248484u;
#elif MLXL3_QUANT_CB == 1
    uint bits = cw * 0xCBAC1FEDu;
#else
    uint bits = cw * 0x83DCD12Du;
    uint sum = 0x6400u;
    for (uint lane = 0; lane < 4; lane++) sum += (bits >> (8u * lane)) & 0xFFu;
    half value = as_type<half>(ushort(sum & 0xFFFFu));
    half scale = as_type<half>(ushort(0x1EEEu));
    half bias = as_type<half>(ushort(0xC931u));
    return float(value * scale + bias);
#endif
#if MLXL3_QUANT_CB < 2
    half2 values = as_type<half2>((bits & 0x8FFF8FFFu) ^ 0x3B603B60u);
    return float(values.x + values.y);
#endif
}


kernel void mlxl3_quantize_tiles(
    const device float* tiles [[buffer(0)]],
    device float* q_tiles [[buffer(1)]],
    device ushort* indices [[buffer(2)]],
    device ushort* temp_edges [[buffer(3)]],
    device half* temp_costs [[buffer(4)]],
    const device float* sorted_values [[buffer(5)]],
    const device uchar* sorted_fresh [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {
#define MLXL3_QUANT_DECODE(cw, out) float out = mlxl3_quantize_codeword(cw)

#define K_BITS 7u
#define KR_BITS 9u
#define EDGES 512u
#define KK 128u
#define H_INF_F 65504.0f

    uint tile = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;

    const device float* in_tile = tiles + tile * 256u;
    device float* out_tile = q_tiles + tile * 256u;
    device ushort* out_idx = indices + tile * 256u;
    device ushort* edge_ptr = temp_edges + ulong(tile) * 256u * EDGES;

    threadgroup half costs[2][EDGES];

    threadgroup uint sh_pin;
threadgroup half minima[4];

    uint pin = 0u;
    bool pinned = false;

    for (uint pass = 0u; pass < 2u; pass++) {
        uint curr = 0u;
        uint roll = pass == 0u ? 128u : 0u;

        for (uint e = tid; e < EDGES; e += 256u) {
            float target = in_tile[roll];
            float best = H_INF_F;
            uint best_pred = 0u;
            for (uint fresh = 0u; fresh < KK; fresh++) {
                uint cw = (fresh << KR_BITS) | e;
                uint pred = cw >> K_BITS;
                float err;
                if (pinned && pred != pin) {
                    err = H_INF_F;
                } else {

                MLXL3_QUANT_DECODE(cw, dq_val);

                    float dh = dq_val - target;
                    err = dh * dh;
                    if (err > H_INF_F) err = H_INF_F;
                }
                if (err < best) {
                    best = err;
                    best_pred = pred;
                }
            }
            costs[curr][e] = half(best);
            if (pass == 1u || roll < 128u) {
                edge_ptr[roll * EDGES + e] = ushort(best_pred);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step = 1u; step < 256u; step++) {
            uint ri = (step + roll) & 255u;
            uint prev_buf = curr;
            curr = 1u - curr;

            for (uint g = tid; g < 4u; g += 256u) {
                half lo = half(H_INF_F);
                for (uint fresh = 0; fresh < KK; fresh++)
                    lo = min(lo, costs[prev_buf][fresh * 4u + g]);
                minima[g] = lo;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < EDGES; e += 256u) {
                float target = in_tile[ri];
                int low = 0, high = int(KK);
                while (low < high) {
                    int mid = (low + high) / 2;
                    if (sorted_values[uint(mid) * EDGES + e] < target) low = mid + 1;
                    else high = mid;
                }
                int left = low - 1, right = low;
                float best = H_INF_F;
                uint best_pred = 0u;
                float minimum = float(minima[e >> K_BITS]);
                for (uint iteration = 0; iteration < KK; iteration++) {
                    float dl = left >= 0 ? sorted_values[uint(left) * EDGES + e] - target : INFINITY;
                    float dr = right < int(KK) ? sorted_values[uint(right) * EDGES + e] - target : INFINITY;
                    bool take_left = right >= int(KK) || (left >= 0 && abs(dl) <= abs(dr));
                    float dh = take_left ? dl : dr;
                    // Strict bound: equal-cost candidates may still win the reference tie-break.
                    if (fma(dh, dh, minimum) > best) break;
                    uint pos = uint(take_left ? left-- : right++);
                    uint fresh = uint(sorted_fresh[pos * EDGES + e]);
                    uint pred = fresh * 4u + (e >> K_BITS);
                    float err = fma(dh, dh, float(costs[prev_buf][pred]));
                    if (err > H_INF_F) err = H_INF_F;
                    if (err < best || (err == best && pred < best_pred)) {
                        best = err;
                        best_pred = pred;
                    }
                }
                costs[curr][e] = half(best);
                if (pass == 1u || ri < 128u) edge_ptr[ulong(ri) * EDGES + e] = ushort(best_pred);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            uint edge = pin;
            if (pass == 0u) {
                float best = H_INF_F;
                edge = 0u;
                for (uint e = 0u; e < EDGES; e++) {
                    float v = float(costs[curr][e]);
                    if (v < best) {
                        best = v;
                        edge = e;
                    }
                }
            }

            for (int step_i = 255; step_i >= 0; step_i--) {
                uint ri = (uint(step_i) + roll) & 255u;
                uint prev = uint(edge_ptr[ulong(ri) * EDGES + edge]);
                uint state = (prev << K_BITS) | edge;
                edge = prev;
                if (pass == 1u) {
                    out_idx[ri] = ushort(state);

                MLXL3_QUANT_DECODE(state, dq_out);

                    out_tile[ri] = dq_out;
                } else if (ri == 0u) {
                    break;
                }
            }
            sh_pin = edge;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pin = sh_pin;
        pinned = true;
    }
}
