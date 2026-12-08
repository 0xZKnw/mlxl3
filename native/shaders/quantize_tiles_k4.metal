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
    const device half* codebook [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {
#define MLXL3_QUANT_DECODE(cw, out) float out = mlxl3_quantize_codeword(cw)

#define K_BITS 4u
#define KR_BITS 12u
#define EDGES 4096u
#define KK 16u
#define H_INF_F 65504.0f

    uint tile = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;

    const device float* in_tile = tiles + tile * 256u;
    device float* out_tile = q_tiles + tile * 256u;
    device ushort* out_idx = indices + tile * 256u;
    device ushort* edge_ptr = temp_edges + ulong(tile) * 256u * EDGES;

    threadgroup half costs[2][EDGES];

    threadgroup uint sh_pin;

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
for (uint e = tid * 16u; e < EDGES; e += 4096u) {

            float2 best0 = H_INF_F;
            ushort2 pred0 = 0u;
        
            float2 best1 = H_INF_F;
            ushort2 pred1 = 0u;
        
            float2 best2 = H_INF_F;
            ushort2 pred2 = 0u;
        
            float2 best3 = H_INF_F;
            ushort2 pred3 = 0u;
        
            float2 best4 = H_INF_F;
            ushort2 pred4 = 0u;
        
            float2 best5 = H_INF_F;
            ushort2 pred5 = 0u;
        
            float2 best6 = H_INF_F;
            ushort2 pred6 = 0u;
        
            float2 best7 = H_INF_F;
            ushort2 pred7 = 0u;
        
        float target = in_tile[ri];
        for (uint fresh = 0u; fresh < KK; fresh++) {
            uint pred = ((fresh << KR_BITS) | e) >> K_BITS;
            float previous = float(costs[prev_buf][pred]);
    half2 loaded0 = *((const device half2*)&codebook[(fresh << KR_BITS) + e + 0u]);
half2 loaded1 = *((const device half2*)&codebook[(fresh << KR_BITS) + e + 2u]);
half2 loaded2 = *((const device half2*)&codebook[(fresh << KR_BITS) + e + 4u]);
half2 loaded3 = *((const device half2*)&codebook[(fresh << KR_BITS) + e + 6u]);
half2 loaded4 = *((const device half2*)&codebook[(fresh << KR_BITS) + e + 8u]);
half2 loaded5 = *((const device half2*)&codebook[(fresh << KR_BITS) + e + 10u]);
half2 loaded6 = *((const device half2*)&codebook[(fresh << KR_BITS) + e + 12u]);
half2 loaded7 = *((const device half2*)&codebook[(fresh << KR_BITS) + e + 14u]);

            {
                float2 dq = float2(loaded0);
                float2 dh = dq - target;
                float2 err = min(fma(dh, dh, float2(previous)), float2(H_INF_F));
                pred0 = select(pred0, ushort2(pred), err < best0);
                best0 = min(best0, err);
            }
        
            {
                float2 dq = float2(loaded1);
                float2 dh = dq - target;
                float2 err = min(fma(dh, dh, float2(previous)), float2(H_INF_F));
                pred1 = select(pred1, ushort2(pred), err < best1);
                best1 = min(best1, err);
            }
        
            {
                float2 dq = float2(loaded2);
                float2 dh = dq - target;
                float2 err = min(fma(dh, dh, float2(previous)), float2(H_INF_F));
                pred2 = select(pred2, ushort2(pred), err < best2);
                best2 = min(best2, err);
            }
        
            {
                float2 dq = float2(loaded3);
                float2 dh = dq - target;
                float2 err = min(fma(dh, dh, float2(previous)), float2(H_INF_F));
                pred3 = select(pred3, ushort2(pred), err < best3);
                best3 = min(best3, err);
            }
        
            {
                float2 dq = float2(loaded4);
                float2 dh = dq - target;
                float2 err = min(fma(dh, dh, float2(previous)), float2(H_INF_F));
                pred4 = select(pred4, ushort2(pred), err < best4);
                best4 = min(best4, err);
            }
        
            {
                float2 dq = float2(loaded5);
                float2 dh = dq - target;
                float2 err = min(fma(dh, dh, float2(previous)), float2(H_INF_F));
                pred5 = select(pred5, ushort2(pred), err < best5);
                best5 = min(best5, err);
            }
        
            {
                float2 dq = float2(loaded6);
                float2 dh = dq - target;
                float2 err = min(fma(dh, dh, float2(previous)), float2(H_INF_F));
                pred6 = select(pred6, ushort2(pred), err < best6);
                best6 = min(best6, err);
            }
        
            {
                float2 dq = float2(loaded7);
                float2 dh = dq - target;
                float2 err = min(fma(dh, dh, float2(previous)), float2(H_INF_F));
                pred7 = select(pred7, ushort2(pred), err < best7);
                best7 = min(best7, err);
            }
        }

            *((threadgroup half2*)&costs[curr][e + 0u]) = half2(best0);
            if (pass == 1u || ri < 128u)
                ((device ushort2*)edge_ptr)[(ulong(ri) * EDGES + e) / 2u + 0u] = pred0;
        
            *((threadgroup half2*)&costs[curr][e + 2u]) = half2(best1);
            if (pass == 1u || ri < 128u)
                ((device ushort2*)edge_ptr)[(ulong(ri) * EDGES + e) / 2u + 1u] = pred1;
        
            *((threadgroup half2*)&costs[curr][e + 4u]) = half2(best2);
            if (pass == 1u || ri < 128u)
                ((device ushort2*)edge_ptr)[(ulong(ri) * EDGES + e) / 2u + 2u] = pred2;
        
            *((threadgroup half2*)&costs[curr][e + 6u]) = half2(best3);
            if (pass == 1u || ri < 128u)
                ((device ushort2*)edge_ptr)[(ulong(ri) * EDGES + e) / 2u + 3u] = pred3;
        
            *((threadgroup half2*)&costs[curr][e + 8u]) = half2(best4);
            if (pass == 1u || ri < 128u)
                ((device ushort2*)edge_ptr)[(ulong(ri) * EDGES + e) / 2u + 4u] = pred4;
        
            *((threadgroup half2*)&costs[curr][e + 10u]) = half2(best5);
            if (pass == 1u || ri < 128u)
                ((device ushort2*)edge_ptr)[(ulong(ri) * EDGES + e) / 2u + 5u] = pred5;
        
            *((threadgroup half2*)&costs[curr][e + 12u]) = half2(best6);
            if (pass == 1u || ri < 128u)
                ((device ushort2*)edge_ptr)[(ulong(ri) * EDGES + e) / 2u + 6u] = pred6;
        
            *((threadgroup half2*)&costs[curr][e + 14u]) = half2(best7);
            if (pass == 1u || ri < 128u)
                ((device ushort2*)edge_ptr)[(ulong(ri) * EDGES + e) / 2u + 7u] = pred7;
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
