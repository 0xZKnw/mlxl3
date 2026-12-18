#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// All offsets are in bytes from the beginning of the inspected safetensors shard.
struct Expert { uint up, down, in1, out1, in2, out2, k, pad; };
struct Params { uint routes, tile; };

// One 512-thread group. The two scans allocate rows and blocks independently.
// No CPU readback is needed to launch W1 or W2.
kernel void nano_plan(device const uint* ids [[buffer(3)]],
                      device uint* inverse [[buffer(7)]],
                      device uint4* groups [[buffer(8)]],
                      constant Params& p [[buffer(10)]],
                      uint i [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint heads[512], bad, bucket[4];
    threadgroup uint2 prefix[16];
    atomic_store_explicit(&heads[i], 0u, memory_order_relaxed);
    if (!i) atomic_store_explicit(&bad, 0u, memory_order_relaxed);
    if (i<4) atomic_store_explicit(&bucket[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = i; r < p.routes; r += 512) {
        uint e = ids[r];
        if (e >= 512) atomic_store_explicit(&bad, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&heads[min(e,511u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rows = atomic_load_explicit(&heads[i], memory_order_relaxed);
    uint width = p.tile ? p.tile : 32;
    uint blocks = (rows + width - 1) / width;
    uint2 offset(simd_prefix_exclusive_sum(rows), simd_prefix_exclusive_sum(blocks));
    if (lane == 31) prefix[sg] = offset + uint2(rows, blocks);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint2 v = lane < 16 ? prefix[lane] : uint2(0);
        uint2 start(simd_prefix_exclusive_sum(v.x), simd_prefix_exclusive_sum(v.y));
        if (lane < 16) prefix[lane] = start;
        if (lane == 16) groups[0] = uint4(start.y, atomic_load_explicit(&bad, memory_order_relaxed),0,0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    offset += prefix[sg];
    for (uint b = 0; b < blocks; ++b) {
        uint local = b * width, count = min(width, rows-local);
        uint target = 1 + offset.y + b;
        if (p.tile==0) {
            uint kind = count==1 ? 0 : count<=8 ? 1 : count<=16 ? 2 : 3;
            uint n = atomic_fetch_add_explicit(&bucket[kind],1u,memory_order_relaxed);
            target = 9 + 512*kind + n;
        }
        groups[target] = uint4(i, offset.x + local, count, 0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.tile==0 && i<4) {
        uint n=atomic_load_explicit(&bucket[i],memory_order_relaxed);
        groups[1+i]=uint4(i<2 ? 128 : 64,n,1,0);
        groups[5+i]=uint4(i<2 ? 24 : 12,n,1,0);
    }
    // Give each expert its rows in input order. With more than 32 routes the
    // tail can use a different kernel, so atomic arrival order changes logits.
    // Each thread writes only its expert's slots. There are at most 1280 routes.
    uint assigned = 0;
    for (uint r = 0; assigned < rows && r < p.routes; ++r) {
        if (min(ids[r], 511u) == i) inverse[r] = offset.x + assigned++;
    }
}

inline float4 h128(float4 x, uint lane) {
    float4 a = float4(x.x+x.y, x.x-x.y, x.z+x.w, x.z-x.w);
    x = float4(a.xy+a.zw, a.xy-a.zw);
    #pragma unroll
    for (ushort mask = 1; mask < 32; mask *= 2) {
        float4 other = simd_shuffle_xor(x, mask);
        x = (lane & mask) ? other - x : other + x;
    }
    return x * 0.08838834764831844f;
}
inline float4 scales(device const uchar* raw, uint offset, uint c) {
    return float4(((device const half4*)(raw + offset))[c]);
}

#define NANO_INPUTS device const uchar* raw [[buffer(0)]], \
    device const Expert* table [[buffer(1)]], device const half4* x [[buffer(2)]], \
    device const uint* ids [[buffer(3)]], device const float* scores [[buffer(4)]], \
    device half4* small [[buffer(5)]], device half4* wide [[buffer(6)]], \
    device const uint* inverse [[buffer(7)]], device const uint4* groups [[buffer(8)]], \
    device float4* y [[buffer(9)]], constant Params& p [[buffer(10)]], \
    uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]

kernel void nano_input(NANO_INPUTS) {
    uint r = pos.y, c = pos.x * 32 + lane;
    uint row = p.tile == 1 ? r : inverse[r];
    uint e = min(ids[r], 511u);
    float4 v = float4(x[(r/10)*192+c]) * scales(raw, table[e].in1, c);
    small[row*192+c] = half4(h128(v, lane));
}

// Each SIMD group owns a full Hadamard block. Reuse W1's buffer for W2's input.
kernel void nano_bridge(NANO_INPUTS) {
    uint r = pos.y, c = (pos.x*4+sg)*32 + lane;
    uint row = p.tile == 1 ? r : inverse[r];
    uint e = min(ids[r],511u);
    float4 z = h128(float4(wide[row*1024+c]),lane);
    z = float4(half4(z * scales(raw, table[e].out1,c)));
    float4 a = 16.0f * precise::tanh(max(z,0.0f) * 0.0625f);
    float4 v = float4(half4(a*a)) * scales(raw, table[e].in2,c);
    wide[row*1024+c] = half4(h128(v,lane));
}

kernel void nano_reduce(NANO_INPUTS) {
    uint c = pos.x*32+lane;
    float4 sum = 0;
    for (uint r=pos.y*10; r<(pos.y+1)*10; ++r) {
        uint row = p.tile == 1 ? r : inverse[r];
        // All lanes in this SIMD group own the same token. Reject invalid
        // routes rather than silently returning expert 511 for a bad ID.
        if (ids[r]>=512u) {
            y[pos.y*192+c]=float4(as_type<float>(0x7fc00000u));
            return;
        }
        uint e = ids[r];
        float4 v = h128(float4(small[row*192+c]),lane);
        sum += float4(half4(v * scales(raw, table[e].out2,c))) * scores[r];
    }
    y[pos.y*192+c] = sum;
}

inline half mcg(uint state) {
    half2 v = as_type<half2>(0x3b603b60u ^ (((state & 65535u) * 0xcbac1fedu) & 0x8fff8fffu));
    return v.x + v.y;
}

// A lane's eight consecutive codewords need at most 30 bits. The final bit
// of each group is byte-aligned for K1/K2, so two 32-bit loads suffice.
template<uint K>
inline half4 weights(device const uint* tile, uint l, thread half4& second) {
    uint end = (l+1)*8*K-1;
    uint i = end >> 5, shift = 31 - (end & 31);
    uint prev = tile[(i-1) & (8*K-1)];
    uint v = (tile[i] >> shift) | ((prev << 1) << (31-shift));
    second = half4(mcg(v>>(3*K)),mcg(v>>(2*K)),mcg(v>>K),mcg(v));
    return half4(mcg(v>>(7*K)),mcg(v>>(6*K)),mcg(v>>(5*K)),mcg(v>>(4*K)));
}

// Keep a separate direct reduction for each row, sharing only MCG decoding.
template<uint K, uint D, uint N, uint Rows = 1>
inline void direct(device const uint* w, device const half* x, device half* y,
                   uint ob, uint lane) {
    float2 s[Rows] = {};
    for (uint depth=0; depth<D/16; ++depth) {
        half4 b;
        half4 a = weights<K>(w+(depth*(N/16)+ob)*8*K,lane,b);
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            uint q = r*D + depth*16 + 2*(lane&3);
            float4 v(x[q],x[q+1],x[q+8],x[q+9]);
            s[r] += float2(dot(v,float4(a)),dot(v,float4(b)));
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        s[r] += simd_shuffle_xor(s[r],1);
        s[r] += simd_shuffle_xor(s[r],2);
        if (!(lane & 3)) {
            uint c = r*N + ob*16 + lane/4;
            y[c] = half(s[r].x);
            y[c+8] = half(s[r].y);
        }
    }
}

// Compute W^T X^T. The Apple 8x8 SIMD fragment owns one adjacent pair
// per lane. Choose the decoding lane to place all four weight quadrants
// directly into matrix registers with no threadgroup memory transpose.
template<uint K, uint D, uint N, uint M>
inline void grouped(device const uint* w, device const half* x, device half* y,
                    uint ob, uint lane, uint count) {
    uint r = (lane>>4)*4 + ((lane>>1)&3);
    uint c = ((lane>>3)&1)*4 + 2*(lane&1);
    uint l = r*4+c/2;
    simdgroup_float8x8 sum0[M/8], sum1[M/8];
    #pragma unroll
    for (uint t=0;t<M/8;++t) {
        sum0[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        sum1[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    for (uint depth=0;depth<D/16;++depth) {
        half4 b;
        half4 a = weights<K>(w+(depth*(N/16)+ob)*8*K,l,b);
        simdgroup_half8x8 w00, w01, w10, w11;
        w00.thread_elements()[0]=a.x; w00.thread_elements()[1]=a.y;
        w01.thread_elements()[0]=a.z; w01.thread_elements()[1]=a.w;
        w10.thread_elements()[0]=b.x; w10.thread_elements()[1]=b.y;
        w11.thread_elements()[0]=b.z; w11.thread_elements()[1]=b.w;
        #pragma unroll
        for (uint t=0;t<M/8;++t) {
            simdgroup_half8x8 a0,a1;
            device const half* base = x+t*8*D+depth*16;
            simdgroup_load(a0,base,D,ulong2(0),true);
            simdgroup_load(a1,base+8,D,ulong2(0),true);
            simdgroup_multiply_accumulate(sum0[t],w00,a0,sum0[t]);
            simdgroup_multiply_accumulate(sum1[t],w10,a0,sum1[t]);
            simdgroup_multiply_accumulate(sum0[t],w01,a1,sum0[t]);
            simdgroup_multiply_accumulate(sum1[t],w11,a1,sum1[t]);
        }
    }
    #pragma unroll
    for (uint t=0;t<M/8;++t) {
        #pragma unroll
        for (uint j=0;j<2;++j) {
            uint row=t*8+c+j;
            if (row<count) {
                uint i=row*N+ob*16+r;
                y[i]=half(sum0[t].thread_elements()[j]);
                y[i+8]=half(sum1[t].thread_elements()[j]);
            }
        }
    }
}

template<uint K, uint D, uint N, uint M>
inline void product(device const uchar* raw, uint offset, device const half4* input,
                    device half4* output, uint start, uint ob, uint lane, uint count) {
    device const uint* w = (device const uint*)(raw+offset);
    device const half* x = ((device const half*)input)+start*D;
    device half* y = ((device half*)output)+start*N;
    if constexpr (M == 1) direct<K,D,N>(w,x,y,ob,lane);
    else if constexpr (M == 4) {
        // Uniform within a threadgroup. Never read or write another expert's rows.
        switch (count) {
            case 1: direct<K,D,N,1>(w,x,y,ob,lane); break;
            case 2: direct<K,D,N,2>(w,x,y,ob,lane); break;
            case 3: direct<K,D,N,3>(w,x,y,ob,lane); break;
            case 4: direct<K,D,N,4>(w,x,y,ob,lane); break;
        }
    }
    else grouped<K,D,N,M>(w,x,y,ob,lane,count);
}

#define NANO_PRODUCT(FN, M, UP) \
kernel void FN(NANO_INPUTS) { \
    if (M > 1 && pos.y >= groups[0].x) return; \
    uint4 b; \
    if (!p.tile) b=groups[9+(M==1 ? 0 : 512)+pos.y]; \
    else if (M==1) b=uint4(min(ids[pos.y],511u),pos.y,1,0); \
    else b=groups[pos.y+1]; \
    Expert e = table[b.x]; \
    uint ob = pos.x*2+sg; \
    if (UP) product<2,768,4096,M>(raw,e.up,small,wide,b.y,ob,lane,b.z); \
    else if (e.k == 1) product<1,4096,768,M>(raw,e.down,wide,small,b.y,ob,lane,b.z); \
    else product<2,4096,768,M>(raw,e.down,wide,small,b.y,ob,lane,b.z); \
}
NANO_PRODUCT(nano_up1, 1, true)
NANO_PRODUCT(nano_down1, 1, false)
NANO_PRODUCT(nano_up4, 4, true)
NANO_PRODUCT(nano_down4, 4, false)
NANO_PRODUCT(nano_up8, 8, true)
NANO_PRODUCT(nano_down8, 8, false)

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp;

// Metal 4 M5 matrix units. Decode directly in the cooperative right operand.
// Each projection has one contiguous expert bank with a fixed tile stride.
template<uint K, uint D, uint N, uint M>
inline void tensor_product(device const uchar* raw, uint offset, device half4* input,
                           device half4* output, uint start, uint ob, uint count) {
    constexpr auto desc = tensor_ops::matmul2d_descriptor(
        M,32,16,false,false,false,tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    tensor_ops::matmul2d<desc,execution_simdgroup> op;
    auto b = op.template get_right_input_cooperative_tensor<half,half,float>();
    using Left = tensor<device half,dextents<int,2>,tensor_inline>;
    using Right = typename tensor_ops::matmul2d<desc,execution_simdgroup>::template cooperative_tensor_right_input_t<half,half,float>;
    auto acc = op.template get_destination_cooperative_tensor<Left,Right,float>();
    for (ushort a=0;a<acc.get_capacity();++a)
        if (acc.is_valid_element(a)) acc[a]=0.0f;

    device const uint* w = (device const uint*)(raw+offset);
    device half* x = ((device half*)input)+start*D;
    device half* y = ((device half*)output)+start*N;
    for (uint depth=0;depth<D;depth+=16) {
        for (ushort a=0;a<b.get_capacity();++a) {
            if (!b.is_valid_element(a)) continue;
            auto coord=b.get_multidimensional_index(a);
            uint i=coord[1], j=coord[0];
            uint src = (j&7)*32 + (i&6)*4 + ((j&8)>>1) + ((i&8)>>2) + (i&1);
            uint end = (src+1)*K-1;
            uint idx = end>>5, shift = 31-(end&31);
            device const uint* tile = w+((depth/16)*(N/16)+ob*2+(j>>4))*8*K;
            uint v = (tile[idx] >> shift) | ((tile[(idx-1)&(8*K-1)]<<1) << (31-shift));
            b[a]=mcg(v);
        }
        auto left=tensor(x+depth,dextents<int,2>{16,int(M)},array<int,2>{1,int(D)});
        op.run(left,b,acc);
    }
    for (ushort a=0;a<acc.get_capacity();++a) {
        if (!acc.is_valid_element(a)) continue;
        auto coord=acc.get_multidimensional_index(a);
        uint r=coord[1], c=coord[0];
        if (r<count) y[r*N+ob*32+c]=half(acc[a]);
    }
}

#define NANO_TENSOR(FN, M, UP) \
kernel void FN(NANO_INPUTS) { \
    if (pos.y>=groups[0].x) return; \
    uint4 b=groups[pos.y+(p.tile ? 1 : 9+512*(M==16 ? 2 : 3))]; \
    Expert e=table[b.x]; \
    uint ob=pos.x*2+sg; \
    if (UP) tensor_product<2,768,4096,M>(raw,e.up,small,wide,b.y,ob,b.z); \
    else if (e.k==1) tensor_product<1,4096,768,M>(raw,e.down,wide,small,b.y,ob,b.z); \
    else tensor_product<2,4096,768,M>(raw,e.down,wide,small,b.y,ob,b.z); \
}
NANO_TENSOR(nano_up116,16,true)
NANO_TENSOR(nano_down116,16,false)
NANO_TENSOR(nano_up132,32,true)
NANO_TENSOR(nano_down132,32,false)
