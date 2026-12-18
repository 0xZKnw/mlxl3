// SPDX-License-Identifier: GPL-3.0-or-later
#include <metal_stdlib>
using namespace metal;

// Same file layout as nano.metal. Groups share weights across 4 or 16 independent
// rows while preserving the original scalar QMV reduction order.
struct Expert { uint up, down, in1, out1, in2, out2, k, pad; };

#define EXACT_BINDINGS device const uchar* raw [[buffer(0)]], \
    device const Expert* table [[buffer(1)]], device const half4* x [[buffer(2)]], \
    device const uint2* order [[buffer(3)]], device const float* scores [[buffer(4)]], \
    device half4* small [[buffer(5)]], device half4* wide [[buffer(6)]], \
    device half4* routes [[buffer(7)]], device float4* y [[buffer(8)]], \
    uint3 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]

// Match MLX 0.32.2 FP16 Hadamard-128. Its two radices (16 and 8) write back
// to half between stages and before multiplying by 1/sqrt(128).
inline half4 exact_hadamard(half4 v, uint lane) {
    float4 x = float4(v);
    float4 a = float4(x.x+x.y, x.x-x.y, x.z+x.w, x.z-x.w);
    x = float4(a.xy+a.zw, a.xy-a.zw);
    #pragma unroll
    for (ushort mask=1; mask<32; mask*=2) {
        float4 other = simd_shuffle_xor(x, mask);
        x = (lane & mask) ? other-x : x+other;
        if (mask==2) x = float4(half4(x));
    }
    return half4(float4(half4(x))*0.0883883461356163f);
}
inline half4 exact_scale(device const uchar* raw, uint offset, uint c) {
    return ((device const half4*)(raw+offset))[c];
}

// The two half2 pairs used by a QMV lane are eight elements apart.
inline half4 lane_order(half4 x, uint lane) {
    ushort low = ushort((lane & ~3u) + ((lane & 3u)>>1));
    half4 a = simd_shuffle(x, low);
    half4 b = simd_shuffle(x, ushort(low+2));
    return (lane & 1u) ? half4(a.zw,b.zw) : half4(a.xy,b.xy);
}

kernel void nano_exact_input(EXACT_BINDINGS) {
    uint r = pos.y, c = pos.x*32+lane;
    uint2 slot = order[r];
    half4 v = slot.y == UINT_MAX ? half4(0.0h) : x[(slot.y/10)*192+c];
    v *= exact_scale(raw,table[slot.x].in1,c);
    small[r*192+c] = lane_order(exact_hadamard(v,lane),lane);
}

kernel void nano_exact_bridge(EXACT_BINDINGS) {
    uint r = pos.y, c = (pos.x*4+sg)*32+lane;
    Expert e = table[order[r].x];
    half4 z = exact_hadamard(wide[r*1024+c],lane) * exact_scale(raw,e.out1,c);
    // MLX maximum(tanh(z/16)*16, 0) keeps a NaN in its first input.
    // A native max can erase it and let an invalid expert produce logits.
    float4 h = 16.0f * precise::tanh(float4(z)*0.0625f);
    float4 a = select(h, float4(0.0f), h <= 0.0f);
    half4 v = half4(a*a) * exact_scale(raw,e.in2,c);
    wide[r*1024+c] = lane_order(exact_hadamard(v,lane),lane);
}

kernel void nano_exact_output(EXACT_BINDINGS) {
    uint r = pos.y, c = pos.x*32+lane;
    uint2 slot = order[r];
    if (slot.y == UINT_MAX) return;
    device const float4* parts = (device const float4*)small;
    float4 z = 0;
    for (uint s=0; s<8; ++s) z += parts[(r*8+s)*192+c];
    half4 rotated = exact_hadamard(half4(z),lane);
    routes[slot.y*192+c] = rotated * exact_scale(raw,table[slot.x].out2,c);
}

kernel void nano_exact_blend(EXACT_BINDINGS) {
    uint c = pos.x*32+lane;
    float4 z[3] = {};
    for (uint i=0; i<10; ++i) {
        uint r = pos.y*10+i;
        z[i/4] = fma(float4(routes[r*192+c]),float4(scores[r]),z[i/4]);
    }
    y[pos.y*192+c] = (z[0]+z[2])+z[1];
}

inline half exact_mcg(uint word) {
    half2 v = as_type<half2>(0x3b603b60u ^ (((word & 65535u) * 0xcbac1fedu) & 0x8fff8fffu));
    return v.x+v.y;
}

// A lane's eight consecutive K1/K2 codewords fit in two overlapping words.
template<uint K>
inline half4 exact_weights(device const uint* tile, uint l, thread half4& second) {
    uint end = (l+1)*8*K-1;
    uint i = end >> 5, shift = 31 - (end & 31);
    uint prev = tile[(i-1) & (8*K-1)];
    uint v = (tile[i] >> shift) | ((prev << 1) << (31-shift));
    second = half4(exact_mcg(v>>(3*K)),exact_mcg(v>>(2*K)),exact_mcg(v>>K),exact_mcg(v));
    return half4(exact_mcg(v>>(7*K)),exact_mcg(v>>(6*K)),exact_mcg(v>>(5*K)),exact_mcg(v>>(4*K)));
}

// Each quad loads weights for two output columns. Its four lanes follow
// the scalar QMV FMA chains separately on each of four rows. After the
// quad reductions, each lane owns one row and adds the eight QMV groups
// in order. A single SIMD group suffices, including on the fallback path.
template<uint K,uint D,uint N,uint S>
inline void exact_product(device const uchar* raw, uint offset,
                            device const half4* input, device half4* output,
                            uint3 pos, uint lane) {
    constexpr uint span=D/16/S;
    uint start=pos.y*4;
    device const uint* w=(device const uint*)(raw+offset);
    float2 total=0;
    #pragma clang loop unroll(disable)
    for (uint g=0;g<8;++g) {
        float4 low[4]={}, high[4]={};
        #pragma unroll
        for (uint d=0;d<span;d+=8) {
            uint tile=pos.z*span+g+d;
            half4 b;
            half4 a=exact_weights<K>(w+(tile*(N/16)+pos.x)*8*K,lane,b);
            #pragma unroll
            for (uint j=0;j<4;++j) {
                float4 v=float4(input[(start+j)*(D/4)+tile*4+(lane&3)]);
                low[j]=fma(v,float4(a),low[j]);
                high[j]=fma(v,float4(b),high[j]);
            }
        }
        float2 part=0;
        #pragma unroll
        for (uint j=0;j<4;++j) {
            float4 a=low[j],b=high[j];
            float lo=quad_sum(a.x+a.y)+quad_sum(a.z+a.w);
            float hi=quad_sum(b.x+b.y)+quad_sum(b.z+b.w);
            if ((lane&3)==j) part=float2(lo,hi);
        }
        total+=part;
    }
    uint at=((start+(lane&3))*S+pos.z)*N+pos.x*16+(lane>>2);
    if constexpr(S==1) {
        ((device half*)output)[at]=half(total.x);
        ((device half*)output)[at+8]=half(total.y);
    } else {
        ((device float*)output)[at]=total.x;
        ((device float*)output)[at+8]=total.y;
    }
}

kernel void nano_exact_up(EXACT_BINDINGS) {
    Expert e=table[order[pos.y*4].x];
    exact_product<2,768,4096,1>(raw,e.up,small,wide,pos,lane);
}

kernel void nano_exact_down(EXACT_BINDINGS) {
    Expert e=table[order[pos.y*4].x];
    if (e.k==1) exact_product<1,4096,768,8>(raw,e.down,wide,small,pos,lane);
    else exact_product<2,4096,768,8>(raw,e.down,wide,small,pos,lane);
}

#if defined(NANO_EXACT_MPP) && NANO_EXACT_MPP
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// End-aligned bit streams for all four QMV lanes of a column pair.
// The preceding tile word supplies the wraparound codeword bits.
template<uint K>
inline uint4 exact_stream(device const uint* tile, uint r) {
    uint prev=tile[(r*K+8*K-1)%(8*K)];
    if constexpr(K==2) {
        uint2 words=((device const uint2*)tile)[r];
        return uint4((prev<<16)|(words.x>>16),words.x,(words.x<<16)|(words.y>>16),words.y);
    } else {
        uint word=tile[r];
        return uint4((prev<<8)|(word>>24),(prev<<16)|(word>>16),(prev<<24)|(word>>8),word);
    }
}

using ExactOp=matmul2d<matmul2d_descriptor(16,32,16,false,false,true,
    matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroup>;
using ExactLeft=ExactOp::cooperative_tensor_left_input_t<half,half,float>;
using ExactRight=ExactOp::cooperative_tensor_right_input_t<half,half,float>;

template<uint K>
inline void exact_nax4(device const uchar* raw,uint offset,device const half4* input,
                       device half4* output,threadgroup float4* partial,
                       uint3 pos,uint lane,uint sg) {
    ExactOp op;
    auto a=op.get_left_input_cooperative_tensor<half,half,float>();
    auto b=op.get_right_input_cooperative_tensor<half,half,float>();
    auto c=op.get_destination_cooperative_tensor<ExactLeft,ExactRight,float>();
    // A changed capacity leaves NaNs in the startup probe, selecting SIMD.
    if (a.get_capacity()!=8 || b.get_capacity()!=16 || c.get_capacity()!=16) return;
    uint r=(lane>>4)*4+((lane>>1)&3);
    uint col=(lane&8)+4*(lane&1);

    // M5 MPP groups the 16 products into four additions to the accumulator.
    // Keep only one weight in each group to recover the four QMV FMAs.
    // Columns 0..15 use K=0,2,4,6 and columns 16..31 use K=9,11,13,15.
    // This spreads decoding evenly across lanes. Repeat the input values
    // in the two layouts, with no global expansion of X or W.
    uint base=pos.z*32+sg;
    uint ka=base+8*((col>>1)%4);
    uint kb=ka+8;
    uint tile=base+8*(r/2);
    uint block=r&1;
    device const uint* w=(device const uint*)(raw+offset)+(tile*48+pos.x*2+block)*8*K;
    uint4 w0=exact_stream<K>(w,col/2);
    uint4 w1=exact_stream<K>(w,col/2+1);
    uint row=pos.y*16+r;
    float4 levels[4][4];
    #pragma clang loop unroll(full)
    for (uint j=0; j<16; ++j) {
        uint p=(j>>1)&3, q=2*(j>>3)+(j&1);
        #pragma unroll
        for (uint line=0; line<2; ++line) {
            uint at=(row+8*line)*1024;
            half x0=input[at+4*ka+p][q];
            half x1=input[at+4*kb+p][q];
            #pragma unroll
            for (uint i=0; i<4; ++i) a[4*line+i]=i<2 ? x0 : x1;
        }
        half4 weights=half4(exact_mcg(w0[p]>>((7-q)*K)),exact_mcg(w1[p]>>((7-q)*K)),
                            exact_mcg(w0[p]>>((3-q)*K)),exact_mcg(w1[p]>>((3-q)*K)));
        #pragma unroll
        for (uint i=0; i<16; ++i) {
            b[i]=(i/4==3*block) ? weights[i%4] : 0.0h;
            c[i]=0.f;
        }
        op.run(a,b,c);

        // Adjacent pairs, two independent quad_sum reductions, then add.
        #pragma unroll
        for (uint h=0; h<4; ++h) {
            float4 z=float4(c[4*h],c[4*h+1],c[4*h+2],c[4*h+3]);
            if (j%2==0) {levels[0][h]=z; continue;}
            z=levels[0][h]+z;
            if (j%4!=3) {levels[1][h]=z; continue;}
            z=levels[1][h]+z;
            if (j%8!=7) {levels[2][h]=z; continue;}
            z=levels[2][h]+z;
            if (j==7) {levels[3][h]=z; continue;}
            uint at=sg*128+r*8+col/4;
            partial[at+64*(h%2)+4*(h/2)]=levels[3][h]+z;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tid=32*sg+lane;
    threadgroup const float2* terms=(threadgroup const float2*)partial;
    float2 sum=0;
    #pragma unroll
    for (uint s=0; s<8; ++s) sum+=terms[s*256+tid];
    // Reverse the 0,1,8,9,... column order used by the two MCG streams.
    uint outRow=pos.y*16+tid/16;
    uint pair=(tid&8)+((tid&6)>>1)+(tid&1)*4;
    ((device float2*)output)[(outRow*8+pos.z)*384+pos.x*16+pair]=sum;
}

kernel void nano_exact_down_mpp(EXACT_BINDINGS) {
    // Launch the eight splits first. Restore (column, row, split).
    pos=pos.yzx;
    threadgroup float4 partial[8*128];
    Expert e=table[order[pos.y*16].x];
    if (e.k==1) exact_nax4<1>(raw,e.down,wide,small,partial,pos,lane,sg);
    else exact_nax4<2>(raw,e.down,wide,small,partial,pos,lane,sg);
}
template<uint K>
inline void exact_nax6(device const uchar* raw,uint offset,device const half4* input,
                       device half4* output,threadgroup float4* partial,
                       uint3 pos,uint lane,uint sg) {
    ExactOp op;
    auto a=op.get_left_input_cooperative_tensor<half,half,float>();
    auto b=op.get_right_input_cooperative_tensor<half,half,float>();
    auto c=op.get_destination_cooperative_tensor<ExactLeft,ExactRight,float>();
    // A changed capacity leaves NaNs in the startup probe, selecting SIMD.
    if (a.get_capacity()!=8 || b.get_capacity()!=16 || c.get_capacity()!=16) return;
    uint r=(lane>>4)*4+((lane>>1)&3);
    uint col=(lane&8)+4*(lane&1);

    // W1 has six terms and starts from zero. The first addition can
    // combine three products, then the remaining three are added in order.
    // The two groups of 16 columns place their six weights at K positions
    // [0,1,8,2,4,6] and [0,1,9,11,13,15] respectively. Redistribute the
    // first pair of weights to keep decoding balanced across lanes.
    uint ta=(col&4) ? 4 : col/4;
    uint tb=(col==0) ? 1 : ta;
    uint tc=(col&4) ? 5 : 3;
    uint ka=sg+8*ta;
    uint kb=sg+8*tb;
    uint kc=sg+8*tc;
    uint tile=sg+8*(r/2+2);
    uint block=r&1;
    device const uint* base=(device const uint*)(raw+offset);
    device const uint* w=base+(tile*256+pos.x*2+block)*8*K;
    uint4 w0=exact_stream<K>(w,col/2);
    uint4 w1=exact_stream<K>(w,col/2+1);
    uint g=(r>>1)&1;
    device const uint* u=base+((sg+8*block)*256+pos.x*2+g)*8*K;
    uint4 extra=exact_stream<K>(u,col/2+(r>>2));
    uint row=pos.y*16+r;
    float4 levels[4][4];
    #pragma clang loop unroll(full)
    for (uint j=0; j<16; ++j) {
        uint p=(j>>1)&3, q=2*(j>>3)+(j&1);
        #pragma unroll
        for (uint line=0; line<2; ++line) {
            uint at=(row+8*line)*192;
            a[4*line]=input[at+4*ka+p][q];
            a[4*line+1]=input[at+4*kb+p][q];
            a[4*line+2]=a[4*line+3]=input[at+4*kc+p][q];
        }
        half4 weights=half4(exact_mcg(w0[p]>>((7-q)*K)),exact_mcg(w1[p]>>((7-q)*K)),
                            exact_mcg(w0[p]>>((3-q)*K)),exact_mcg(w1[p]>>((3-q)*K)));
        half2 pair=half2(exact_mcg(extra[p]>>((7-q)*K)),exact_mcg(extra[p]>>((3-q)*K)));
        half2 a0=pair,a1=simd_shuffle_xor(pair,16);
        half2 b0=simd_shuffle_xor(pair,4),b1=simd_shuffle_xor(pair,20);
        half4 first=half4(a0.x,a1.x,a0.y,a1.y),second=half4(b0.x,b1.x,b0.y,b1.y);
        #pragma unroll
        for(uint i=0;i<4;++i) {
            b[i]=r<2 ? first[i] : block ? 0.h : weights[i];
            b[i+4]=(r==0) ? weights[i] : 0.h;
            b[i+8]=(r<2) ? second[i] : 0.h;
            b[i+12]=block ? weights[i] : 0.h;
        }
        #pragma unroll
        for(uint i=0;i<16;++i) c[i]=0.f;
        op.run(a,b,c);

        // Adjacent pairs, two independent quad_sum reductions, then add.
        #pragma unroll
        for (uint h=0; h<4; ++h) {
            float4 z=float4(c[4*h],c[4*h+1],c[4*h+2],c[4*h+3]);
            if (j%2==0) {levels[0][h]=z; continue;}
            z=levels[0][h]+z;
            if (j%4!=3) {levels[1][h]=z; continue;}
            z=levels[1][h]+z;
            if (j%8!=7) {levels[2][h]=z; continue;}
            z=levels[2][h]+z;
            if (j==7) {levels[3][h]=z; continue;}
            uint at=sg*128+r*8+col/4;
            partial[at+64*(h%2)+4*(h/2)]=levels[3][h]+z;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tid=32*sg+lane;
    threadgroup const float2* terms=(threadgroup const float2*)partial;
    float2 sum=0;
    #pragma unroll
    for (uint s=0; s<8; ++s) sum+=terms[s*256+tid];
    // Reverse the 0,1,8,9,... column order used by the two MCG streams.
    uint outRow=pos.y*16+tid/16;
    uint pair=(tid&8)+((tid&6)>>1)+(tid&1)*4;
    ((device half2*)output)[outRow*2048+pos.x*16+pair]=half2(sum);
}

kernel void nano_exact_up_mpp(EXACT_BINDINGS) {
    // Launch adjacent 16-row tiles first. Restore (column, row, split).
    pos=pos.yxz;
    threadgroup float4 partial[8*128];
    Expert e=table[order[pos.y*16].x];
    exact_nax6<2>(raw,e.up,small,wide,partial,pos,lane,sg);
}
#endif
