// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "prefill.hpp"
#include "exact_order.hpp"
#include <type_traits>

namespace nano {
static_assert(sizeof(Slot) == 8);  // uint2 in nano_exact.metal

struct ExactScratch {
    // Limit live W2 split sums to 1024 routes. Each chunk processes whole
    // groups of 16 or four, even when an expert spans multiple chunks.
    static constexpr uint32_t chunk=1024;
    Buffer small, wide, order, routes;
    void prepare(id<MTLDevice> d) {
        if (!small) small=allocate(d,chunk*8*768*4);
        if (!wide) wide=allocate(d,chunk*4096*2);
        if (!order) order=allocate(d,maxSlots*sizeof(Slot));
        if (!routes) routes=allocate(d,maxRoutes*768*2);
    }
    void clear() {
        small=nil;
        wide=nil;
        order=nil;
        routes=nil;
    }
};

// Validate the real MPP dispatch against the independent QMV path. MSL
// does not promise a fixed fragment layout or exact order of accumulation.
// Try mixed rates for W2 and cancellation stress for W1. No checkpoint I/O.
template<bool Up>
inline bool checkExactProjection(id<MTLDevice> d, Pipeline direct, Pipeline candidate) {
    @autoreleasepool {
        if (!candidate || candidate.threadExecutionWidth!=32 ||
            candidate.maxTotalThreadsPerThreadgroup<256) return false;
        constexpr uint32_t tileWidth=32;
        using Word=std::conditional_t<Up,uint16_t,uint32_t>;
        constexpr uint32_t rows=32, depth=Up ? 768 : 4096;
        constexpr uint32_t channels=Up ? 4096 : 768;
        constexpr uint32_t splits=Up ? 1 : 8;
        constexpr uint32_t width=channels;
        constexpr uint32_t values=rows*splits*channels;
        constexpr uint32_t weightBytes=depth*channels/4;  // K2, K1 uses the first half.
        auto make = [&](NSUInteger length) {
            return [d newBufferWithLength:length options:MTLResourceStorageModeShared];
        };
        // W2 samples both rates from distinct non-zero offsets. Neither
        // a missing byte offset nor a fixed column tile may pass the probe.
        constexpr uint32_t firstDown=16, secondDown=firstDown+weightBytes/2;
        constexpr uint32_t bytes=Up ? weightBytes : secondDown+weightBytes;
        auto weights=make(bytes);
        auto table=make(2*sizeof(Expert));
        auto order=make(rows*sizeof(Slot));
        auto input=make(rows*depth*sizeof(uint16_t));
        auto reference=make(values*sizeof(Word));
        auto actual=make(values*sizeof(Word));
        auto queue=[d newCommandQueue];
        if (!weights || !table || !order || !input || !reference || !actual || !queue)
            return false;
        Expert records[2]={};
        records[0].k=1;
        records[1].k=2;
        if constexpr (!Up) {
            records[0].down=firstDown;
            records[1].down=secondDown;
        }
        std::memcpy(table.contents,records,sizeof(records));
        for (uint32_t i=0; i<rows; ++i)
            static_cast<Slot*>(order.contents)[i]={Up ? 0u : i/16,i};
        uint32_t seed=0x5f472379u;
        auto next = [&]() {
            seed^=seed<<13;
            seed^=seed>>17;
            seed^=seed<<5;
            return seed;
        };
        for (uint32_t i=0; i<bytes/4; ++i)
            static_cast<uint32_t*>(weights.contents)[i]=next();
        // Finite FP16 values with varied signs, mantissas and exponents.
        for (uint32_t i=0; i<rows*depth; ++i) {
            uint32_t v=next();
            static_cast<uint16_t*>(input.contents)[i]=uint16_t((v&0x83ffu)|((5+(v>>16)%13)<<10));
        }
        if constexpr (Up) {
            // In the last 16 rows, each six-term chain starts with a large
            // product, a correction near one FP32 ULP and the exact negative
            // of the first product. The three remaining inputs are zero.
            constexpr uint32_t group=8*16;  // Eight SIMD groups of a W1 term.
            constexpr uint32_t bytes=group*channels/4;
            std::memcpy(static_cast<uint8_t*>(weights.contents)+2*bytes,weights.contents,bytes);
            for (uint32_t i=16; i<rows; ++i) {
                auto x=static_cast<uint16_t*>(input.contents)+i*depth;
                for (uint32_t j=0; j<group; ++j) {
                    x[j]=uint16_t((next()&0x83ffu)|(24u<<10));
                    uint32_t v=next();
                    x[j+group]=uint16_t((v&0x83ffu)|((1+(v>>16)%3)<<10));
                    x[j+2*group]=uint16_t(x[j]^0x8000u);
                }
                std::memset(x+3*group,0,3*group*sizeof(uint16_t));
            }
        }
        std::memset(reference.contents,0xff,reference.length);
        std::memset(actual.contents,0xff,actual.length);
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!cmd || !enc) return false;
        [enc setBuffer:weights offset:0 atIndex:0];
        [enc setBuffer:table offset:0 atIndex:1];
        [enc setBuffer:order offset:0 atIndex:3];
        constexpr NSUInteger from=Up ? 5 : 6, to=Up ? 6 : 5;
        [enc setBuffer:input offset:0 atIndex:from];
        [enc setBuffer:reference offset:0 atIndex:to];
        [enc setComputePipelineState:direct];
        [enc dispatchThreadgroups:MTLSizeMake(width/16,rows/4,splits)
           threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc setBuffer:actual offset:0 atIndex:to];
        [enc setComputePipelineState:candidate];
        // Match the physical tile orders used by encode and the kernels.
        auto grid=Up ? MTLSizeMake(rows/16,width/tileWidth,splits)
                     : MTLSizeMake(splits,width/tileWidth,rows/16);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        auto a=static_cast<const Word*>(reference.contents);
        auto b=static_cast<const Word*>(actual.contents);
        constexpr Word exponent=Up ? 0x7c00u : 0x7f800000u;
        constexpr Word magnitude=Up ? 0x7fffu : 0x7fffffffu;
        bool nonzero[2]={};
        for (uint32_t s=0; s<rows*splits; ++s) {
            for (uint32_t c=0; c<width; ++c) {
                uint32_t i=s*channels+c;
                if ((a[i]&exponent)==exponent || a[i]!=b[i]) return false;
                nonzero[s/(16*splits)]|=(a[i]&magnitude)!=0;
            }
        }
        return nonzero[0] && nonzero[1];
    }
}

struct ExactKernel {
    Pipeline input, up, bridge, down, output, blend;
    Pipeline upMpp=nil, downMpp=nil;
    ExactKernel(id<MTLDevice> device, NSString* source) {
        if (!device || !source) throw std::runtime_error("Missing Nano device or exact shader");
        NSError* error=nil;
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        options.preprocessorMacros=@{@"NANO_EXACT_MPP":@1};
        auto lib=[device newLibraryWithSource:source options:options error:&error];
        if (!lib) {
            // The four-row QMV kernels also build without the MPP headers.
            options.preprocessorMacros=@{@"NANO_EXACT_MPP":@0};
            error=nil;
            lib=[device newLibraryWithSource:source options:options error:&error];
        }
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String ?: "Cannot compile Nano exact library");
        auto build = [&](NSString* name, unsigned threads) {
            auto function=[lib newFunctionWithName:name];
            if (!function) throw std::runtime_error(name.UTF8String);
            NSError* failure=nil;
            auto p=[device newComputePipelineStateWithFunction:function error:&failure];
            if (!p) throw std::runtime_error(failure.localizedDescription.UTF8String ?: "Cannot build Nano exact pipeline");
            if (p.threadExecutionWidth!=32 || p.maxTotalThreadsPerThreadgroup<threads)
                throw std::runtime_error("Incompatible Nano exact SIMD layout");
            return p;
        };
        input=build(@"nano_exact_input",32);
        up=build(@"nano_exact_up",32);
        bridge=build(@"nano_exact_bridge",128);
        down=build(@"nano_exact_down",32);
        output=build(@"nano_exact_output",32);
        blend=build(@"nano_exact_blend",32);
        auto upFunction=[lib newFunctionWithName:@"nano_exact_up_mpp"];
        if (upFunction) {
            auto candidate=[device newComputePipelineStateWithFunction:upFunction error:&error];
            if (checkExactProjection<true>(device,up,candidate)) upMpp=candidate;
        }
        auto function=[lib newFunctionWithName:@"nano_exact_down_mpp"];
        if (function) {
            auto candidate=[device newComputePipelineStateWithFunction:function error:&error];
            if (checkExactProjection<false>(device,down,candidate)) downMpp=candidate;
        }
    }

    void encode(id<MTLComputeCommandEncoder> enc, const Layer& layer, ExactScratch& s,
                Buffer x, const uint32_t* ids, Buffer scores, Buffer y, uint32_t rows) const {
        uint32_t full=0;
        auto slots=orderRoutes(ids,rows,static_cast<Slot*>(s.order.contents),full);
        if (!enc || !slots) throw std::invalid_argument("Invalid exact route plan");
        Buffer buffers[] = {layer.weights,layer.table,x,s.order,scores,s.small,s.wide,s.routes,y};
        NSUInteger offsets[9]={};
        [enc setBuffers:buffers offsets:offsets withRange:NSMakeRange(0,9)];
        auto dispatch = [&](Pipeline p, uint32_t w, uint32_t h, uint32_t d, uint32_t threads) {
            [enc setComputePipelineState:p];
            [enc dispatchThreadgroups:MTLSizeMake(w,h,d)
               threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        };
        for (uint32_t offset=0; offset<slots; ) {
            bool matrix=offset<full;
            uint32_t count=std::min(ExactScratch::chunk,(matrix ? full : slots)-offset);
            // Each aligned group of 16 can also be handled by four
            // direct QMV groups. Never rely on an unverified MMA mapping.
            bool fastUp=matrix && upMpp;
            bool fastDown=matrix && downMpp;
            [enc setBufferOffset:offset*sizeof(Slot) atIndex:3];
            dispatch(input,6,count,1,32);
            if (fastUp) dispatch(upMpp,count/16,128,1,256);
            else dispatch(up,256,count/4,1,32);
            dispatch(bridge,8,count,1,128);
            if (fastDown) dispatch(downMpp,8,24,count/16,256);
            else dispatch(down,48,count/4,8,32);
            dispatch(output,6,count,1,32);
            offset+=count;
        }
        dispatch(blend,6,rows,1,32);
    }
};
}  // namespace nano
