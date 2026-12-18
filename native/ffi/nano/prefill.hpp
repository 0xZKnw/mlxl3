#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <stdexcept>
#include <algorithm>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include "shard.hpp"
static_assert(sizeof(Expert) == 8 * sizeof(uint32_t));

namespace nano {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
inline Buffer allocate(id<MTLDevice> d, size_t bytes) {
    auto buf = [d newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("Nano buffer allocation failed");
    return buf;
}
struct Layer {
    Buffer table, weights;
    Layer(id<MTLDevice> device, int fd, uint32_t length, const uint32_t* records,
          __strong Buffer& active) {
        struct stat st {};
        if (!records || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size != length)
            throw std::runtime_error("Invalid Nano expert shard");
        table = allocate(device,512*sizeof(Expert));
        std::memcpy(table.contents, records, 512 * sizeof(Expert));
        auto experts = static_cast<const Expert*>(table.contents);
        for (size_t i = 0; i < 512; ++i)
            if (!validExpert(experts[i], length))
                throw std::runtime_error("Invalid Nano expert span");
        if (!active || active.length<length) {
            active=nil;
            active=allocate(device,length);
        }
        weights=active;
    }
};
struct Scratch {
    uint32_t capacity;
    Buffer small, wide, inverse, groups;
    Scratch(id<MTLDevice> d, uint32_t tokens) : capacity(tokens) {
        if (!tokens || tokens>128) throw std::invalid_argument("Expected 1..128 tokens");
        size_t rows = tokens*10;
        // Last partial SIMD tile may load up to 31 extra rows, never store them.
        small = allocate(d,(rows+31)*768*2);
        wide = allocate(d,(rows+31)*4096*2);
        inverse = allocate(d,rows*4);
        // Header, eight indirect dispatch records, three tails per expert
        // and a final region for full blocks and all remaining tails.
        groups = allocate(d,std::max(1+std::min(rows,(rows+7*512)/8),9+4*512+rows/32)*16);
    }
};
struct Kernel {
    Pipeline plan, input, bridge, reduce, up[4], down[4], shortUp, shortDown;
    Kernel(id<MTLDevice> d, NSString* source) {
        if (!d || !source) throw std::runtime_error("Missing Metal device or Nano shader");
        NSError* error = nil;
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        auto lib = [d newLibraryWithSource:source options:options error:&error];
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String ?: "Cannot compile Nano library");
        auto build = [&](NSString* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) throw std::runtime_error(name.UTF8String);
            NSError* failure = nil;
            auto p = [d newComputePipelineStateWithFunction:fn error:&failure];
            if (!p) throw std::runtime_error(failure.localizedDescription.UTF8String ?: "Cannot build Nano pipeline");
            if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup <
                ([name isEqualToString:@"nano_plan"] ? 512u : 128u))
                throw std::runtime_error("Incompatible Metal SIMD layout");
            return p;
        };
        plan=build(@"nano_plan"); input=build(@"nano_input");
        bridge=build(@"nano_bridge"); reduce=build(@"nano_reduce");
        shortUp=build(@"nano_up4"); shortDown=build(@"nano_down4");
        unsigned idx=0;
        for (auto m : {1,8,116,132}) {
            up[idx]=build([NSString stringWithFormat:@"nano_up%d",m]);
            down[idx]=build([NSString stringWithFormat:@"nano_down%d",m]);
            ++idx;
        }
    }

    // Serial encoder. No command submission, synchronization or readback inside.
    void encode(id<MTLComputeCommandEncoder> enc, const Layer& layer, Scratch& s,
                Buffer x, Buffer ids, Buffer scores, Buffer y,
                uint32_t tokens, uint32_t start) const {
        NanoOffsets block;
        if (!enc || tokens>s.capacity || !nanoOffsets(start,tokens,block))
            throw std::invalid_argument("Invalid Nano routed expert batch");
        uint32_t rows = tokens*10;
        // At most 630 groups for a short block. The plan packs one 16-byte
        // record per group after its header, within the adaptive scratch.
        uint32_t tile = tokens<64 ? 4 : 0;
        Buffer buffers[] = {layer.weights,layer.table,x,ids,scores,s.small,s.wide,s.inverse,s.groups,y};
        NSUInteger offsets[] = {0,0,block.input,block.routing,block.routing,0,0,0,0,block.output};
        [enc setBuffers:buffers offsets:offsets withRange:NSMakeRange(0,10)];
        uint32_t params[] = {rows,tile};
        [enc setBytes:params length:sizeof(params) atIndex:10];
        auto dispatch = [&](Pipeline p, uint32_t w, uint32_t h, uint32_t threads) {
            [enc setComputePipelineState:p];
            [enc dispatchThreadgroups:MTLSizeMake(w,h,1)
               threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        };
        auto projection = [&](bool first) {
            auto* kernels = first ? up : down;
            if (tile) {
                dispatch(first ? shortUp : shortDown,first ? 128 : 24,rows,64);
                return;
            }
            // Buckets are direct, SIMD-8, cooperative-16 and cooperative-32.
            for (int j=0;j<4;++j) {
                [enc setComputePipelineState:kernels[j]];
                [enc dispatchThreadgroupsWithIndirectBuffer:s.groups
                                       indirectBufferOffset:((first ? 1 : 5)+j)*16
                                      threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            }
        };
        if (tile!=1) dispatch(plan,1,1,512);
        dispatch(input,6,rows,32);
        projection(true);
        dispatch(bridge,8,rows,128);
        projection(false);
        dispatch(reduce,6,tokens,32);
    }
};
}  // namespace nano
