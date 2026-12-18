// SPDX-License-Identifier: GPL-3.0-or-later
#include "nano/exact.hpp"
#include <cstdio>

// Match the scalar activation's NaN propagation and saturation. A simple
// infinity in W1 is legal: tanh bounds it. A NaN must never turn into zero.
static void checkActivation(id<MTLDevice> device, nano::Pipeline bridge) {
    constexpr unsigned rows=8, cols=4096, block=128;
    auto raw=nano::allocate(device,2*cols*sizeof(uint16_t));
    auto table=nano::allocate(device,2*sizeof(Expert));
    auto order=nano::allocate(device,rows*sizeof(nano::Slot));
    auto values=nano::allocate(device,rows*cols*sizeof(uint16_t));
    auto scale=static_cast<uint16_t*>(raw.contents);
    std::fill_n(scale,2*cols,0x3c00); // out1 and in2 use the same all-ones vector.
    std::memset(table.contents,0,table.length);
    std::memset(order.contents,0,order.length);
    std::memset(values.contents,0,values.length);
    static_cast<Expert*>(table.contents)[1].out1=cols*sizeof(uint16_t);
    static_cast<nano::Slot*>(order.contents)[7].expert=1;
    scale[cols]=0;
    auto w=static_cast<uint16_t*>(values.contents);
    w[0]=0x7c00;
    w[cols]=0xfc00;
    w[2*cols]=0x7c00;
    w[2*cols+1]=0x7c00;
    w[3*cols]=0xfe31;
    // Two groups overflow in the first half-precision writeback.
    // The following butterfly subtracts +inf from +inf.
    for (unsigned j : {0,1,16,17}) w[4*cols+j]=0x7bff;
    w[5*cols+127]=0x7e01;
    // Finite inputs give a single infinity in the last half writeback.
    // The second row then multiplies it by zero in the W1 output scale.
    std::fill_n(w+6*cols,block,0x60b0); // 600.0h
    std::fill_n(w+7*cols,block,0x60b0);
    auto queue=[device newCommandQueue];
    auto cmd=[queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    if (!bridge || !enc) throw std::runtime_error("missing activation pipeline");
    [enc setComputePipelineState:bridge];
    [enc setBuffer:raw offset:0 atIndex:0];
    [enc setBuffer:table offset:0 atIndex:1];
    [enc setBuffer:order offset:0 atIndex:3];
    [enc setBuffer:values offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(8,rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status!=MTLCommandBufferStatusCompleted)
        throw std::runtime_error("activation dispatch failed");
    unsigned total=0;
    for (unsigned r=0;r<rows;++r) {
        unsigned mismatches=0;
        for (unsigned i=0;i<cols;++i) {
            uint16_t magnitude=w[r*cols+i]&0x7fff;
            if (i<block && r==6) mismatches+=w[r*cols+i]!=0x4da8; // 256/sqrt(128)
            else if (i<block && r>=2) mismatches+=magnitude<=0x7c00;
            else if (!r && !i) mismatches+=w[0]!=0x69a8; // 256 * sqrt(128), rounded to half.
            else mismatches+=magnitude!=0;
        }
        std::printf("activation %u mismatches %u/%u\n",r,mismatches,cols);
        total+=mismatches;
    }
    if (total) throw std::runtime_error("wrong activation result");
}

int main(int argc,char** argv) {
    @autoreleasepool {
        setbuf(stdout,nullptr);
        alarm(90);
        try {
            if (argc!=2) throw std::invalid_argument("shader path");
            auto device=MTLCreateSystemDefaultDevice();
            auto src=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]
                                     encoding:NSUTF8StringEncoding error:nullptr];
            if (!src.length || !device) throw std::runtime_error("input");
            nano::ExactKernel k(device,src);
            checkActivation(device,k.bridge);
            puts("complete");
        } catch(const std::exception& e) {
            std::fprintf(stderr,"failed: %s\n",e.what());return 2;
        }
    }
    return 0;
}
