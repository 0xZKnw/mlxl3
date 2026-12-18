// SPDX-License-Identifier: GPL-3.0-or-later
#include "nano/exact.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>

// Run on an M5 with native/src/nemochonk/nano_exact.metal as the argument.
// An altered register layout, a compile failure and a capacity mismatch
// must each select the direct four-row QMV pipeline. No model files are needed.

namespace {
constexpr unsigned rows=37;
using Output=std::array<float,rows*768>;

// One complete command buffer including the bridge, the padded tail and
// the final blend. Repeat deterministic data for the two W2 rates.
Output evaluate(id<MTLDevice> device, const nano::ExactKernel& kernel) {
    constexpr uint32_t in1=16+2*786432;
    constexpr uint32_t bytes=in1+19456;
    std::unique_ptr<FILE,decltype(&fclose)> file(std::tmpfile(),fclose);
    if (!file || ftruncate(fileno(file.get()),bytes)) throw std::runtime_error("temp file");
    std::array<Expert,512> table;
    for (unsigned i=0;i<table.size();++i)
        table[i]={16,16+786432,in1,in1+1536,in1+9728,in1+17920,1+i%2,0};
    nano::Buffer weights=nil;
    nano::Layer layer(device,fileno(file.get()),bytes,
                      reinterpret_cast<const uint32_t*>(table.data()),weights);
    auto src=static_cast<uint32_t*>(weights.contents);
    uint32_t bits=974537;
    for (unsigned i=0;i<in1/4;++i) {
        bits^=bits<<13; bits^=bits>>17; bits^=bits<<5;
        src[i]=bits;
    }
    // FP16 0.25 for all input and output scales.
    std::fill(src+in1/4,src+bytes/4,0x34003400u);
    std::array<uint32_t,rows*10> ids;
    auto x=nano::allocate(device,rows*768*2);
    auto scores=nano::allocate(device,rows*10*4);
    auto y=nano::allocate(device,sizeof(Output));
    static_assert(sizeof(Output)==rows*768*4);
    std::memset(y.contents,0xff,sizeof(Output));
    for (unsigned i=0;i<ids.size();++i) {
        ids[i]=(i+i/10)%10;
        static_cast<float*>(scores.contents)[i]=float(1+i%10)/55.f;
    }
    for (unsigned i=0;i<rows*768;++i)
        static_cast<uint16_t*>(x.contents)[i]=uint16_t(0x2800u+((i*71u)&0xbffu));
    nano::ExactScratch scratch;
    scratch.prepare(device);
    auto q=[device newCommandQueue];
    auto cmd=[q commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    kernel.encode(enc,layer,scratch,x,ids.data(),scores,y,rows);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("dispatch");
    Output values;
    std::memcpy(values.data(),y.contents,sizeof(Output));
    bool nonzero=false;
    for (auto v:values) {
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite");
        nonzero|=v!=0;
    }
    if (!nonzero) throw std::runtime_error("empty");
    return values;
}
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
            std::unique_ptr<Output> reference;
            auto run = [&](NSString* source, unsigned width, bool up) {
                nano::ExactKernel k(device,source);
                if ((k.downMpp ? 24u : 48u)!=width || bool(k.upMpp)!=up) throw std::runtime_error("wrong candidate");
                auto out=evaluate(device,k);
                if (!reference) {
                    if (k.downMpp || k.upMpp) throw std::runtime_error("expected direct QMV");
                    reference=std::make_unique<Output>(out);
                }
                if (std::memcmp(out.data(),reference->data(),sizeof(Output)))
                    throw std::runtime_error("projection mismatch");
                std::printf("verified width %u up %d values %zu\n",width,int(up),out.size());
            };
            auto mutant = [&](NSString* needle,NSString* replacement, unsigned width, bool up) {
                auto source=[src stringByReplacingOccurrencesOfString:needle withString:replacement];
                if ([source isEqualToString:src]) throw std::runtime_error("mutation absent");
                run(source,width,up);
            };
            mutant(@"#include <metal_tensor>",@"#error no MPP",48,false);
            run(src,24,true);
            mutant(@"tile*48+pos.x*2+block",@"tile*48+block",48,true);
            mutant(@"(raw+offset)+(tile*48",@"(raw+0)+(tile*48",48,true);
            mutant(@"uint tile=base+8*(r/2);",@"uint tile=base+16;",48,true);
            mutant(@"a.get_capacity()!=8 ||",@"a.get_capacity()!=7 ||",48,false);
            mutant(@"uint tb=(col==0) ? 1 : ta;",@"uint tb=ta;",24,false);
            // Exchange the second and third terms of W1 in both operands.
            // Products are unchanged, only the floating-point order differs.
            auto reordered=src;
            auto replace = [&](NSString* from, NSString* to) {
                auto v=[reordered stringByReplacingOccurrencesOfString:from withString:to];
                if ([v isEqualToString:reordered]) throw std::runtime_error("mutation absent");
                reordered=v;
            };
            replace(@"uint ta=(col&4) ? 4 : col/4;",@"uint ta=(col&4) ? 4 : (col==8 ? 1 : 0);");
            replace(@"uint tb=(col==0) ? 1 : ta;",@"uint tb=(col==0) ? 2 : ta;");
            replace(@"uint tile=sg+8*(r/2+2);",@"uint tile=sg+8*(r<2 ? 1 : r/2+2);");
            replace(@"((sg+8*block)*256+pos.x*2+g)",@"((sg+16*block)*256+pos.x*2+g)");
            run(reordered,24,false);
            run(src,24,true);
            puts("complete");
        } catch(const std::exception& e) {
            std::fprintf(stderr,"failed: %s\n",e.what());return 2;
        }
    }
    return 0;
}
