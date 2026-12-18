// SPDX-License-Identifier: GPL-3.0-or-later
#include "prefill.hpp"
#include <cstdio>
#include <array>
#include <cerrno>
#include <dispatch/dispatch.h>

namespace {
struct Runner {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    nano::Kernel kernel;
    nano::Scratch scratch;
    nano::Buffer x, ids, scores, y, active;
    Runner(NSString* shader)
        : device(MTLCreateSystemDefaultDevice()), queue([device newCommandQueue]),
          kernel(device,shader), scratch(device,128), x(nano::allocate(device,128*768*2)),
          ids(nano::allocate(device,128*40)),scores(nano::allocate(device,128*40)),
          y(nano::allocate(device,128*768*4)) {}
};
}

// The borrowed host slices remain valid until this function returns. One
// checked read per selected expert per layer, including across 128-row
// blocks. The GPU still uses a separate route plan for each original block.
extern "C" int nano_batch(const char* shader, int fd, int layer, uint32_t rows,
                         uint32_t bytes, const uint32_t* records,
                         const uint16_t* x, const uint32_t* ids, const float* scores, float* out) noexcept {
    @autoreleasepool {
        try {
            if (!rows || rows>2048 || !shader || fd<0 || !x || !ids || !scores || !out) return -1;
            static thread_local Runner run([NSString stringWithUTF8String:shader]);
            nano::Layer bank(run.device,fd,bytes,records,run.active);
            // The checked spans of distinct experts do not overlap. Preserve
            // file offsets in one reusable device buffer across all layers.
            {
                bool errors[4]={};
                auto failures=errors;
                auto* dst=(uint8_t*)run.active.contents;
                auto* table=(const Expert*)bank.table.contents;
                bool seen[512]={};
                for (uint32_t r=0;r<rows*10;++r) {
                    if (ids[r]>=512) return -1;
                    seen[ids[r]]=true;
                }
                std::array<unsigned,512> list;
                size_t used=0;
                for (unsigned i=0;i<512;++i) if (seen[i]) list[used++]=i;
                auto work=list.data();
                dispatch_apply(4,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t j) {
                    for (size_t t=j*used/4;t<(j+1)*used/4;++t) {
                        auto e=table[work[t]];
                        auto copy=[&](uint32_t off, uint32_t len) {
                            while (len) {
                                auto count=pread(fd,dst+off,len,off);
                                if (count<0 && errno==EINTR) continue;
                                if (count<=0) { failures[j]=true; return; }
                                off+=uint32_t(count);
                                len-=uint32_t(count);
                            }
                        };
                        // Merge only contiguous checked spans of this expert. Never
                        // read across another expert, even on a reordered export.
                        if (uint64_t(e.up) + 786432 == e.down) {
                            copy(e.up, 786432 + 393216 * e.k);
                        } else {
                            copy(e.up, 786432); copy(e.down, 393216 * e.k);
                        }
                        if (uint64_t(e.in1) + 1536 == e.out1 &&
                            uint64_t(e.out1) + 8192 == e.in2 &&
                            uint64_t(e.in2) + 8192 == e.out2) {
                            copy(e.in1, 2 * (1536 + 8192));
                        } else {
                            copy(e.in1, 1536); copy(e.out1, 8192);
                            copy(e.in2, 8192); copy(e.out2, 1536);
                        }
                    }
                });
                for (bool error:errors) if (error) return -1;
            }
            // Keep GPU scratch bounded and preserve partial-tile rounding.
            for (uint32_t offset=0; offset<rows; offset+=128) {
                uint32_t count=std::min(128u,rows-offset);
                memcpy(run.x.contents,x+offset*768,count*768*2);
                memcpy(run.ids.contents,ids+offset*10,count*40);
                memcpy(run.scores.contents,scores+offset*10,count*40);
                auto cmd=[run.queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                run.kernel.encode(enc,bank,run.scratch,run.x,run.ids,run.scores,run.y,count);
                [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
                if (cmd.status!=MTLCommandBufferStatusCompleted)
                    throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: "Nano GPU command failed");
                memcpy(out+offset*768,run.y.contents,count*768*4);
            }
            return 0;
        } catch (const std::exception& e) {
            fprintf(stderr,"Nano layer %d failed (%s)\n",layer,e.what());
            return -1;
        } catch (...) {
            // No Objective-C or C++ exception may unwind across the Rust ABI.
            return -1;
        }
    }
}
