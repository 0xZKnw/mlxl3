// SPDX-License-Identifier: GPL-3.0-or-later
#include "prefill.hpp"
#include <cstdio>
#include <array>
#include <cerrno>
#include <dispatch/dispatch.h>

namespace {
// Do not pin a complete expert shard for the lifetime of a bridge thread.
struct Staging { nano::Buffer weights; };
thread_local Staging staging;
struct Runner {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    nano::Kernel kernel;
    nano::Scratch scratch;
    nano::Buffer x, ids, scores, y;
    Runner(NSString* shader)
        : device(MTLCreateSystemDefaultDevice()), queue([device newCommandQueue]),
          kernel(device,shader), scratch(device,128), x(nano::allocate(device,2048*768*2)),
          ids(nano::allocate(device,2048*40)),scores(nano::allocate(device,2048*40)),
          y(nano::allocate(device,2048*768*4)) {}
};
}

// All command buffers using the shard have completed when nano_batch returns.
extern "C" uint64_t nano_release_staging() noexcept {
    uint64_t bytes=staging.weights.length;
    staging.weights=nil;
    return bytes;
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
            nano::Layer bank(run.device,fd,bytes,records,staging.weights);
            // The checked spans of distinct experts do not overlap. Preserve
            // file offsets in one reusable device buffer across all layers.
            {
                bool errors[4]={};
                auto failures=errors;
                auto* dst=(uint8_t*)staging.weights.contents;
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
            // Serial dispatches reuse the same scratch and indirect arguments.
            // Retain distinct I/O until the entire layer has completed.
            memcpy(run.x.contents,x,rows*768*2);
            memcpy(run.ids.contents,ids,rows*40);
            memcpy(run.scores.contents,scores,rows*40);
            auto cmd=[run.queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            for (uint32_t offset=0; offset<rows; offset+=128) {
                uint32_t count=std::min(128u,rows-offset);
                run.kernel.encode(enc,bank,run.scratch,run.x,run.ids,run.scores,run.y,count,offset);
            }
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted)
                throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: "Nano GPU command failed");
            memcpy(out,run.y.contents,rows*768*4);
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
